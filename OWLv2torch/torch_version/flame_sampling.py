"""Spatial sampling, capped positives and fixed-budget hard-negative mining for FLAME."""

from __future__ import annotations

import math
import time

import torch
from torch.nn.functional import normalize
from torchvision.ops import box_iou, nms


def _validate_counts(hard_negatives, random_negatives, max_positives_per_object):
    if any(not isinstance(n, int) or n < 0 for n in (hard_negatives, random_negatives)):
        raise ValueError("Negative sample counts must be nonnegative integers")
    if max_positives_per_object is not None and (
        not isinstance(max_positives_per_object, int) or max_positives_per_object < 1
    ):
        raise ValueError("max_positives_per_object must be None or a positive integer")


def _validate_patch_options(count, patch_centers, uncovered_positive, exclude_own_negatives, device):
    if uncovered_positive not in (None, "best", "mean"):
        raise ValueError("uncovered_positive must be None, 'best' or 'mean'")
    if not isinstance(exclude_own_negatives, bool):
        raise ValueError("exclude_own_negatives must be a boolean")
    if patch_centers is None:
        if uncovered_positive is not None or exclude_own_negatives:
            raise ValueError("patch_centers is required for spatial sampling options")
        return None
    grid = math.isqrt(count)
    if not grid or grid * grid != count:
        raise ValueError("Spatial sampling requires a full square proposal grid")
    centers = torch.as_tensor(patch_centers, dtype=torch.float32, device=device)
    if centers.shape != (count, 2) or not bool(torch.isfinite(centers).all()):
        raise ValueError(f"patch_centers must have shape ({count}, 2) with finite coordinates")
    # Verify full row-major cell centres, rather than accepting a pruned grid
    # that happens to have a square number of rows.
    axis = (torch.arange(grid, device=device) + 0.5) * (2 * centers[0, 0])
    yy, xx = torch.meshgrid(axis, axis, indexing="ij")
    expected = torch.stack((xx.flatten(), yy.flatten()), dim=-1)
    if centers[0, 0] <= 0 or not torch.allclose(centers, expected, rtol=1e-4, atol=1e-4):
        raise ValueError("patch_centers must describe the full square grid in row-major order")
    return centers


def _ignored(props, ignore_boxes, ignore_ioa):
    """Proposals whose predicted box lies mostly (IoA >= ``ignore_ioa``) inside any ignore box, or None."""
    if not isinstance(ignore_ioa, (int, float)) or not math.isfinite(ignore_ioa) or not 0 < ignore_ioa <= 1:
        raise ValueError("ignore_ioa must be in (0, 1]")
    if ignore_boxes is None:
        return None
    regions = torch.as_tensor(ignore_boxes, dtype=torch.float32, device=props.device).reshape(-1, 4)
    if not len(regions):
        return None
    lt = torch.maximum(props[:, None, :2], regions[None, :, :2])
    rb = torch.minimum(props[:, None, 2:], regions[None, :, 2:])
    inter = (rb - lt).clamp_min(0).prod(-1)
    area = (props[:, 2:] - props[:, :2]).clamp_min(0).prod(-1)
    return (inter / area.clamp_min(1e-6)[:, None]).max(1).values >= ignore_ioa


def _inside_boxes(centers, boxes):
    # Half-open bounds keep cell centres on an image's right/bottom edge in
    # padding, and assign a shared edge consistently to just one side.
    return ((centers[:, None] >= boxes[None, :, :2]).all(-1)
            & (centers[:, None] < boxes[None, :, 2:]).all(-1))


def _cap_positives(features, overlap, matched, cap):
    positives = (overlap >= 0.7).nonzero()[:, 0]
    if cap is None or not len(positives):
        return positives
    selected = []
    for object_id in matched[positives].unique():
        candidates = positives[matched[positives] == object_id]
        if len(candidates) <= cap:
            selected.append(candidates)
            continue
        # Start at the tightest proposal, then cover different feature directions.
        candidates = candidates[overlap[candidates].argsort(descending=True, stable=True)]
        x = normalize(features[candidates].float(), dim=-1)
        chosen = [0]
        distance = x.new_full((len(x),), float("inf"))
        for _ in range(cap - 1):
            distance = torch.minimum(distance, (1 - x @ x[chosen[-1]]).clamp_min(0))
            distance[chosen] = -1
            chosen.append(int(distance.argmax()))
        selected.append(candidates[torch.tensor(chosen, device=candidates.device)])
    return torch.cat(selected).sort().values


@torch.inference_mode()
def sample_proposals(proposals, boxes, labels, classes, rng, *, hard_negatives=50,
                     random_negatives=50, max_positives_per_object=None,
                     patch_centers=None, uncovered_positive=None, exclude_own_negatives=False,
                     ignore_boxes=None, ignore_ioa=0.5):
    """Return indices and optional prototype rows per query.

    Spatial options require the full square grid's cell centres in box pixels.
    Uncovered objects have no proposal at IoU >= 0.7. Each gains its best inside
    proposal or one L2-normalized mean feature; a box without inside centres
    falls back to the cell containing its centre. Positive/prototype source
    rows are excluded from negatives. Random priorities come from the original
    unfiltered pool, keeping draws paired across spatial options. Defaults
    retain the original sampler, including its RNG stream.

    ``ignore_boxes`` are regions with unlabelled or ambiguous objects (e.g.
    KITTI DontCare). A proposal whose predicted box lies at least
    ``ignore_ioa`` inside one is no negative for any query; positives are
    unaffected. Filtering keeps random draws paired, as for spatial options.
    """
    _validate_counts(hard_negatives, random_negatives, max_positives_per_object)
    features, logits, objectness, props = proposals
    centers = _validate_patch_options(len(props), patch_centers, uncovered_positive,
                                      exclude_own_negatives, props.device)
    boxes = torch.as_tensor(boxes, dtype=torch.float32, device=props.device).reshape(-1, 4)
    labels = (torch.zeros(len(boxes), dtype=torch.long, device=props.device) if labels is None
              else torch.as_tensor(labels, device=props.device))
    if len(labels) != len(boxes):
        raise ValueError(f"got {len(boxes)} boxes but {len(labels)} labels")
    if bool(((labels < 0) | (labels >= classes)).any()):
        raise ValueError("Support labels must index the queries")
    scores = torch.sigmoid(logits) * torch.sigmoid(objectness)[:, None]
    ignored = _ignored(props, ignore_boxes, ignore_ioa)
    states = []
    for c in range(classes):
        own = boxes[labels == c]
        if len(own):
            ious = box_iou(props, own)
            overlap, matched = ious.max(1)
            uncovered = ~(ious >= 0.7).any(0)
        else:
            overlap = props.new_zeros(len(props))
            matched = torch.zeros(len(props), dtype=torch.long, device=props.device)
            uncovered = torch.empty(0, dtype=torch.bool, device=props.device)
        positive = _cap_positives(features, overlap, matched, max_positives_per_object)
        represented = len(matched[positive].unique()) if len(positive) else 0
        prototypes = features.new_empty((0, features.shape[-1]))
        inside = _inside_boxes(centers, own) if centers is not None else None
        extra_indices, extra_features, positive_sources = [], [], []
        if uncovered_positive is not None:
            grid = math.isqrt(len(props))
            cell_size = 2 * centers[0, 0]
            for object_id in uncovered.nonzero()[:, 0]:
                candidates = inside[:, object_id].nonzero()[:, 0]
                if not len(candidates):
                    xy = ((own[object_id, :2] + own[object_id, 2:]) / (2 * cell_size)).floor().long()
                    xy = xy.clamp(0, grid - 1)
                    candidates = (xy[1] * grid + xy[0]).reshape(1)
                if uncovered_positive == "best":
                    selected = candidates[ious[candidates, object_id].argmax()].reshape(1)
                    extra_indices.append(selected)
                    positive_sources.append(selected)
                else:
                    extra_features.append(normalize(features[candidates].float().mean(0), dim=0))
                    positive_sources.append(candidates)
            if extra_indices:
                positive = torch.cat((positive, *extra_indices))
            if extra_features:
                prototypes = torch.stack(extra_features)
            represented += int(uncovered.sum())
        negative_mask = overlap < 0.3
        baseline_negative = negative_mask.nonzero()[:, 0]
        baseline_hard = baseline_negative[scores[baseline_negative, c].argsort(descending=True)[:hard_negatives]]
        baseline_rest = baseline_negative[~torch.isin(baseline_negative, baseline_hard)]
        # Consume exactly the legacy RNG stream, regardless of spatial options.
        # Filtering this complete order retains every still-eligible random
        # anchor and fills vacancies without perturbing later classes/images.
        baseline_order = baseline_rest[torch.randperm(len(baseline_rest), generator=rng).to(baseline_rest.device)]
        baseline_easy = baseline_order[:random_negatives]
        excluded = 0
        if exclude_own_negatives:
            excluded = int((negative_mask & inside.any(1)).sum())
            negative_mask &= ~inside.any(1)
        ignored_negatives = 0
        if ignored is not None:
            ignored_negatives = int((negative_mask & ignored).sum())
            negative_mask &= ~ignored
        protected = (torch.cat(positive_sources).unique() if positive_sources
                     else torch.empty(0, dtype=torch.long, device=props.device))
        source_excluded = int(negative_mask[protected].sum())
        negative_mask[protected] = False
        if excluded or source_excluded or ignored_negatives:
            negative = negative_mask.nonzero()[:, 0]
            hard = negative[scores[negative, c].argsort(descending=True)[:hard_negatives]]
            random_eligible = negative_mask.clone()
            random_eligible[hard] = False
            # Former hard negatives can become random-eligible when scores tie
            # at the budget boundary. Put them after the baseline random order.
            priority = torch.cat((baseline_order, baseline_hard))
            easy = priority[random_eligible[priority]][:random_negatives]
            changed_hard = int((~torch.isin(hard, baseline_hard)).sum())
            changed_easy = int((~torch.isin(easy, baseline_easy)).sum())
            unnecessary_changes = int((random_eligible[baseline_easy] & ~torch.isin(baseline_easy, easy)).sum())
        else:
            negative, hard, easy = baseline_negative, baseline_hard, baseline_easy
            changed_hard = changed_easy = unnecessary_changes = 0
        states.append(dict(positive=positive, negative_pool=negative, hard=hard, easy=easy,
                           prototypes=prototypes, uncovered_objects=int(uncovered.sum()),
                           excluded_negatives=excluded, ignored_negatives=ignored_negatives,
                           positive_sources=protected,
                           source_excluded_negatives=source_excluded,
                           changed_initial_hard_negatives=changed_hard,
                           changed_random_negatives=changed_easy,
                           unnecessary_random_negative_changes=unnecessary_changes,
                           positive_before=int((overlap >= 0.7).sum()), objects=len(own),
                           represented_objects=represented))
    return states


def _synchronize(device):
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def _counts(flame):
    counts = []
    for chunks in flame.examples:
        y = torch.cat([y for _, y in chunks]) if chunks else torch.empty(0)
        counts.append(dict(positive=int((y == 1).sum()), negative=int((y == 0).sum())))
    return counts


def _populate(flame, support, selections, *, tune_oof: bool = True):
    flame.examples = [[] for _ in flame.queries]
    flame._example_groups = [[] for _ in flame.queries]
    flame._oof_records = []
    record_oof = flame._auto_alpha and tune_oof
    if record_oof:
        from .flame_alpha import prepare_oof_record
    for group_id, (record, states) in enumerate(zip(support, selections)):
        proposals = record[0]
        features = proposals[0]
        for c, state in enumerate(states):
            flame._append(c, features[state["positive"].to(features.device)], 1, group_id=group_id)
            flame._append(c, state["prototypes"], 1, group_id=group_id)
            negatives = torch.cat((state["hard"], state["easy"]))
            flame._append(c, features[negatives.to(features.device)], 0, group_id=group_id)
        if record_oof:
            ignore_boxes = record[4] if len(record) == 5 else None
            flame._oof_records.append(prepare_oof_record(
                group_id, proposals[0], proposals[1], proposals[2], proposals[3],
                record[1], record[2], ignore_boxes=ignore_boxes,
            ))
    flame._next_group_id = len(support)
    flame._loaded_without_oof = False
    flame._oof_dirty = bool(record_oof and flame._oof_records)


def fit_support(flame, support, *, max_positives_per_object=None, mining_rounds=0,
                mining_nms=None, hard_negatives=50, random_negatives=50, seed=0,
                uncovered_positive=None, exclude_own_negatives=False, ignore_ioa=0.5):
    """Fit from cached (proposals, xyxy ground-truth boxes, labels) records.

    Records may include a fourth element, (height, width), required by spatial
    sampling options, and a fifth, the record's ignore boxes (fourth may be None). A mining round replaces hard negatives while retaining
    the original random anchors and selected positives, including prototypes.
    This keeps the training-bank budget fixed.
    Ground truth must cover every instance of every query in the support images.
    The full support pool is caller-owned and is not saved in a checkpoint.
    """
    _validate_counts(hard_negatives, random_negatives, max_positives_per_object)
    if not isinstance(mining_rounds, int) or mining_rounds < 0:
        raise ValueError("mining_rounds must be a nonnegative integer")
    if mining_nms is not None and (not math.isfinite(mining_nms) or not 0 < mining_nms <= 1):
        raise ValueError("mining_nms must be None or between 0 and 1")
    support = list(support)
    if not support:
        raise ValueError("At least one fully annotated support record is required")
    config = dict(max_positives_per_object=max_positives_per_object, mining_rounds=mining_rounds,
                  mining_nms=mining_nms, hard_negatives=hard_negatives,
                  random_negatives=random_negatives, seed=seed,
                  uncovered_positive=uncovered_positive, exclude_own_negatives=exclude_own_negatives,
                  ignore_ioa=ignore_ioa)
    rng = torch.Generator().manual_seed(seed)
    _synchronize(flame.device)
    start = time.perf_counter()
    selections = []
    with torch.inference_mode():
        for record in support:
            if len(record) not in (3, 4, 5):
                raise ValueError("Support records must contain proposals, boxes, labels and optional "
                                 "(height, width) and ignore boxes")
            proposals, boxes, labels = record[:3]
            centers = None
            if uncovered_positive is not None or exclude_own_negatives:
                if len(record) < 4 or record[3] is None:
                    raise ValueError("Spatial sampling requires (height, width) in every support record")
                centers = flame.patch_centers(*record[3])
            states = sample_proposals(tuple(t.to(flame.device) for t in proposals), boxes, labels,
                                      len(flame.queries), rng, hard_negatives=hard_negatives,
                                      random_negatives=random_negatives,
                                      max_positives_per_object=max_positives_per_object,
                                      patch_centers=centers, uncovered_positive=uncovered_positive,
                                      exclude_own_negatives=exclude_own_negatives,
                                      ignore_boxes=record[4] if len(record) == 5 else None, ignore_ioa=ignore_ioa)
            selections.append([{k: v.cpu() if torch.is_tensor(v) else v for k, v in s.items()} for s in states])
    _populate(flame, support, selections)
    _synchronize(flame.device)
    stats = dict(config=config, sampling_seconds=time.perf_counter() - start,
                 initial_counts=_counts(flame), rounds=[])
    stats["objects"] = [sum(states[c]["objects"] for states in selections) for c in range(len(flame.queries))]
    stats["represented_objects"] = [sum(states[c]["represented_objects"] for states in selections)
                                    for c in range(len(flame.queries))]
    stats["positive_before"] = [sum(states[c]["positive_before"] for states in selections)
                               for c in range(len(flame.queries))]
    for key in ("uncovered_objects", "excluded_negatives", "ignored_negatives", "source_excluded_negatives",
                "changed_initial_hard_negatives", "changed_random_negatives", "unnecessary_random_negative_changes"):
        stats[key] = [sum(states[c][key] for states in selections) for c in range(len(flame.queries))]
    stats["random_negative_order"] = "baseline_pool_permutation"
    stats["mean_source_negatives"] = "exclude"

    def fit_once():
        _synchronize(flame.device)
        started = time.perf_counter()
        flame.fit()
        _synchronize(flame.device)
        return dict(fit_seconds=time.perf_counter() - started,
                    solver=[head.get("fit") if head else None for head in flame.svms])

    stats["initial_fit"] = fit_once()
    for _ in range(mining_rounds):
        _synchronize(flame.device)
        start = time.perf_counter()
        changed, total, fallback = 0, 0, 0
        with torch.inference_mode():
            for record, states in zip(support, selections):
                proposals = record[0]
                features, logits, objectness, boxes = (t.to(flame.device) for t in proposals)
                scores = flame.scores(features, logits, objectness)
                for c, state in enumerate(states):
                    eligible = state["negative_pool"].to(flame.device)
                    easy = state["easy"].to(flame.device)
                    eligible = eligible[~torch.isin(eligible, easy)]
                    budget = len(state["hard"])
                    ranked = eligible[scores[eligible, c].argsort(descending=True)]
                    if mining_nms is None:
                        selected = ranked[:budget]
                    else:
                        selected = ranked[nms(boxes[ranked], scores[ranked, c], mining_nms)[:budget]]
                        if len(selected) < budget:
                            fill = ranked[~torch.isin(ranked, selected)][:budget - len(selected)]
                            fallback += len(fill)
                            selected = torch.cat((selected, fill))
                    selected = selected.cpu()
                    if len(selected) != budget or bool(torch.isin(selected, state["easy"]).any()):
                        raise RuntimeError("Mining changed the negative budget or duplicated random anchors")
                    changed += int((~torch.isin(selected, state["hard"])).sum())
                    total += budget
                    state["hard"] = selected
        _populate(flame, support, selections, tune_oof=False)
        if _counts(flame) != stats["initial_counts"]:
            raise RuntimeError("A mining round changed the positive or negative sample counts")
        _synchronize(flame.device)
        stage = dict(mining_seconds=time.perf_counter() - start, changed_hard_negatives=changed,
                     hard_negative_count=total, nms_fill_count=fallback)
        stage.update(fit_once())
        stats["rounds"].append(stage)
    stats["final_counts"] = _counts(flame)
    flame.sampling_config, flame.sampling_stats = config, stats
    return flame
