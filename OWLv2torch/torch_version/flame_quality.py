"""Experimental support-only selection of FLAME proposal corrections."""

import random
from copy import copy
from statistics import mean

import torch
from torch.nn.functional import normalize
from torchvision.ops import box_iou

from .flame import _load, select_detections
from .flame_alpha import coco_map
from .flame_svm import RBFScorer
from .flame_tta import fuse_views, map_boxes, resolve_views, view_image

HEADS = ("base", "visual", "fgo", "visual+fgo")
COMPONENTS = ("visual", "fgo", "neighbors")


def fit_near_head(samples, device):
    """Standardized ridge as in dior_quality_embeddings, folded into an objectness logit delta."""
    x, y = [torch.cat(block).double() for block in zip(*samples)]
    if not 0 < y.sum() < len(y):
        raise ValueError("Visual near-miss fit needs both tight and near proposals")
    mu, std = x.mean(0), x.std(0).clamp_min(1e-8)
    z = (x - mu) / std
    w = torch.linalg.solve(z.T @ z + .1 * len(y) * torch.eye(z.size(1), dtype=z.dtype), z.T @ (y - y.mean()))
    weight = 2 * w / std
    bias = 2 * (y.mean() - .5) - mu @ weight
    return weight.float().to(device), bias.float().to(device), int(y.sum()), len(y)


def sample_foreground(boxes, logits, objectness, gt_boxes, rng, hard, random_count, max_per_object, max_per_view):
    """Class-agnostic rows of one support view: (positive indices, negative indices)."""
    gt_boxes = gt_boxes.to(boxes.device)
    empty = torch.empty(0, dtype=torch.long, device=boxes.device)
    if len(gt_boxes):
        ious = box_iou(boxes, gt_boxes)
        overlap = ious.max(1).values
        best = ious.topk(min(max_per_object, len(boxes)), dim=0)
        positive = best.indices[best.values >= 0.7].unique()
        if len(positive) > max_per_view:
            positive = positive[torch.randperm(len(positive), generator=rng)[:max_per_view].to(boxes.device)]
    else:
        overlap, positive = boxes.new_zeros(len(boxes)), empty
    background = (overlap < 0.3).nonzero()[:, 0]
    score = (torch.sigmoid(logits).max(1).values * torch.sigmoid(objectness))[background]
    hard_rows = background[score.argsort(descending=True)[:hard]]
    rest = background[~torch.isin(background, hard_rows)]
    easy = rest[torch.randperm(len(rest), generator=rng)[:random_count].to(boxes.device)]
    return positive, torch.cat((hard_rows, easy))


def rerank(detections):
    """Discount same-class rivals once, after NMS and any view fusion."""
    boxes, scores, labels = detections
    if len(scores) < 2:
        return detections
    overlap = box_iou(boxes, boxes).nan_to_num().fill_diagonal_(0)
    relative = scores / (scores[:, None] + scores).clamp_min(1e-10)
    rival = (overlap * relative * (labels[:, None] == labels)).amax(1)
    scores = scores * (1 - rival).square()
    order = scores.argsort(descending=True, stable=True)
    return boxes[order], scores[order], labels[order]


def samples(features, visual, logits, obj, boxes, gt, rng):
    gt = gt.to(boxes.device)
    idx = obj.topk(min(100, len(obj))).indices
    q = box_iou(boxes[idx], gt).amax(1) if len(gt) else obj.new_zeros(len(idx))
    keep = (q >= .7) | ((q >= .1) & (q < .5))
    near = normalize(visual[idx[keep]], dim=1).cpu(), (q[keep] >= .7).cpu()
    pos, neg = sample_foreground(boxes, logits, obj, gt, rng, 100, 100, 4, 200)
    rows = features[torch.cat((pos, neg))].half().cpu()
    return near, (rows, torch.arange(len(rows)) < len(pos))


def fit_heads(flame, bank, selected):
    heads = {}
    if "visual" in selected:
        near = [a for a, _ in bank]
        y = torch.cat([labels for _, labels in near])
        if y.any() and not y.all():
            heads["visual"] = fit_near_head(near, "cpu")[:2]
    if "fgo" in selected:
        x, y = (torch.cat(block) for block in zip(*(b for _, b in bank)))
        if y.any() and not y.all():
            heads["fgo"] = flame._fit_class_svm(x, y.long(), 0)
    return heads


def deltas(flame, features, visual):
    heads = flame._quality_heads
    near = fg = 0
    if "visual" in heads:
        weight, bias = heads["visual"]
        near = normalize(visual, dim=1) @ weight.to(visual.device) + bias.to(visual.device)
    if "fgo" in heads:
        if flame._quality_scorer is None:
            flame._quality_scorer = RBFScorer([heads["fgo"]], flame.device)
        fg = 2 * flame._quality_scorer(flame._ape_features(features))[:, 0]
    return near, fg


@torch.no_grad()
def predict_variants(flame, image, views, top_k, nms):
    """Share the detector, classifier and both quality heads across all eight choices."""
    image = _load(image)
    parts = {name: [] for name in HEADS}
    outputs = flame.proposal_features([view_image(v, image) for v in views])
    for view, (embeds, visual, logits, obj, boxes) in zip(views, outputs):
        features = flame.select_features(embeds, visual)
        prob = flame._class_probability(features, logits)
        near, fg = deltas(flame, features, visual)
        boxes = flame.refine_boxes(visual, boxes)
        for name in HEADS:
            adjusted = obj + (near if "visual" in name else 0) + (fg if "fgo" in name else 0)
            scores = prob * flame._objectness_weight(adjusted)
            b, s, c = select_detections(boxes, scores, 0., top_k, nms, multi_label=flame.multi_label)
            parts[name].append((map_boxes(view, b, image.width, image.height, inverse=True).cpu(), s.cpu(), c.cpu()))
    result = {}
    for name, rows in parts.items():
        result[name] = fuse_views(rows, top_k)
        result[name + "+neighbors"] = rerank(result[name])
    return result


def training_subset(full, box_groups, held):
    """Share immutable sampled rows and encoders. Fit every learned head on training images only."""
    fold = copy(full)
    fold.svms = [None] * len(full.queries)
    fold.examples, fold._example_groups = [], []
    for chunks, groups in zip(full.examples, full._example_groups):
        fold.examples.append([row for row, i in zip(chunks, groups) if i not in held])
        fold._example_groups.append([i for i in groups if i not in held])
    fold.box_examples = [row for row, i in zip(full.box_examples, box_groups) if i not in held]
    fold._oof_records = [r for r in full._oof_records if r["group_id"] not in held]
    return fold.fit()


def choose(scores, rule):
    effects = {}
    for component in COMPONENTS:
        on = [score for name, score in scores.items() if component in name]
        off = [score for name, score in scores.items() if component not in name]
        effects[component] = mean(on) - mean(off)
    best = max(scores, key=scores.get)
    marginal = tuple(c for c in COMPONENTS if effects[c] > 0)
    selected = marginal if rule == "mean_effect" else tuple(c for c in COMPONENTS if c in best)
    return dict(pooled=scores, effects=effects, best=best, marginal=marginal, rule=rule, selected=selected)


def fit_quality(flame, support, rule, folds, seed, views, tta, top_k, nms):
    if rule not in ("mean_effect", "best"):
        raise ValueError("rule must be 'mean_effect' or 'best'")
    if flame.svm_backend != "torch":
        raise ValueError("Quality cross-validation requires svm_backend='torch'")
    support = list(support)
    if not isinstance(folds, int) or not 2 <= folds <= len(support):
        raise ValueError("folds must be between 2 and the number of support images")
    views, tta = resolve_views(views), resolve_views(tta)
    records = []
    for _, boxes, labels in support:
        gt = torch.as_tensor(boxes, dtype=torch.float32, device="cpu").reshape(-1, 4)
        ids = (torch.zeros(len(gt), dtype=torch.long) if labels is None else
               torch.as_tensor(labels, dtype=torch.long, device="cpu").reshape(-1))
        if len(ids) != len(gt) or (ids < 0).any() or (ids >= len(flame.queries)).any():
            raise ValueError("Expected one valid query index per support box")
        records.append(dict(gt_boxes=gt, gt_labels=ids))
    if not any(len(r["gt_boxes"]) for r in records):
        raise ValueError("Quality selection requires at least one annotated object")

    full = copy(flame)
    full._reset_support()
    full._rng.manual_seed(seed)
    fg_rng = torch.Generator().manual_seed(1000 + seed)
    bank, box_groups = [], []
    for j, view in enumerate(views):
        for i, ((source, _, _), record) in enumerate(zip(support, records)):
            image = _load(source)
            gt = map_boxes(view, record["gt_boxes"], image.width, image.height, inverse=False)
            emb, visual, logits, obj, boxes = next(full.proposal_features([view_image(view, image)]))
            features = full.select_features(emb, visual)
            before = len(full.box_examples)
            full._add_proposals((features, logits, obj, boxes), gt, record["gt_labels"], visual_feats=visual,
                                group_id=i, record_oof=view == "identity" or (j == 0 and "identity" not in views))
            box_groups.extend([i] * (len(full.box_examples) - before))
            bank.append((i, samples(features, visual, logits, obj, boxes, gt, fg_rng)))
    full._next_group_id = len(support)

    order = list(range(len(support)))
    random.Random(seed).shuffle(order)
    predictions = [None] * len(support)

    def evaluate(indices):
        truth = [records[i] for i in indices]
        return {name: coco_map(truth, [predictions[i][name] for i in indices], len(full.queries))
                for name in predictions[indices[0]]}

    diagnostics = []
    for f in range(folds):
        held = set(order[f::folds])
        fold = training_subset(full, box_groups, held)
        fold._quality_heads = fit_heads(fold, [row for i, row in bank if i not in held], COMPONENTS)
        for i in sorted(held):
            predictions[i] = predict_variants(fold, support[i][0], tta, top_k, nms)
        scores = evaluate(sorted(held))
        diagnostics.append(dict(held=sorted(held), heads=tuple(fold._quality_heads), alpha=fold.alpha,
                                scores=scores, best=max(scores, key=scores.get)))
        del fold

    info = choose(evaluate(range(len(support))), rule)
    full.fit()
    full._quality_heads = fit_heads(full, [row for _, row in bank], info["selected"])
    full.quality_tuning = dict(**info, folds=diagnostics, seed=seed, views=views, tta=tta, top_k=top_k, nms=nms)
    flame.__dict__.update(vars(full))
    return flame
