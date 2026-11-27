"""Support-only out-of-fold global alpha selection for FLAME.

Fits K-fold image-grouped SVMs on the already-added boxed support examples,
scores each held-out support image with its fold's SVMs, and picks the single
global ``alpha`` that maximizes COCO-style mAP@[.5:.95] over the pooled
out-of-fold detections. Uses pure PyTorch/NumPy so ``OWLv2torch`` keeps no
runtime dependency on ``pycocotools``.
"""

from __future__ import annotations

from collections import defaultdict
from typing import Sequence

import numpy as np
import torch
from torchvision.ops import box_iou

from .flame_svm import RBFScorer

DEFAULT_ALPHA_GRID: tuple[float, ...] = (0.0, 0.5, 1.0, 2.0, 3.0, 4.0, 6.0, 8.0, 12.0, 16.0)
_IOU_THRESHOLDS = np.linspace(0.50, 0.95, 10)
_RECALL_THRESHOLDS = np.linspace(0.0, 1.0, 101)


def prepare_oof_record(
    group_id: int,
    features: torch.Tensor,
    logits: torch.Tensor,
    objectness: torch.Tensor,
    boxes: torch.Tensor,
    gt_boxes,
    gt_labels=None,
    ignore_boxes=None,
    *,
    max_proposals: int = 1000,
) -> dict:
    """Build a compact CPU record for out-of-fold alpha evaluation on one support image.

    Retains the top ``max_proposals`` proposals by objectness plus any proposal
    overlapping a ground-truth box at IoU >= 0.3, so recall matches the full grid
    while keeping host memory small even with DINO-concatenated features.
    """
    gt_t = torch.as_tensor(gt_boxes, dtype=torch.float32, device=boxes.device).reshape(-1, 4)
    if gt_labels is None:
        labels_t = torch.zeros(len(gt_t), dtype=torch.long, device=boxes.device)
    else:
        labels_t = torch.as_tensor(gt_labels, dtype=torch.long, device=boxes.device).reshape(-1)
    if len(labels_t) != len(gt_t):
        raise ValueError(f"got {len(gt_t)} boxes but {len(labels_t)} labels")

    n = len(boxes)
    if n > max_proposals:
        keep = torch.topk(objectness, max_proposals).indices
        if len(gt_t):
            matched = (box_iou(boxes.float(), gt_t).max(dim=1).values >= 0.3).nonzero()[:, 0]
            if len(matched):
                keep = torch.cat((keep, matched)).unique()
        features = features[keep]
        logits = logits[keep]
        objectness = objectness[keep]
        boxes = boxes[keep]

    ign_t = (None if ignore_boxes is None
             else torch.as_tensor(ignore_boxes, dtype=torch.float32).reshape(-1, 4).cpu())
    return {
        "group_id": int(group_id),
        "features": features.detach().half().cpu(),
        "logits": logits.detach().half().cpu(),
        "objectness": objectness.detach().half().cpu(),
        "boxes": boxes.detach().float().cpu(),
        "gt_boxes": gt_t.detach().float().cpu(),
        "gt_labels": labels_t.detach().long().cpu(),
        "ignore_boxes": ign_t,
    }


def make_stratified_folds(records: Sequence[dict], num_folds: int = 5) -> dict[int, int]:
    """Assign each ``group_id`` to one of ``num_folds`` folds, balancing rare classes first."""
    groups = []
    group_classes: dict[int, set[int]] = {}
    class_counts: dict[int, int] = defaultdict(int)
    for rec in records:
        gid = rec["group_id"]
        if gid in group_classes:
            continue
        groups.append(gid)
        cs = set(rec["gt_labels"].tolist())
        group_classes[gid] = cs
        for c in cs:
            class_counts[c] += 1

    k = max(2, min(int(num_folds), len(groups)))
    ordered = sorted(
        groups,
        key=lambda g: (min((class_counts[c] for c in group_classes[g]), default=10**9), -len(group_classes[g]), g),
    )
    fold_sizes = [0] * k
    fold_class_counts = [defaultdict(int) for _ in range(k)]
    assignment: dict[int, int] = {}
    for gid in ordered:
        cs = group_classes[gid]
        best_f = min(
            range(k),
            key=lambda f: (
                sum(fold_class_counts[f][c] / max(class_counts[c], 1) for c in cs),
                fold_sizes[f],
                f,
            ),
        )
        assignment[gid] = best_f
        fold_sizes[best_f] += 1
        for c in cs:
            fold_class_counts[best_f][c] += 1
    return assignment


def _box_ioa(det_boxes: torch.Tensor, ignore_boxes: torch.Tensor) -> torch.Tensor:
    lt = torch.maximum(det_boxes[:, None, :2], ignore_boxes[None, :, :2])
    rb = torch.minimum(det_boxes[:, None, 2:], ignore_boxes[None, :, 2:])
    inter = (rb - lt).clamp_min(0).prod(-1)
    area = (det_boxes[:, 2:] - det_boxes[:, :2]).clamp_min(0).prod(-1)
    return inter / area.clamp_min(1e-6)[:, None]


def coco_map(
    records: Sequence[dict],
    detections: Sequence[tuple[torch.Tensor, torch.Tensor, torch.Tensor]],
    num_classes: int,
) -> float:
    """Compute COCO-style box mAP@[.5:.95] across ``records`` (pure PyTorch/NumPy).

    Each entry in ``detections`` is ``(boxes [K,4], scores [K], labels [K])`` on CPU.
    """
    gt_counts = [0] * num_classes
    per_class_img_gt: list[dict[int, torch.Tensor]] = [{} for _ in range(num_classes)]
    img_ignore: dict[int, torch.Tensor | None] = {}
    for img_idx, rec in enumerate(records):
        gt_b = rec["gt_boxes"]
        gt_l = rec["gt_labels"]
        img_ignore[img_idx] = rec.get("ignore_boxes")
        if len(gt_b):
            for c in gt_l.unique().tolist():
                if 0 <= c < num_classes:
                    mask = gt_l == c
                    boxes_c = gt_b[mask]
                    per_class_img_gt[c][img_idx] = boxes_c
                    gt_counts[c] += len(boxes_c)

    # Pre-group detections by (class, image)
    per_class_dets: list[list[tuple[int, float, int]]] = [[] for _ in range(num_classes)]
    det_boxes_by_img = [d[0] for d in detections]
    for img_idx, (_, scores, labels) in enumerate(detections):
        if not len(scores):
            continue
        sc_list = scores.tolist()
        lb_list = labels.tolist()
        for det_i, (s, c) in enumerate(zip(sc_list, lb_list)):
            if 0 <= c < num_classes:
                per_class_dets[c].append((img_idx, s, det_i))

    aps = []
    num_t = len(_IOU_THRESHOLDS)
    for c in range(num_classes):
        n_gt = gt_counts[c]
        if n_gt == 0:
            continue
        entries = per_class_dets[c]
        if not entries:
            aps.append(0.0)
            continue
        # Group by image to compute IoUs once per image, then sort globally by score.
        by_img: dict[int, list[tuple[float, int]]] = defaultdict(list)
        for img_idx, s, det_i in entries:
            by_img[img_idx].append((s, det_i))

        all_scores = []
        all_tp = []
        all_fp = []
        for img_idx, img_entries in by_img.items():
            img_entries.sort(key=lambda x: -x[0])
            det_idx = torch.tensor([di for _, di in img_entries], dtype=torch.long)
            scores_arr = np.array([s for s, _ in img_entries], dtype=np.float64)
            d_boxes = det_boxes_by_img[img_idx][det_idx]
            n_d = len(d_boxes)

            gt_c = per_class_img_gt[c].get(img_idx)
            ign = img_ignore[img_idx]
            ign_mask = (
                (_box_ioa(d_boxes, ign).max(dim=1).values >= 0.5).numpy()
                if ign is not None and len(ign) else np.zeros(n_d, dtype=bool)
            )

            tp = np.zeros((num_t, n_d), dtype=np.float64)
            fp = np.zeros((num_t, n_d), dtype=np.float64)
            if gt_c is not None and len(gt_c):
                ious = box_iou(d_boxes, gt_c).numpy()
                n_g = len(gt_c)
                for ti, thr in enumerate(_IOU_THRESHOLDS):
                    matched_gt = np.zeros(n_g, dtype=bool)
                    for di in range(n_d):
                        row = ious[di]
                        best_g = -1
                        best_iou = thr - 1e-12
                        for gi in range(n_g):
                            if not matched_gt[gi] and row[gi] >= best_iou:
                                best_iou = row[gi]
                                best_g = gi
                        if best_g >= 0:
                            matched_gt[best_g] = True
                            tp[ti, di] = 1.0
                        elif not ign_mask[di]:
                            fp[ti, di] = 1.0
            else:
                fp[:, ~ign_mask] = 1.0

            all_scores.append(scores_arr)
            all_tp.append(tp)
            all_fp.append(fp)

        scores_cat = np.concatenate(all_scores)
        order = np.argsort(-scores_cat, kind="mergesort")
        tp_cat = np.concatenate(all_tp, axis=1)[:, order]
        fp_cat = np.concatenate(all_fp, axis=1)[:, order]

        tp_cum = np.cumsum(tp_cat, axis=1)
        fp_cum = np.cumsum(fp_cat, axis=1)
        rec = tp_cum / n_gt
        prec = tp_cum / np.maximum(tp_cum + fp_cum, 1e-12)

        ap_t = np.zeros(num_t, dtype=np.float64)
        for ti in range(num_t):
            p = np.maximum.accumulate(prec[ti][::-1])[::-1]
            r = rec[ti]
            idx = np.searchsorted(r, _RECALL_THRESHOLDS, side="left")
            valid = idx < len(p)
            sampled = np.zeros(len(_RECALL_THRESHOLDS), dtype=np.float64)
            sampled[valid] = p[idx[valid]]
            ap_t[ti] = sampled.mean()
        aps.append(float(ap_t.mean()))

    return float(np.mean(aps)) if aps else 0.0


@torch.inference_mode()
def select_global_alpha(
    flame,
    alphas: Sequence[float] = DEFAULT_ALPHA_GRID,
    *,
    folds: int = 5,
    top_k: int = 100,
    nms: float | None = 0.5,
) -> dict:
    """Choose a single global ``alpha`` for ``flame`` by image-grouped OOF mAP on boxed support."""
    from .flame import select_detections

    records = flame._oof_records
    if len(records) < 2:
        return {"alpha": float(flame.alpha), "folds": 0, "oof_map": {}, "fallback": "too_few_support_images"}

    fold_map = make_stratified_folds(records, num_folds=folds)
    num_folds = max(fold_map.values()) + 1
    num_classes = len(flame.queries)

    # Pre-score each held-out support image with its fold's SVMs.
    oof_margins: list[torch.Tensor | None] = [None] * len(records)
    for f in range(num_folds):
        val_groups = {gid for gid, fold in fold_map.items() if fold == f}
        fold_svms = []
        for c, (chunks, gids) in enumerate(zip(flame.examples, flame._example_groups)):
            kept = [chunk for chunk, gid in zip(chunks, gids) if gid not in val_groups]
            if not kept:
                fold_svms.append(None)
                continue
            x, y = (torch.cat(t) for t in zip(*kept))
            fold_svms.append(flame._fit_class_svm(x, y, c))
        use_fast_scorer = (
            flame.svm_backend == "torch"
            and flame.device.type == "cuda"
            and flame.ape_indices is None
            and not torch.is_autocast_enabled()
        )
        scorer = RBFScorer(fold_svms, flame.device) if use_fast_scorer else None
        for idx, rec in enumerate(records):
            if rec["group_id"] not in val_groups:
                continue
            feats = rec["features"].to(flame.device, dtype=torch.float32)
            if scorer is not None:
                m = scorer(feats)
            else:
                m = flame._margins_from_svms(feats, fold_svms)
            oof_margins[idx] = m.half().cpu()
        del scorer, fold_svms

    # Evaluate every candidate alpha on the pooled OOF predictions.
    oof_map: dict[float, float] = {}
    for alpha in alphas:
        alpha_f = float(alpha)
        dets = []
        for rec, m_cpu in zip(records, oof_margins):
            logits = rec["logits"].to(flame.device, dtype=torch.float32)
            margins = m_cpu.to(flame.device, dtype=torch.float32)
            obj = rec["objectness"].to(flame.device, dtype=torch.float32)
            boxes = rec["boxes"].to(flame.device, dtype=torch.float32)
            scores = torch.sigmoid(logits + alpha_f * margins) * flame._objectness_weight(obj)
            kb, ks, kl = select_detections(
                boxes, scores, threshold=0.0, top_k=top_k, nms=nms, multi_label=flame.multi_label
            )
            dets.append((kb.cpu(), ks.cpu(), kl.cpu()))
        oof_map[alpha_f] = coco_map(records, dets, num_classes)

    best_map = max(oof_map.values())
    # Tie-break toward the middle of the grid (closest to 4.0) if identical.
    tied = [a for a, v in oof_map.items() if v >= best_map - 1e-6]
    best_alpha = min(tied, key=lambda a: abs(a - 4.0))
    return {
        "alpha": float(best_alpha),
        "folds": num_folds,
        "images": len(records),
        "multi_label": bool(flame.multi_label),
        "oof_map": {str(a): round(v, 5) for a, v in oof_map.items()},
    }
