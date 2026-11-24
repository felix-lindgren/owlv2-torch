"""Test-time augmentation for FLAME: dihedral image views, box mapping and WBF fusion.

A view is a flip or rotation of the whole image (``VIEW_SETS``). Detections made in a
view map back to the source image with ``map_boxes(..., inverse=True)`` and the views
fuse per (image, class) by weighted boxes fusion with ``model_avg`` scoring at IoU 0.55:
a fused box scores the mean over views of each view's best match, a view that missed it
counting 0 (the openvocab evals harness's TTA rule). Rotated support uses the same
views with ``inverse=False`` to move ground-truth boxes into the view.

On nadir aerial imagery (DIOR) ``rot`` TTA plus rotated support was +0.04-0.05 mAP; on
upright photos rotations are off-distribution, so use ``hflip`` there.
"""

from __future__ import annotations

import numpy as np
import torch
from PIL import Image

# Each (x, y) of a w x h image goes to (a x + b y + c, d x + e y + f) in the view.
TRANSPOSES = {
    "hflip": (Image.Transpose.FLIP_LEFT_RIGHT, lambda w, h: [[-1, 0, w], [0, 1, 0]]),
    "vflip": (Image.Transpose.FLIP_TOP_BOTTOM, lambda w, h: [[1, 0, 0], [0, -1, h]]),
    "rot90": (Image.Transpose.ROTATE_90, lambda w, h: [[0, 1, 0], [-1, 0, w]]),
    "rot180": (Image.Transpose.ROTATE_180, lambda w, h: [[-1, 0, w], [0, -1, h]]),
    "rot270": (Image.Transpose.ROTATE_270, lambda w, h: [[0, -1, h], [1, 0, 0]]),
    "transpose": (Image.Transpose.TRANSPOSE, lambda w, h: [[0, 1, 0], [1, 0, 0]]),
    "transverse": (Image.Transpose.TRANSVERSE, lambda w, h: [[0, -1, h], [-1, 0, w]]),
}
VIEW_SETS = {
    "identity": ("identity",),
    "hflip": ("identity", "hflip"),  # upright photos, where rotations are off-distribution
    "rot": ("identity", "rot90", "rot180", "rot270"),
    "d4": ("identity", "rot90", "rot180", "rot270", "hflip", "vflip", "transpose", "transverse"),
}
WBF_IOU = 0.55
TOP_K = 100


def resolve_views(views) -> tuple[str, ...]:
    """A ``VIEW_SETS`` name or an explicit sequence of view names."""
    if isinstance(views, str):
        if views not in VIEW_SETS:
            raise ValueError(f"Unknown view set {views!r}; expected one of {sorted(VIEW_SETS)}")
        return VIEW_SETS[views]
    views = tuple(views)
    unknown = [v for v in views if v != "identity" and v not in TRANSPOSES]
    if unknown or not views:
        raise ValueError(f"Unknown views {unknown}" if unknown else "No views given")
    return views


def view_image(view: str, image: Image.Image) -> Image.Image:
    return image if view == "identity" else image.transpose(TRANSPOSES[view][0])


def map_boxes(view: str, boxes: torch.Tensor, width: int, height: int, inverse: bool) -> torch.Tensor:
    """xyxy boxes of the ``width x height`` source into ``view`` (or back, with ``inverse``)."""
    if view == "identity" or len(boxes) == 0:
        return boxes
    matrix = torch.eye(3, dtype=torch.float64)
    matrix[:2] = torch.tensor(TRANSPOSES[view][1](width, height), dtype=torch.float64)
    if inverse:
        matrix = torch.linalg.inv(matrix)
    matrix = matrix.to(device=boxes.device, dtype=boxes.dtype)
    linear, offset = matrix[:2, :2], matrix[:2, 2]
    a = boxes[:, :2] @ linear.T + offset
    b = boxes[:, 2:] @ linear.T + offset
    return torch.cat([torch.minimum(a, b), torch.maximum(a, b)], dim=1)


def wbf_group(boxes: np.ndarray, scores: np.ndarray, views: np.ndarray, n_views: int, iou_threshold: float = WBF_IOU):
    """``openvocab_evals.fusion.weighted_boxes_fusion`` with ``conf_type='model_avg'``, equal weights."""
    n = len(scores)
    fused = np.zeros((n, 4))
    weighted_sum = np.zeros((n, 4))
    weight = np.zeros(n)
    view_best = np.zeros((n, n_views))
    k = 0
    for i in np.argsort(-scores, kind="stable"):
        box, v = boxes[i], float(scores[i])
        j = k
        if k:
            cand = fused[:k]
            iw = np.minimum(cand[:, 2], box[2]) - np.maximum(cand[:, 0], box[0])
            ih = np.minimum(cand[:, 3], box[3]) - np.maximum(cand[:, 1], box[1])
            inter = np.clip(iw, 0.0, None) * np.clip(ih, 0.0, None)
            union = (cand[:, 2] - cand[:, 0]) * (cand[:, 3] - cand[:, 1]) + (box[2] - box[0]) * (box[3] - box[1]) - inter
            iou = inter / np.maximum(union, 1e-12)
            m = int(iou.argmax())
            if iou[m] > iou_threshold:
                j = m
        if j == k:
            k += 1
        weighted_sum[j] += v * box
        weight[j] += v
        view_best[j, views[i]] = max(view_best[j, views[i]], v)
        fused[j] = weighted_sum[j] / weight[j] if weight[j] > 0 else box
    return fused[:k], view_best[:k].sum(1) / n_views


def fuse_rows(rows: np.ndarray, n_views: int, top_k: int = TOP_K) -> np.ndarray:
    """Rows ``[image_id, label, x1, y1, x2, y2, score, view]`` of every view: WBF per (image, class),
    then each image's ``top_k`` best."""
    if n_views == 1:
        return rows
    if len(rows) == 0:
        return rows.reshape(0, 8)
    out = []
    order = np.lexsort((rows[:, 1], rows[:, 0]))
    rows = rows[order]
    keys = rows[:, 0] * 1000 + rows[:, 1]
    bounds = np.flatnonzero(np.diff(keys)) + 1
    for group in np.split(rows, bounds):
        boxes, scores = wbf_group(group[:, 2:6], group[:, 6], group[:, 7].astype(np.int64), n_views)
        block = np.empty((len(scores), 8))
        block[:, 0], block[:, 1], block[:, 2:6], block[:, 6], block[:, 7] = group[0, 0], group[0, 1], boxes, scores, 0
        out.append(block)
    fused = np.concatenate(out)
    keep = []
    order = np.lexsort((-fused[:, 6], fused[:, 0]))
    fused = fused[order]
    starts = np.flatnonzero(np.r_[True, np.diff(fused[:, 0]) != 0])
    ends = np.r_[starts[1:], len(fused)]
    for s, e in zip(starts, ends):
        keep.append(np.arange(s, min(e, s + top_k)))
    return fused[np.concatenate(keep)]


def fuse_views(per_view, top_k: int = TOP_K):
    """Fuse one image's per-view detections, each ``(boxes xyxy, scores, labels)`` already mapped back
    to the source image. Returns ``(boxes, scores, labels)`` (CPU, scores descending)."""
    n_views = len(per_view)
    if n_views == 1:
        return per_view[0]
    rows = []
    for v, (boxes, scores, labels) in enumerate(per_view):
        boxes, scores, labels = boxes.cpu(), scores.cpu(), labels.cpu()
        rows.append(np.column_stack([np.zeros(len(scores)), labels.double().numpy(), boxes.double().numpy(),
                                     scores.double().numpy(), np.full(len(scores), v)]))
    fused = fuse_rows(np.concatenate(rows), n_views, top_k)
    return (torch.from_numpy(fused[:, 2:6]).float(), torch.from_numpy(fused[:, 6]).float(),
            torch.from_numpy(fused[:, 1]).long())
