"""Go/no-go for a learned ROI box refiner on MAVREC: is SAM's box a consistent transform of the GT box?

Reads a ``dior_sam_boxes.py refine`` file (rows ``[image_id, label, x1, y1, x2, y2, score, sx1, sy1,
sx2, sy2, sam_iou]``; x1..y2 are FLAME's fused boxes with the linear box head at strength 0.5) and
fits a small ridge correction ``source box -> GT box`` on test detections matched to GT (same class,
IoU >= ``--match-iou`` with the original box). Cross-fit by scene: fit on one test scene, apply to the
other, and vice versa, so every detection is corrected by a model that never saw its scene. This uses
test labels, so it is an upper bound on what any support-fitted style correction could reach.

Arms (each corrects every detection, matched or not; scores are unchanged):

* ``orig``: source = the original box. The control: how much a stronger, oracle-fitted geometric
  correction of FLAME's own boxes gains (this is where ``agn_s1``-style gains live).
* ``sam``: source = SAM's mask box.
* ``sam+orig``: source = SAM's box, features also hold the SAM-minus-original edge deltas and SAM's IoU.

Features: log width, log height, box centre y / tile height (oblique camera), plus a global intercept and
per-class intercept deviations shrunk toward it. Targets: (dcx / w, dcy / h, log gw / w, log gh / h) of the
source box. The two test scenes hold very different classes (several classes have no matched detection in
one of them), so ``--folds frames`` (early vs late frames, both scenes in every fit) is reported beside the
scene cross-fit.

If ``sam`` / ``sam+orig`` cannot clearly beat ``orig``, a COCO/LVIS-trained edge refiner plus a few-shot
style calibration cannot either on MAVREC, and the box track should be dropped there.

    .venv/bin/python tools/mavrec_sam_box_correction.py \
        --refined /mnt/datasets/uav/MAVREC/flame_tiles1024_scene025/dumps/sam/base_s{0,1,2}_hflip_a4_C.npz \
        --output logs/mavrec_flame/sam_correction.json
"""

from __future__ import annotations

import argparse
import contextlib
import io
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
for path in (REPO_ROOT, REPO_ROOT / "tools"):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

from datasets import load_dataset  # noqa: E402
from dior_flame_tta import to_records  # noqa: E402
from ovd_eval import coco_eval_with_custom_sizes  # noqa: E402
from test_dior_flame import DATASETS, coco_gt  # noqa: E402


def iou_matrix(a, b):
    """[N, 4] x [M, 4] XYXY -> [N, M]."""
    lt = np.maximum(a[:, None, :2], b[None, :, :2])
    rb = np.minimum(a[:, None, 2:], b[None, :, 2:])
    inter = np.clip(rb - lt, 0, None).prod(-1)
    area_a = (a[:, 2:] - a[:, :2]).prod(-1)
    area_b = (b[:, 2:] - b[:, :2]).prod(-1)
    return inter / np.maximum(area_a[:, None] + area_b[None] - inter, 1e-9)


def paired_iou(a, b):
    """Row-wise IoU of two [N, 4] XYXY arrays."""
    inter = np.clip(np.minimum(a[:, 2:], b[:, 2:]) - np.maximum(a[:, :2], b[:, :2]), 0, None).prod(-1)
    union = (a[:, 2:] - a[:, :2]).prod(-1) + (b[:, 2:] - b[:, :2]).prod(-1) - inter
    return inter / np.maximum(union, 1e-9)


def to_cxcywh(boxes):
    wh = np.maximum(boxes[:, 2:] - boxes[:, :2], 1e-3)
    return np.c_[boxes[:, :2] + wh / 2, wh]


def encode(source, target):
    s, t = to_cxcywh(source), to_cxcywh(target)
    return np.c_[(t[:, :2] - s[:, :2]) / s[:, 2:], np.log(t[:, 2:] / s[:, 2:])]


def decode(source, deltas):
    s = to_cxcywh(source)
    centre = s[:, :2] + deltas[:, :2] * s[:, 2:]
    wh = s[:, 2:] * np.exp(np.clip(deltas[:, 2:], -2, 2))
    return np.c_[centre - wh / 2, centre + wh / 2]


def design(rows, source, arm, tile_h):
    """Continuous features: log width, log height, centre y / tile height (+ SAM-minus-original edges, SAM IoU)."""
    cxcywh = to_cxcywh(source)
    cols = [np.log(cxcywh[:, 2:]), (cxcywh[:, 1] / tile_h)[:, None]]
    if arm == "sam+orig":
        cols += [(source - rows[:, 2:6]) / np.tile(cxcywh[:, 2:], 2), rows[:, 11:12]]
    return np.concatenate(cols, axis=1)


def ridge(x, labels, y, lam, n_classes):
    """Unpenalized global intercept; standardized continuous slopes and per-class intercept deviations, both
    penalized by ``lam * n``. A class without fit rows falls back to the global intercept, and features are
    clamped to the fit's 1st-99th percentile so slopes never extrapolate."""
    lo, hi = np.percentile(x, 1, axis=0), np.percentile(x, 99, axis=0)
    x = np.clip(x, lo, hi)
    mean, std = x.mean(0), x.std(0) + 1e-9

    def features(q, q_labels):
        return np.c_[np.ones(len(q)), (np.clip(q, lo, hi) - mean) / std, np.eye(n_classes)[q_labels]]

    z = features(x, labels)
    penalty = np.full(z.shape[1], lam * len(z))
    penalty[0] = 0.0
    w = np.linalg.solve(z.T @ z + np.diag(penalty) + 1e-6 * np.eye(z.shape[1]), z.T @ y)
    return lambda q, q_labels: features(q, q_labels) @ w


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--refined", nargs="+", required=True, help="One dior_sam_boxes.py refine file per seed.")
    p.add_argument("--match-iou", type=float, default=0.5)
    p.add_argument("--min-score", type=float, default=0.0, help="Only matched detections at or above this score train.")
    p.add_argument("--lambdas", type=float, nargs="+", default=[0.001, 1.0, 100.0],
                   help="Ridge penalty per fit row (penalty = lam * n): 0.001 is a near-free fit, 1 halves the slopes, "
                        "100 is a single global shift.")
    p.add_argument("--folds", nargs="+", choices=["scene", "frames"], default=["scene", "frames"],
                   help="scene: fit on one test scene, apply to the other. frames: fit on the early half of every "
                        "scene's frames, apply to the late half, and vice versa (both scenes in every fit).")
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args()

    dataset_id, split, box_format, _ = DATASETS["mavrec"]
    test = load_dataset(dataset_id, split=split)
    names = test.features["objects"]["category"].feature.names
    meta = test.remove_columns("image")
    scene_of = {int(i): int(s) for i, s in zip(meta["image_id"], meta["scene"])}
    frame_of = {int(i): int(f) for i, f in zip(meta["image_id"], meta["frame_id"])}
    median_frame = {s: np.median([frame_of[i] for i in scene_of if scene_of[i] == s]) for s in set(scene_of.values())}
    tile_h = float(np.median(meta["height"]))
    gt_boxes, gt_labels = defaultdict(lambda: np.zeros((0, 4))), defaultdict(lambda: np.zeros(0, int))
    for sample in meta:
        b = np.asarray(sample["objects"]["bbox"], dtype=np.float64).reshape(-1, 4)
        if box_format == "xywh":
            b = np.c_[b[:, :2], b[:, :2] + b[:, 2:]]
        gt_boxes[int(sample["image_id"])] = b
        gt_labels[int(sample["image_id"])] = np.asarray(sample["objects"]["category"], dtype=int)
    scenes = sorted(set(scene_of.values()))
    print(f"test scenes {scenes}, {len(scene_of)} tiles", flush=True)

    def evaluate(rows, gt, title):
        with contextlib.redirect_stdout(io.StringIO()):
            m = coco_eval_with_custom_sizes(gt, to_records(rows), names, title=title)
        return {k: float(m[k]) for k in ("map", "map_50", "map_75", "map_small", "map_medium", "map_large")}

    results = {}
    for path in args.refined:
        rows = np.load(path)["rows"]
        gt = coco_gt(test, box_format, {c: c for c in range(len(names))}, names)
        ids = set(np.unique(rows[:, 0]).astype(int).tolist())
        gt["images"] = [im for im in gt["images"] if im["id"] in ids]
        gt["annotations"] = [a for a in gt["annotations"] if a["image_id"] in ids]

        # Match each detection to its best same-class GT by the original box.
        target = np.full((len(rows), 4), np.nan)
        match_iou = np.zeros(len(rows))
        order = np.argsort(rows[:, 0], kind="stable")
        rows = rows[order]
        bounds = np.searchsorted(rows[:, 0], np.unique(rows[:, 0]))
        for lo, hi in zip(bounds, list(bounds[1:]) + [len(rows)]):
            image_id = int(rows[lo, 0])
            gb, gl = gt_boxes[image_id], gt_labels[image_id]
            if not len(gb):
                continue
            ious = iou_matrix(rows[lo:hi, 2:6], gb)
            ious[rows[lo:hi, 1].astype(int)[:, None] != gl[None]] = 0
            best = ious.argmax(1)
            match_iou[lo:hi] = ious[np.arange(hi - lo), best]
            target[lo:hi] = gb[best]
        matched = (match_iou >= args.match_iou) & (rows[:, 6] >= args.min_score)
        scene = np.array([scene_of[int(i)] for i in rows[:, 0]])
        sources = {"orig": rows[:, 2:6], "sam": rows[:, 7:11], "sam+orig": rows[:, 7:11]}

        # Mean IoU of matched detections with their GT, per source: how far each box is from the convention.
        seed_result = {"matched_rows": int(matched.sum()), "rows": len(rows),
                       "mean_iou_matched": {k: float(paired_iou(v[matched], target[matched]).mean())
                                            for k, v in (("orig", rows[:, 2:6]), ("sam", rows[:, 7:11]))},
                       "uncorrected": {"orig": evaluate(rows[:, :7], gt, "orig"),
                                       "sam": evaluate(np.c_[rows[:, :2], rows[:, 7:11], rows[:, 6]], gt, "sam")}}
        corrected = {}
        labels = rows[:, 1].astype(int)
        late = np.array([frame_of[int(i)] > median_frame[scene_of[int(i)]] for i in rows[:, 0]])
        fold_ids = {"scene": scene, "frames": late.astype(int)}
        for arm, source in sources.items():
            x = design(rows, source, arm, tile_h)
            y = encode(source, np.nan_to_num(target))
            for fold in args.folds:
                for lam in args.lambdas:
                    out = rows[:, :7].copy()
                    for held in np.unique(fold_ids[fold]):
                        fit = matched & (fold_ids[fold] != held)
                        apply = fold_ids[fold] == held
                        predict = ridge(x[fit], labels[fit], y[fit], lam, len(names))
                        out[apply, 2:6] = decode(source[apply], predict(x[apply], labels[apply]))
                    key = f"{arm} {fold} lam{lam:g}"
                    corrected[key] = evaluate(out, gt, key)
                    print(f"{Path(path).name} {key:24s}: mAP {corrected[key]['map']:.4f}  "
                          f"AP75 {corrected[key]['map_75']:.4f}", flush=True)
        seed_result["corrected"] = corrected
        u = seed_result["uncorrected"]
        print(f"{Path(path).name}: uncorrected orig {u['orig']['map']:.4f}, sam {u['sam']['map']:.4f}; "
              f"matched {seed_result['matched_rows']}/{len(rows)}; mean IoU orig "
              f"{seed_result['mean_iou_matched']['orig']:.3f} sam {seed_result['mean_iou_matched']['sam']:.3f}", flush=True)
        results[path] = seed_result

    keys = ["uncorrected orig", "uncorrected sam"] + list(next(iter(results.values()))["corrected"])

    def value(r, key, metric):
        return r["uncorrected"][key.split()[1]][metric] if key.startswith("uncorrected") else r["corrected"][key][metric]

    summary = {k: {m: float(np.mean([value(r, k, m) for r in results.values()])) for m in ("map", "map_50", "map_75")}
               for k in keys}
    print("\nmean of seeds          mAP     AP50    AP75   (vs uncorrected orig)")
    base = summary["uncorrected orig"]["map"]
    for k, v in summary.items():
        print(f"  {k:20s} {v['map']:.4f}  {v['map_50']:.4f}  {v['map_75']:.4f}  {v['map'] - base:+.4f}")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps({"protocol": {k: (str(v) if isinstance(v, Path) else v) for k, v in vars(args).items()},
                                       "scenes": scenes, "summary": summary, "per_seed": results}, indent=1) + "\n")
    print(f"Wrote {args.output}")


if __name__ == "__main__":
    main()
