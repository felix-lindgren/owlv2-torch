"""Pseudo-labels for ``train_text.py`` from a ``dior_flame_tta.py --eval-split train --save-dump`` file.

The labeller is whatever the dump scored (e.g. the 10-shot teacher + FLAME with
rotation TTA), fused as in the tool. Against ``tools/pseudo_label.py`` this adds:

- per-class thresholds: each class's target threshold is the lowest score at
  which a validation dump of the same scorer still reaches ``--precision``
  (``--val-dump``), instead of one global score. Scores in
  ``[--ignore-ratio * threshold, threshold)`` become ignore boxes;
- shot images keep their human labels and are tagged ``stream=category_centered``,
  so ``train_text.py --category-stream-fraction F`` draws them for a share ``F`` of
  every epoch (the pseudo images are ``uniform``).

The written scores are 1.0 for targets and 0.5 for ignore boxes (the raw score
is kept as ``raw_score``), so train with ``--pseudo-label-threshold 0.9
--pseudo-ignore-threshold 0.4``.

    .venv/bin/python tools/dior_pseudo_from_dump.py \
        --dump /mnt/datasets/sat/dior_coco/tta_dumps/teacher_shots10_train.npz --scorer flame_s0_rot_a2 \
        --val-dump /mnt/datasets/sat/dior_coco/tta_dumps/teacher_shots10_stack_val.npz --val-scorer flame_s0_rot_a2_A \
        --output /mnt/datasets/sat/dior_coco/pseudo/T0_flame_rot_p80.json
"""

from __future__ import annotations

import argparse
import datetime
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
from torchvision.ops import box_iou

REPO_ROOT = Path(__file__).resolve().parents[1]
for path in (REPO_ROOT, REPO_ROOT / "tools"):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

from dior_flame_tta import VIEW_SETS, fuse_rows
from pseudo_label import shot_image_ids


def fused(dump_path: str, scorer: str, tta: str) -> np.ndarray:
    dump = np.load(dump_path)
    views = VIEW_SETS[tta]
    return fuse_rows(np.concatenate([np.c_[dump[f"{scorer}|{v}"][:, :7], np.full(len(dump[f"{scorer}|{v}"]), i)]
                                     for i, v in enumerate(views)]), len(views))


def sam_blended(refined_path: str, scorer: str, blend: float) -> np.ndarray:
    """Fused rows from a ``dior_sam_boxes.py refine`` file, boxes blended toward SAM's by ``blend``."""
    refined = np.load(refined_path)
    assert str(refined["scorer"]) == scorer, f"{refined_path} was refined from {refined['scorer']}, not {scorer}"
    rows = refined["rows"][:, :7].copy()
    rows[:, 2:6] = (1 - blend) * rows[:, 2:6] + blend * refined["rows"][:, 7:11]
    return rows


def match(rows: np.ndarray, coco: dict, skip_images: set[int] = frozenset()):
    """Per detection (not on ``skip_images``): label, score, true positive at IoU 0.5; and the ground-truth count per class."""
    gt = defaultdict(list)
    for a in coco["annotations"]:
        if a["image_id"] not in skip_images:
            x, y, w, h = a["bbox"]
            gt[a["image_id"]].append([x, y, x + w, y + h, a["category_id"]])
    n_gt = np.bincount([a["category_id"] for a in coco["annotations"] if a["image_id"] not in skip_images],
                       minlength=len(coco["categories"]))
    order = np.lexsort((-rows[:, 6], rows[:, 0]))
    rows = rows[order]
    out = []
    bounds = np.flatnonzero(np.diff(rows[:, 0])) + 1
    for group in np.split(rows, bounds):
        image_id = int(group[0, 0])
        if image_id in skip_images:
            continue
        tp = np.zeros(len(group), dtype=bool)
        if image_id in gt:
            g = torch.tensor(gt[image_id], dtype=torch.float64)
            iou = box_iou(torch.from_numpy(group[:, 2:6]), g[:, :4])
            iou[torch.from_numpy(group[:, 1:2]).long() != g[None, :, 4].long()] = 0
            taken = torch.zeros(len(g), dtype=torch.bool)
            for i in range(len(group)):  # score order
                row = iou[i].masked_fill(taken, 0)
                j = int(row.argmax())
                if row[j] >= 0.5:
                    taken[j] = True
                    tp[i] = True
        out.append(np.c_[group[:, 1], group[:, 6], tp])
    return np.concatenate(out), n_gt


def class_thresholds(matched: np.ndarray, n_gt: np.ndarray, precision: float, min_tp: int) -> list[dict]:
    """Per class the lowest score whose detections above it reach ``precision``."""
    out = []
    for c in range(len(n_gt)):
        rows = matched[matched[:, 0] == c]
        rows = rows[np.argsort(-rows[:, 1])]
        tp = np.cumsum(rows[:, 2])
        prec = tp / np.arange(1, len(rows) + 1)
        ok = np.flatnonzero((prec >= precision) & (tp >= min_tp))
        if len(ok):
            k = int(ok[-1])
            out.append({"threshold": float(rows[k, 1]), "precision": float(prec[k]),
                        "recall": float(tp[k] / max(n_gt[c], 1)), "fallback": False})
        else:  # never precise enough: the most precise point with at least min_tp hits
            valid = np.flatnonzero(tp >= min_tp)
            k = int(valid[prec[valid].argmax()]) if len(valid) else len(rows) - 1
            out.append({"threshold": float(rows[k, 1]) if len(rows) else 1.0,
                        "precision": float(prec[k]) if len(rows) else 0.0,
                        "recall": float(tp[k] / max(n_gt[c], 1)) if len(rows) else 0.0, "fallback": True})
    return out


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--dump", required=True, help="Train-split dump.")
    p.add_argument("--scorer", required=True)
    p.add_argument("--tta", default="rot", choices=list(VIEW_SETS))
    p.add_argument("--val-dump", help="Validation dump of the same scorer, for per-class thresholds.")
    p.add_argument("--val-scorer", help="Its name in the validation dump (default --scorer).")
    p.add_argument("--precision", type=float, default=0.8)
    p.add_argument("--min-tp", type=int, default=5, help="Hits a class needs above its threshold on validation.")
    p.add_argument("--min-fallback-precision", type=float, default=0.0,
                   help="A class that never reaches --precision and whose best precision is below this gets no "
                        "targets: its detections above the ignore threshold all become ignore boxes, so it is "
                        "learned from the shots only and not trained as background on pseudo images.")
    p.add_argument("--global-threshold", type=float, help="One threshold for every class instead of --val-dump.")
    p.add_argument("--shot-thresholds", action="store_true",
                   help="Per-class thresholds from the labeller's own detections on the shot images (no validation "
                        "labels). The labeller has seen those images, so its precision there is optimistic.")
    p.add_argument("--ignore-ratio", type=float, default=0.25, help="Ignore band = [ratio * threshold, threshold).")
    p.add_argument("--weak-recall", type=float, default=None,
                   help="Classes whose validation recall at their threshold is below this use --weak-ignore-ratio.")
    p.add_argument("--weak-ignore-ratio", type=float, default=0.05)
    p.add_argument("--train-annotations", default="/mnt/datasets/sat/dior_coco/train/annotations.json")
    p.add_argument("--train-images", default="/mnt/datasets/sat/dior_coco/train/images")
    p.add_argument("--val-annotations", default="/mnt/datasets/sat/dior_coco/validation/annotations.json")
    p.add_argument("--pool-ids", default=None,
                   help="JSON list of image ids the dump covers, when it is a subset of train: the output keeps only "
                        "these and the shot images.")
    p.add_argument("--shots", type=int, default=10)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--min-box-size", type=float, default=2.0)
    p.add_argument("--refined", default=None,
                   help="dior_sam_boxes.py refine file of --dump: take the fused rows from it, boxes blended toward "
                        "SAM's by --sam-blend.")
    p.add_argument("--val-refined", default=None, help="The same for --val-dump (thresholds match blended boxes).")
    p.add_argument("--sam-blend", type=float, default=0.75)
    p.add_argument("--output", required=True)
    args = p.parse_args()
    if sum([args.val_dump is not None, args.global_threshold is not None, args.shot_thresholds]) != 1:
        raise SystemExit("Give exactly one of --val-dump, --global-threshold and --shot-thresholds")

    train = json.loads(Path(args.train_annotations).read_text())
    names = [c["name"] for c in sorted(train["categories"], key=lambda c: c["id"])]
    assert [c["id"] for c in sorted(train["categories"], key=lambda c: c["id"])] == list(range(len(names)))
    if args.val_dump:
        val = json.loads(Path(args.val_annotations).read_text())
        matched, n_gt = match(sam_blended(args.val_refined, args.val_scorer or args.scorer, args.sam_blend) if args.val_refined
                           else fused(args.val_dump, args.val_scorer or args.scorer, args.tta), val)
        thresholds = class_thresholds(matched, n_gt, args.precision, args.min_tp)
    elif args.global_threshold is not None:
        thresholds = [{"threshold": args.global_threshold, "fallback": False} for _ in names]

    shots = shot_image_ids(Path(args.train_annotations), Path(args.train_images), args.shots, args.seed)
    rows = (sam_blended(args.refined, args.scorer, args.sam_blend) if args.refined
            else fused(args.dump, args.scorer, args.tta))
    all_ids = {im["id"] for im in train["images"]}
    pool = set(json.loads(Path(args.pool_ids).read_text())) if args.pool_ids else all_ids
    outside = (all_ids - pool) | shots  # images whose labels the diagnostics below must not count
    if args.shot_thresholds:
        not_shots = {im["id"] for im in train["images"]} - shots
        matched, n_gt = match(rows, train, skip_images=not_shots)
        thresholds = class_thresholds(matched, n_gt, args.precision, args.min_tp)
    t = np.array([th["threshold"] for th in thresholds])[rows[:, 1].astype(int)]
    ratios = np.array([args.weak_ignore_ratio if args.weak_recall is not None and th.get("recall", 1.0) < args.weak_recall
                       else args.ignore_ratio for th in thresholds])[rows[:, 1].astype(int)]
    wh = rows[:, 4:6] - rows[:, 2:4]
    keep = (rows[:, 6] >= ratios * t) & (wh.min(1) >= args.min_box_size) & ~np.isin(rows[:, 0].astype(int), list(shots))
    no_targets = np.array([th["fallback"] and th.get("precision", 1.0) < args.min_fallback_precision
                           for th in thresholds])
    is_target = (rows[:, 6] >= t) & ~no_targets[rows[:, 1].astype(int)]

    # Quality against the real train labels (diagnostic only; nothing is selected on it).
    target_rows = rows[keep & is_target]
    matched_train, n_gt_train = match(target_rows, train, skip_images=outside)
    ignore_matched, _ = match(rows[keep & ~is_target], train, skip_images=outside)
    print(f"{'class':<26s} {'thr':>6s} {'val P':>6s} {'val R':>6s} {'targets':>8s} {'train P':>8s} {'train R':>8s} {'ignore':>7s}")
    for c, name in enumerate(names):
        sel = matched_train[:, 0] == c
        tp = matched_train[sel, 2].sum()
        th = thresholds[c]
        print(f"{name:<26s} {th['threshold']:>6.3f} {th.get('precision', float('nan')):>6.2f} {th.get('recall', float('nan')):>6.2f} "
              f"{int(sel.sum()):>8d} {tp / max(sel.sum(), 1):>8.2f} {tp / max(n_gt_train[c], 1):>8.2f} "
              f"{int((ignore_matched[:, 0] == c).sum()):>7d}{'  (fallback)' if th['fallback'] else ''}{', no targets' if no_targets[c] else ''}")
    tp = matched_train[:, 2].sum()
    print(f"{'all':<26s} {'':>6s} {'':>6s} {'':>6s} {len(matched_train):>8d} {tp / max(len(matched_train), 1):>8.2f} "
          f"{tp / n_gt_train.sum():>8.2f} {len(ignore_matched):>7d}")

    images = [dict(im, stream="category_centered" if im["id"] in shots else "uniform") for im in train["images"]
              if im["id"] in pool or im["id"] in shots]
    annotations = [a for a in train["annotations"] if a["image_id"] in shots]
    n_human = len(annotations)
    next_id = max(a["id"] for a in train["annotations"]) + 1
    for row, target in zip(rows[keep], is_target[keep]):
        w, h = float(row[4] - row[2]), float(row[5] - row[3])
        annotations.append({"id": next_id, "image_id": int(row[0]), "category_id": int(row[1]),
                            "bbox": [round(float(row[2]), 2), round(float(row[3]), 2), round(w, 2), round(h, 2)],
                            "area": round(w * h, 1), "iscrowd": 0, "score": 1.0 if target else 0.5,
                            "raw_score": round(float(row[6]), 5)})
        next_id += 1
    info = {"description": "Pseudo-labels from a dior_flame_tta.py dump (tools/dior_pseudo_from_dump.py)",
            "date_created": datetime.datetime.now().isoformat(timespec="seconds"),
            "labeller": {k: getattr(args, k) for k in ("dump", "scorer", "tta", "val_dump", "val_scorer", "precision",
                                                       "min_tp", "min_fallback_precision", "global_threshold", "shot_thresholds", "ignore_ratio", "weak_recall",
                                                       "weak_ignore_ratio", "pool_ids", "shots", "seed")},
            "thresholds": dict(zip(names, thresholds))}
    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    Path(args.output).write_text(json.dumps({"info": info, "licenses": [], "images": images, "annotations": annotations,
                                             "categories": train["categories"]}), encoding="utf-8")
    print(f"Wrote {args.output}: {n_human} human labels on {len(shots)} shot images, "
          f"{int((keep & is_target).sum())} targets, {int((keep & ~is_target).sum())} ignore boxes")


if __name__ == "__main__":
    main()
