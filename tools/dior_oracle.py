"""Oracle decomposition of a ``dior_flame_tta.py --save-dump`` file: where is the remaining mAP?

For each chosen scorer the views are fused as in the tool, then the fused
top-100 detections are re-evaluated after each substitution:

- ``class``: every detection with IoU >= 0.5 to a ground-truth box takes that
  box's class (then per-class NMS at 0.5, as a relabelled pipeline would). The
  ceiling of rescoring the kept boxes among the classes.
- ``class+bg``: as ``class``, and detections under IoU 0.5 to every ground-truth
  box are dropped. The ceiling of any rescoring, background included.
- ``class-far`` / ``class-near``: ``class+bg`` split in two: drop only the
  detections under IoU 0.1 to every ground-truth box (plain background), or
  only those between 0.1 and 0.5 (parts, groups and badly placed boxes).
- ``box``: every detection with IoU >= 0.5 to a ground-truth box of its own
  class takes that box. The ceiling of localization work.
- ``class+box``: both.

It also reports the miss rate: the share of ground-truth boxes with no
detection of any class (and of the right class) at IoU >= 0.5 / 0.75, by size.

    .venv/bin/python tools/dior_oracle.py --dump /mnt/datasets/sat/dior_coco/tta_dumps/base_shots10_stack.npz \
        --scorers flame_s0_rot_a8_A --tta rot --save-metrics logs/rs_frozen/base_shots10_oracle.json
"""

from __future__ import annotations

import argparse
import contextlib
import io
import json
import re
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
from datasets import load_dataset
from torchvision.ops import batched_nms, box_iou

REPO_ROOT = Path(__file__).resolve().parents[1]
for path in (REPO_ROOT, REPO_ROOT / "tools"):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

from dior_flame_tta import VIEW_SETS, fuse_rows, to_records
from ovd_eval import coco_eval_with_custom_sizes
from test_dior_flame import DATASETS, coco_gt, per_class_ap

SIZES = (("<16", 0, 16), ("16-32", 16, 32), ("32-96", 32, 96), (">=96", 96, 1e9))


def evaluate(gt: dict, rows: np.ndarray, names: list[str]) -> dict:
    with contextlib.redirect_stdout(io.StringIO()):
        records = to_records(rows)
        overall = coco_eval_with_custom_sizes(gt, records, names, title="oracle")
        per_class = per_class_ap(gt, records)
    return {"overall": overall, "per_class": {names[c]: ap for c, ap in per_class.items()}}


def oracles(rows: np.ndarray, gt_by_image: dict[int, tuple[torch.Tensor, torch.Tensor]]):
    """Rows of each substitution, and per ground-truth box whether it was found."""
    out = {k: [] for k in ("class", "class+bg", "class-far", "class-near", "box", "class+box")}
    found = []  # [gt area, any class @0.5, right class @0.5, any class @0.75, right class @0.75]
    order = np.argsort(rows[:, 0], kind="stable")
    rows = rows[order]
    bounds = np.flatnonzero(np.diff(rows[:, 0])) + 1
    seen = set()
    for group in np.split(rows, bounds):
        image_id = int(group[0, 0])
        seen.add(image_id)
        gt_boxes, gt_labels = gt_by_image.get(image_id, (torch.zeros((0, 4), dtype=torch.float64), torch.zeros(0)))
        if len(gt_boxes) == 0:
            for k in ("class", "class-near", "box", "class+box"):
                out[k].append(group)
            continue
        det = torch.from_numpy(group)
        iou = box_iou(det[:, 2:6], gt_boxes)  # [D, G]
        best_iou, best_gt = iou.max(1)
        hit = best_iou >= 0.5

        # Class oracle: relabel, then the pipeline's per-class NMS.
        relabel = det.clone()
        relabel[hit, 1] = gt_labels[best_gt[hit]].double()
        keep = batched_nms(relabel[:, 2:6].float(), relabel[:, 6].float(), relabel[:, 1].long(), 0.5)
        relabel = relabel[keep]
        out["class"].append(relabel.numpy())
        hit_kept = hit[keep]
        out["class+bg"].append(relabel[hit_kept].numpy())
        iou_kept = best_iou[keep]
        out["class-far"].append(relabel[iou_kept >= 0.1].numpy())
        out["class-near"].append(relabel[(iou_kept < 0.1) | hit_kept].numpy())

        # Box oracle: best same-class ground truth at IoU >= 0.5.
        def snap(d: torch.Tensor) -> torch.Tensor:
            same = box_iou(d[:, 2:6], gt_boxes).masked_fill(d[:, 1:2].long() != gt_labels[None].long(), -1.0)
            s_iou, s_gt = same.max(1)
            d = d.clone()
            d[s_iou >= 0.5, 2:6] = gt_boxes[s_gt[s_iou >= 0.5]]
            return d

        out["box"].append(snap(det).numpy())
        out["class+box"].append(snap(relabel).numpy())

        same_class = det[:, 1:2].long() == gt_labels[None].long()
        any_best = iou.max(0).values
        right_best = iou.masked_fill(~same_class, 0.0).max(0).values
        area = (gt_boxes[:, 2] - gt_boxes[:, 0]) * (gt_boxes[:, 3] - gt_boxes[:, 1])
        found.append(torch.stack([area, any_best >= 0.5, right_best >= 0.5, any_best >= 0.75, right_best >= 0.75], 1))
    for image_id, (gt_boxes, _) in gt_by_image.items():  # images with no detection at all
        if image_id not in seen and len(gt_boxes):
            area = (gt_boxes[:, 2] - gt_boxes[:, 0]) * (gt_boxes[:, 3] - gt_boxes[:, 1])
            found.append(torch.cat([area[:, None], torch.zeros(len(area), 4, dtype=torch.float64)], 1))
    return {k: np.concatenate(v) for k, v in out.items()}, torch.cat(found).numpy()


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--dump", required=True)
    p.add_argument("--scorers", nargs="+", required=True, help="Scorer names or regexes (full match) in the dump.")
    p.add_argument("--tta", default="rot", choices=list(VIEW_SETS))
    p.add_argument("--split", default=None, help="Split the dump was made on (default test).")
    p.add_argument("--dataset", default="dior", choices=sorted(DATASETS), help="Dataset the dump was made on.")
    p.add_argument("--save-metrics", default=None)
    args = p.parse_args()

    dump = np.load(args.dump)
    available = sorted({k.split("|")[0] for k in dump.files})
    scorers = [s for s in available if any(re.fullmatch(pat, s) for pat in args.scorers)]
    if not scorers:
        raise SystemExit(f"No scorer matches {args.scorers}; the dump has {available}")

    dataset_id, eval_split, box_format, _ = DATASETS[args.dataset]
    test = load_dataset(dataset_id, split=args.split or eval_split)
    names: list[str] = test.features["objects"]["category"].feature.names
    gt = coco_gt(test, box_format, {c: c for c in range(len(names))}, names)
    image_ids = {int(r) for k in dump.files[:1] for r in np.unique(dump[k][:, 0])}
    if len(image_ids) < len(gt["images"]):  # a --limit dump
        gt["images"] = [im for im in gt["images"] if im["id"] in image_ids]
        gt["annotations"] = [a for a in gt["annotations"] if a["image_id"] in image_ids]
    per_image = defaultdict(list)
    for a in gt["annotations"]:
        x, y, w, h = a["bbox"]
        per_image[a["image_id"]].append([x, y, x + w, y + h, a["category_id"]])
    gt_by_image = {i: (torch.tensor(v, dtype=torch.float64)[:, :4], torch.tensor(v, dtype=torch.float64)[:, 4])
                   for i, v in per_image.items()}

    views = VIEW_SETS[args.tta]
    payload = {"dump": args.dump, "tta": args.tta, "scorers": {}}
    for scorer in scorers:
        rows = fuse_rows(np.concatenate([np.c_[dump[f"{scorer}|{v}"][:, :7], np.full(len(dump[f"{scorer}|{v}"]), i)]
                                         for i, v in enumerate(views)]), len(views))
        variants, found = oracles(rows, gt_by_image)
        results = {"base": evaluate(gt, rows, names)}
        results.update({k: evaluate(gt, v, names) for k, v in variants.items()})

        print(f"\n=== {scorer}, tta={args.tta} ===")
        print(f"{'variant':<10s} {'mAP':>7s} {'AP50':>7s} {'AP75':>7s} {'small':>7s} {'d mAP':>7s}")
        base_map = results["base"]["overall"]["map"]
        for k, r in results.items():
            o = r["overall"]
            print(f"{k:<10s} {o['map']:>7.4f} {o['map_50']:>7.4f} {o['map_75']:>7.4f} {o['map_small']:>7.4f} "
                  f"{o['map'] - base_map:>+7.4f}")

        side = np.sqrt(found[:, 0])
        miss = {}
        print(f"{'GT size':<8s} {'n':>7s} {'miss any@.5':>12s} {'miss cls@.5':>12s} {'miss any@.75':>13s} {'miss cls@.75':>13s}")
        for label, lo, hi in SIZES + (("all", 0, 1e9),):
            sel = (side >= lo) & (side < hi)
            rates = [float(1 - found[sel, c].mean()) if sel.any() else float("nan") for c in range(1, 5)]
            miss[label] = {"n": int(sel.sum()), "any_50": rates[0], "class_50": rates[1],
                           "any_75": rates[2], "class_75": rates[3]}
            print(f"{label:<8s} {int(sel.sum()):>7d} {rates[0]:>12.3f} {rates[1]:>12.3f} {rates[2]:>13.3f} {rates[3]:>13.3f}")

        print(f"{'class':<26s} {'base':>7s} {'class':>7s} {'cls+bg':>7s} {'box':>7s}")
        for name in names:
            row = [results[k]["per_class"][name] for k in ("base", "class", "class+bg", "box")]
            print(f"{name:<26s} " + " ".join(f"{v:>7.3f}" for v in row))
        payload["scorers"][scorer] = {"results": results, "miss": miss}

    if args.save_metrics:
        path = Path(args.save_metrics)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
        print(f"Wrote metrics to {path}")


if __name__ == "__main__":
    main()
