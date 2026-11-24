"""DIOR version of the learned-box-refiner go/no-go (see ``mavrec_sam_box_correction.py``).

Reads ``dior_sam_boxes.py refine`` files for the validation and test dumps of the same FLAME run (rows
``[image_id, label, x1, y1, x2, y2, score, sx1, sy1, sx2, sy2, sam_iou]``) and fits a small ridge
correction ``source box -> GT box`` on detections matched to same-class GT (IoU >= ``--match-iou`` with
the original box).

Unlike MAVREC, DIOR has a labelled validation split, so the correction is fitted on validation and applied
to test: an honest number (validation labels, not test labels), not only an upper bound. The penalty is
picked by a two-fold cross-fit on validation (odd vs even image ids). A test cross-fit (odd vs even) is
reported beside it as the in-distribution upper bound.

Arms (each corrects every detection; scores are unchanged):

* ``orig``: source = FLAME's box. A geometric style correction of FLAME's own boxes.
* ``sam``: source = SAM's mask box.
* ``sam+orig``: source = SAM's box; features also hold the SAM-minus-original edge deltas and SAM's IoU.
* reference, no fit: SAM box alone, and the 50/50 SAM blend (the known DIOR +0.007-0.009).

Features: log width, log height, a global intercept and per-class deviations shrunk toward it (no centre y:
DIOR is nadir with rotation TTA). If ``sam`` / ``sam+orig`` cannot clearly beat ``orig`` on test, a strong
visible-edge refiner plus a style calibration has little room on DIOR either.

    .venv/bin/python tools/dior_sam_box_correction.py \
        --val /mnt/datasets/sat/dior_coco/tta_dumps/sam/base_s0_rot_a4_C_val.npz \
        --test /mnt/datasets/sat/dior_coco/tta_dumps/sam/base_s0_rot_a4_C_test.npz \
        --output logs/rs_frozen/sam_correction/dior_base_s0.json
"""

from __future__ import annotations

import argparse
import contextlib
import io
import json
import sys
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
for path in (REPO_ROOT, REPO_ROOT / "tools"):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

from datasets import load_dataset  # noqa: E402
from dior_flame_tta import to_records  # noqa: E402
from mavrec_sam_box_correction import decode, encode, iou_matrix, paired_iou, ridge, to_cxcywh  # noqa: E402
from ovd_eval import coco_eval_with_custom_sizes  # noqa: E402
from test_dior_flame import DATASETS, coco_gt  # noqa: E402

ARMS = ("orig", "sam", "sam+orig")


def design(rows, source, arm):
    cxcywh = to_cxcywh(source)
    cols = [np.log(cxcywh[:, 2:])]
    if arm == "sam+orig":
        cols += [(source - rows[:, 2:6]) / np.tile(cxcywh[:, 2:], 2), rows[:, 11:12]]
    return np.concatenate(cols, axis=1)


class Split:
    """One dump plus its GT: matched targets, COCO GT dict, evaluation."""

    def __init__(self, path, split, match_iou, names_out):
        dataset_id, _, box_format, _ = DATASETS["dior"]
        ds = load_dataset(dataset_id, split=split)
        self.names = ds.features["objects"]["category"].feature.names
        names_out.append(self.names)
        meta = ds.remove_columns("image")
        rows = np.load(path)["rows"]
        rows = rows[np.argsort(rows[:, 0], kind="stable")]
        self.rows = rows
        ids = set(np.unique(rows[:, 0]).astype(int).tolist())
        gt = coco_gt(ds, box_format, {c: c for c in range(len(self.names))}, self.names)
        gt["images"] = [im for im in gt["images"] if im["id"] in ids]
        gt["annotations"] = [a for a in gt["annotations"] if a["image_id"] in ids]
        self.gt = gt
        gt_boxes, gt_labels = {}, {}
        for sample in meta:
            b = np.asarray(sample["objects"]["bbox"], dtype=np.float64).reshape(-1, 4)
            if box_format == "xywh":
                b = np.c_[b[:, :2], b[:, :2] + b[:, 2:]]
            gt_boxes[int(sample["image_id"])] = b
            gt_labels[int(sample["image_id"])] = np.asarray(sample["objects"]["category"], dtype=int)
        self.target = np.full((len(rows), 4), np.nan)
        iou = np.zeros(len(rows))
        bounds = np.searchsorted(rows[:, 0], np.unique(rows[:, 0]))
        for lo, hi in zip(bounds, list(bounds[1:]) + [len(rows)]):
            image_id = int(rows[lo, 0])
            gb, gl = gt_boxes.get(image_id, np.zeros((0, 4))), gt_labels.get(image_id, np.zeros(0, int))
            if not len(gb):
                continue
            ious = iou_matrix(rows[lo:hi, 2:6], gb)
            ious[rows[lo:hi, 1].astype(int)[:, None] != gl[None]] = 0
            best = ious.argmax(1)
            iou[lo:hi] = ious[np.arange(hi - lo), best]
            self.target[lo:hi] = gb[best]
        self.matched = iou >= match_iou
        self.labels = rows[:, 1].astype(int)
        self.half = rows[:, 0].astype(int) % 2
        self.sources = {"orig": rows[:, 2:6], "sam": rows[:, 7:11], "sam+orig": rows[:, 7:11]}
        self.x = {arm: design(rows, self.sources[arm], arm) for arm in ARMS}
        self.y = {arm: encode(self.sources[arm], np.nan_to_num(self.target)) for arm in ARMS}

    def evaluate(self, boxes, title):
        out = np.c_[self.rows[:, :2], boxes, self.rows[:, 6]]
        with contextlib.redirect_stdout(io.StringIO()):
            m = coco_eval_with_custom_sizes(self.gt, to_records(out), self.names, title=title)
        return {k: float(m[k]) for k in ("map", "map_50", "map_75", "map_small", "map_medium", "map_large")}

    def mean_iou(self, boxes):
        return float(paired_iou(boxes[self.matched], self.target[self.matched]).mean())


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--val", required=True, help="dior_sam_boxes.py refine file of the validation dump.")
    p.add_argument("--test", required=True, help="Same for the test dump of the same FLAME run.")
    p.add_argument("--match-iou", type=float, default=0.5)
    p.add_argument("--lambdas", type=float, nargs="+", default=[0.001, 0.01, 0.1, 1.0, 100.0])
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args()

    names = []
    val = Split(args.val, "validation", args.match_iou, names)
    test = Split(args.test, "test", args.match_iou, names)
    n_classes = len(names[0])
    result = {"protocol": {k: (str(v) if isinstance(v, Path) else v) for k, v in vars(args).items()}}
    for name, split in (("val", val), ("test", test)):
        orig, sam = split.sources["orig"], split.sources["sam"]
        result[name] = {"rows": len(split.rows), "matched": int(split.matched.sum()),
                        "mean_iou_matched": {"orig": split.mean_iou(orig), "sam": split.mean_iou(sam)},
                        "uncorrected": {"orig": split.evaluate(orig, "orig"), "sam": split.evaluate(sam, "sam"),
                                        "blend0.5": split.evaluate((orig + sam) / 2, "blend")}}
        u = result[name]["uncorrected"]
        print(f"{name}: {result[name]['matched']}/{len(split.rows)} matched; mean IoU orig "
              f"{result[name]['mean_iou_matched']['orig']:.3f} sam {result[name]['mean_iou_matched']['sam']:.3f}; "
              f"mAP orig {u['orig']['map']:.4f} sam {u['sam']['map']:.4f} blend {u['blend0.5']['map']:.4f}", flush=True)

    def crossfit(split, arm, lam):
        out = split.sources["orig"].copy()
        for held in (0, 1):
            fit = split.matched & (split.half != held)
            apply = split.half == held
            predict = ridge(split.x[arm][fit], split.labels[fit], split.y[arm][fit], lam, n_classes)
            out[apply] = decode(split.sources[arm][apply], predict(split.x[arm][apply], split.labels[apply]))
        return out

    for arm in ARMS:
        for lam in args.lambdas:
            key = f"{arm} lam{lam:g}"
            entry = {"val_crossfit": val.evaluate(crossfit(val, arm, lam), key),
                     "test_crossfit": test.evaluate(crossfit(test, arm, lam), key)}
            predict = ridge(val.x[arm][val.matched], val.labels[val.matched], val.y[arm][val.matched], lam, n_classes)
            boxes = decode(test.sources[arm], predict(test.x[arm], test.labels))
            entry["val_to_test"] = test.evaluate(boxes, key)
            entry["val_to_test_mean_iou"] = test.mean_iou(boxes)
            result.setdefault("corrected", {})[key] = entry
            print(f"{key:20s} val cross-fit {entry['val_crossfit']['map']:.4f}  test cross-fit "
                  f"{entry['test_crossfit']['map']:.4f}  val->test {entry['val_to_test']['map']:.4f} "
                  f"(AP75 {entry['val_to_test']['map_75']:.4f}, IoU {entry['val_to_test_mean_iou']:.3f})", flush=True)

    base_val = result["val"]["uncorrected"]["orig"]["map"]
    base_test = result["test"]["uncorrected"]["orig"]["map"]
    summary = {}
    print(f"\nPenalty picked on the validation cross-fit; changes vs uncorrected FLAME (val {base_val:.4f}, "
          f"test {base_test:.4f}). Test SAM alone {result['test']['uncorrected']['sam']['map'] - base_test:+.4f}, "
          f"blend 0.5 {result['test']['uncorrected']['blend0.5']['map'] - base_test:+.4f}.")
    for arm in ARMS:
        keys = [f"{arm} lam{lam:g}" for lam in args.lambdas]
        pick = max(keys, key=lambda k: result["corrected"][k]["val_crossfit"]["map"])
        best_test = max(result["corrected"][k]["test_crossfit"]["map"] for k in keys)
        e = result["corrected"][pick]
        summary[arm] = {"pick": pick, "val_crossfit": e["val_crossfit"]["map"] - base_val,
                        "val_to_test": e["val_to_test"]["map"] - base_test,
                        "val_to_test_ap75": e["val_to_test"]["map_75"] - result["test"]["uncorrected"]["orig"]["map_75"],
                        "test_crossfit_best": best_test - base_test}
        s = summary[arm]
        print(f"  {arm:9s} pick {pick:18s} val cross-fit {s['val_crossfit']:+.4f}  val->test {s['val_to_test']:+.4f} "
              f"(AP75 {s['val_to_test_ap75']:+.4f})  test cross-fit best {s['test_crossfit_best']:+.4f}")
    result["summary"] = summary
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=1) + "\n")
    print(f"Wrote {args.output}")


if __name__ == "__main__":
    main()
