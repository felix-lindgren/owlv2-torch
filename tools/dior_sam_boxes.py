"""SAM box tightening on a ``dior_flame_tta.py --save-dump`` file, after fusion.

``refine``: fuse a scorer's views as the tool does, prompt SAM 3's tracker with
every fused box of an image and store the box of the returned mask beside the
original one (npz rows ``[image_id, label, x1, y1, x2, y2, score, sx1, sy1,
sx2, sy2, sam_iou]``). Nothing is re-scored, so every variant below evaluates
from that file.

``shots``: the same prompt on the few-shot training images, from their
ground-truth boxes jittered like a detection, to pick the classes SAM helps
without looking at the test split.

``eval``: mAP of the original boxes, the SAM boxes, the SAM boxes on a class
subset (``--classes``, or the classes ``shots`` picked), and a blend.

    CUDA_VISIBLE_DEVICES=1 .venv/bin/python tools/dior_sam_boxes.py refine \
        --dump /mnt/datasets/sat/dior_coco/tta_dumps/base_shots10_stack.npz --scorer flame_s0_rot_a8_A \
        --out /mnt/datasets/sat/dior_coco/tta_dumps/sam/base_s0_rot_a8_A.npz
"""

from __future__ import annotations

import argparse
import contextlib
import io
import json
import sys
from pathlib import Path

import numpy as np
import torch
from datasets import load_dataset
from torchvision.ops import box_iou
from tqdm import tqdm

REPO_ROOT = Path(__file__).resolve().parents[1]
for path in (REPO_ROOT, REPO_ROOT / "tools"):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

from dior_flame_tta import VIEW_SETS, fuse_rows, shot_support, to_records
from ovd_eval import coco_eval_with_custom_sizes
from test_dior_flame import DATASETS, coco_gt, per_class_ap

SAM_ID = "facebook/sam3"


class SamBoxes:
    def __init__(self, device: str):
        from transformers import Sam3TrackerModel, Sam3TrackerProcessor

        self.device = device
        self.processor = Sam3TrackerProcessor.from_pretrained(SAM_ID)
        self.model = Sam3TrackerModel.from_pretrained(SAM_ID, torch_dtype=torch.float16).to(device).eval()

    @torch.inference_mode()
    def __call__(self, image, boxes: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Mask boxes ``[N, 4]`` (the prompt where the mask is empty) and SAM's own IoU estimate ``[N]``."""
        if len(boxes) == 0:
            return boxes.clone(), torch.zeros(0)
        inputs = self.processor(images=image, input_boxes=[boxes.tolist()], return_tensors="pt").to(self.device)
        inputs["pixel_values"] = inputs["pixel_values"].half()
        out = self.model(**inputs, multimask_output=False)
        masks = self.processor.post_process_masks(out.pred_masks.float(), inputs["original_sizes"])[0][:, 0]  # [N, H, W]
        masks = masks.to(self.device).bool()
        cols, rows = masks.any(1), masks.any(2)  # [N, W], [N, H]
        ok = cols.any(1)
        w, h = masks.shape[2], masks.shape[1]
        x1 = cols.float().argmax(1)
        x2 = w - cols.flip(1).float().argmax(1)
        y1 = rows.float().argmax(1)
        y2 = h - rows.flip(1).float().argmax(1)
        tight = torch.stack([x1, y1, x2, y2], 1).double().cpu()
        tight[~ok.cpu()] = boxes[~ok.cpu()].double()
        return tight, out.iou_scores.float().reshape(-1).cpu()


def dior(split: str | None = None, dataset: str = "dior"):
    dataset_id, eval_split, box_format, _ = DATASETS[dataset]
    test = load_dataset(dataset_id, split=split or eval_split)
    names: list[str] = test.features["objects"]["category"].feature.names
    return dataset_id, test, box_format, names


def refine(args) -> None:
    dump = np.load(args.dump)
    views = VIEW_SETS[args.tta]
    rows = fuse_rows(np.concatenate([np.c_[dump[f"{args.scorer}|{v}"][:, :7], np.full(len(dump[f"{args.scorer}|{v}"]), i)]
                                     for i, v in enumerate(views)]), len(views))
    rows = rows[np.argsort(rows[:, 0], kind="stable")]
    _, test, _, _ = dior(args.split, args.dataset)
    index = {int(i): n for n, i in enumerate(test["image_id"])}
    image_ids = np.unique(rows[:, 0]).astype(int)
    if args.limit:
        image_ids = image_ids[:args.limit]
    sam = SamBoxes(args.device)
    out = []
    for image_id in tqdm(image_ids, desc="SAM"):
        group = rows[rows[:, 0] == image_id] if args.limit else None
        if group is None:
            lo, hi = np.searchsorted(rows[:, 0], [image_id, image_id + 1])
            group = rows[lo:hi]
        image = test[index[int(image_id)]]["image"].convert("RGB")
        tight, iou = sam(image, torch.from_numpy(group[:, 2:6]))
        out.append(np.c_[group[:, :7], tight.numpy(), iou.numpy()])
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(args.out, rows=np.concatenate(out), scorer=args.scorer, tta=args.tta, dump=args.dump)
    print(f"Wrote {sum(len(o) for o in out)} rows to {args.out}")


def shots(args) -> None:
    """Per class: IoU to the ground truth of a jittered box, and of SAM's box prompted with it."""
    dataset_id, test, box_format, names = dior(dataset=args.dataset)
    train = load_dataset(dataset_id, split="train")
    support = shot_support(train, {c: c for c in range(len(names))}, box_format, args.shots_annotations,
                           args.support_shots, args.seed)
    sam = SamBoxes(args.device)
    gen = torch.Generator().manual_seed(0)
    before, after, labels_all = [], [], []
    for image, boxes, labels in tqdm(support, desc="shots"):
        if len(boxes) == 0:
            continue
        boxes = boxes.double()
        wh = (boxes[:, 2:] - boxes[:, :2]).repeat(1, 2)
        for _ in range(args.jitters):
            prompt = boxes + wh * args.jitter * torch.randn(boxes.shape, generator=gen, dtype=torch.float64)
            prompt[:, 0::2] = prompt[:, 0::2].clamp(0, image.width)
            prompt[:, 1::2] = prompt[:, 1::2].clamp(0, image.height)
            prompt = torch.cat([torch.minimum(prompt[:, :2], prompt[:, 2:]), torch.maximum(prompt[:, :2], prompt[:, 2:])], 1)
            ok = ((prompt[:, 2:] - prompt[:, :2]) > 1).all(1)
            tight, _ = sam(image, prompt[ok])
            before.append(box_iou(prompt[ok], boxes).diagonal() if ok.all() else box_iou(prompt[ok], boxes[ok]).diagonal())
            after.append(box_iou(tight, boxes[ok]).diagonal())
            labels_all.append(labels[ok])
    before, after, labels_all = torch.cat(before), torch.cat(after), torch.cat(labels_all)
    print(f"jitter {args.jitter:g} of the box side, {len(before)} prompts")
    print(f"{'class':<26s} {'n':>6s} {'IoU in':>7s} {'IoU SAM':>8s} {'gain':>7s} {'better':>7s}")
    picked, table = [], {}
    for c, name in enumerate(names):
        sel = labels_all == c
        if not sel.any():
            continue
        b, a = float(before[sel].mean()), float(after[sel].mean())
        better = float((after[sel] > before[sel]).float().mean())
        table[name] = {"n": int(sel.sum()), "iou_in": b, "iou_sam": a, "better": better}
        if a - b > args.min_gain:
            picked.append(name)
        print(f"{name:<26s} {int(sel.sum()):>6d} {b:>7.3f} {a:>8.3f} {a - b:>+7.3f} {better:>7.2f}")
    print("picked:", picked)
    if args.out:
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out).write_text(json.dumps({"jitter": args.jitter, "seed": args.seed, "min_gain": args.min_gain,
                                              "picked": picked, "classes": table}, indent=2) + "\n", encoding="utf-8")


def evaluate(args) -> None:
    _, test, box_format, names = dior(args.split, args.dataset)
    rows = np.load(args.refined)["rows"]
    gt = coco_gt(test, box_format, {c: c for c in range(len(names))}, names)
    image_ids = set(np.unique(rows[:, 0]).astype(int).tolist())
    if len(image_ids) < len(gt["images"]):
        gt["images"] = [im for im in gt["images"] if im["id"] in image_ids]
        gt["annotations"] = [a for a in gt["annotations"] if a["image_id"] in image_ids]

    def variant(mask: np.ndarray, blend: float = 1.0) -> np.ndarray:
        out = rows[:, :7].copy()
        out[mask, 2:6] = (1 - blend) * rows[mask, 2:6] + blend * rows[mask, 7:11]
        return out

    everything = np.ones(len(rows), dtype=bool)
    variants = {"original": variant(~everything), "sam all": variant(everything)}
    for b in args.blends:
        variants[f"blend {b:g} all"] = variant(everything, b)
    for thr in args.sam_iou:
        variants[f"sam all, iou>={thr:g}"] = variant(rows[:, 11] >= thr)
    subsets = {}
    if args.classes:
        subsets["listed"] = args.classes
    if args.shots_json:
        subsets["shots"] = json.loads(Path(args.shots_json).read_text())["picked"]
    for label, subset in subsets.items():
        in_subset = np.isin(rows[:, 1].astype(int), [names.index(n) for n in subset])
        variants[f"sam {label}"] = variant(in_subset)
        for b in args.blends:
            variants[f"blend {b:g} {label}"] = variant(in_subset, b)
        for thr in args.sam_iou:
            variants[f"sam {label}, iou>={thr:g}"] = variant(in_subset & (rows[:, 11] >= thr))

    results = {}
    print(f"{'variant':<26s} {'mAP':>7s} {'AP50':>7s} {'AP75':>7s} {'small':>7s}")
    for label, v in variants.items():
        with contextlib.redirect_stdout(io.StringIO()):
            records = to_records(v)
            overall = coco_eval_with_custom_sizes(gt, records, names, title=label)
            per_class = per_class_ap(gt, records)
        results[label] = {"overall": overall, "per_class": {names[c]: ap for c, ap in per_class.items()}}
        print(f"{label:<26s} {overall['map']:>7.4f} {overall['map_50']:>7.4f} {overall['map_75']:>7.4f} {overall['map_small']:>7.4f}")
    print(f"\n{'class':<26s} {'original':>9s} {'sam':>7s} {'delta':>7s}")
    for name in names:
        a, b = results["original"]["per_class"][name], results["sam all"]["per_class"][name]
        print(f"{name:<26s} {a:>9.3f} {b:>7.3f} {b - a:>+7.3f}")
    if args.pick_classes:
        candidates = ["sam all", *(f"blend {b:g} all" for b in args.blends)]
        pick_variant = max(candidates, key=lambda k: results[k]["overall"]["map"])
        gains = {n: results[pick_variant]["per_class"][n] - results["original"]["per_class"][n] for n in names}
        picked = [n for n in names if gains[n] > args.min_gain]
        print(f"picked ({pick_variant}):", picked)
        Path(args.pick_classes).parent.mkdir(parents=True, exist_ok=True)
        Path(args.pick_classes).write_text(json.dumps({"refined": args.refined, "split": args.split,
                                                       "variant": pick_variant, "min_gain": args.min_gain,
                                                       "picked": picked, "gains": gains}, indent=2) + "\n", encoding="utf-8")
    if args.save_metrics:
        Path(args.save_metrics).parent.mkdir(parents=True, exist_ok=True)
        Path(args.save_metrics).write_text(json.dumps({"refined": args.refined, "results": results}, indent=2) + "\n",
                                           encoding="utf-8")


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="command", required=True)
    r = sub.add_parser("refine")
    r.add_argument("--dump", required=True)
    r.add_argument("--scorer", required=True)
    r.add_argument("--tta", default="rot", choices=list(VIEW_SETS))
    r.add_argument("--out", required=True)
    r.add_argument("--limit", type=int, default=None)
    r.add_argument("--split", default=None, help="Split the dump was made on (default test).")
    r.add_argument("--device", default="cuda")
    s = sub.add_parser("shots")
    s.add_argument("--support-shots", type=int, default=10)
    s.add_argument("--seed", type=int, default=0)
    s.add_argument("--shots-annotations", default="/mnt/datasets/sat/dior_coco/train/annotations.json")
    s.add_argument("--jitter", type=float, default=0.08, help="Std of each box edge's shift, as a share of the box side.")
    s.add_argument("--jitters", type=int, default=2, help="Jittered prompts per ground-truth box.")
    s.add_argument("--min-gain", type=float, default=0.0, help="Mean IoU gain a class needs to be picked.")
    s.add_argument("--out", default=None)
    s.add_argument("--device", default="cuda")
    e = sub.add_parser("eval")
    e.add_argument("--refined", required=True)
    e.add_argument("--split", default=None, help="Split the dump was made on (default test).")
    e.add_argument("--pick-classes", default=None,
                   help="Write the classes whose AP the SAM boxes raise by more than --min-gain to this JSON "
                        "(same format as shots; use on a validation dump).")
    e.add_argument("--min-gain", type=float, default=0.005)
    e.add_argument("--classes", nargs="+", default=None)
    e.add_argument("--shots-json", default=None)
    e.add_argument("--sam-iou", type=float, nargs="*", default=[])
    e.add_argument("--save-metrics", default=None)
    e.add_argument("--blends", type=float, nargs="+", default=[0.5], help="Blend weights of the SAM box to evaluate.")
    for sp in (r, s, e):
        sp.add_argument("--dataset", default="dior", choices=sorted(DATASETS))
    args = p.parse_args()
    {"refine": refine, "shots": shots, "eval": evaluate}[args.command](args)


if __name__ == "__main__":
    main()
