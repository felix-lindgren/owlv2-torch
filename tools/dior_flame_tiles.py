"""FLAME with tiled support and tiled eval on DIOR: does FLAME score the small objects tiling finds?

``dior_small_object_probe.py`` found that zero-shot 2x2 tiles of 480 px (overlap
160, a 1.67x zoom) lift AR small 0.095 -> 0.132 (full+tiles) but leave AP small
flat: the extra objects are proposed and then scored too low or as the wrong
class. FLAME re-scores the same proposals with a support-fitted SVM, so here
every scorer sees the same proposals of three eval configurations:

- ``full``: the image as is;
- ``tiles``: the tiles only, boxes shifted back, seam duplicates removed by
  per-class NMS;
- ``full+tiles``: both, merged by the same NMS.

Scorers are zero-shot and FLAME (``--alpha``) fitted on support ``full`` (the
support images as they are), ``tiles`` (their tiles) or ``both``, for every
``--seeds`` draw of ``--support-images`` images per class (the support draw of
``test_dior_flame.py``). A tile keeps a box's clipped part when at least
``--min-visibility`` of the box lies inside it; boxes the tile cuts more than
that become ignore regions, so they are no negatives.

Each view goes through the per-patch argmax, NMS 0.5 and top-100 of
``test_dior_flame.py``; after merging each image keeps its 100 best. ``full``
with ``full`` support is exactly ``dior_flame_tta.py``'s identity view.

    uv run --extra train python tools/dior_flame_tiles.py --tensorrt \
        --save-metrics logs/rs_frozen/base_tiles.json
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import torch
from datasets import load_dataset
from torch.utils.data import DataLoader
from torchvision.ops import batched_nms
from tqdm import tqdm

REPO_ROOT = Path(__file__).resolve().parents[1]
for path in (REPO_ROOT, REPO_ROOT / "tools"):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

from OWLv2torch.torch_version.flame import Flame, select_detections
from dior_flame_tta import build_model, shot_support, support_draw, svm_margins
from ovd_eval import AREA_RANGES, class_name_to_query, generate_tiles
from test_dior_flame import DATASETS, coco_gt

TOP_K = 100
MERGE_NMS = 0.5
CONFIGS = ("full", "tiles", "full+tiles")


def tile_support(image, boxes: torch.Tensor, labels: torch.Tensor, tile: int, overlap: int, min_visibility: float):
    """``(crop, boxes, labels, ignore)`` per tile, boxes in tile pixels."""
    out = []
    area = (boxes[:, 2] - boxes[:, 0]) * (boxes[:, 3] - boxes[:, 1])
    for x0, y0, x1, y1 in generate_tiles(image.width, image.height, tile, overlap):
        clipped = torch.stack([boxes[:, 0].clamp(x0, x1), boxes[:, 1].clamp(y0, y1),
                               boxes[:, 2].clamp(x0, x1), boxes[:, 3].clamp(y0, y1)], 1)
        inside = (clipped[:, 2] - clipped[:, 0]) * (clipped[:, 3] - clipped[:, 1])
        vis = inside / area.clamp_min(1e-6)
        shift = torch.tensor([x0, y0, x0, y0], dtype=boxes.dtype)
        keep, cut = vis >= min_visibility, (vis > 0) & (vis < min_visibility)
        ignore = clipped[cut] - shift if cut.any() else None
        out.append((image.crop((x0, y0, x1, y1)), clipped[keep] - shift, labels[keep], ignore))
    return out


def merge(rows: np.ndarray) -> np.ndarray:
    """Per-(image, class) NMS over rows ``[image_id, label, x1, y1, x2, y2, score]``, then top-K per image."""
    if len(rows) == 0:
        return rows
    t = torch.from_numpy(rows)
    groups = t[:, 0] * 1000 + t[:, 1]
    keep = batched_nms(t[:, 2:6].float(), t[:, 6].float(), groups.long(), MERGE_NMS).numpy()
    rows = rows[keep]
    rows = rows[np.lexsort((-rows[:, 6], rows[:, 0]))]
    starts = np.flatnonzero(np.r_[True, np.diff(rows[:, 0]) != 0])
    ends = np.r_[starts[1:], len(rows)]
    return rows[np.concatenate([np.arange(s, min(e, s + TOP_K)) for s, e in zip(starts, ends)])]


def compact_eval(gt: dict, rows: np.ndarray) -> dict[str, float]:
    """AP@[.5:.95], AP50 and AR@100 per ``AREA_RANGES`` bucket."""
    from faster_coco_eval import COCO, COCOeval_faster

    records = [{"image_id": int(r[0]), "category_id": int(r[1]),
                "bbox": [float(r[2]), float(r[3]), float(r[4] - r[2]), float(r[5] - r[3])], "score": float(r[6])}
               for r in rows]
    coco = COCO(gt)
    ev = COCOeval_faster(coco, coco.loadRes(records), iouType="bbox")
    ev.params.areaRng = [list(r) for _, r in AREA_RANGES]
    ev.params.areaRngLbl = [lbl for lbl, _ in AREA_RANGES]
    ev.params.maxDets = [1, 10, TOP_K]
    ev.evaluate()
    ev.accumulate()
    prec, rec = ev.eval["precision"], ev.eval["recall"]
    i50 = int(np.where(np.isclose(ev.params.iouThrs, 0.5))[0][0])

    def mean(a):
        a = a[a > -1]
        return float(a.mean()) if a.size else float("nan")

    out = {}
    for a, (lbl, _) in enumerate(AREA_RANGES):
        out[f"AP {lbl}"] = mean(prec[:, :, :, a, -1])
        out[f"AP50 {lbl}"] = mean(prec[i50, :, :, a, -1])
        out[f"AR {lbl}"] = mean(rec[:, :, a, -1])
    return out


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--model-size", default="base", choices=["base", "large"])
    p.add_argument("--tensorrt", action="store_true", help="Run the vision tower as a TensorRT engine.")
    p.add_argument("--checkpoint", default=None, help="train_text.py checkpoint to load.")
    p.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2], help="FLAME support draws.")
    p.add_argument("--support-images", type=int, default=5)
    p.add_argument("--support-shots", type=int, default=None,
                   help="Use train_text.py's --shots-per-class N images as the support (see dior_flame_tta.py).")
    p.add_argument("--shots-annotations", default="/mnt/datasets/sat/dior_coco/train/annotations.json")
    p.add_argument("--support", nargs="+", default=["full", "tiles", "both"], choices=["full", "tiles", "both"])
    p.add_argument("--alpha", type=float, default=8.0)
    p.add_argument("--tile-size", type=int, default=480)
    p.add_argument("--tile-overlap", type=int, default=160)
    p.add_argument("--min-visibility", type=float, default=0.5,
                   help="A support box cut by a tile stays a positive when this fraction of it is inside.")
    p.add_argument("--limit", type=int, default=None)
    p.add_argument("--batch-size", type=int, default=8)
    p.add_argument("--num-workers", type=int, default=4)
    p.add_argument("--save-metrics", default=None)
    p.add_argument("--device", default="cuda")
    args = p.parse_args()

    dataset_id, eval_split, box_format, template = DATASETS["dior"]
    train = load_dataset(dataset_id, split="train")
    test = load_dataset(dataset_id, split=eval_split)
    if args.limit is not None:
        test = test.select(range(min(args.limit, len(test))))
    names: list[str] = test.features["objects"]["category"].feature.names
    class_ids = list(range(len(names)))
    to_query = {c: c for c in class_ids}
    queries = [class_name_to_query(n, template) for n in names]

    model = build_model(args)
    print(f"OWLv2 {args.model_size}{' + ' + args.checkpoint if args.checkpoint else ''}, "
          f"tower: {'TensorRT' if args.tensorrt else 'torch'}, GPU {torch.cuda.get_device_name(torch.device(args.device))}")
    ref = Flame(model, queries, batch_size=args.batch_size)

    flames: dict[str, Flame] = {}
    for seed in args.seeds:
        if args.support_shots:
            support = shot_support(train, to_query, box_format, args.shots_annotations, args.support_shots, seed)
        else:
            support = support_draw(train, class_ids, to_query, box_format, args.support_images, seed)
        for kind in args.support:
            flame = Flame(model, queries, batch_size=args.batch_size, alpha=args.alpha)
            start, n_examples = time.perf_counter(), 0
            for image, boxes, labels in support:
                if kind in ("full", "both"):
                    flame.add_example(image, boxes, labels)
                    n_examples += 1
                if kind in ("tiles", "both"):
                    for crop, t_boxes, t_labels, ignore in tile_support(
                            image, boxes, labels, args.tile_size, args.tile_overlap, args.min_visibility):
                        flame.add_example(crop, t_boxes, t_labels, ignore_boxes=ignore)
                        n_examples += 1
            flame.fit()
            # Host RAM: scoring needs only the fitted SVMs.
            flame.examples = [[] for _ in flame.queries]
            flame.box_examples = []
            n_sv = sum(len(s["vectors"]) for s in flame.svms if s is not None)
            print(f"FLAME seed {seed} support {kind}: {len(support)} images, {n_examples} examples, "
                  f"{n_sv} support vectors, {time.perf_counter() - start:.1f}s")
            flames[f"s{seed}_{kind}"] = flame

    scorers = ["zero-shot"] + [f"flame_{key}" for key in flames]
    # rows [image_id, label, x1, y1, x2, y2, score] per (scorer, view kind: full / tiles)
    chunks: dict[tuple[str, str], list[np.ndarray]] = {(s, k): [] for s in scorers for k in ("full", "tiles")}

    loader = DataLoader(test, batch_size=args.batch_size, num_workers=args.num_workers, collate_fn=lambda b: b)
    checked, n_views = False, 0
    start = time.perf_counter()
    with torch.inference_mode():
        for batch in tqdm(loader, desc="eval full + tiles"):
            # Views: each image whole, then each of its tiles, as (image_id, kind, offset, crop).
            views = []
            for s in batch:
                im = s["image"].convert("RGB")
                views.append((s["image_id"], "full", (0.0, 0.0), im))
                for x0, y0, x1, y1 in generate_tiles(im.width, im.height, args.tile_size, args.tile_overlap):
                    views.append((s["image_id"], "tiles", (float(x0), float(y0)), im.crop((x0, y0, x1, y1))))
            n_views += len(views)
            for c0 in range(0, len(views), args.batch_size):
                chunk = views[c0:c0 + args.batch_size]
                proposals = list(ref.proposal_features([v[3] for v in chunk]))
                all_embeds = torch.cat([prop[0] for prop in proposals])
                margins = {key: svm_margins(flame, all_embeds).split([len(prop[0]) for prop in proposals])
                           for key, flame in flames.items()}
                for i, ((image_id, kind, (ox, oy), _), (embeds, _, logits, objectness, boxes)) in enumerate(
                        zip(chunk, proposals)):
                    obj = torch.sigmoid(objectness)[:, None]
                    base = torch.sigmoid(logits) * obj
                    scored = {"zero-shot": base}
                    for key, flame in flames.items():
                        margin = margins[key][i]
                        has = ~torch.isnan(margin[0])
                        sc = base.clone()
                        sc[:, has] = torch.sigmoid(logits[:, has] + args.alpha * margin[:, has]) * obj
                        scored[f"flame_{key}"] = sc
                        if not checked:
                            assert torch.allclose(sc, flame.scores(embeds, logits, objectness), atol=1e-5)
                    checked = True
                    shift = torch.tensor([ox, oy, ox, oy], device=boxes.device)
                    for name, sc in scored.items():
                        b, s_, lab = select_detections(boxes, sc, threshold=0.0)
                        rows = torch.cat([torch.full_like(s_[:, None], float(image_id)), lab[:, None].float(),
                                          b + shift, s_[:, None]], 1)
                        chunks[(name, kind)].append(rows.double().cpu().numpy())
    elapsed = time.perf_counter() - start
    print(f"eval pass: {len(test)} images, {n_views} views in {elapsed:.0f}s ({n_views / elapsed:.1f} views/s)")

    dump = {k: np.concatenate(v) if v else np.zeros((0, 7)) for k, v in chunks.items()}
    gt = coco_gt(test, box_format, to_query, names)
    results = {}
    for s in scorers:
        for config in CONFIGS:
            if config == "full":
                rows = merge(dump[(s, "full")])  # already NMSed: only caps at TOP_K
            elif config == "tiles":
                rows = merge(dump[(s, "tiles")])
            else:
                rows = merge(np.concatenate([dump[(s, "full")], dump[(s, "tiles")]]))
            results[f"{s}|{config}"] = compact_eval(gt, rows)

    keys = ["AP all", "AP small", "AR small", "AP very_tiny", "AP tiny", "AP medium", "AP large", "AR all"]
    print(f"\n=== summary: DIOR test, OWLv2 {args.model_size}, tiles {args.tile_size}/{args.tile_overlap}, "
          f"mean over seeds {args.seeds} ===")
    print(f"{'scorer':<22s} {'eval':<11s}" + "".join(f"{k:>13s}" for k in keys) + f"{'mAP spread':>11s}")
    summary = {}
    for variant in ["zero-shot"] + list(args.support):
        members = ["zero-shot"] if variant == "zero-shot" else [f"flame_s{seed}_{variant}" for seed in args.seeds]
        label = variant if variant == "zero-shot" else f"FLAME {variant} support"
        for config in CONFIGS:
            rs = [results[f"{m}|{config}"] for m in members]
            row = {k: float(np.mean([r[k] for r in rs])) for k in rs[0]}
            row["map_per_seed"] = [r["AP all"] for r in rs]
            row["ap_small_per_seed"] = [r["AP small"] for r in rs]
            summary[f"{variant}|{config}"] = row
            print(f"{label:<22s} {config:<11s}" + "".join(f"{row[k]:>13.4f}" for k in keys)
                  + f"{max(row['map_per_seed']) - min(row['map_per_seed']):>11.4f}")

    if args.save_metrics:
        def finite(value):
            if isinstance(value, dict):
                return {k: finite(v) for k, v in value.items()}
            if isinstance(value, list):
                return [finite(v) for v in value]
            return None if isinstance(value, float) and math.isnan(value) else value

        payload = {"model_size": args.model_size, "tensorrt": args.tensorrt, "checkpoint": args.checkpoint,
                   "seeds": args.seeds, "support_images": args.support_images, "support_shots": args.support_shots,
                   "support": args.support, "alpha": args.alpha, "tile_size": args.tile_size,
                   "tile_overlap": args.tile_overlap, "min_visibility": args.min_visibility, "limit": args.limit,
                   "eval_seconds": elapsed, "summary": summary, "results": results}
        path = Path(args.save_metrics)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(finite(payload), indent=2, allow_nan=False) + "\n", encoding="utf-8")
        print(f"Wrote metrics to {path}")


if __name__ == "__main__":
    main()
