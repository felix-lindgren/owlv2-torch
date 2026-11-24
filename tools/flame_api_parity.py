"""Parity check: the public ``Flame`` API (DINO + rotated support + rot TTA) vs ``benchmark_flame_dino.py``.

DIOR test mini500, OWLv2-large (torch, pad drop) or ``--owl-backend trt``, support manifest seed(s), rot
support added views-outermost (the benchmark's sampler order), ``detect(tta="rot", threshold=0)``, no box head.
Reference (benchmark, seed 0): control 0.3999, + DINOv2-L 560 ``cat2_w0.25`` 0.4131.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from collections import defaultdict
from pathlib import Path

import torch
from PIL import Image
from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).resolve().parent))
from benchmark_flame_features import metrics  # noqa: E402

from OWLv2torch import Flame, OwlV2  # noqa: E402
from OWLv2torch.torch_version.flame_dino import DinoRegions  # noqa: E402
from OWLv2torch.torch_version.flame_tta import VIEW_SETS, map_boxes, view_image  # noqa: E402

ROOT = Path("/mnt/datasets/sat/dior_coco")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--seeds", type=int, nargs="+", default=[0])
    p.add_argument("--arms", nargs="+", default=["control", "dino"], choices=["control", "dino"])
    p.add_argument("--owl-backend", default="torch", choices=["torch", "trt"])
    p.add_argument("--limit", type=int)
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args()
    torch.backends.cuda.matmul.allow_fp16_accumulation = True
    torch.set_float32_matmul_precision("high")

    train = json.loads((ROOT / "train/annotations.json").read_text())
    categories = sorted(train["categories"], key=lambda c: c["id"])
    to_query = {c["id"]: i for i, c in enumerate(categories)}
    queries = [f"a satellite photo of a {c['name'].strip().lower().replace('-', ' ').replace('_', ' ')}"
               for c in categories]
    meta = {im["id"]: im for im in train["images"]}
    anns = defaultdict(list)
    for a in train["annotations"]:
        anns[a["image_id"]].append(a)
    test = json.loads((ROOT / "test/annotations_mini500.json").read_text())
    images = sorted(test["images"], key=lambda im: im["id"])[:args.limit]
    ids = {im["id"] for im in images}
    gt = {**test, "images": images, "categories": [{**c, "id": to_query[c["id"]]} for c in categories],
          "annotations": [{**a, "category_id": to_query[a["category_id"]]} for a in test["annotations"]
                          if a["image_id"] in ids]}
    manifest = json.loads(Path("data/flame_ape_dior/support_5.json").read_text())

    if args.owl_backend == "trt":
        from OWLv2torch.torch_version.owlv2_tensorrt import OwlV2TRT

        model = OwlV2TRT(Path("trt_engines/owlv2_vis_large_sm120.engine"),
                         heads_engine_path=Path("trt_engines/owlv2_heads_large_sm120.engine"),
                         model_type="large").eval().to("cuda")
    else:
        model = OwlV2("large").eval().to("cuda")
    model.set_preprocessing(pad_drop=True)
    dino = DinoRegions("dinov2_vitl14", 560, "cuda", backend="trt", roi_backend="triton") \
        if "dino" in args.arms else None
    results = {}
    for seed in args.seeds:
        for arm in args.arms:
            start = time.perf_counter()
            flame = Flame(model, queries, alpha=8.0, box_refinement=False, dino=dino if arm == "dino" else None)
            support = sorted(manifest[str(seed)])
            for view in VIEW_SETS["rot"]:  # views outermost, as the benchmark consumes the sampler
                for image_id in support:
                    im = meta[image_id]
                    with Image.open(ROOT / "train/images" / im["file_name"]) as f:
                        image = f.convert("RGB")
                    rows = [a for a in anns[image_id] if a["category_id"] in to_query]
                    boxes = torch.tensor([[x, y, x + w, y + h] for x, y, w, h in (a["bbox"] for a in rows)],
                                         dtype=torch.float32).reshape(-1, 4)
                    flame.add_example(view_image(view, image), map_boxes(view, boxes, im["width"], im["height"], False),
                                      [to_query[a["category_id"]] for a in rows])
            flame.fit()
            fit_s = time.perf_counter() - start
            dets = []
            for im in tqdm(images, desc=f"seed {seed} {arm}"):
                b, s, l = flame.detect(ROOT / "test/images" / im["file_name"], threshold=0.0, tta="rot")
                dets += [{"image_id": im["id"], "category_id": int(c), "score": float(v),
                          "bbox": [float(x[0]), float(x[1]), float(x[2] - x[0]), float(x[3] - x[1])]}
                         for x, v, c in zip(b.tolist(), s.tolist(), l.tolist())]
            m = metrics(gt, dets)
            results[f"{arm}@{seed}"] = {k: v for k, v in m.items() if k != "per_class"} | {
                "seconds": time.perf_counter() - start, "fit_seconds": fit_s}
            print(f"seed {seed} {arm}: mAP {m['map']:.4f}  ({time.perf_counter() - start:.0f}s)", flush=True)
    args.output.write_text(json.dumps({"owl_backend": args.owl_backend, "results": results}, indent=1))


if __name__ == "__main__":
    main()
