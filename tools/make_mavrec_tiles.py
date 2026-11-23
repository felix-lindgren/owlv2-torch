"""Tile the scene-split MAVREC aerial subset into 1024 px tiles, as a local HF dataset.

MAVREC frames are 2704x1520 or 3840x2160 with ~160 boxes each (median side ~28-41 px),
so whole frames at OWL's input size shrink most objects under 16 px and overflow the
top-100 cap. The evals harness tiles MAVREC at 1024; here every tile becomes its own
image, so ``dior_flame_tta.py`` and ``dior_oracle.py`` run unchanged (``--dataset
mavrec``), evaluated per tile.

Tiles are evenly spaced, overlapping, and cover the frame: 3x2 tiles on 2704x1520,
4x3 on 3840x2160. A box keeps its clipped part in a tile when at least
``--min-visibility`` of its area lies inside; boxes cut more than that are dropped
from that tile (no ignore regions; this is a small source of label noise). Tiles with
no boxes are kept.

Splits come from ``train_subset_scene025`` (whole scenes in train or val):
``train`` = train scenes, ``test`` = val scenes. Image ids are ``frame_id * 100 + tile``.

    .venv/bin/python tools/make_mavrec_tiles.py
"""

from __future__ import annotations

import argparse
import json
import math
from multiprocessing import Pool
from pathlib import Path

from datasets import ClassLabel, Dataset, Features, Image, Sequence, Value
from PIL import Image as PILImage

ROOT = Path("/mnt/datasets/uav/MAVREC/train_subset_scene025")
SPLITS = {"train": ("train/annotations/aerial_train_subset.json", "train/aerial"),
          "test": ("val/annotations/aerial_val_subset.json", "val/aerial")}
# Bare "other" is a poor prompt; the evals harness uses "other object" too.
RENAME = {"other": "other object"}


def starts(length: int, tile: int) -> list[int]:
    n = max(1, math.ceil(length / tile))
    if n == 1:
        return [0]
    return [round(i * (length - tile) / (n - 1)) for i in range(n)]


def cut(job):
    src, dst, box = job
    if not Path(dst).exists():
        with PILImage.open(src) as im:
            im.convert("RGB").crop(box).save(dst, quality=95)
    return dst


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--out", type=Path, default=Path("/mnt/datasets/uav/MAVREC/flame_tiles1024_scene025"))
    p.add_argument("--tile", type=int, default=1024)
    p.add_argument("--min-visibility", type=float, default=0.5)
    p.add_argument("--workers", type=int, default=12)
    args = p.parse_args()

    names = None
    for split, (ann, image_dir) in SPLITS.items():
        coco = json.loads((ROOT / ann).read_text())
        cats = sorted(coco["categories"], key=lambda c: c["id"])
        split_names = [RENAME.get(c["name"], c["name"]) for c in cats]
        assert names is None or names == split_names
        names = split_names
        cat_index = {c["id"]: i for i, c in enumerate(cats)}
        by_image: dict[int, list[dict]] = {}
        for a in coco["annotations"]:
            by_image.setdefault(a["image_id"], []).append(a)

        tile_dir = args.out / "tiles" / split
        tile_dir.mkdir(parents=True, exist_ok=True)
        rows = {"image": [], "image_id": [], "width": [], "height": [], "scene": [], "frame_id": [], "objects": []}
        jobs, kept, dropped = [], 0, 0
        for img in coco["images"]:
            W, H = img["width"], img["height"]
            tiles = [(x, y) for y in starts(H, args.tile) for x in starts(W, args.tile)]
            assert len(tiles) < 100
            for t, (x0, y0) in enumerate(tiles):
                x1, y1 = min(x0 + args.tile, W), min(y0 + args.tile, H)
                bboxes, labels = [], []
                for a in by_image.get(img["id"], []):
                    bx, by, bw, bh = a["bbox"]
                    if bw <= 0 or bh <= 0:
                        continue
                    cx0, cy0 = max(bx, x0), max(by, y0)
                    cx1, cy1 = min(bx + bw, x1), min(by + bh, y1)
                    if cx1 <= cx0 or cy1 <= cy0:
                        continue
                    if (cx1 - cx0) * (cy1 - cy0) < args.min_visibility * bw * bh:
                        dropped += 1
                        continue
                    kept += 1
                    bboxes.append([cx0 - x0, cy0 - y0, cx1 - cx0, cy1 - cy0])
                    labels.append(cat_index[a["category_id"]])
                dst = tile_dir / f"{Path(img['file_name']).stem}_t{t:02d}.jpg"
                jobs.append((str(ROOT / image_dir / img["file_name"]), str(dst), (x0, y0, x1, y1)))
                rows["image"].append(str(dst))
                rows["image_id"].append(img["id"] * 100 + t)
                rows["width"].append(x1 - x0)
                rows["height"].append(y1 - y0)
                rows["scene"].append(int(img["scene"]))
                rows["frame_id"].append(int(img["id"]))
                rows["objects"].append({"bbox": bboxes, "category": labels})
        with Pool(args.workers) as pool:
            for _ in pool.imap_unordered(cut, jobs, chunksize=16):
                pass
        features = Features({
            "image": Image(), "image_id": Value("int64"), "width": Value("int32"), "height": Value("int32"),
            "scene": Value("int32"), "frame_id": Value("int64"),
            "objects": {"bbox": Sequence(Sequence(Value("float32"), length=4)),
                        "category": Sequence(ClassLabel(names=names))},
        })
        ds = Dataset.from_dict(rows, features=features)
        (args.out / "data").mkdir(exist_ok=True)
        ds.to_parquet(str(args.out / "data" / f"{split}-00000-of-00001.parquet"))
        scenes = sorted(set(rows["scene"]))
        print(f"{split}: {len(coco['images'])} frames -> {len(ds)} tiles, scenes {scenes}, "
              f"{kept} boxes kept, {dropped} cut below visibility {args.min_visibility}")
    (args.out / "README.md").write_text(
        "MAVREC aerial, scene-split subset (train_subset_scene025), tiled 1024 px by "
        "owlv2-torch/tools/make_mavrec_tiles.py. Splits: train (train scenes), test (val scenes).\n")


if __name__ == "__main__":
    main()
