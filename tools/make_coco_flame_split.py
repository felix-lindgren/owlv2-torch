"""COCO val2017 as a local HF dataset for ``dior_flame_tta.py`` / ``dior_oracle.py`` (``--dataset coco``).

Same split as ``benchmark_flame_dino.py --preset coco``: ``test`` = val2017 mini500,
``validation`` = dev300, ``train`` = the rest of val2017 (the support pool), minus
images with a crowd annotation. mini500 and dev300 hold no crowd boxes (``make_coco_mini.py``
drops them), so ``coco_gt``'s all-``iscrowd=0`` ground truth is exact; ``objects.iscrowd`` is
kept for the record. Images stay on disk (paths, not bytes). Category ids map to 0..79 in
COCO id order.

    .venv/bin/python tools/make_coco_flame_split.py
"""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path

from datasets import ClassLabel, Dataset, Features, Image, Sequence, Value

ANN = Path("/mnt/datasets/coco/annotations")


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--out", type=Path, default=Path("/mnt/datasets/coco/flame_val2017_split"))
    p.add_argument("--images", type=Path, default=Path("/mnt/datasets/coco/val2017"))
    args = p.parse_args()

    full = json.loads((ANN / "instances_val2017.json").read_text())
    cats = sorted(full["categories"], key=lambda c: c["id"])
    names = [c["name"] for c in cats]
    cat_index = {c["id"]: i for i, c in enumerate(cats)}
    by_image = defaultdict(list)
    for a in full["annotations"]:
        by_image[a["image_id"]].append(a)
    splits = {"test": {im["id"] for im in json.loads((ANN / "instances_val2017_mini500.json").read_text())["images"]},
              "validation": {im["id"] for im in json.loads((ANN / "instances_val2017_dev300.json").read_text())["images"]}}
    assert not splits["test"] & splits["validation"]
    held = splits["test"] | splits["validation"]
    splits["train"] = {im["id"] for im in full["images"] if im["id"] not in held
                       and not any(a.get("iscrowd", 0) for a in by_image[im["id"]])}

    features = Features({
        "image": Image(), "image_id": Value("int64"), "width": Value("int32"), "height": Value("int32"),
        "objects": {"bbox": Sequence(Sequence(Value("float32"), length=4)),
                    "category": Sequence(ClassLabel(names=names)), "iscrowd": Sequence(Value("int8"))},
    })
    (args.out / "data").mkdir(parents=True, exist_ok=True)
    for split, ids in splits.items():
        rows = {"image": [], "image_id": [], "width": [], "height": [], "objects": []}
        for im in sorted((im for im in full["images"] if im["id"] in ids), key=lambda im: im["id"]):
            anns = [a for a in by_image[im["id"]] if a["bbox"][2] > 0 and a["bbox"][3] > 0]
            rows["image"].append(str(args.images / im["file_name"]))
            rows["image_id"].append(im["id"])
            rows["width"].append(im["width"])
            rows["height"].append(im["height"])
            rows["objects"].append({"bbox": [a["bbox"] for a in anns],
                                    "category": [cat_index[a["category_id"]] for a in anns],
                                    "iscrowd": [int(a.get("iscrowd", 0)) for a in anns]})
        ds = Dataset.from_dict(rows, features=features)
        ds.to_parquet(str(args.out / "data" / f"{split}-00000-of-00001.parquet"))
        n_crowd = sum(sum(o["iscrowd"]) for o in rows["objects"])
        print(f"{split}: {len(ds)} images, {sum(len(o['bbox']) for o in rows['objects'])} boxes ({n_crowd} crowd)")
    (args.out / "README.md").write_text(
        "COCO val2017 split for FLAME tools (owlv2-torch/tools/make_coco_flame_split.py): "
        "test = mini500, validation = dev300, train = rest of val2017 without crowd images.\n")


if __name__ == "__main__":
    main()
