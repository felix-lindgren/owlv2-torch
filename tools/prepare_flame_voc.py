"""Freeze VOC2012 support/evaluation draws and cache proposals for FLAME sampling.

Use official train/val splits, fully annotated images without difficult objects,
five support images per class, and a fixed class-covering validation subset.
The resulting --protocol file works with benchmark_flame_sampling.py. No SVM
is fitted during preparation. Cached proposal features are float32.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import time
import xml.etree.ElementTree as ET
from collections import Counter, defaultdict
from pathlib import Path

import torch
from PIL import Image
from tqdm import tqdm

from OWLv2torch import Flame, OwlV2
from make_coco_mini import select_images


CLASSES = [
    ("aeroplane", "airplane"), ("bicycle", "bicycle"), ("bird", "bird"), ("boat", "boat"),
    ("bottle", "bottle"), ("bus", "bus"), ("car", "car"), ("cat", "cat"), ("chair", "chair"),
    ("cow", "cow"), ("diningtable", "dining table"), ("dog", "dog"), ("horse", "horse"),
    ("motorbike", "motorcycle"), ("person", "person"), ("pottedplant", "potted plant"),
    ("sheep", "sheep"), ("sofa", "sofa"), ("train", "train"), ("tvmonitor", "tv monitor"),
]


def read_split(root, split):
    categories = [dict(id=i, name=name, voc_name=voc_name) for i, (voc_name, name) in enumerate(CLASSES)]
    to_category = {category["voc_name"]: category["id"] for category in categories}
    stems = (root / "ImageSets" / "Main" / f"{split}.txt").read_text().split()
    images, annotations = [], []
    for stem in stems:
        annotation = ET.parse(root / "Annotations" / f"{stem}.xml").getroot()
        width, height = (int(annotation.findtext(f"size/{axis}")) for axis in ("width", "height"))
        image_id = int(stem.replace("_", ""))
        images.append(dict(id=image_id, file_name=f"{stem}.jpg", width=width, height=height))
        for obj in annotation.findall("object"):
            # VOC boxes are 1-based inclusive; COCO uses a 0-based origin and
            # widths/heights, so only the minimum coordinates lose one pixel.
            x1, y1, x2, y2 = (float(obj.findtext(f"bndbox/{key}"))
                              for key in ("xmin", "ymin", "xmax", "ymax"))
            x1, y1 = x1 - 1, y1 - 1
            if not (0 <= x1 < x2 <= width and 0 <= y1 < y2 <= height):
                raise ValueError(f"Invalid box in {stem}: {(x1, y1, x2, y2)} for {(height, width)}")
            difficult = int(obj.findtext("difficult", "0"))
            annotations.append(dict(id=len(annotations) + 1, image_id=image_id,
                                    category_id=to_category[obj.findtext("name")],
                                    bbox=[x1, y1, x2 - x1, y2 - y1], area=(x2 - x1) * (y2 - y1),
                                    # Mark difficult objects so selection can
                                    # exclude the entire image, not ignore boxes.
                                    iscrowd=difficult, difficult=difficult))
    return dict(images=images, annotations=annotations, categories=categories,
                info=dict(dataset="VOC2012", split=split, box_conversion="1-based inclusive to 0-based xywh"))


def write_json(path, value):
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")
    temporary.replace(path)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--voc-root", type=Path, default=Path("/mnt/datasets/VOC2012/VOCdevkit/VOC2012"))
    parser.add_argument("--output-dir", type=Path, default=Path("data/flame_spatial_voc"))
    parser.add_argument("--support-images", type=int, default=5)
    parser.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    parser.add_argument("--eval-images", type=int, default=500)
    parser.add_argument("--eval-seed", type=int, default=0)
    parser.add_argument("--min-eval-images-per-class", type=int, default=5)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()
    if min(args.support_images, args.eval_images, args.min_eval_images_per_class, args.batch_size) < 1:
        parser.error("Image counts and batch size must be positive")
    torch.set_num_threads(8)
    torch.set_float32_matmul_precision("highest")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    train, validation = (read_split(args.voc_root, split) for split in ("train", "val"))
    train_ids = {im["id"] for im in train["images"]}
    if train_ids & {im["id"] for im in validation["images"]}:
        raise ValueError("VOC train and validation image IDs overlap")
    anns_by_image = defaultdict(list)
    for ann in train["annotations"]:
        anns_by_image[ann["image_id"]].append(ann)
    by_class = defaultdict(set)
    for image_id, anns in anns_by_image.items():
        if any(ann["difficult"] for ann in anns):
            continue
        for ann in anns:
            by_class[ann["category_id"]].add(image_id)
    support_sets = {}
    for seed in args.seeds:
        rng = random.Random(seed)
        selected = set()
        for category in train["categories"]:
            pool = sorted(by_class[category["id"]])
            if len(pool) < args.support_images:
                raise ValueError(f"Not enough eligible support images for {category['name']}")
            selected.update(rng.sample(pool, args.support_images))
        support_sets[str(seed)] = sorted(selected)
    eval_ids = select_images(validation, args.eval_images, args.min_eval_images_per_class, args.eval_seed)
    if len(eval_ids) != args.eval_images:
        raise ValueError("Not enough eligible validation images")
    eval_set = set(eval_ids)
    evaluation = {**validation, "images": [im for im in validation["images"] if im["id"] in eval_set],
                  "annotations": [ann for ann in validation["annotations"] if ann["image_id"] in eval_set]}
    if any(ann["difficult"] for ann in evaluation["annotations"]):
        raise RuntimeError("Evaluation selection retained difficult objects")
    train_path = args.output_dir / "train.json"
    eval_path = args.output_dir / f"val{args.eval_images}.json"
    manifest_path = args.output_dir / f"support_{args.support_images}.json"
    write_json(train_path, train)
    write_json(eval_path, evaluation)
    write_json(manifest_path, support_sets)
    image_root = args.voc_root / "JPEGImages"
    names = [category["name"] for category in train["categories"]]
    query_template = "a photo of a {name}"
    queries = [query_template.format(name=name) for name in names]
    identity = dict(model="owlv2-base", image_size=960, image_root=str(image_root.resolve()), queries=queries)
    namespace = hashlib.sha256(json.dumps(identity, sort_keys=True).encode()).hexdigest()[:16]
    cache = args.output_dir / "base_default_float32_v1" / namespace
    cache.mkdir(parents=True, exist_ok=True)
    support_ids = sorted({i for ids in support_sets.values() for i in ids})
    needed = sorted(set(support_ids) | eval_set)
    images = {im["id"]: im for im in [*train["images"], *validation["images"]]}
    missing = [i for i in needed if not (cache / f"{i}.pt").exists()]
    print(f"VOC2012: {len(names)} classes, support { {s: len(ids) for s, ids in support_sets.items()} }, "
          f"{len(eval_ids)} eval images, {len(missing)} uncached", flush=True)
    device = torch.device(args.device)
    model = OwlV2("base").eval().to(device)
    extractor = Flame(model, queries, svm_backend="torch", batch_size=args.batch_size, box_refinement=False)
    start = time.perf_counter()
    for offset in tqdm(range(0, len(missing), args.batch_size), desc="cache VOC proposals"):
        ids = missing[offset:offset + args.batch_size]
        batch = []
        for image_id in ids:
            with Image.open(image_root / images[image_id]["file_name"]) as image:
                batch.append(image.convert("RGB"))
        for image_id, proposals in zip(ids, extractor.proposals(batch)):
            if len(proposals[0]) != model.sqrt_num_patches ** 2:
                raise RuntimeError("Expected a full square grid of proposals")
            path = cache / f"{image_id}.pt"
            temporary = path.with_suffix(".tmp")
            torch.save(tuple(t.float().cpu().clone() for t in proposals), temporary)
            temporary.replace(path)
    area_counts = Counter("small" if a["area"] < 32**2 else "medium" if a["area"] < 96**2 else "large"
                          for a in evaluation["annotations"])
    protocol = dict(model="owlv2-base", dataset="voc2012", classes=names, query_template=query_template,
                    annotations=str(train_path), eval_annotations=str(eval_path),
                    support_image_root=str(image_root), eval_image_root=str(image_root),
                    support_image_ids=support_sets, eval_image_ids=eval_ids,
                    support_manifest=str(manifest_path),
                    support_images_per_class=args.support_images,
                    support_eval_image_paths_disjoint=True, support_split="train", eval_split="val",
                    cache_directories=dict(support=str(cache), eval=str(cache)),
                    feature_cache_kind="class", feature_source="class", alpha=8.0, svm_c=1.0,
                    difficult_policy="exclude any image containing a difficult object",
                    eval_selection=dict(seed=args.eval_seed, images=args.eval_images,
                                        min_images_per_class=args.min_eval_images_per_class),
                    eval_area_counts=dict(area_counts), extraction_seconds=time.perf_counter() - start)
    write_json(args.output_dir / "protocol.json", protocol)
    print(f"Wrote {args.output_dir / 'protocol.json'}; evaluation objects by area: {dict(area_counts)}", flush=True)


if __name__ == "__main__":
    main()
