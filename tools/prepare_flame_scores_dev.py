"""Build a 200-image development set from a COCO-style train split for the score grid.

Images are sampled with a fixed seed from train images that carry annotations of
the evaluated classes, exclude every support draw and every image with a
difficult/crowd annotation, and are written as a COCO subset plus a protocol JSON
whose evaluation split is that subset (support draws are taken from --base-protocol).
"""

import argparse
import json
import random
from collections import Counter, defaultdict
from pathlib import Path

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--base-protocol", type=Path, required=True)
parser.add_argument("--annotations", type=Path, help="train annotations (default: base protocol annotations)")
parser.add_argument("--exclude-image-ids", type=Path, nargs="*", default=[])
parser.add_argument("--count", type=int, default=200)
parser.add_argument("--seed", type=int, default=0)
parser.add_argument("--output-annotations", type=Path, required=True)
parser.add_argument("--output-protocol", type=Path, required=True)
args = parser.parse_args()
protocol = json.loads(args.base_protocol.read_text())
full = json.loads(Path(args.annotations or protocol["annotations"]).read_text())
support = {i for ids in protocol["support_image_ids"].values() for i in ids}
extra_excluded = set()
for path in args.exclude_image_ids:
    data = json.loads(path.read_text())
    if isinstance(data, list):
        extra_excluded.update(data)
    elif isinstance(data, dict):
        if "images" in data:
            extra_excluded.update(im["id"] for im in data["images"])
        if "eval_image_ids" in data:
            extra_excluded.update(data["eval_image_ids"])
        if "support_image_ids" in data:
            for ids in data["support_image_ids"].values():
                extra_excluded.update(ids)
excluded = support | extra_excluded
names = {c["id"]: c["name"] for c in full["categories"]}
by_image = defaultdict(list)
for a in full["annotations"]:
    by_image[a["image_id"]].append(a)
eligible = sorted(im["id"] for im in full["images"]
                  if im["id"] not in excluded and by_image[im["id"]]
                  and not any(a.get("difficult", 0) or a.get("iscrowd", 0) for a in by_image[im["id"]])
                  and any(names[a["category_id"]] in protocol["classes"] for a in by_image[im["id"]]))
chosen = set(random.Random(args.seed).sample(eligible, args.count))
images = [im for im in full["images"] if im["id"] in chosen]
subset = {**full, "images": images, "annotations": [a for a in full["annotations"] if a["image_id"] in chosen]}
args.output_annotations.parent.mkdir(parents=True, exist_ok=True)
args.output_annotations.write_text(json.dumps(subset) + "\n")
protocol = {**protocol, "eval_annotations": str(args.output_annotations),
            "eval_image_root": protocol["support_image_root"], "eval_image_ids": sorted(chosen),
            "dev_selection": dict(seed=args.seed, count=args.count, eligible=len(eligible),
                                  excluded_support_images=len(support),
                                  excluded_extra_images=len(extra_excluded))}
args.output_protocol.write_text(json.dumps(protocol, indent=1) + "\n")
counts = Counter(names[a["category_id"]] for a in subset["annotations"])
print(f"eligible {len(eligible)}; chosen {len(chosen)}; objects {len(subset['annotations'])}; "
      f"classes with images: {len(counts)}; min class objects {min(counts.values())}")
