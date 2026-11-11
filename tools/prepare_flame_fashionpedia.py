"""Freeze Fashionpedia support draws and a held-out val subset for the score grid.

Follows tools/test_dior_flame.py: per class, random.Random(seed).sample of 5 train
images containing the class (in annotation-file image order), pooled over classes,
seeds 0/1/2; query template "a photo of {name}". The held-out set is 500 val
images chosen with a fixed seed. Development images are built afterwards with
prepare_flame_scores_dev.py (disjoint from every support draw).
"""

import json
import random
from collections import defaultdict
from pathlib import Path

ROOT = Path("/mnt/datasets/fashion/fashionpedia_coco")
OUT = Path("data/flame_scores_fashionpedia")
train = json.loads((ROOT / "train/annotations.json").read_text())
val = json.loads((ROOT / "val/annotations.json").read_text())
names = [c["name"] for c in sorted(train["categories"], key=lambda c: c["id"])]
assert names == [c["name"] for c in sorted(val["categories"], key=lambda c: c["id"])] and len(set(names)) == 46
cats = defaultdict(set)
for a in train["annotations"]:
    cats[a["image_id"]].add(a["category_id"])
by_class = {c["id"]: [im["id"] for im in train["images"] if c["id"] in cats[im["id"]]] for c in train["categories"]}
support = {}
for seed in (0, 1, 2):
    rng = random.Random(seed)
    chosen = {c: rng.sample(by_class[c], min(5, len(by_class[c]))) for c in sorted(by_class)}
    support[str(seed)] = sorted({i for ids in chosen.values() for i in ids})
has = {a["image_id"] for a in val["annotations"]}
eligible = sorted(im["id"] for im in val["images"] if im["id"] in has)
held = sorted(random.Random(0).sample(eligible, 500))
subset = {**val, "images": [im for im in val["images"] if im["id"] in set(held)],
          "annotations": [a for a in val["annotations"] if a["image_id"] in set(held)]}
(OUT / "val500.json").write_text(json.dumps(subset) + "\n")
(OUT / "support_5.json").write_text(json.dumps(support) + "\n")
protocol = dict(model="owlv2-base", dataset="fashionpedia", classes=names, query_template="a photo of {name}",
                annotations=str(ROOT / "train/annotations.json"), eval_annotations=str(OUT / "val500.json"),
                support_image_root=str(ROOT / "train/images"), eval_image_root=str(ROOT / "val/images"),
                support_image_ids=support, eval_image_ids=held, support_images_per_class=5,
                support_manifest=str(OUT / "support_5.json"))
(OUT / "protocol_heldout.json").write_text(json.dumps(protocol, indent=1) + "\n")
print({k: len(v) for k, v in support.items()}, len(held), len(subset["annotations"]))
