"""FLAME on clothing datasets, and how it transfers to an ergani closet.

Two vocabularies, one proposal pass per eval set and view:

- ``--vocab native``: in-domain FLAME benchmark. Support (``--support-images``
  train images per class, ``--seeds`` draws) and eval come from the same dataset
  and use its own classes (LV-MHP: clothing and accessories only, left/right shoe
  merged).
- ``--vocab ergani``: ergani's detection prompts (its ``category`` table).
  Support comes from any ``--sources`` (public datasets with their classes mapped
  onto ergani's, ambiguous ones such as DeepFashion2's "long sleeve top" as
  FLAME ignore regions) or from the closet itself, cross-validated over photo
  folds so no photo supports its own score. Eval on the closet, and on
  Fashionpedia val (mapped) as the in-domain reference for the same vocabulary.

Closet ground truth = confirmed sightings (grouped by image, item category over
sighting category); skipped sightings and ergani's undetected "top" are COCO
ignore regions. SAM 3 proposed every sighting, so garments it missed are
unlabelled and count as false positives for any detector: compare scorers with
each other, not with SAM. Closet metrics: fine (ergani categories), kind (top /
layer / outer / bottom / shoes / accessory / extra) and class-agnostic, each
with a paired image-group jackknife SE against zero-shot.

Scoring follows ``dior_flame_tta.py``: sigmoid(zs logit + alpha * SVM margin) *
sigmoid(objectness), per-patch argmax, NMS 0.5, top 100; hflip support views and
hflip TTA fused by WBF. TensorRT tower, full square grid (FLAME has no padding
drop path).

    CUDA_VISIBLE_DEVICES=1 .venv/bin/python -u tools/fashion_flame.py --vocab ergani \
        --sources none fashionpedia deepfashion2 lvmhp closet fashionpedia+closet \
        --eval closet fashionpedia --model-size base --save-metrics logs/fashion_flame/ergani_base.json
"""

from __future__ import annotations

import argparse
import json
import math
import random
import sqlite3
import sys
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torchvision.ops import batched_nms

REPO_ROOT = Path(__file__).resolve().parents[1]
for path in (REPO_ROOT, REPO_ROOT / "tools"):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

from OWLv2torch.torch_version.flame import Flame, select_detections  # noqa: E402
from dior_flame_tta import VIEW_SETS, build_model, fuse_rows, map_boxes, svm_margins, view_image  # noqa: E402
from ovd_eval import FASHIONPEDIA_DATASET_ID, PHOTO_QUERY_TEMPLATE, class_name_to_query  # noqa: E402

FASHION = Path("/mnt/datasets/fashion")
IGNORE = "__ignore__"

# ---- vocabularies ----

DF2_NAMES = ["short sleeve top", "long sleeve top", "short sleeve outwear", "long sleeve outwear", "vest", "sling",
             "shorts", "trousers", "skirt", "short sleeve dress", "long sleeve dress", "vest dress", "sling dress"]
LVMHP_NATIVE = ["hat", "sunglasses", "upper clothes", "skirt", "pants", "dress", "belt", "shoe", "bag", "scarf"]
LVMHP_ALIAS = {"left shoe": "shoe", "right shoe": "shoe"}

# Native class -> ergani category, IGNORE (ambiguous: no negative for any query), or absent (background).
TO_ERGANI = {
    "fashionpedia": {"shirt, blouse": "shirt", "top, t-shirt, sweatshirt": "t-shirt", "sweater": "sweater",
                     "cardigan": "sweater", "jacket": "jacket", "vest": "vest", "pants": "trousers",
                     "shorts": "shorts", "coat": "coat", "shoe": "shoes", "bag, wallet": "bag", "hat": "hat",
                     "scarf": "scarf"},
    "deepfashion2": {"short sleeve top": "t-shirt", "long sleeve top": IGNORE, "short sleeve outwear": "jacket",
                     "long sleeve outwear": "jacket", "vest": IGNORE, "sling": IGNORE, "shorts": "shorts",
                     "trousers": "trousers"},
    "lvmhp": {"hat": "hat", "upper clothes": IGNORE, "pants": "trousers", "shoe": "shoes", "bag": "bag",
              "scarf": "scarf"},
}
# Fashionpedia cannot tell these ergani categories apart from the one they fold into,
# so on Fashionpedia val a prediction of the left one counts as the right one.
FP_EVAL_ALIAS = {"jeans": "trousers", "blazer": "jacket", "hoodie": "t-shirt"}


def ergani_vocab(db: str):
    con = sqlite3.connect(f"file:{db}?mode=ro", uri=True)
    rows = con.execute("select name, kind, prompt, detect from category order by position").fetchall()
    names = [r[0] for r in rows if r[3]]
    prompts = {r[0]: r[2] for r in rows}
    kinds = {r[0]: r[1] for r in rows}
    return names, prompts, kinds


# ---- datasets: records of {id, src, boxes (xyxy, float), cats (native names)} ----

_HF: dict = {}


def hf_split(split: str):
    if split not in _HF:
        from datasets import load_dataset

        _HF[split] = load_dataset(FASHIONPEDIA_DATASET_ID, split=split)
    return _HF[split]


def load_fashionpedia(split: str):
    ds = hf_split(split)
    names = ds.features["objects"]["category"].feature.names
    out = []
    for i, obj in enumerate(ds.remove_columns("image")["objects"]):
        out.append({"id": i, "src": ("hf", split, i), "boxes": np.array(obj["bbox"], dtype=np.float32).reshape(-1, 4),
                    "cats": [names[c] for c in obj["category"]]})
    return out


def load_deepfashion2(split: str, n: int | None, seed: int = 0):
    root = FASHION / "deepfashion2" / split
    files = sorted((root / "annos").iterdir())
    if n is not None and n < len(files):
        files = sorted(random.Random(seed).sample(files, n))
    out = []
    for i, f in enumerate(files):
        d = json.loads(f.read_text())
        items = [v for k, v in d.items() if k.startswith("item")]
        out.append({"id": i, "src": ("file", str(root / "image" / (f.stem + ".jpg"))),
                    "boxes": np.array([it["bounding_box"] for it in items], dtype=np.float32).reshape(-1, 4),
                    "cats": [it["category_name"] for it in items]})
    return out


def load_lvmhp(split: str):
    root = FASHION / "lv_mhp_coco" / split
    d = json.loads((root / "annotations.json").read_text())
    names = {c["id"]: c["name"] for c in d["categories"]}
    by_image = defaultdict(list)
    for a in d["annotations"]:
        by_image[a["image_id"]].append(a)
    out = []
    for i, im in enumerate(sorted(d["images"], key=lambda x: x["id"])):
        anns = by_image[im["id"]]
        boxes = np.array([a["bbox"] for a in anns], dtype=np.float32).reshape(-1, 4)
        boxes[:, 2:] += boxes[:, :2]
        cats = [LVMHP_ALIAS.get(names[a["category_id"]], names[a["category_id"]]) for a in anns]
        out.append({"id": i, "src": ("file", str(root / "images" / im["file_name"])), "boxes": boxes, "cats": cats})
    return out


def load_closet(db: str, images: Path, long_side: int):
    """One record per stored image; boxes in the downscaled image's pixels."""
    con = sqlite3.connect(f"file:{db}?mode=ro", uri=True)
    rows = con.execute(
        "select p.path, p.width, p.height, p.kind, s.bbox, coalesce(i.category, s.category), s.review, s.item_id "
        "from sighting s join photo p on p.id = s.photo_id left join item i on i.id = s.item_id "
        "where s.review in ('confirmed', 'skipped') and s.bbox is not null order by p.path, s.id").fetchall()
    by_path = {}
    for path, w, h, kind, bbox, cat, review, item in rows:
        rec = by_path.setdefault(path, {"size": (w, h), "kind": kind, "confirmed": {}, "skipped": []})
        x, y, bw, bh = json.loads(bbox)
        box = (round(x), round(y), round(x + bw), round(y + bh))
        if review == "confirmed":
            rec["confirmed"][box] = (cat, item)  # duplicate uploads of one image repeat the same box
        else:
            rec["skipped"].append(box)
    out = []
    for i, (path, rec) in enumerate(sorted(by_path.items())):
        if not rec["confirmed"]:
            continue
        with Image.open(images / path) as im:
            im = im.convert("RGB")
            scale = long_side / max(im.size) if max(im.size) > long_side else 1.0
            # Boxes are stored in photo.width/height pixels; the stored image may differ.
            sx, sy = im.width / rec["size"][0] * scale, im.height / rec["size"][1] * scale
            if scale < 1:
                im = im.resize((round(im.width * scale), round(im.height * scale)), Image.BICUBIC)
        conf = list(rec["confirmed"].items())
        skipped = [b for b in rec["skipped"] if b not in rec["confirmed"]]
        to_px = lambda bs: (np.array(bs, dtype=np.float32).reshape(-1, 4) * np.array([sx, sy, sx, sy], dtype=np.float32))
        out.append({"id": len(out), "src": ("pil", im), "kind": rec["kind"], "path": path,
                    "boxes": to_px([b for b, _ in conf]), "cats": [c for _, (c, _) in conf], "items": [it for _, (_, it) in conf],
                    "skip_boxes": to_px(skipped)})
    return out


def load_image(src) -> Image.Image:
    if src[0] == "pil":
        return src[1]
    if src[0] == "hf":
        return hf_split(src[1])[src[2]]["image"].convert("RGB")
    with Image.open(src[1]) as im:
        return im.convert("RGB")


def labelled(rec, mapping, vocab):
    """(boxes, labels, ignore boxes) of a record in ``vocab`` through ``mapping`` (None = identity)."""
    index = {n: k for k, n in enumerate(vocab)}
    keep, labels, ignore = [], [], []
    for j, c in enumerate(rec["cats"]):
        target = c if mapping is None else mapping.get(c)
        if target == IGNORE or (target is not None and target not in index and mapping is None):
            ignore.append(j)
        elif target in index:
            keep.append(j)
            labels.append(index[target])
    ign = rec["boxes"][ignore]
    if "skip_boxes" in rec:
        ign = np.concatenate([ign, rec["skip_boxes"]])
    return (torch.from_numpy(rec["boxes"][keep]), torch.tensor(labels, dtype=torch.long), torch.from_numpy(ign))


def draw_support(records, mapping, vocab, n: int | None, seed: int):
    """``n`` images per (mapped) class, pooled; ``None`` = every record."""
    if n is None:
        return list(records)
    rng = random.Random(seed)
    by_class = defaultdict(list)
    for r in records:
        _, labels, _ = labelled(r, mapping, vocab)
        for c in set(labels.tolist()):
            by_class[c].append(r["id"])
    chosen = set()
    for c in sorted(by_class):
        chosen |= set(rng.sample(by_class[c], min(n, len(by_class[c]))))
    by_id = {r["id"]: r for r in records}
    return [by_id[i] for i in sorted(chosen)]


# ---- evaluation ----

def coco_ap(images, gts, dets, cat_ids):
    """AP, AP50 and per-class AP (COCO, all areas, 100 dets); gts = (image, cat, xyxy, ignore)."""
    from faster_coco_eval import COCO, COCOeval_faster

    gt = {"images": [{"id": int(i), "width": 1, "height": 1} for i in images],
          "categories": [{"id": int(c), "name": str(c)} for c in cat_ids], "annotations": []}
    for k, (im, c, b, ign) in enumerate(gts):
        w, h = float(b[2] - b[0]), float(b[3] - b[1])
        gt["annotations"].append({"id": k + 1, "image_id": int(im), "category_id": int(c), "bbox": [float(b[0]), float(b[1]), w, h],
                                  "area": w * h, "iscrowd": int(ign), "ignore": int(ign)})
    if not any(not a["iscrowd"] for a in gt["annotations"]):
        return {"map": float("nan"), "map50": float("nan"), "per_class": {}}
    coco = COCO(gt)
    keep = set(int(i) for i in images)
    records = [{"image_id": int(r[0]), "category_id": int(r[1]), "bbox": [float(r[2]), float(r[3]), float(r[4] - r[2]), float(r[5] - r[3])],
                "score": float(r[6])} for r in dets if int(r[0]) in keep]
    if not records:
        return {"map": 0.0, "map50": 0.0, "per_class": {}}
    ev = COCOeval_faster(coco, coco.loadRes(records), iouType="bbox")
    ev.params.imgIds = sorted(keep)
    ev.evaluate()
    ev.accumulate()
    p = ev.eval["precision"][:, :, :, 0, -1]  # [T, R, K]
    per = {}
    for k, c in enumerate(ev.params.catIds):
        v = p[:, :, k]
        per[int(c)] = float(v[v > -1].mean()) if (v > -1).any() else float("nan")
    valid = [v for v in per.values() if not math.isnan(v)]
    ap50 = [p[0, :, k][p[0, :, k] > -1].mean() for k in range(p.shape[2]) if (p[0, :, k] > -1).any()]
    return {"map": float(np.mean(valid)) if valid else float("nan"),
            "map50": float(np.mean(ap50)) if ap50 else float("nan"), "per_class": per}


def relabel(dets: np.ndarray, label_map: np.ndarray, nms: bool) -> np.ndarray:
    """Map detection labels; with ``nms`` rerun per-class NMS 0.5 so merged classes don't double count."""
    out = dets.copy()
    out[:, 1] = label_map[dets[:, 1].astype(np.int64)]
    out = out[out[:, 1] >= 0]
    if not nms or not len(out):
        return out
    t = torch.from_numpy(out)
    groups = t[:, 0] * 1000 + t[:, 1]
    keep = batched_nms(t[:, 2:6].float(), t[:, 6].float(), groups.long(), 0.5)
    return out[keep.numpy()]


def jackknife(images, groups, fn):
    """Leave-one-group-out estimates of ``fn(image subset)`` and the jackknife SE."""
    imgs = np.array(sorted(images))
    parts = np.array_split(imgs, groups)  # contiguous ids: closet ids follow path order, datasets file order
    vals = np.array([fn(np.setdiff1d(imgs, p)) for p in parts])
    g = len(parts)
    return float(np.sqrt((g - 1) / g * ((vals - vals.mean(0)) ** 2).sum(0)))


# ---- main ----

def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--vocab", required=True, choices=["native", "ergani"])
    p.add_argument("--sources", nargs="+", default=["none"],
                   help="Support sources: none, fashionpedia, deepfashion2, lvmhp, closet, fashionpedia+closet "
                        "(native vocab: none and the eval dataset).")
    p.add_argument("--eval", nargs="+", default=["closet"], choices=["closet", "fashionpedia", "deepfashion2", "lvmhp"])
    p.add_argument("--model-size", default="base", choices=["base", "large"])
    p.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    p.add_argument("--support-images", type=int, default=10, help="Dataset support images per class.")
    p.add_argument("--closet-support", nargs="+", default=["3", "all"],
                   help="Closet support per class from the other folds: integers and/or 'all'.")
    p.add_argument("--folds", type=int, default=5)
    p.add_argument("--support-views", default="hflip", choices=["none", "hflip"])
    p.add_argument("--alphas", type=float, nargs="+", default=[2.0, 4.0, 8.0])
    p.add_argument("--tta", default="hflip", choices=["identity", "hflip"])
    p.add_argument("--df2-eval-images", type=int, default=1500)
    p.add_argument("--df2-train-pool", type=int, default=30000, help="Random DF2 train images the support is drawn from.")
    p.add_argument("--db", default="/mnt/datasets/ergani-backup/db/ergani-20261120-111425.db")
    p.add_argument("--images", default="/mnt/datasets/ergani-backup/images")
    p.add_argument("--closet-long-side", type=int, default=1600)
    p.add_argument("--jackknife-groups", type=int, default=15)
    p.add_argument("--batch-size", type=int, default=8)
    p.add_argument("--device", default="cuda")
    p.add_argument("--save-metrics", default=None)
    args = p.parse_args()
    args.tensorrt, args.checkpoint = True, None

    model = build_model(args)
    print(f"OWLv2 {args.model_size} TensorRT on {torch.cuda.get_device_name(torch.device(args.device))}")

    # Vocabulary, queries, per-source mapping.
    _, prompts, kinds = ergani_vocab(args.db)
    if args.vocab == "ergani":
        vocab, _, _ = ergani_vocab(args.db)
        queries = [class_name_to_query(prompts[n], PHOTO_QUERY_TEMPLATE) for n in vocab]
    else:
        assert len(args.eval) == 1 and args.eval[0] != "closet", "native vocab: one public eval dataset"
        name = args.eval[0]
        vocab = {"fashionpedia": hf_split("val").features["objects"]["category"].feature.names,
                 "deepfashion2": DF2_NAMES, "lvmhp": LVMHP_NATIVE}[name]
        queries = [class_name_to_query(n, PHOTO_QUERY_TEMPLATE) for n in vocab]
    print(f"{len(vocab)} queries: {queries}")

    def mapping(source):
        """None = identity, with unknown classes (the closet's "top") as ignore regions."""
        if source == "closet":
            return None
        if args.vocab == "native":
            return {n: n for n in vocab} if source == "lvmhp" else None  # LV-MHP body parts: background
        return TO_ERGANI[source]

    # Lazy dataset loads.
    cache: dict = {}

    def train_records(source):
        if source not in cache:
            t = time.perf_counter()
            cache[source] = {"fashionpedia": lambda: load_fashionpedia("train"),
                             "deepfashion2": lambda: load_deepfashion2("train", args.df2_train_pool),
                             "lvmhp": lambda: load_lvmhp("train")}[source]()
            print(f"loaded {source} train: {len(cache[source])} records in {time.perf_counter() - t:.0f}s")
        return cache[source]

    closet = None
    if "closet" in args.eval or any("closet" in s for s in args.sources):
        closet = load_closet(args.db, Path(args.images), args.closet_long_side)
        n_gt = sum(len(r["cats"]) for r in closet)
        print(f"closet: {len(closet)} images, {n_gt} confirmed sightings, "
              f"{sum(len(r['skip_boxes']) for r in closet)} skipped (ignore), kinds "
              f"{dict(sorted(defaultdict(int, {k: sum(r['kind'] == k for r in closet) for k in {r['kind'] for r in closet}}).items()))}")
        fold_of = {}
        order = list(range(len(closet)))
        random.Random(0).shuffle(order)
        for k, i in enumerate(order):
            fold_of[i] = k % args.folds
        # A sighting is "seen" when its item is also photographed in another fold, i.e. can be in its support.
        item_folds = defaultdict(set)
        for r in closet:
            for it in r["items"]:
                item_folds[it].add(fold_of[r["id"]])
        for r in closet:
            r["seen"] = [it is not None and bool(item_folds[it] - {fold_of[r["id"]]}) for it in r["items"]]
        n_seen = sum(sum(r["seen"]) for r in closet)
        print(f"closet: {n_seen} of {n_gt} sightings show an item photographed in another fold; 'novel' ignores them")

    ref = Flame(model, queries, batch_size=args.batch_size, box_refinement=False)
    sv_views = VIEW_SETS["identity" if args.support_views == "none" else args.support_views]

    closet_props = {}  # (image id, view) -> (embeds, logits, objectness, boxes) on CPU, fp16 embeds

    def closet_proposals(rec, view):
        key = (rec["id"], view)
        if key not in closet_props:
            e, _, lg, ob, bx = next(ref.proposal_features([view_image(view, load_image(rec["src"]))]))
            closet_props[key] = (e.half().cpu(), lg.cpu(), ob.cpu(), bx.cpu())
        return closet_props[key]

    def add_support(flame, rec, mp, from_closet):
        boxes, labels, ignore = labelled(rec, mp, vocab)
        image = None if from_closet else load_image(rec["src"])
        for view in sv_views:
            if from_closet:
                e, lg, ob, bx = closet_proposals(rec, view)
                props = (e.float().to(flame.device), lg.to(flame.device), ob.to(flame.device), bx.to(flame.device))
                w, h = rec["src"][1].size
            else:
                e, vis, lg, ob, bx = next(ref.proposal_features([view_image(view, image)]))
                props = (e, lg, ob, bx)
                w, h = image.size
            vb = map_boxes(view, boxes.to(props[3].device), w, h, inverse=False)
            vi = map_boxes(view, ignore.to(props[3].device), w, h, inverse=False) if len(ignore) else None
            flame._add_proposals(props, vb, labels.to(props[3].device), ignore_boxes=vi)

    def new_flame():
        return Flame(model, queries, batch_size=args.batch_size, box_refinement=False)

    def finish(flame, label):
        t = time.perf_counter()
        flame.fit()
        flame.examples = [[] for _ in flame.queries]
        n_sv = sum(len(s["vectors"]) for s in flame.svms if s is not None)
        print(f"  {label}: {sum(s is not None for s in flame.svms)}/{len(vocab)} SVMs, {n_sv} SVs, fit {time.perf_counter() - t:.0f}s")
        return flame

    # Scorers: name -> {fold or None: Flame}; fold None = every eval image.
    scorers: dict[str, dict] = {}
    for source in args.sources:
        if source == "none":
            continue
        parts = source.split("+")
        for seed in args.seeds:
            data_part = [s for s in parts if s != "closet"]
            base_examples = None
            if data_part:
                (ds,) = data_part
                t = time.perf_counter()
                f = new_flame()
                support = draw_support(train_records(ds), mapping(ds), vocab, args.support_images, seed)
                for rec in support:
                    add_support(f, rec, mapping(ds), from_closet=False)
                print(f"{ds} seed {seed}: {len(support)} support images x {len(sv_views)} views in {time.perf_counter() - t:.0f}s")
                if "closet" not in parts:
                    scorers[f"{source}_s{seed}"] = {None: finish(f, f"{source} s{seed}")}
                    continue
                base_examples = f.examples
            for cs in args.closet_support:
                n = None if cs == "all" else int(cs)
                per_fold = {}
                for fold in range(args.folds):
                    f = new_flame()
                    if base_examples is not None:
                        f.examples = [list(e) for e in base_examples]
                    pool = [r for r in closet if fold_of[r["id"]] != fold]
                    for rec in draw_support(pool, None, vocab, n, seed * 100 + fold):
                        add_support(f, rec, None, from_closet=True)
                    per_fold[fold] = finish(f, f"{source} n{cs} s{seed} fold {fold}")
                scorers[f"{source}_n{cs}_s{seed}"] = per_fold

    # Eval sets.
    evals = {}
    for name in args.eval:
        if name == "closet":
            evals[name] = closet
        elif name == "fashionpedia":
            evals[name] = load_fashionpedia("val")
        elif name == "deepfashion2":
            evals[name] = load_deepfashion2("validation", args.df2_eval_images)
        else:
            evals[name] = load_lvmhp("val")

    eval_views = VIEW_SETS[args.tta]
    all_names = ["zero-shot"] + [f"{s}_a{a:g}" for s in scorers for a in args.alphas]
    results = {}
    for ename, records in evals.items():
        dets = {(s, v): [] for s in all_names for v in eval_views}
        t = time.perf_counter()
        is_closet = ename == "closet"
        with torch.inference_mode():
            for start in range(0, len(records), args.batch_size):
                batch = records[start:start + args.batch_size]
                images = [load_image(r["src"]) for r in batch]
                for v_idx, view in enumerate(eval_views):
                    if is_closet:
                        props = []
                        for r in batch:
                            e, lg, ob, bx = closet_proposals(r, view)
                            props.append((e.float().to(args.device), lg.to(args.device), ob.to(args.device), bx.to(args.device)))
                    else:
                        props = [(e, lg, ob, bx) for e, _, lg, ob, bx in ref.proposal_features([view_image(view, im) for im in images])]
                    for r, im, (embeds, logits, objectness, boxes) in zip(batch, images, props):
                        obj = torch.sigmoid(objectness)[:, None]
                        scored = {"zero-shot": torch.sigmoid(logits) * obj}
                        for sname, per_fold in scorers.items():
                            flame = per_fold.get(fold_of[r["id"]] if (is_closet and None not in per_fold) else None)
                            if flame is None:  # closet-supported scorer on a non-closet eval set
                                continue
                            margin = svm_margins(flame, embeds)
                            has = ~torch.isnan(margin[0])
                            for a in args.alphas:
                                sc = torch.sigmoid(logits) * obj
                                sc[:, has] = torch.sigmoid(logits[:, has] + a * margin[:, has]) * obj
                                scored[f"{sname}_a{a:g}"] = sc
                        for sname, sc in scored.items():
                            b_img = map_boxes(view, boxes, im.width, im.height, inverse=True)
                            b, s, lab = select_detections(b_img, sc, threshold=0.0)
                            rows = torch.cat([torch.full_like(s[:, None], float(r["id"])), lab[:, None].float(), b, s[:, None],
                                              torch.full_like(s[:, None], float(v_idx))], 1)
                            dets[(sname, view)].append(rows.double().cpu().numpy())
        print(f"eval {ename}: {len(records)} images x {len(eval_views)} views in {time.perf_counter() - t:.0f}s")

        present = [s for s in all_names if dets[(s, eval_views[0])]]
        fused = {}
        for s in present:
            for vs in ("identity", args.tta) if args.tta != "identity" else ("identity",):
                views = VIEW_SETS[vs]
                fused[(s, vs)] = fuse_rows(np.concatenate([np.concatenate(dets[(s, v)]) for v in views]), len(views))

        # Metric spaces: fine (vocab, maybe aliased), and on the closet kind and agnostic.
        index = {n: k for k, n in enumerate(vocab)}
        spaces = {}
        if args.vocab == "native":
            spaces["fine"] = (np.arange(len(vocab)), list(range(len(vocab))), None)
        else:
            alias = FP_EVAL_ALIAS if ename == "fashionpedia" else {}
            fine_map = np.array([index[alias.get(n, n)] for n in vocab])
            spaces["fine"] = (fine_map, sorted(set(fine_map.tolist())), alias)
            kind_names = sorted({kinds[n] for n in vocab})
            spaces["kind"] = (np.array([kind_names.index(kinds[n]) for n in vocab]), list(range(len(kind_names))), kind_names)
            spaces["agnostic"] = (np.zeros(len(vocab), dtype=np.int64), [0], None)

        gts = {sp: [] for sp in spaces}
        for r in records:
            seen = r.get("seen", [False] * len(r["cats"]))
            for b, c, sn in zip(r["boxes"], r["cats"], seen):
                if args.vocab == "native":
                    target = mapping(ename).get(c) if mapping(ename) else c
                    if target in index:
                        gts["fine"].append((r["id"], index[target], b, False, False))
                    continue
                target = c if is_closet else TO_ERGANI[ename].get(c)
                if target is None:  # unmapped class: background
                    continue
                fine_ok = target in index
                gts["fine"].append((r["id"], int(spaces["fine"][0][index[target]]) if fine_ok else 0, b, not fine_ok, sn))
                kind_names = spaces["kind"][2]
                kn = kinds.get(target) if target != IGNORE else None
                gts["kind"].append((r["id"], kind_names.index(kn) if kn in kind_names else 0, b, kn not in kind_names, sn))
                gts["agnostic"].append((r["id"], 0, b, target == IGNORE, sn))
            for b in r.get("skip_boxes", []):
                for sp in spaces:
                    gts[sp].append((r["id"], 0, b, True, False))
        # An ignore region must cover every class: replicate per category. "novel" also ignores seen items.
        gt_variants = {}
        for sp, (_, cat_ids, _) in spaces.items():
            for variant, use_seen in (("plain", False), ("novel", True)):
                out = []
                for im, c, b, ign, sn in gts[sp]:
                    out += [(im, cc, b, True) for cc in cat_ids] if (ign or (use_seen and sn)) else [(im, c, b, False)]
                gt_variants[(sp, variant)] = out

        def gt_of(sp, sub, ids):
            keep = set(int(i) for i in ids)
            return [g for g in gt_variants[(sp, "novel" if sub == "novel" else "plain")] if g[0] in keep]

        img_ids = [r["id"] for r in records]
        subsets = {"all": img_ids}
        if is_closet:
            for k in sorted({r["kind"] for r in records if sum(x["kind"] == r["kind"] for x in records) >= 10}):
                subsets[k] = [r["id"] for r in records if r["kind"] == k]
            subsets["novel"] = img_ids
        res = {}
        for (s, vs), rows in fused.items():
            for sp, (lm, cat_ids, _) in spaces.items():
                d = relabel(rows, lm, nms=sp != "fine" or ename == "fashionpedia")
                for sub, ids in subsets.items():
                    res[(s, vs, sp, sub)] = (d, coco_ap(ids, gt_of(sp, sub, ids), d, cat_ids))
        results[ename] = res

        # Summary: seed means and the jackknife SE of the paired difference to zero-shot.
        def variant(s):
            if s == "zero-shot":
                return s
            head, a = s.rsplit("_a", 1)
            return f"{head.rsplit('_s', 1)[0]}_a{a}"

        groups = defaultdict(list)
        for s in present:
            groups[variant(s)].append(s)
        print(f"\n=== {ename} ({len(records)} images), OWLv2 {args.model_size}, vocab {args.vocab}, mean over seeds ===")
        for sp in spaces:
            for sub, ids in subsets.items():
                print(f"-- {sp} / {sub} ({len(ids)} images): mAP  AP50  (delta vs zero-shot ± jackknife SE)")
                for vs in ("identity", args.tta) if args.tta != "identity" else ("identity",):
                    zs_rows = res[("zero-shot", vs, sp, sub)][0]
                    gt_sub = gt_of(sp, sub, ids)
                    for var, members in groups.items():
                        rs = [res[(m, vs, sp, sub)][1] for m in members]
                        m_ap = float(np.mean([r["map"] for r in rs]))
                        m_50 = float(np.mean([r["map50"] for r in rs]))
                        se = float("nan")
                        # Jackknife: everywhere on the closet; on the bigger public sets only fine at full TTA.
                        if var != "zero-shot" and args.jackknife_groups > 1 and (is_closet or (sp == "fine" and vs == args.tta)):
                            cat_ids = spaces[sp][1]

                            def delta(subset, members=members, vs=vs):
                                sub_gt = [g for g in gt_sub if g[0] in set(subset.tolist())]
                                zs = coco_ap(subset, sub_gt, zs_rows, cat_ids)["map"]
                                return np.mean([coco_ap(subset, sub_gt, res[(m, vs, sp, sub)][0], cat_ids)["map"] for m in members]) - zs

                            se = jackknife(ids, min(args.jackknife_groups, len(ids)), delta)
                        zs_ap = res[("zero-shot", vs, sp, sub)][1]["map"]
                        spread = max(r["map"] for r in rs) - min(r["map"] for r in rs)
                        print(f"   {vs:<8s} {var:<32s} {m_ap:.4f} {m_50:.4f}  {m_ap - zs_ap:+.4f} ± {se:.4f}  (seed spread {spread:.4f}, n={len(rs)})")
                        results.setdefault("summary", {})[f"{ename}|{sp}|{sub}|{vs}|{var}"] = {
                            "map": m_ap, "map50": m_50, "delta": m_ap - zs_ap, "se": se,
                            "per_seed": [r["map"] for r in rs],
                            "per_class": {str(k): float(np.mean([r["per_class"].get(k, float("nan")) for r in rs]))
                                          for k in (rs[0]["per_class"] if rs else {})}}
        print(f"   classes: {vocab if args.vocab == 'native' else {k: n for k, n in enumerate(vocab)}}")

    if args.save_metrics:
        out = Path(args.save_metrics)
        out.parent.mkdir(parents=True, exist_ok=True)
        clean = lambda v: None if isinstance(v, float) and math.isnan(v) else v
        summary = {k: {kk: (clean(vv) if not isinstance(vv, (list, dict)) else
                            ([clean(x) for x in vv] if isinstance(vv, list) else {a: clean(b) for a, b in vv.items()}))
                       for kk, vv in v.items()} for k, v in results.get("summary", {}).items()}
        out.write_text(json.dumps({"args": vars(args), "vocab": vocab, "queries": queries, "summary": summary}, indent=1) + "\n")
        print(f"Wrote {out}")


if __name__ == "__main__":
    main()
