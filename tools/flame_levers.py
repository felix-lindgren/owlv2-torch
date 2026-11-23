"""FLAME levers on one cached proposal set: DINO concat, foreground SVM, box heads, box voting, box quality.

Two phases over a ``DATASETS`` entry (built for ``mavrec``, 1024 px tiles):

``extract`` runs frozen OWLv2 (TensorRT) and DINOv2 (TensorRT) once:

- support: for each seed, ``--support-images`` train tiles per class (scenes outside
  ``--dev-scenes``), views identity + hflip. Kept per view: the C-configuration SVM
  rows (``sample_proposals``, 200 hard + 200 random negatives), foreground rows
  (IoU >= 0.7 to any box vs. IoU < 0.3 to every box, 200 hard + 200 random), and every
  proposal with IoU >= 0.1 to a box (for box heads and box quality).
- dev (train tiles of ``--dev-scenes``, every ``--dev-stride``-th frame) and test: per
  view, the ``--top-k`` proposals by objectness with class embeddings, pre-projection
  visual features, DINO mean-pooled ROI features, logits, objectness and boxes, in
  fp16 memmaps.

``eval`` fits every head from the support cache and scores every variant on the
cached proposals. Each variant is (classifier, foreground, box head, merge, quality):

- classifier: ``class`` or ``cat1_w{w}`` ([class | DINO], DINO block weight w);
- foreground: off, or a shared SVM margin added to the objectness logit, ``fg_{feats}_l{λ}``;
- box: ``none``, ``agn`` (FLAME's shared linear head on visual features, strength 0.5),
  ``agn_s1`` (strength 1), ``agn_dino`` (head on [visual | DINO]), ``agn_bias`` (agn +
  per-class mean residual, shrunk), ``percls`` (a head per class, agn fallback);
- merge: ``nms`` or ``vote{t}`` (each kept box becomes the class-score-weighted mean of
  the proposals with IoU >= t to it);
- quality: off, or ``q_{feats}_b{β}``: score x predicted IoU^β, from a ridge regressor
  fitted on support proposals near objects (target: IoU of the agn-refined box).

Scores are FLAME C: sigmoid(logit + α·margin) · sigmoid(objectness [+ λ·fg margin])^0.5.
Views are fused by WBF (``dior_flame_tta.fuse_rows``); mAP is per tile.

    .venv/bin/python tools/flame_levers.py extract --cache /mnt/datasets/uav/MAVREC/flame_tiles1024_scene025/levers
    .venv/bin/python tools/flame_levers.py eval --cache ... --split dev --output logs/mavrec_flame/levers_dev.json
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from multiprocessing import get_context
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from datasets import load_dataset
from torchvision.ops import batched_nms, box_iou
from tqdm import tqdm

REPO_ROOT = Path(__file__).resolve().parents[1]
for path in (REPO_ROOT, REPO_ROOT / "tools"):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

from benchmark_flame_dino import DinoRegions, fit_svm  # noqa: E402
from benchmark_flame_features import metrics  # noqa: E402
from dior_flame_tta import build_model, fuse_rows, map_boxes, view_image  # noqa: E402
from ovd_eval import class_name_to_query  # noqa: E402
from test_dior_flame import DATASETS, coco_gt, gt_boxes  # noqa: E402

from OWLv2torch.torch_version.flame import Flame  # noqa: E402
from OWLv2torch.torch_version.flame_boxes import BoxRefiner  # noqa: E402
from OWLv2torch.torch_version.flame_sampling import sample_proposals  # noqa: E402
from OWLv2torch.torch_version.flame_svm import RBFScorer  # noqa: E402

VIEWS = ("identity", "hflip")
DIMS = {"cls": 512, "vis": 768, "dino": 1024}
TOP_DET = 100


# ---------------------------------------------------------------- extract

def load_splits(args):
    dataset_id, _, box_format, template = DATASETS[args.dataset]
    train = load_dataset(dataset_id, split="train")
    test = load_dataset(dataset_id, split="test")
    scenes = np.asarray(train["scene"])
    dev_scenes = set(args.dev_scenes)
    pool_idx = [i for i, s in enumerate(scenes) if s not in dev_scenes]
    frames = np.asarray(train["frame_id"])
    dev_frames = sorted({int(f) for f, s in zip(frames, scenes) if s in dev_scenes})
    keep_frames = set(dev_frames[::args.dev_stride])
    dev_idx = [i for i, (f, s) in enumerate(zip(frames, scenes)) if s in dev_scenes and int(f) in keep_frames]
    if args.limit:
        dev_idx = dev_idx[:args.limit]
        test = test.select(range(min(args.limit, len(test))))
    names = test.features["objects"]["category"].feature.names
    queries = [class_name_to_query(n, template) for n in names]
    return train.select(pool_idx), train.select(dev_idx), test, names, queries, box_format


def support_indices(pool, classes, n, seed):
    rng = np.random.default_rng(seed)
    by_class = {c: [] for c in range(classes)}
    for i, cats in enumerate(pool["objects"]):
        for c in set(cats["category"]):
            by_class[c].append(i)
    chosen = set()
    for c in range(classes):
        if by_class[c]:
            chosen.update(rng.choice(by_class[c], min(n, len(by_class[c])), replace=False).tolist())
    return sorted(chosen)


def dino_d1(dino, image, boxes):
    pooled = dino(image, boxes).float()
    return F.normalize(pooled.view(len(pooled), -1, 4).mean(-1), dim=-1)


@torch.inference_mode()
def extract_support(ref, dino, pool, box_format, classes, args, seed):
    gen = torch.Generator().manual_seed(seed)
    idx = support_indices(pool, classes, args.support_images, seed)
    cls_rows = [[] for _ in range(classes)]  # (cls, dino, y)
    fg_rows = []
    box_views = []
    for i in tqdm(idx, desc=f"support seed {seed}"):
        sample = pool[i]
        image = sample["image"].convert("RGB")
        boxes, cats = gt_boxes(sample, box_format)
        for view in VIEWS:
            v_img = view_image(view, image)
            v_boxes = map_boxes(view, boxes, image.width, image.height, inverse=False)
            embeds, visual, logits, obj, props = next(ref.proposal_features([v_img]))
            d1 = dino_d1(dino, v_img, props)
            states = sample_proposals((embeds, logits, obj, props), v_boxes, cats, classes, gen,
                                      hard_negatives=200, random_negatives=200)
            for c, st in enumerate(states):
                pos, neg = st["positive"], torch.cat((st["hard"], st["easy"]))
                rows = torch.cat((pos, neg))
                if len(rows):
                    y = torch.cat((torch.ones(len(pos)), torch.zeros(len(neg)))).to(torch.int8)
                    cls_rows[c].append((embeds[rows].half().cpu(), d1[rows].half().cpu(), y))
            gt = v_boxes.to(props.device)
            overlap = box_iou(props, gt).max(1).values if len(gt) else props.new_zeros(len(props))
            pos = (overlap >= 0.7).nonzero()[:, 0]
            pool_neg = (overlap < 0.3).nonzero()[:, 0]
            zs = (torch.sigmoid(logits).max(1).values * torch.sigmoid(obj))[pool_neg]
            hard = pool_neg[zs.argsort(descending=True)[:200]]
            rest = pool_neg[~torch.isin(pool_neg, hard)]
            easy = rest[torch.randperm(len(rest), generator=gen)[:200].to(rest.device)]
            rows = torch.cat((pos, hard, easy))
            y = torch.cat((torch.ones(len(pos)), torch.zeros(len(hard) + len(easy)))).to(torch.int8)
            fg_rows.append((embeds[rows].half().cpu(), d1[rows].half().cpu(), y))
            near = (overlap >= 0.1).nonzero()[:, 0]
            box_views.append(dict(vis=visual[near].half().cpu(), dino=d1[near].half().cpu(),
                                  props=props[near].cpu(), gt=v_boxes.cpu(), labels=cats.cpu()))
    return dict(image_ids=[int(pool[i]["image_id"]) for i in idx], cls_rows=cls_rows, fg_rows=fg_rows,
                box_views=box_views)


@torch.inference_mode()
def extract_eval(ref, dino, ds, out_dir: Path, k: int, batch: int):
    out_dir.mkdir(parents=True, exist_ok=True)
    n = len(ds) * len(VIEWS)
    arrays = {
        "cls": np.lib.format.open_memmap(out_dir / "cls.npy", "w+", np.float16, (n, k, DIMS["cls"])),
        "vis": np.lib.format.open_memmap(out_dir / "vis.npy", "w+", np.float16, (n, k, DIMS["vis"])),
        "dino": np.lib.format.open_memmap(out_dir / "dino.npy", "w+", np.float16, (n, k, DIMS["dino"])),
        "logits": np.lib.format.open_memmap(out_dir / "logits.npy", "w+", np.float32, (n, k, len(ref.queries))),
        "obj": np.lib.format.open_memmap(out_dir / "obj.npy", "w+", np.float32, (n, k)),
        "boxes": np.lib.format.open_memmap(out_dir / "boxes.npy", "w+", np.float32, (n, k, 4)),
    }
    meta = np.zeros((n, 4), dtype=np.int64)  # image_id, view, width, height
    for start in tqdm(range(0, len(ds), batch), desc=f"extract {out_dir.name}"):
        samples = [ds[i] for i in range(start, min(start + batch, len(ds)))]
        images = [s["image"].convert("RGB") for s in samples]
        for v, view in enumerate(VIEWS):
            v_imgs = [view_image(view, im) for im in images]
            for j, (s, im, (embeds, visual, logits, obj, props)) in enumerate(
                    zip(samples, v_imgs, ref.proposal_features(v_imgs))):
                keep = obj.topk(min(k, len(obj))).indices.sort().values
                row = (start + j) * len(VIEWS) + v
                arrays["cls"][row] = embeds[keep].half().cpu().numpy()
                arrays["vis"][row] = visual[keep].half().cpu().numpy()
                arrays["dino"][row] = dino_d1(dino, im, props[keep]).half().cpu().numpy()
                arrays["logits"][row] = logits[keep].cpu().numpy()
                arrays["obj"][row] = obj[keep].cpu().numpy()
                arrays["boxes"][row] = props[keep].cpu().numpy()
                meta[row] = (int(s["image_id"]), v, images[j].width, images[j].height)
    for a in arrays.values():
        a.flush()
    np.save(out_dir / "meta.npy", meta)


def run_extract(args):
    pool, dev, test, names, queries, box_format = load_splits(args)
    print(f"support pool {len(pool)} tiles, dev {len(dev)} tiles (scenes {args.dev_scenes}), test {len(test)} tiles")
    model = build_model(argparse.Namespace(tensorrt=True, model_size=args.model_size, device=args.device,
                                           checkpoint=None, batch_size=args.batch_size))
    ref = Flame(model, queries, batch_size=args.batch_size)
    dino = DinoRegions(args.dino_model, args.dino_long_side, args.device, "trt", "trt_engines", roi_backend="triton")
    cache = Path(args.cache)
    cache.mkdir(parents=True, exist_ok=True)
    for seed in args.seeds:
        path = cache / f"support_s{seed}.pt"
        if not path.exists():
            torch.save(extract_support(ref, dino, pool, box_format, len(names), args, seed), path)
    for name, ds in (("dev", dev), ("test", test)):
        if not (cache / name / "meta.npy").exists():
            extract_eval(ref, dino, ds, cache / name, args.top_k, args.batch_size)
    (cache / "config.json").write_text(json.dumps(vars(args), indent=1) + "\n")


# ---------------------------------------------------------------- eval: heads

def cat_feats(cls, dino, w):
    """Rows for a classifier variant; the weight is applied inside fit_svm's standardization."""
    return [(cls.float(), 1.0)] if w is None else [(cls.float(), 1 - w), (dino.float(), w)]


def box_feats(vis, dino, kind):
    vis = F.normalize(vis.float(), dim=-1)
    return vis if kind == "vis" else torch.cat((vis, F.normalize(dino.float(), dim=-1)), 1)


def offsets(boxes, target):
    size = boxes[:, 2:] - boxes[:, :2]
    center = (boxes[:, 2:] + boxes[:, :2]) / 2
    t_size = target[:, 2:] - target[:, :2]
    t_center = (target[:, 2:] + target[:, :2]) / 2
    return torch.cat(((t_center - center) / size, (t_size / size).log()), 1)


def apply_offsets(boxes, off):
    size = boxes[:, 2:] - boxes[:, :2]
    center = (boxes[:, 2:] + boxes[:, :2]) / 2 + off[:, :2] * size
    size = size * off[:, 2:].exp()
    return torch.cat((center - size / 2, center + size / 2), 1)


def ridge(x, y, w, lam):
    x = torch.cat((x, x.new_ones(len(x), 1)), 1).double()
    w = (w / w.sum()).double()
    gram = x.T @ (w[:, None] * x)
    gram.diagonal().add_(lam)
    return torch.cholesky_solve(x.T @ (w[:, None] * y.double()), torch.linalg.cholesky(gram)).float()


class Heads:
    """Every fitted head of one support seed."""

    def __init__(self, support, classes, args, device):
        self.device, self.classes = device, classes
        self._scaled = {}
        svm_args = argparse.Namespace(svm_c=1.0, svm_max_iter=300, svm_tol=1e-3, svm_cache_size_mb=256)
        self.cls = {}
        for name, w in [("class", None)] + [(f"cat1_w{w:g}", w) for w in args.concat_weights]:
            bank = []
            for c in range(classes):
                rows = support["cls_rows"][c]
                if not rows:
                    bank.append(None)
                    continue
                cls, dino, y = (torch.cat(t) for t in zip(*rows))
                bank.append(None if y.min() == y.max() else fit_svm(cat_feats(cls, dino, w), y, device, svm_args))
            self.cls[name] = RBFScorer(bank, device)
        cls, dino, y = (torch.cat(t) for t in zip(*support["fg_rows"]))
        self.fg = {"class": RBFScorer([fit_svm(cat_feats(cls, dino, None), y, device, svm_args)], device),
                   "cat": RBFScorer([fit_svm(cat_feats(cls, dino, 0.25), y, device, svm_args)], device)}

        views = support["box_views"]
        def records(kind, label=None):
            out = []
            for v in views:
                gt = v["gt"] if label is None else v["gt"][v["labels"] == label]
                out.append((box_feats(v["vis"], v["dino"], kind), v["props"], gt))
            return out
        self.agn = BoxRefiner().fit(records("vis"), device=device)
        self.agn_s1 = BoxRefiner(strength=1.0)
        self.agn_s1.weight, self.agn_s1.stats = self.agn.weight, self.agn.stats
        self.agn_dino = BoxRefiner().fit(records("vis+dino"), device=device)
        self.percls = {}
        for c in range(classes):
            try:
                head = BoxRefiner().fit(records("vis", c), device=device)
            except ValueError:
                continue
            if head.stats["represented_objects"] >= args.percls_min_objects:
                self.percls[c] = head
        # Per-class residual after agn, and box-quality regressors.
        bias_sum = torch.zeros(classes, 4)
        bias_n = torch.zeros(classes)
        q_rows = {"vis": [], "vis+dino": []}
        q_targets, q_weights = [], []
        for v in views:
            if not len(v["props"]) or not len(v["gt"]):
                continue
            feats = box_feats(v["vis"], v["dino"], "vis").to(device)
            refined = self.agn(feats, v["props"].to(device))
            gt = v["gt"].to(device)
            overlap, matched = box_iou(v["props"].to(device), gt).max(1)
            refined_iou = box_iou(refined, gt)[torch.arange(len(refined), device=device), matched]
            for obj in matched.unique():
                own = (matched == obj).nonzero()[:, 0]
                top = own[overlap[own] >= 0.3]
                top = top[overlap[top].argsort(descending=True)[:4]]
                if len(top):
                    lab = int(v["labels"][obj])
                    bias_sum[lab] += offsets(refined[top], gt[obj].expand(len(top), 4)).mean(0).cpu()
                    bias_n[lab] += 1
                pick = own[torch.randperm(len(own), device=device)[:16]]
                for kind in q_rows:
                    q_rows[kind].append(box_feats(v["vis"][pick.cpu()], v["dino"][pick.cpu()], kind))
                q_targets.append(refined_iou[pick].cpu())
                q_weights.append(torch.full((len(pick),), 1 / len(pick)))
        self.bias = (bias_sum / (bias_n[:, None] + args.bias_shrink)).to(device)
        y, w = torch.cat(q_targets), torch.cat(q_weights)
        self.quality = {kind: ridge(torch.cat(rows), y[:, None], w, args.quality_ridge).to(device)
                        for kind, rows in q_rows.items()}
        self.stats = dict(agn=self.agn.stats, percls_classes=sorted(self.percls), bias_objects=bias_n.tolist(),
                          bias=self.bias.cpu().tolist(), quality_rows=len(y), quality_target_mean=float(y.mean()))

    def scaled(self, head, strength, wide):
        """A copy of ``head`` at ``strength`` (may exceed 1), optionally with doubled clamps."""
        key = (id(head), strength, wide)
        if key not in self._scaled:
            copy = BoxRefiner()
            copy.weight, copy.stats = head.weight, head.stats
            copy.config = {**head.config, "strength": strength}
            if wide:
                copy.config["max_center_shift"] *= 2
                copy.config["max_log_scale"] *= 2
            self._scaled[key] = copy
        return self._scaled[key]

    def boxes(self, kind, vis, dino, props, labels):
        """``none``, ``agn_bias``, or ``{agn,agn_dino,percls}[_s<strength>][_wide]`` (default strength 0.5)."""
        if kind == "none":
            return props
        if kind == "agn_s1":
            kind = "agn_s1.0"
        if kind not in ("agn", "agn_bias") and not kind.startswith(("agn_s", "agn_dino", "percls")):
            raise ValueError(kind)
        if kind != "agn_bias":
            parts = kind.split("_")
            wide = parts[-1] == "wide"
            strength = next((float(x[1:]) for x in parts if x.startswith("s") and x[1:2].isdigit()), 0.5)
            base = "agn_dino" if kind.startswith("agn_dino") else "percls" if kind.startswith("percls") else "agn"
            if base == "agn_dino":
                return self.scaled(self.agn_dino, strength, wide)(box_feats(vis, dino, "vis+dino"), props)
            feats = box_feats(vis, dino, "vis")
            out = self.scaled(self.agn, strength, wide)(feats, props)
            if base == "percls":
                for c, head in self.percls.items():
                    m = labels == c
                    if m.any():
                        out[m] = self.scaled(head, strength, wide)(feats[m], props[m])
            return out
        feats = box_feats(vis, dino, "vis")
        return apply_offsets(self.agn(feats, props), self.bias[labels])

    def quality_score(self, kind, vis, dino):
        x = box_feats(vis, dino, kind)
        x = torch.cat((x, x.new_ones(len(x), 1)), 1)
        return (x @ self.quality[kind])[:, 0].clamp(0.02, 1.0)


# ---------------------------------------------------------------- eval: variants

def parse_variant(name):
    """``cls|fg|box|merge|quality``, e.g. ``cat1_w0.25|fg_class_l2|agn|vote0.7|q_vis_b1``; ``zero-shot``."""
    if name == "zero-shot":
        return None
    cls, fg, box, merge, quality = name.split("|")
    return dict(cls=cls, fg=None if fg == "-" else (fg.split("_")[1], float(fg.split("_l")[1])), box=box,
                merge=None if merge == "nms" else float(merge[4:]),
                quality=None if quality == "-" else (quality.split("_")[1], float(quality.split("_b")[1])))


DEFAULT_VARIANTS = [
    "zero-shot",
    # classifier and foreground, FLAME's default box head
    "class|-|agn|nms|-", "cat1_w0.1|-|agn|nms|-", "cat1_w0.25|-|agn|nms|-", "cat1_w0.5|-|agn|nms|-",
    "class|fg_class_l1|agn|nms|-", "class|fg_class_l2|agn|nms|-", "class|fg_class_l4|agn|nms|-",
    "class|fg_cat_l1|agn|nms|-", "class|fg_cat_l2|agn|nms|-", "class|fg_cat_l4|agn|nms|-",
    # box heads
    "class|-|none|nms|-", "class|-|agn_s1|nms|-", "class|-|agn_dino|nms|-", "class|-|agn_bias|nms|-",
    "class|-|percls|nms|-",
    # box voting
    "class|-|agn|vote0.6|-", "class|-|agn|vote0.7|-", "class|-|agn|vote0.8|-",
    # box quality
    "class|-|agn|nms|q_vis_b0.5", "class|-|agn|nms|q_vis_b1", "class|-|agn|nms|q_vis_b2",
    "class|-|agn|nms|q_vis+dino_b0.5", "class|-|agn|nms|q_vis+dino_b1", "class|-|agn|nms|q_vis+dino_b2",
]


def select(boxes, scores, vote):
    s, lab = scores.max(1)
    keep = batched_nms(boxes, s, lab, 0.5)
    keep = keep[s[keep].argsort(descending=True)[:TOP_DET]]
    out = boxes[keep]
    if vote is not None and len(keep):
        weight = scores[:, lab[keep]].T * (box_iou(out, boxes) >= vote)
        out = (weight @ boxes) / weight.sum(1, keepdim=True)
    return out, s[keep], lab[keep]


@torch.inference_mode()
def score_split(cache: Path, heads: dict, variants: list[str], alpha: float, power: float, device, chunk=32):
    meta = np.load(cache / "meta.npy")
    arrays = {k: np.load(cache / f"{k}.npy", mmap_mode="r") for k in ("cls", "vis", "dino", "logits", "obj", "boxes")}
    specs = {name: parse_variant(name) for name in variants}
    rows = {(name, seed): [] for name in variants for seed in heads}
    for start in tqdm(range(0, len(meta), chunk), desc=f"score {cache.name}"):
        block = {k: torch.from_numpy(np.ascontiguousarray(a[start:start + chunk])).to(device) for k, a in arrays.items()}
        for j in range(len(block["obj"])):
            image_id, v, width, height = (int(x) for x in meta[start + j])
            view = VIEWS[v]
            cls, vis, dino = (block[k][j].float() for k in ("cls", "vis", "dino"))
            logits, obj, props = block["logits"][j], block["obj"][j], block["boxes"][j]
            for seed, h in heads.items():
                margins, fgm, qual = {}, {}, {}
                for name, spec in specs.items():
                    if spec is None:
                        if seed != next(iter(heads)):
                            continue
                        scores, boxes, vote = torch.sigmoid(logits) * torch.sigmoid(obj)[:, None], props, None
                    else:
                        if spec["cls"] not in margins:
                            feats = cls if spec["cls"] == "class" else torch.cat((cls, dino), 1)
                            margins[spec["cls"]] = h.cls[spec["cls"]](feats)
                        o = obj
                        if spec["fg"] is not None:
                            kind, lam = spec["fg"]
                            if kind not in fgm:
                                fgm[kind] = h.fg[kind](cls if kind == "class" else torch.cat((cls, dino), 1))[:, 0]
                            o = obj + lam * fgm[kind]
                        scores = torch.sigmoid(logits + alpha * margins[spec["cls"]]) * \
                            torch.sigmoid(o).pow(power)[:, None]
                        if spec["quality"] is not None:
                            kind, beta = spec["quality"]
                            if kind not in qual:
                                qual[kind] = h.quality_score(kind, vis, dino)
                            scores = scores * qual[kind].pow(beta)[:, None]
                        boxes = h.boxes(spec["box"], vis, dino, props, scores.argmax(1))
                        vote = spec["merge"]
                    b, s, lab = select(boxes, scores, vote)
                    b = map_boxes(view, b, width, height, inverse=True)
                    r = torch.cat((torch.full_like(s[:, None], image_id), lab[:, None].float(), b, s[:, None],
                                   torch.full_like(s[:, None], v)), 1)
                    rows[(name, seed)].append(r.cpu().numpy().astype(np.float64))
    return {k: np.concatenate(v) for k, v in rows.items() if v}


_ROWS, _GT = {}, None


def _eval_job(key):
    fused = fuse_rows(_ROWS[key], len(VIEWS))
    records = [{"image_id": int(r[0]), "category_id": int(r[1]),
                "bbox": [float(r[2]), float(r[3]), float(r[4] - r[2]), float(r[5] - r[3])], "score": float(r[6])}
               for r in fused]
    return key, metrics(_GT, records)


def run_eval(args):
    global _ROWS, _GT
    pool, dev, test, names, queries, box_format = load_splits(args)
    ds = {"dev": dev, "test": test}[args.split]
    device = torch.device(args.device)
    cache = Path(args.cache)
    heads, fit_stats = {}, {}
    for seed in args.seeds:
        start = time.perf_counter()
        heads[seed] = Heads(torch.load(cache / f"support_s{seed}.pt", weights_only=False), len(names), args, device)
        fit_stats[seed] = {**heads[seed].stats, "seconds": time.perf_counter() - start}
        print(f"seed {seed}: heads fitted in {fit_stats[seed]['seconds']:.0f}s, per-class box heads for "
              f"{[names[c] for c in heads[seed].percls]}")
    variants = args.variants or DEFAULT_VARIANTS
    start = time.perf_counter()
    _ROWS = score_split(cache / args.split, heads, variants, args.alpha, args.objectness_power, device)
    print(f"scored {len(variants)} variants x {len(heads)} seeds in {time.perf_counter() - start:.0f}s")
    _GT = coco_gt(ds, box_format, {c: c for c in range(len(names))}, names)
    with get_context("fork").Pool(args.workers) as p:
        results = dict(p.imap_unordered(_eval_job, list(_ROWS)))
    summary = {}
    control = "class|-|agn|nms|-"
    for name in variants:
        per_seed = [results[(name, s)] for s in args.seeds if (name, s) in results]
        summary[name] = {k: float(np.mean([r[k] for r in per_seed])) for k in
                         ("map", "map_50", "map_75", "map_small", "map_medium", "map_large")}
        summary[name]["map_per_seed"] = [r["map"] for r in per_seed]
        summary[name]["per_class"] = {c: float(np.mean([r["per_class"][c] for r in per_seed
                                                        if r["per_class"][c] is not None] or [float("nan")]))
                                      for c in per_seed[0]["per_class"]}
    base = summary.get(control, {}).get("map", float("nan"))
    print(f"\n=== {args.dataset} {args.split}: {len(ds)} tiles, hflip TTA, α {args.alpha:g}, mean of seeds {args.seeds} ===")
    print(f"{'variant':<40s} {'mAP':>7s} {'Δ':>8s} {'AP50':>7s} {'AP75':>7s} {'S':>7s} {'M':>7s} {'L':>7s}  seeds")
    for name in variants:
        r = summary[name]
        print(f"{name:<40s} {r['map']:7.4f} {r['map'] - base:+8.4f} {r['map_50']:7.4f} {r['map_75']:7.4f} "
              f"{r['map_small']:7.4f} {r['map_medium']:7.4f} {r['map_large']:7.4f}  "
              + " ".join(f"{m:.4f}" for m in r["map_per_seed"]))
    if args.output:
        Path(args.output).parent.mkdir(parents=True, exist_ok=True)
        Path(args.output).write_text(json.dumps(
            {"args": vars(args), "fits": fit_stats, "summary": summary,
             "results": {f"{k[0]}@{k[1]}": v for k, v in results.items()}}, indent=1, default=float) + "\n")
        print(f"Wrote {args.output}")


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("phase", choices=["extract", "eval"])
    p.add_argument("--dataset", default="mavrec", choices=sorted(DATASETS))
    p.add_argument("--cache", required=True)
    p.add_argument("--dev-scenes", type=int, nargs="+", default=[1, 12])
    p.add_argument("--dev-stride", type=int, default=2, help="Keep every n-th dev frame (video: near duplicates).")
    p.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    p.add_argument("--support-images", type=int, default=5)
    p.add_argument("--model-size", default="base", choices=["base", "large"])
    p.add_argument("--dino-model", default="dinov2_vitl14")
    p.add_argument("--dino-long-side", type=int, default=1120)
    p.add_argument("--top-k", type=int, default=1000, help="Proposals cached per eval view, by objectness.")
    p.add_argument("--batch-size", type=int, default=8)
    p.add_argument("--split", default="dev", choices=["dev", "test"])
    p.add_argument("--variants", nargs="+")
    p.add_argument("--concat-weights", type=float, nargs="+", default=[0.1, 0.25, 0.5])
    p.add_argument("--alpha", type=float, default=4.0)
    p.add_argument("--objectness-power", type=float, default=0.5)
    p.add_argument("--percls-min-objects", type=int, default=30)
    p.add_argument("--bias-shrink", type=float, default=10.0)
    p.add_argument("--quality-ridge", type=float, default=0.01)
    p.add_argument("--workers", type=int, default=8)
    p.add_argument("--output")
    p.add_argument("--limit", type=int, help="Smoke test: first N dev and test tiles.")
    p.add_argument("--device", default="cuda:0")
    args = p.parse_args()
    (run_extract if args.phase == "extract" else run_eval)(args)


if __name__ == "__main__":
    main()
