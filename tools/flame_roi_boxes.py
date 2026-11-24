"""Few-shot ROI box heads for FLAME: expanded ROIAlign on dense maps, jittered support, 2-stage cascade.

Reuses ``flame_levers.py``'s cache (classification SVMs, cached top-1000 eval proposals) and swaps
only the box correction. Dense maps are recomputed per view (nothing dense is cached):

- ``owl``: OWLv2 base image tokens (60x60 grid on a 1024 tile, stride ~17 px);
- ``dino``: DINOv2-L patch tokens at 1120 px (80x80, ~13 px);
- ``cnx8``: DINOv3 ConvNeXt-tiny stage 1 (stride 8, 192 channels); ``a+b`` concatenates sources;
- ``geom``: no image features, only log box size + intercept (the "average bias" control).

Box features: a ``--grid`` x ``--grid`` ROIAlign over the box expanded ``--expand`` times (each cell
L2-normalized and kept separate), plus log box size and an intercept. Offsets are BoxRefiner's
(dx/w, dy/h, log dw, log dh), clamped like it (0.25 / 0.4) and applied at strength 1.

Support rows (per seed, the levers support tiles, identity + hflip):

- ``real``: the ``--max-real`` tightest cached support proposals with IoU >= ``--min-iou`` to their
  best GT (BoxRefiner's rows at the default 4; with 32 random ones the heads regress to the mean and
  wreck tight proposals: AP75 collapses);
- ``jit``: ``real`` plus ``--jitter`` GT boxes per object, perturbed by draws from a Gaussian fitted
  to the real rows' errors (half the object's weight each).

Each object weighs 1 in total. Ridge fits come from accumulated Gram matrices. The support tiles
are split into two folds by scene (MAVREC is video: a tile split leaks near-duplicate frames); ridge strength is chosen by out-of-fold localization on real proposals
(mean over IoU 0.5:0.95 of the fraction above threshold). Stage 2 is trained on stage 1's out-of-fold
outputs. Dev and test are never used for selection.

Baselines in the same run: ``none``, ``agn`` (FLAME default, strength 0.5), ``agn_s1``, ``tok32_s1``
(BoxRefiner on the single token, 32 proposals per object, strength 1) and ``oracle`` (each proposal
with IoU >= 0.5 to a GT snapped to it, so the ceiling is measured in this pipeline).

    .venv/bin/python tools/flame_roi_boxes.py --cache /mnt/datasets/uav/MAVREC/flame_tiles1024_scene025/levers \\
        --splits dev test --output-dir logs/mavrec_flame/roi_boxes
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
from torchvision.ops import box_iou, roi_align
from tqdm import tqdm

REPO_ROOT = Path(__file__).resolve().parents[1]
for path in (REPO_ROOT, REPO_ROOT / "tools"):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

from benchmark_flame_dino import DinoRegions  # noqa: E402
from benchmark_flame_features import metrics  # noqa: E402
from dior_flame_tta import build_model, fuse_rows, map_boxes, view_image  # noqa: E402
from flame_levers import VIEWS, Heads, apply_offsets, load_splits, offsets, select, support_indices  # noqa: E402
from test_dior_flame import coco_gt, gt_boxes  # noqa: E402

from OWLv2torch.torch_version.flame import Flame  # noqa: E402
from OWLv2torch.torch_version.flame_boxes import BoxRefiner  # noqa: E402

CENTER_CLAMP, SCALE_CLAMP = 0.25, 0.4
THRESHOLDS = torch.arange(0.5, 0.951, 0.05)
DATA = ("real", "jit")


# ---------------------------------------------------------------- dense maps and box features

class DenseMaps:
    def __init__(self, args, queries):
        self.device = torch.device(args.device)
        sources = {s for spec in args.sources for s in spec.split("+")}
        model = build_model(argparse.Namespace(tensorrt=True, model_size="base", device=args.device,
                                               checkpoint=None, batch_size=1))
        self.owl = model
        self.ref = Flame(model, queries, batch_size=1)
        self.dino = self.cnx = None
        if "dino" in sources:
            self.dino = DinoRegions(args.dino_model, args.dino_long_side, args.device, "trt", "trt_engines")
        if "cnx8" in sources:
            import timm

            self.cnx = timm.create_model(args.convnext, pretrained=True, features_only=True,
                                         out_indices=(1,)).eval().to(self.device)
            cfg = self.cnx.pretrained_cfg
            self.cnx_mean = torch.tensor(cfg["mean"], device=self.device).view(1, 3, 1, 1)
            self.cnx_std = torch.tensor(cfg["std"], device=self.device).view(1, 3, 1, 1)

    @torch.inference_mode()
    def __call__(self, image):
        """``{source: ([1, C, H, W] fp16 map, image pixels -> map cells)}``."""
        W, H = image.size
        out = {}
        with torch.autocast(self.device.type, dtype=torch.float16):
            pixels = self.owl.preprocess_image([image], device=self.device)
            feats, _ = self.owl._image_grid_features(pixels)
        side = math.isqrt(feats.shape[1])
        assert side * side == feats.shape[1], "OWL grid is not square (padding drop?)"
        out["owl"] = (feats.view(1, side, side, -1).permute(0, 3, 1, 2).half().contiguous(), side / max(W, H))
        if self.dino is not None:
            pixels = self.dino.preprocess(image)
            with torch.autocast(self.device.type, dtype=torch.float16):
                tokens = self.dino.patch_tokens(pixels)
            gh, gw = pixels.shape[-2] // self.dino.patch, pixels.shape[-1] // self.dino.patch
            assert abs(gw / W - gh / H) < 1e-6
            out["dino"] = (tokens.reshape(1, gh, gw, -1).permute(0, 3, 1, 2).half().contiguous(), gw / W)
        if self.cnx is not None:
            x = torch.from_numpy(np.asarray(image)).to(self.device).permute(2, 0, 1)[None].float() / 255
            with torch.autocast(self.device.type, dtype=torch.float16):
                f = self.cnx((x - self.cnx_mean) / self.cnx_std)[0]
            out["cnx8"] = (f.half().contiguous(), f.shape[-1] / W)
        return out


def pool(maps, boxes, sources, expand, grid):
    """``{source: [N, grid*grid*C]}`` cell-normalized ROI features over the expanded boxes."""
    center = (boxes[:, :2] + boxes[:, 2:]) / 2
    size = (boxes[:, 2:] - boxes[:, :2]).clamp_min(1.0) * expand
    rois = torch.cat((center - size / 2, center + size / 2), 1).float()
    out = {}
    for src in sources:
        if src == "geom":
            continue
        fmap, scale = maps[src]
        r = roi_align(fmap.float(), [rois], grid, spatial_scale=scale, sampling_ratio=2, aligned=True)
        out[src] = F.normalize(r.flatten(2), dim=1).transpose(1, 2).flatten(1)
    return out


def design(pooled, spec, boxes):
    size = (boxes[:, 2:] - boxes[:, :2]).clamp_min(1.0)
    parts = [pooled[s] for s in spec.split("+") if s != "geom"] + [(size / 64).log(), size.new_ones(len(size), 1)]
    return torch.cat(parts, 1)


def features(maps, boxes, spec, args):
    return design(pool(maps, boxes, spec.split("+"), args.expand, args.grid), spec, boxes)


def refine(weight, x, boxes):
    off = x @ weight
    off = torch.cat((off[:, :2].clamp(-CENTER_CLAMP, CENTER_CLAMP), off[:, 2:].clamp(-SCALE_CLAMP, SCALE_CLAMP)), 1)
    return apply_offsets(boxes, off)


def paired_iou(a, b):
    lt, rb = torch.maximum(a[:, :2], b[:, :2]), torch.minimum(a[:, 2:], b[:, 2:])
    inter = (rb - lt).clamp_min(0).prod(1)
    area = lambda x: (x[:, 2:] - x[:, :2]).clamp_min(0).prod(1)  # noqa: E731
    return inter / (area(a) + area(b) - inter).clamp_min(1e-6)


def solve(gram, rhs, ridges):
    """``{r: W}`` minimizing the normalized weighted loss + r * mean(diag) * ||W||^2."""
    gram = (gram + gram.T) / 2
    scale = float(gram.diagonal()[:-1].mean())
    e, v = torch.linalg.eigh(gram)
    vb = v.T @ rhs
    return {r: v @ (vb / (e + r * scale)[:, None]) for r in ridges}


# ---------------------------------------------------------------- support rows

def to_device(maps, device):
    return {k: (m.to(device, non_blocking=True), s) for k, (m, s) in maps.items()}


@torch.inference_mode()
def support_views(support, pool_ds, classes, args, seed, dense):
    idx = support_indices(pool_ds, classes, args.support_images, seed)
    assert [int(pool_ds[i]["image_id"]) for i in idx] == support["image_ids"], "support tiles differ from the cache"
    cached = support["box_views"]
    assert len(cached) == len(idx) * len(VIEWS)
    gen = torch.Generator().manual_seed(1000 + seed)
    scenes = [int(pool_ds[i]["scene"]) for i in idx]
    fold_of, load = {}, [0, 0]
    for scene in sorted(set(scenes), key=lambda s: (-scenes.count(s), s)):  # balance tiles across two scene folds
        f = int(load[1] < load[0])
        fold_of[scene] = f
        load[f] += scenes.count(scene)
    views, errors, error_w = [], [], []
    for k, i in enumerate(tqdm(idx, desc=f"support maps seed {seed}")):
        image = pool_ds[i]["image"].convert("RGB")
        for v, view in enumerate(VIEWS):
            rec = cached[k * len(VIEWS) + v]
            v_img = view_image(view, image)
            maps = dense(v_img)
            if k == 0 and v == 0:  # the maps and the cached proposals come from the same pass
                _, visual, _, _, fresh = next(dense.ref.proposal_features([v_img]))
                assert torch.allclose(visual, maps["owl"][0][0].flatten(1).T.float(), atol=2e-2), "OWL map mismatch"
                gap = torch.cdist(rec["props"].float().to(fresh.device), fresh).min(1).values
                print(f"cached vs fresh support proposals: median {gap.median():.4f} px, max {gap.max():.3f} px "
                      "(TRT batch-size noise)")
                assert gap.median() < 0.05 and gap.max() < 2, "cached support proposals not reproduced"
            gt, props = rec["gt"].float(), rec["props"].float()
            real_boxes, real_obj, real_vis = [], [], []
            if len(gt) and len(props):
                overlap, matched = box_iou(props, gt).max(1)
                for o in range(len(gt)):
                    own = ((matched == o) & (overlap >= args.min_iou)).nonzero()[:, 0]
                    own = own[overlap[own].argsort(descending=True, stable=True)[:args.max_real]]
                    if len(own):
                        real_boxes.append(props[own])
                        real_vis.append(rec["vis"][own].float())
                        real_obj.append(torch.full((len(own),), o))
                        g = gt[o].expand(len(own), 4)
                        gs = g[:, 2:] - g[:, :2]
                        ps = props[own][:, 2:] - props[own][:, :2]
                        gc, pc = (g[:, 2:] + g[:, :2]) / 2, (props[own][:, 2:] + props[own][:, :2]) / 2
                        errors.append(torch.cat(((pc - gc) / gs, (ps / gs).log()), 1))
                        error_w.append(torch.full((len(own),), 1 / len(own)))
            views.append(dict(maps={s: (m.cpu(), sc) for s, (m, sc) in maps.items()}, gt=gt, fold=fold_of[scenes[k]],
                              rec=(rec["vis"], rec["props"], rec["gt"]),
                              real_vis=torch.cat(real_vis) if real_vis else torch.zeros(0, rec["vis"].shape[1]),
                              real_boxes=torch.cat(real_boxes) if real_boxes else torch.zeros(0, 4),
                              real_obj=torch.cat(real_obj) if real_obj else torch.zeros(0, dtype=torch.long)))
    e, w = torch.cat(errors), torch.cat(error_w)
    w = w / w.sum()
    mu = (w[:, None] * e).sum(0)
    sd = ((w[:, None] * (e - mu).square()).sum(0)).sqrt()
    jitter_stats = dict(mean=mu.tolist(), std=sd.tolist(), real_rows=len(e), fold_tiles=load,
                        scenes={str(s): fold_of[s] for s in sorted(fold_of)})
    for view in views:
        gt = view["gt"]
        boxes, targets, w_real, w_jit, vis = [], [], [], [], []
        for o in range(len(gt)):
            real = view["real_boxes"][view["real_obj"] == o]
            real_v = view["real_vis"][view["real_obj"] == o]
            draws = torch.randn(args.jitter, 4, generator=gen) * sd + mu
            draws = torch.cat((draws[:, :2].clamp(-0.5, 0.5), draws[:, 2:].clamp(-0.8, 0.8)), 1)
            gs, gc = gt[o, 2:] - gt[o, :2], (gt[o, 2:] + gt[o, :2]) / 2
            c, s = gc + draws[:, :2] * gs, gs * draws[:, 2:].exp()
            jit = torch.cat((c - s / 2, c + s / 2), 1)
            jit = jit[paired_iou(jit, gt[o].expand(len(jit), 4)) >= args.min_iou]
            nr, nj = len(real), len(jit)
            if nr + nj == 0:
                continue
            boxes += [real, jit]
            vis += [real_v, real_v.new_zeros(len(jit), real_v.shape[1])]
            targets.append(gt[o].expand(nr + nj, 4))
            w_real += [torch.full((nr,), 1 / max(nr, 1)), torch.zeros(nj)]
            jr = 0.5 if nj else 1.0
            w_jit += [torch.full((nr,), jr / max(nr, 1)), torch.full((nj,), (1 - jr if nr else 1.0) / max(nj, 1))]
        view["boxes"] = torch.cat(boxes) if boxes else torch.zeros(0, 4)
        view["targets"] = torch.cat(targets) if targets else torch.zeros(0, 4)
        view["vis"] = torch.cat(vis) if vis else torch.zeros(0, view["real_vis"].shape[1])
        view["w"] = {"real": torch.cat(w_real) if w_real else torch.zeros(0),
                     "jit": torch.cat(w_jit) if w_jit else torch.zeros(0)}
        del view["real_boxes"], view["real_obj"], view["real_vis"]
    return views, jitter_stats


# ---------------------------------------------------------------- fitting

def fit_stage(views, inputs, keys, args, device):
    """``{key: {'full'|0|1: {r: W}}}``; fold f's model is trained on the other fold."""
    acc = {}
    for k, view in enumerate(tqdm(views, desc="gram", leave=False)):
        maps = to_device(view["maps"], device)
        for key in keys:
            spec, data = key
            w = view["w"][data].to(device)
            rows = (w > 0).nonzero()[:, 0]
            if not len(rows):
                continue
            boxes = inputs[k][key].to(device)[rows]
            x = features(maps, boxes, spec, args)
            y = offsets(boxes, view["targets"].to(device)[rows])
            wx = w[rows, None] * x
            slot = acc.setdefault((key, view["fold"]), [0, 0, 0.0])
            slot[0] = slot[0] + x.T @ wx
            slot[1] = slot[1] + wx.T @ y
            slot[2] += float(w[rows].sum())
    models = {}
    for key in keys:
        parts = {f: acc[(key, f)] for f in (0, 1)}
        def fit(ps):
            total = sum(p[2] for p in ps)
            return solve(sum(p[0] for p in ps) / total, sum(p[1] for p in ps) / total, args.ridges)
        models[key] = {"full": fit([parts[0], parts[1]]), 0: fit([parts[1]]), 1: fit([parts[0]])}
    del acc
    return models


def loc_stats(boxes, targets, w, tight):
    """[sum w*IoU, sum w*1(IoU >= t) per threshold, sum w*IoU over tight inputs, sum w over tight inputs]."""
    iou = paired_iou(boxes, targets)
    frac = ((iou[:, None] >= THRESHOLDS.to(iou.device)).float() * w[:, None]).sum(0)
    return torch.cat(((iou * w).sum()[None], frac, (iou * w * tight).sum()[None], (w * tight).sum()[None]))


def summarize(s, total):
    s = s.tolist()
    t = len(THRESHOLDS)
    return dict(iou=s[0] / total, loc=float(np.mean(s[1:1 + t])) / total, r50=s[1] / total, r75=s[6] / total,
                iou_tight=s[1 + t] / max(s[2 + t], 1e-9), tight_share=s[2 + t] / total)


@torch.inference_mode()
def out_of_fold(views, inputs, models, keys, args, device):
    """Stats on real rows: input boxes and each ridge; returns the out-of-fold boxes per ridge."""
    stats = {key: {"input": 0, **{r: 0 for r in args.ridges}} for key in keys}
    total = 0.0
    outputs = []
    for k, view in enumerate(views):
        maps = to_device(view["maps"], device)
        targets, w = view["targets"].to(device), view["w"]["real"].to(device)
        total += float(w.sum())
        outputs.append({})
        for key in keys:
            boxes = inputs[k][key].to(device)
            if not len(boxes):
                outputs[k][key] = {r: boxes.cpu() for r in args.ridges}
                continue
            x = features(maps, boxes, key[0], args)
            tight = (paired_iou(boxes, targets) >= 0.7).float()
            stats[key]["input"] = stats[key]["input"] + loc_stats(boxes, targets, w, tight)
            outputs[k][key] = {}
            for r, weight in models[key][view["fold"]].items():
                pred = refine(weight, x, boxes)
                stats[key][r] = stats[key][r] + loc_stats(pred, targets, w, tight)
                outputs[k][key][r] = pred.cpu()
    return {key: {str(r): summarize(v, total) for r, v in s.items()} for key, s in stats.items()}, outputs


@torch.inference_mode()
def agn_out_of_fold(views, device):
    """FLAME's single-token head under the same scene folds, scored on the same real rows."""
    out = {}
    for strength in (0.5, 1.0):
        heads = {f: BoxRefiner(strength=strength).fit([v["rec"] for v in views if v["fold"] != f], device=device)
                 for f in (0, 1)}
        acc, total = 0, 0.0
        for v in views:
            w = v["w"]["real"].to(device)
            rows = w > 0
            if not bool(rows.any()):
                continue
            boxes, targets = v["boxes"].to(device), v["targets"].to(device)
            tight = (paired_iou(boxes, targets) >= 0.7).float()
            pred = boxes.clone()
            pred[rows] = heads[v["fold"]](v["vis"].to(device)[rows], boxes[rows])
            acc = acc + loc_stats(pred, targets, w, tight)
            total += float(w.sum())
        out[f"agn_s{strength:g}"] = summarize(acc, total)
    return out


def fit_roi(support, pool_ds, classes, args, seed, dense, device):
    views, jitter_stats = support_views(support, pool_ds, classes, args, seed, dense)
    keys = [(spec, data) for spec in args.sources for data in args.data]
    inputs = [{key: view["boxes"] for key in keys} for view in views]
    report = dict(jitter=jitter_stats, views=len(views),
                  rows={d: int(sum(int((v["w"][d] > 0).sum()) for v in views)) for d in args.data})
    report["agn_oof"] = agn_out_of_fold(views, device)
    for name, st in report["agn_oof"].items():
        print(f"  seed {seed} {name:<14s} OOF loc -> {st['loc']:.4f};  r75 -> {st['r75']:.3f};  "
              f"tight IoU -> {st['iou_tight']:.3f}")
    s1 = fit_stage(views, inputs, keys, args, device)
    oof1, out1 = out_of_fold(views, inputs, s1, keys, args, device)
    r1 = {key: max(args.ridges, key=lambda r: oof1[key][str(r)]["loc"]) for key in keys}
    inputs2 = [{key: out1[k][key][r1[key]] for key in keys} for k in range(len(views))]
    s2 = fit_stage(views, inputs2, keys, args, device)
    oof2, _ = out_of_fold(views, inputs2, s2, keys, args, device)
    r2 = {key: max(args.ridges, key=lambda r: oof2[key][str(r)]["loc"]) for key in keys}
    heads = {}
    for key in keys:
        name = f"{key[0]}|{key[1]}"
        heads[name] = dict(spec=key[0], s1=s1[key]["full"][r1[key]], s2=s2[key]["full"][r2[key]])
        report[name] = dict(r1=r1[key], r2=r2[key], stage1=oof1[key], stage2=oof2[key])
        b, a1, a2 = oof1[key]["input"], oof1[key][str(r1[key])], oof2[key][str(r2[key])]
        print(f"  seed {seed} {name:<14s} OOF loc {b['loc']:.4f} -> s1 {a1['loc']:.4f} (r {r1[key]:g}) -> "
              f"s2 {a2['loc']:.4f} (r {r2[key]:g});  r75 {b['r75']:.3f} -> {a1['r75']:.3f} -> {a2['r75']:.3f};  "
              f"tight IoU {b['iou_tight']:.3f} -> {a1['iou_tight']:.3f} -> {a2['iou_tight']:.3f}")
    return heads, report


# ---------------------------------------------------------------- evaluation

@torch.inference_mode()
def score_split(name, ds, cache, box_format, dense, heads, roi, tok, args, device):
    meta = np.load(cache / "meta.npy")
    n = len(meta) if not args.limit else min(len(meta), args.limit * len(VIEWS))
    arrays = {k: np.load(cache / f"{k}.npy", mmap_mode="r") for k in ("cls", "vis", "dino", "logits", "obj", "boxes")}
    rows = {}
    sample = image = gt = None
    for row in tqdm(range(n), desc=f"score {name}"):
        tile, v = divmod(row, len(VIEWS))
        image_id, vv, width, height = (int(x) for x in meta[row])
        if v == 0:
            sample = ds[tile]
            image = sample["image"].convert("RGB")
            gt, _ = gt_boxes(sample, box_format)
        assert image_id == int(sample["image_id"]) and vv == v
        view = VIEWS[v]
        v_img = view_image(view, image)
        maps = dense(v_img)
        cls, vis, dino, logits, obj, props = (torch.from_numpy(np.ascontiguousarray(arrays[k][row])).to(device).float()
                                              for k in ("cls", "vis", "dino", "logits", "obj", "boxes"))
        v_gt = map_boxes(view, gt, width, height, inverse=False).to(device)
        oracle = props.clone()
        if len(v_gt):
            overlap, matched = box_iou(props, v_gt).max(1)
            hit = overlap >= 0.5
            oracle[hit] = v_gt[matched[hit]]
        pooled0 = pool(maps, props, sorted({s for h in roi[next(iter(roi))].values() for s in h["spec"].split("+")}),
                       args.expand, args.grid)
        for seed, h in heads.items():
            scores = torch.sigmoid(logits + args.alpha * h.cls["class"](cls)) * \
                torch.sigmoid(obj).pow(args.objectness_power)[:, None]
            labels = scores.argmax(1)
            arms = {"none": props, "agn": h.boxes("agn", vis, dino, props, labels),
                    "agn_s1": h.boxes("agn_s1", vis, dino, props, labels), "tok32_s1": tok[seed](vis, props),
                    "oracle": oracle}
            for arm, head in roi[seed].items():
                spec = head["spec"]
                b1 = refine(head["s1"], design(pooled0, spec, props), props)
                b2 = refine(head["s2"], features(maps, b1, spec, args), b1)
                arms[f"{arm}|s1"], arms[f"{arm}|s2"] = b1, b2
            for arm, boxes in arms.items():
                b, s, lab = select(boxes, scores, None)
                b = map_boxes(view, b, width, height, inverse=True)
                r = torch.cat((torch.full_like(s[:, None], image_id), lab[:, None].float(), b, s[:, None],
                               torch.full_like(s[:, None], v)), 1)
                rows.setdefault((arm, seed), []).append(r.cpu().numpy().astype(np.float64))
    return {k: np.concatenate(v) for k, v in rows.items()}, n // len(VIEWS)


_ROWS, _GT = {}, None


def _eval_job(key):
    fused = fuse_rows(_ROWS[key], len(VIEWS))
    records = [{"image_id": int(r[0]), "category_id": int(r[1]),
                "bbox": [float(r[2]), float(r[3]), float(r[4] - r[2]), float(r[5] - r[3])], "score": float(r[6])}
               for r in fused]
    return key, metrics(_GT, records)


def run(args):
    global _ROWS, _GT
    torch.backends.cuda.matmul.allow_tf32 = False
    device = torch.device(args.device)
    pool_ds, dev, test, names, queries, box_format = load_splits(args)
    dense = DenseMaps(args, queries)
    cache = Path(args.cache)
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    heads_args = argparse.Namespace(concat_weights=[], percls_min_objects=30, bias_shrink=10.0, quality_ridge=0.01)
    heads, roi, tok, reports = {}, {}, {}, {}
    for seed in args.seeds:
        start = time.perf_counter()
        support = torch.load(cache / f"support_s{seed}.pt", weights_only=False)
        heads[seed] = Heads(support, len(names), heads_args, device)
        tok[seed] = BoxRefiner(max_proposals_per_object=32, strength=1.0).fit(
            [(v["vis"], v["props"], v["gt"]) for v in support["box_views"]], device=device)
        roi[seed], reports[seed] = fit_roi(support, pool_ds, len(names), args, seed, dense, device)
        del support
        torch.cuda.empty_cache()
        reports[seed]["seconds"] = time.perf_counter() - start
        print(f"seed {seed}: fitted in {reports[seed]['seconds']:.0f}s")
    (out_dir / "support_oof.json").write_text(json.dumps(reports, indent=1, default=str) + "\n")
    for split in args.splits:
        ds = {"dev": dev, "test": test}[split]
        start = time.perf_counter()
        _ROWS, tiles = score_split(split, ds, cache / split, box_format, dense, heads, roi, tok, args, device)
        print(f"scored {split} in {time.perf_counter() - start:.0f}s")
        gt_ds = ds.select(range(tiles)) if args.limit else ds
        _GT = coco_gt(gt_ds, box_format, {c: c for c in range(len(names))}, names)
        with get_context("fork").Pool(args.workers) as p:
            results = dict(p.imap_unordered(_eval_job, list(_ROWS)))
        arms = list(dict.fromkeys(k[0] for k in _ROWS))
        summary = {}
        for arm in arms:
            per_seed = [results[(arm, s)] for s in args.seeds]
            summary[arm] = {k: float(np.mean([np.nan if r[k] is None else r[k] for r in per_seed])) for k in
                            ("map", "map_50", "map_75", "map_small", "map_medium", "map_large")}
            summary[arm]["map_per_seed"] = [r["map"] for r in per_seed]
        base, ceiling = summary["agn_s1"]["map"], summary["oracle"]["map"]
        print(f"\n=== {split}: {tiles} tiles, hflip TTA, α {args.alpha:g}; Δ vs agn_s1; "
              f"'rec' = share of the agn_s1 -> oracle gap ({ceiling - base:+.4f}) ===")
        print(f"{'arm':<24s} {'mAP':>7s} {'Δ':>8s} {'rec':>6s} {'AP50':>7s} {'AP75':>7s} {'S':>7s} {'M':>7s} {'L':>7s}  seeds")
        for arm in arms:
            r = summary[arm]
            rec = (r["map"] - base) / (ceiling - base) if ceiling != base else float("nan")
            print(f"{arm:<24s} {r['map']:7.4f} {r['map'] - base:+8.4f} {rec:6.1%} {r['map_50']:7.4f} {r['map_75']:7.4f} "
                  f"{r['map_small']:7.4f} {r['map_medium']:7.4f} {r['map_large']:7.4f}  "
                  + " ".join(f"{m:.4f}" for m in r["map_per_seed"]))
        (out_dir / f"{split}.json").write_text(json.dumps(
            {"args": vars(args), "summary": summary,
             "results": {f"{k[0]}@{k[1]}": res for k, res in results.items()}}, indent=1, default=float) + "\n")
        print(f"Wrote {out_dir / f'{split}.json'}")


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--dataset", default="mavrec")
    p.add_argument("--cache", required=True)
    p.add_argument("--output-dir", required=True)
    p.add_argument("--splits", nargs="+", default=["dev"], choices=["dev", "test"])
    p.add_argument("--dev-scenes", type=int, nargs="+", default=[1, 12])
    p.add_argument("--dev-stride", type=int, default=2)
    p.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    p.add_argument("--support-images", type=int, default=5)
    p.add_argument("--sources", nargs="+", default=["geom", "owl", "dino", "cnx8", "owl+cnx8"],
                   help="Dense sources joined by '+'; 'geom' alone is the log-size + intercept control.")
    p.add_argument("--data", nargs="+", default=list(DATA), choices=DATA)
    p.add_argument("--dino-model", default="dinov2_vitl14")
    p.add_argument("--dino-long-side", type=int, default=1120)
    p.add_argument("--convnext", default="convnext_tiny.dinov3_lvd1689m")
    p.add_argument("--expand", type=float, default=1.5)
    p.add_argument("--grid", type=int, default=3)
    p.add_argument("--min-iou", type=float, default=0.3)
    p.add_argument("--max-real", type=int, default=4, help="Tightest real proposals per object (BoxRefiner: 4).")
    p.add_argument("--jitter", type=int, default=16)
    p.add_argument("--ridges", type=float, nargs="+", default=[0.1, 0.3, 1.0, 3.0, 10.0, 30.0, 100.0, 300.0, 1000.0])
    p.add_argument("--alpha", type=float, default=4.0)
    p.add_argument("--objectness-power", type=float, default=0.5)
    p.add_argument("--workers", type=int, default=8)
    p.add_argument("--limit", type=int, help="Smoke test: first N tiles of each split.")
    p.add_argument("--device", default="cuda:0")
    args = p.parse_args()
    run(args)


if __name__ == "__main__":
    main()
