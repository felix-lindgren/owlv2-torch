"""Benchmark per-class alpha selection and logit calibration for FLAME.

Measures:
  1. The headroom for per-class alphas (independent and joint test oracles, and
     dev-selected per-class alphas) over the best single global alpha.
  2. Honest, support-only per-class alpha methods (no dev labels):
       - zero-shot support AP heuristics (zero overfitting on support),
       - 5-fold image-grouped out-of-fold (OOF) SVM selection on support:
         OOF global alpha, OOF per-class alpha, shrunk OOF, OOF margin-gated,
         and regularized OOF 1D/3D logistic (Platt) calibration,
       - cross-class logit-scale normalization to test whether mixing alphas
         distorts per-patch argmax and global top-100 ranking.

Uses the fast inference path (OwlV2TRT padding-free engine with pad_drop=True,
plus optional DINOv2 TRT + Triton ROIAlign) and exact GPU Torch RBF SVMs.

    .venv/bin/python tools/benchmark_flame_alpha.py --preset dior --output logs/flame_alpha/dior_base.json
    .venv/bin/python tools/benchmark_flame_alpha.py --preset coco --output logs/flame_alpha/coco_base.json
    .venv/bin/python tools/benchmark_flame_alpha.py --preset fashionpedia --output logs/flame_alpha/fashionpedia_base.json
"""

from __future__ import annotations

import argparse
import json
import math
import os as _os
import random
import sys
import time
from collections import defaultdict
from pathlib import Path

_os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from torchvision.ops import batched_nms, box_iou
from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).resolve().parent))
from benchmark_flame_features import metrics  # noqa: E402

from OWLv2torch import OwlV2, OwlV2TRT  # noqa: E402
from OWLv2torch.torch_version.flame import select_detections  # noqa: E402
from OWLv2torch.torch_version.flame_dino import DinoRegions, dino_block  # noqa: E402
from OWLv2torch.torch_version.flame_sampling import sample_proposals  # noqa: E402
from OWLv2torch.torch_version.flame_svm import RBFScorer, fit_rbf  # noqa: E402
from OWLv2torch.utils.tokenizer import tokenize  # noqa: E402

ALPHAS = [0.0, 0.5, 1.0, 2.0, 3.0, 4.0, 6.0, 8.0, 12.0, 16.0]

PRESETS = {
    "dior": dict(
        annotations="/mnt/datasets/sat/dior_coco/train/annotations.json",
        support_image_root="/mnt/datasets/sat/dior_coco/train/images",
        dev_annotations="/mnt/datasets/sat/dior_coco/validation/annotations_mini300.json",
        dev_image_root="/mnt/datasets/sat/dior_coco/validation/images",
        test_annotations="/mnt/datasets/sat/dior_coco/test/annotations_mini500.json",
        test_image_root="/mnt/datasets/sat/dior_coco/test/images",
        query_template="a satellite photo of a {name}",
        blur=0.0,
        support_manifest="data/flame_ape_dior/support_5.json",
        dino_long_side=560,
    ),
    "coco": dict(
        annotations="/mnt/datasets/coco/annotations/instances_val2017.json",
        support_image_root="/mnt/datasets/coco/val2017",
        dev_annotations="/mnt/datasets/coco/annotations/instances_val2017_dev300.json",
        dev_image_root="/mnt/datasets/coco/val2017",
        test_annotations="/mnt/datasets/coco/annotations/instances_val2017_mini500.json",
        test_image_root="/mnt/datasets/coco/val2017",
        query_template="a photo of a {name}",
        blur=0.5,
        support_manifest=None,
        dino_long_side=560,
    ),
    "fashionpedia": dict(
        annotations="/mnt/datasets/fashion/fashionpedia_coco/train/annotations.json",
        support_image_root="/mnt/datasets/fashion/fashionpedia_coco/train/images",
        dev_annotations="/mnt/datasets/fashion/fashionpedia_coco/val/annotations.json",
        dev_image_root="/mnt/datasets/fashion/fashionpedia_coco/val/images",
        test_annotations="/mnt/datasets/fashion/fashionpedia_coco/val/annotations.json",
        test_image_root="/mnt/datasets/fashion/fashionpedia_coco/val/images",
        split_val_counts=(300, 500),
        query_template="a photo of {name}",
        blur=0.5,
        support_manifest="data/flame_scores_fashionpedia/support_5.json",
        dino_long_side=560,
    ),
}


def load_eval_split(ann_path: str, image_root: str, categories: list[dict], to_query: dict[int, int],
                    limit: int | None = None, image_ids_subset: set[int] | None = None):
    data = json.loads(Path(ann_path).read_text())
    cat_map = {c["id"]: c["name"] for c in data["categories"]}
    expected_map = {c["id"]: c["name"] for c in categories}
    if cat_map != expected_map:
        raise ValueError(f"{ann_path}: categories differ from support set")
    images = sorted(data["images"], key=lambda im: im["id"])
    if image_ids_subset is not None:
        images = [im for im in images if im["id"] in image_ids_subset]
    images = images[:limit]
    ids = {im["id"] for im in images}
    gt = {
        **data,
        "images": images,
        "categories": [{**c, "id": to_query[c["id"]]} for c in categories],
        "annotations": [
            {**a, "category_id": to_query[a["category_id"]]}
            for a in data["annotations"]
            if a["image_id"] in ids
        ],
    }
    root = Path(image_root)
    return dict(
        annotations=ann_path,
        root=root,
        images=images,
        gt=gt,
        all_paths={(root / im["file_name"]).resolve() for im in data["images"]},
    )


def build_support_gt(image_ids: list[int], support_meta: dict, anns_by_image: dict,
                     categories: list[dict], to_query: dict[int, int]):
    images = [support_meta[i] for i in image_ids]
    anns = []
    for image_id in image_ids:
        for a in anns_by_image[image_id]:
            if a["category_id"] in to_query:
                anns.append({**a, "category_id": to_query[a["category_id"]]})
    return {
        "images": images,
        "categories": [{**c, "id": to_query[c["id"]]} for c in categories],
        "annotations": anns,
    }


def make_stratified_image_folds(image_ids: list[int], anns_by_image: dict, to_query: dict[int, int],
                                num_folds: int = 5) -> dict[int, int]:
    """Assign support images to K folds so rare classes are spread evenly across folds."""
    img_classes = {}
    class_counts = defaultdict(int)
    for img_id in image_ids:
        cs = {to_query[a["category_id"]] for a in anns_by_image[img_id]
              if a["category_id"] in to_query and a["bbox"][2] > 0 and a["bbox"][3] > 0}
        img_classes[img_id] = cs
        for c in cs:
            class_counts[c] += 1

    # Greedy assignment: order images by their rarest class first.
    ordered = sorted(
        image_ids,
        key=lambda i: (min((class_counts[c] for c in img_classes[i]), default=10**9), -len(img_classes[i]), i),
    )
    fold_sizes = [0] * num_folds
    fold_class_counts = [defaultdict(int) for _ in range(num_folds)]
    assignment = {}
    for img_id in ordered:
        cs = img_classes[img_id]
        # Pick fold minimizing sum of existing counts for this image's classes, tie-break by fold size.
        best_f = min(
            range(num_folds),
            key=lambda f: (
                sum(fold_class_counts[f][c] / max(class_counts[c], 1) for c in cs),
                fold_sizes[f],
                f,
            ),
        )
        assignment[img_id] = best_f
        fold_sizes[best_f] += 1
        for c in cs:
            fold_class_counts[best_f][c] += 1
    return assignment


def fit_single_svm(x: torch.Tensor, y: torch.Tensor, device: torch.device, args,
                   dino_weight: float | None = None, class_dim: int | None = None):
    x = x.float().to(device)
    mean, std = x.mean(0), x.std(0) + 1e-6
    if dino_weight is not None and class_dim is not None and x.shape[1] > class_dim:
        total = x.shape[1]
        std[:class_dim] *= math.sqrt(class_dim / ((1.0 - dino_weight) * total))
        std[class_dim:] *= math.sqrt((total - class_dim) / (dino_weight * total))
    z = (x - mean) / std
    variance = float(z.var(correction=0))
    gamma = 1.0 / (z.shape[1] * variance) if variance else 1.0
    fitted = fit_rbf(
        z, y.to(device), gamma=gamma, c=args.svm_c, device=device,
        max_iter=args.svm_max_iter, tol=args.svm_tol,
        cache_size_mb=args.svm_cache_size_mb, working_set_size=512,
    )
    return {"mean": mean.cpu(), "std": std.cpu(), **fitted}


def select_detections_multilabel(boxes, scores, top_k: int = 100, nms: float = 0.5, pre_top_k: int = 600):
    """Multi-label variant: keep top (patch, class) pairs without per-patch argmax, then per-class NMS & top_k."""
    flat = scores.reshape(-1)
    k = min(pre_top_k, flat.numel())
    vals, idx = torch.topk(flat, k)
    num_classes = scores.shape[1]
    patch_idx = idx // num_classes
    labels = idx % num_classes
    cand_boxes = boxes[patch_idx]
    keep = batched_nms(cand_boxes, vals, labels, nms)[:top_k]
    return cand_boxes[keep], vals[keep], labels[keep]


def score_cached_split(cache: list[dict], gt: dict, device: torch.device,
                       a: np.ndarray, b: np.ndarray, d: np.ndarray,
                       obj_power: float = 1.0, multi_label: bool = False) -> dict:
    """Evaluate per-class affine logit combination ``a*z + b*m + d`` on cached (logits, margins, obj, boxes)."""
    a_t = torch.as_tensor(a, dtype=torch.float32, device=device)[None, :]
    b_t = torch.as_tensor(b, dtype=torch.float32, device=device)[None, :]
    d_t = torch.as_tensor(d, dtype=torch.float32, device=device)[None, :]
    dets = []
    with torch.inference_mode():
        for rec in cache:
            logits = rec["logits"].to(device, dtype=torch.float32)
            margins = rec["margins"].to(device, dtype=torch.float32)
            obj = rec["obj"].to(device, dtype=torch.float32)
            if obj_power != 1.0:
                obj = obj.pow(obj_power)
            boxes = rec["boxes"].to(device, dtype=torch.float32)
            scores = torch.sigmoid(a_t * logits + b_t * margins + d_t) * obj[:, None]
            if multi_label:
                kb, ks, kl = select_detections_multilabel(boxes, scores)
            else:
                kb, ks, kl = select_detections(boxes, scores, threshold=0.0)
            if len(ks):
                kb_np = kb.cpu().numpy()
                ks_np = ks.cpu().numpy()
                kl_np = kl.cpu().numpy()
                img_id = rec["image_id"]
                for box, score, label in zip(kb_np, ks_np, kl_np):
                    x1, y1, x2, y2 = float(box[0]), float(box[1]), float(box[2]), float(box[3])
                    dets.append({
                        "image_id": img_id,
                        "category_id": int(label),
                        "bbox": [x1, y1, x2 - x1, y2 - y1],
                        "score": float(score),
                    })
    return metrics(gt, dets)


def compute_oof_logit_alignment(oof_cache: list[dict], alpha_vec: np.ndarray, alpha_ref: float,
                                mode: str = "zalign") -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Align per-class logits ``z_c + alpha_c * m_c`` to the distribution of ``z_c + alpha_ref * m_c``.

    Returns ``(a, b, d)`` such that ``a_c * z_c + b_c * m_c + d_c`` preserves the exact
    within-class ranking of ``z_c + alpha_c * m_c`` while matching the reference global-alpha
    scale and offset across classes (so varying alpha_c does not distort argmax or top-100).

    - ``zalign``: match mean and std across all support OOF proposals.
    - ``qalign``: match the 90th and 99.5th percentiles (the detection tail).
    """
    z_all = torch.cat([r["logits"].float() for r in oof_cache], dim=0)
    m_all = torch.cat([r["margins"].float() for r in oof_cache], dim=0)
    num_classes = z_all.shape[1]
    a_out = np.ones(num_classes, dtype=np.float32)
    b_out = alpha_vec.astype(np.float32).copy()
    d_out = np.zeros(num_classes, dtype=np.float32)
    for c in range(num_classes):
        ref = z_all[:, c] + alpha_ref * m_all[:, c]
        cur = z_all[:, c] + float(alpha_vec[c]) * m_all[:, c]
        if mode == "zalign":
            mu_r, sd_r = float(ref.mean()), float(ref.std())
            mu_c, sd_c = float(cur.mean()), float(cur.std())
            scale = (sd_r / sd_c) if (sd_r > 1e-6 and sd_c > 1e-6) else 1.0
            shift = mu_r - scale * mu_c
        elif mode == "qalign":
            q_r = torch.quantile(ref, torch.tensor([0.90, 0.995])).tolist()
            q_c = torch.quantile(cur, torch.tensor([0.90, 0.995])).tolist()
            span_r, span_c = q_r[1] - q_r[0], q_c[1] - q_c[0]
            scale = (span_r / span_c) if (span_r > 1e-6 and span_c > 1e-6) else 1.0
            shift = q_r[1] - scale * q_c[1]
        else:
            raise ValueError(f"Unknown alignment mode: {mode}")
        a_out[c] = scale
        b_out[c] = scale * float(alpha_vec[c])
        d_out[c] = shift
    return a_out, b_out, d_out


def fit_oof_logistic_calibration(
    oof_cache: list[dict],
    anns_by_image: dict,
    to_query: dict[int, int],
    num_classes: int,
    alpha_prior: float,
    mode: str = "1d",
    reg_lambda: float = 2.0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Fit regularized OOF logistic calibration per class on support OOF proposals.

    mode == "1d": logit = z + b_c * m, L2 prior on (b_c - alpha_prior)^2.
    mode == "3d": logit = a_c * z + b_c * m + d_c, L2 prior toward (1, alpha_prior, 0).
    """
    a_out = np.ones(num_classes, dtype=np.float32)
    b_out = np.full(num_classes, alpha_prior, dtype=np.float32)
    d_out = np.zeros(num_classes, dtype=np.float32)

    pos_z = [[] for _ in range(num_classes)]
    pos_m = [[] for _ in range(num_classes)]
    neg_z = [[] for _ in range(num_classes)]
    neg_m = [[] for _ in range(num_classes)]

    rng = torch.Generator().manual_seed(123)
    for rec in oof_cache:
        img_id = rec["image_id"]
        boxes = rec["boxes"].float()
        logits = rec["logits"].float()
        margins = rec["margins"].float()
        obj = rec["obj"].float()
        anns = [a for a in anns_by_image[img_id] if a["category_id"] in to_query and a["bbox"][2] > 0 and a["bbox"][3] > 0]
        gt = torch.tensor([[x, y, x + w, y + h] for x, y, w, h in (a["bbox"] for a in anns)],
                          dtype=torch.float32).reshape(-1, 4)
        gt_labels = torch.tensor([to_query[a["category_id"]] for a in anns], dtype=torch.long)
        ious = box_iou(boxes, gt) if len(gt) else torch.zeros((len(boxes), 0))
        base_scores = torch.sigmoid(logits + alpha_prior * margins) * obj[:, None]

        for c in range(num_classes):
            own = ious[:, gt_labels == c]
            if own.shape[1]:
                max_iou = own.max(1).values
                p_idx = (max_iou >= 0.5).nonzero()[:, 0]
                n_elig = (max_iou < 0.3).nonzero()[:, 0]
            else:
                p_idx = torch.empty(0, dtype=torch.long)
                n_elig = torch.arange(len(boxes))
            if len(p_idx):
                pos_z[c].append(logits[p_idx, c])
                pos_m[c].append(margins[p_idx, c])
            if len(n_elig):
                # Take top-25 hardest by prior score + 25 random negatives per image.
                s_n = base_scores[n_elig, c]
                k_hard = min(25, len(n_elig))
                hard = n_elig[s_n.argsort(descending=True)[:k_hard]]
                perm = torch.randperm(len(n_elig), generator=rng)[:min(25, len(n_elig))]
                easy = n_elig[perm]
                n_pick = torch.cat([hard, easy]).unique()
                neg_z[c].append(logits[n_pick, c])
                neg_m[c].append(margins[n_pick, c])

    for c in range(num_classes):
        if not pos_z[c] or not neg_z[c]:
            continue
        pz, pm = torch.cat(pos_z[c]), torch.cat(pos_m[c])
        nz, nm = torch.cat(neg_z[c]), torch.cat(neg_m[c])
        if len(pz) < 3 or len(nz) < 10:
            continue
        z_vec = torch.cat([pz, nz])
        m_vec = torch.cat([pm, nm])
        y_vec = torch.cat([torch.ones_like(pz), torch.zeros_like(nz)])
        # Balanced weights so sum(pos) = sum(neg) = 0.5 * total effective weight.
        w_pos = 0.5 / len(pz)
        w_neg = 0.5 / len(nz)
        weights = torch.cat([torch.full_like(pz, w_pos), torch.full_like(nz, w_neg)])
        # Scale regularization inversely with number of positives (more positives -> trust data more).
        eff_reg = reg_lambda / max(len(pz), 1)

        if mode == "1d":
            b_param = torch.tensor([alpha_prior], dtype=torch.float32, requires_grad=True)
            opt = torch.optim.LBFGS([b_param], lr=1.0, max_iter=50, line_search_fn="strong_wolfe")

            def closure():
                opt.zero_grad()
                pred = z_vec + b_param * m_vec
                loss = (F.binary_cross_entropy_with_logits(pred, y_vec, reduction="none") * weights).sum()
                reg = 0.5 * eff_reg * ((b_param - alpha_prior) / max(alpha_prior, 1.0)) ** 2
                total = loss + reg
                total.backward()
                return total

            opt.step(closure)
            b_out[c] = float(b_param.detach().clamp(0.0, 16.0).item())
        elif mode == "3d":
            params = torch.tensor([1.0, alpha_prior, 0.0], dtype=torch.float32, requires_grad=True)
            opt = torch.optim.LBFGS([params], lr=1.0, max_iter=50, line_search_fn="strong_wolfe")

            def closure():
                opt.zero_grad()
                pred = params[0] * z_vec + params[1] * m_vec + params[2]
                loss = (F.binary_cross_entropy_with_logits(pred, y_vec, reduction="none") * weights).sum()
                reg = 0.5 * eff_reg * (
                    (params[0] - 1.0) ** 2
                    + ((params[1] - alpha_prior) / max(alpha_prior, 1.0)) ** 2
                    + 0.25 * (params[2] ** 2)
                )
                total = loss + reg
                total.backward()
                return total

            opt.step(closure)
            p = params.detach()
            a_out[c] = float(p[0].clamp(0.1, 3.0).item())
            b_out[c] = float(p[1].clamp(0.0, 16.0).item())
            d_out[c] = float(p[2].clamp(-6.0, 6.0).item())

    return a_out, b_out, d_out


def spearman_corr(x: list[float], y: list[float]) -> float | None:
    if len(x) < 3:
        return None
    xa = np.asarray(x, dtype=np.float64)
    ya = np.asarray(y, dtype=np.float64)
    if np.std(xa) < 1e-12 or np.std(ya) < 1e-12:
        return None
    rx = np.argsort(np.argsort(xa)).astype(np.float64)
    ry = np.argsort(np.argsort(ya)).astype(np.float64)
    return float(np.corrcoef(rx, ry)[0, 1])


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--preset", choices=sorted(PRESETS), required=True)
    parser.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    parser.add_argument("--support-images", type=int, default=5)
    parser.add_argument("--owl-model", choices=["base", "large"], default="base")
    parser.add_argument("--owl-backend", choices=["trt", "torch"], default="trt")
    parser.add_argument("--trt-dir", type=Path, default=Path("trt_engines"))
    parser.add_argument("--trt-suffix", default="_sm120")
    parser.add_argument("--dino-model", default=None, help="Optional DINO model (e.g. dinov2_vitl14) for OWL+DINO.")
    parser.add_argument("--dino-long-side", type=int, default=None)
    parser.add_argument("--dino-weight", type=float, default=0.25)
    parser.add_argument("--folds", type=int, default=5)
    parser.add_argument("--svm-c", type=float, default=1.0)
    parser.add_argument("--svm-max-iter", type=int, default=300)
    parser.add_argument("--svm-tol", type=float, default=1e-3)
    parser.add_argument("--svm-cache-size-mb", type=float, default=256)
    parser.add_argument("--limit", type=int, default=None, help="Smoke test: limit dev/test images.")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    preset = PRESETS[args.preset]
    blur = preset["blur"] if args.owl_model == "base" else 0.0
    dino_long_side = args.dino_long_side or preset["dino_long_side"]
    device = torch.device(args.device)
    torch.backends.cuda.matmul.allow_fp16_accumulation = True
    torch.set_float32_matmul_precision("high")

    full = json.loads(Path(preset["annotations"]).read_text())
    categories = sorted(full["categories"], key=lambda c: c["id"])
    to_query = {c["id"]: i for i, c in enumerate(categories)}
    names = [c["name"] for c in categories]
    num_classes = len(names)
    queries = [
        preset["query_template"].format(name=n.strip().lower().replace("-", " ").replace("_", " "))
        for n in names
    ]
    support_root = Path(preset["support_image_root"])
    support_meta = {im["id"]: im for im in full["images"]}
    anns_by_image = defaultdict(list)
    for ann in full["annotations"]:
        anns_by_image[ann["image_id"]].append(ann)

    if preset.get("split_val_counts"):
        n_dev, n_test = preset["split_val_counts"]
        val_data = json.loads(Path(preset["dev_annotations"]).read_text())
        all_ids = sorted(im["id"] for im in val_data["images"])
        rng_split = random.Random(0)
        rng_split.shuffle(all_ids)
        dev_ids = set(all_ids[:n_dev])
        test_ids = set(all_ids[n_dev:n_dev + n_test])
        dev_spec = load_eval_split(preset["dev_annotations"], preset["dev_image_root"], categories, to_query,
                                   args.limit, image_ids_subset=dev_ids)
        test_spec = load_eval_split(preset["test_annotations"], preset["test_image_root"], categories, to_query,
                                    args.limit, image_ids_subset=test_ids)
    else:
        dev_spec = load_eval_split(preset["dev_annotations"], preset["dev_image_root"], categories, to_query, args.limit)
        test_spec = load_eval_split(preset["test_annotations"], preset["test_image_root"], categories, to_query, args.limit)

    excluded_paths = dev_spec["all_paths"] | test_spec["all_paths"]
    excluded = {
        im["id"] for im in full["images"]
        if (support_root / im["file_name"]).resolve() in excluded_paths
    }
    by_class = defaultdict(set)
    for image_id, anns in anns_by_image.items():
        if image_id in excluded or any(a.get("iscrowd", 0) for a in anns):
            continue
        for a in anns:
            if a["category_id"] in to_query and a["bbox"][2] > 0 and a["bbox"][3] > 0:
                by_class[a["category_id"]].add(image_id)

    support_sets = {}
    if preset["support_manifest"]:
        manifest = json.loads(Path(preset["support_manifest"]).read_text())
        eligible = set().union(*by_class.values())
        for seed in args.seeds:
            ids = sorted(manifest[str(seed)])
            if set(ids) - eligible:
                # Filter out only if dev/test overlap exists
                overlap = set(ids) & excluded
                if overlap:
                    raise ValueError(f"Support manifest seed {seed} overlaps eval sets: {len(overlap)} images")
            support_sets[seed] = ids
    else:
        for seed in args.seeds:
            rng, chosen = random.Random(seed), set()
            for c in categories:
                pool = sorted(by_class[c["id"]])
                chosen.update(rng.sample(pool, min(args.support_images, len(pool))))
            support_sets[seed] = sorted(chosen)

    # Load model on fast path.
    if args.owl_backend == "trt":
        stem = f"{args.owl_model}{args.trt_suffix}"
        model = OwlV2TRT(
            engine_path=args.trt_dir / f"owlv2_vis_{stem}.engine",
            heads_engine_path=args.trt_dir / f"owlv2_heads_{stem}.engine",
            detector_engine_path=args.trt_dir / f"owlv2_padfree_{stem}.engine",
            model_type=args.owl_model,
            build_missing=False,
        ).eval().to(device)
        model.set_preprocessing(pad_drop=True, blur=blur)
        model.prepare_trt_detector()
    else:
        model = OwlV2(args.owl_model).eval().to(device)
        model.set_preprocessing(pad_drop=True, blur=blur)
        model.vision_model.encoder = torch.compile(model.vision_model.encoder)

    tokens = tokenize(queries, context_length=16, truncate=True).to(device)
    with torch.inference_mode():
        query_embeds, query_mask = model.encode_detection_queries(tokens, tokens == 0)

    dino = None
    if args.dino_model:
        dino = DinoRegions(args.dino_model, dino_long_side, device, backend="trt",
                           trt_dir=args.trt_dir, roi_backend="triton")

    @torch.inference_mode()
    def extract_image(path: Path):
        with Image.open(path) as im:
            image = im.convert("RGB")
        with torch.autocast(device.type, dtype=torch.float16):
            pixels = model.preprocess_image([image], device=device)
            logits, objectness, boxes, embeds, _ = model.forward_object_detection_from_embeddings(
                pixels, query_embeds, query_mask
            )
        boxes = model.postprocess_boxes(boxes.float(), [(image.height, image.width)])[0]
        embeds = embeds[0].float()
        if dino is not None:
            pooled = dino(image, boxes)
            d2 = dino_block("d2", pooled)
            embeds = torch.cat([embeds, d2], dim=1)
        return embeds, logits[0].float(), torch.sigmoid(objectness[0].float()), objectness[0].float(), boxes

    class_dim = model.text_dim

    # Pre-extract dev and test proposals once? Keeping embeds for 800 images could be ~1-2 GB;
    # instead, extract per-image features for all unique support images + dev + test cleanly!
    # Wait: dev + test embeds for base (512-d fp16) across 800 images is ~800 * 2800 * 512 * 2B = 2.3 GB.
    # For DINO (3584-d) it would be 16 GB, so if DINO is on we stream eval per seed (or score all seeds at once!).
    # Best pattern: fit all seeds first (keeping only compact SVMs on GPU), then stream dev & test ONCE!
    t0 = time.perf_counter()

    # Cache unique support images across seeds so repeated support images aren't re-extracted.
    all_support_ids = sorted({i for ids in support_sets.values() for i in ids})
    print(f"[{args.preset}] Extracting {len(all_support_ids)} unique support images...", flush=True)
    support_raw = {}
    for img_id in tqdm(all_support_ids, desc="extract support"):
        meta = support_meta[img_id]
        embeds, logits, obj_prob, obj_logit, boxes = extract_image(support_root / meta["file_name"])
        support_raw[img_id] = {
            "embeds": embeds.half().cpu(),
            "logits": logits.half().cpu(),
            "obj": obj_prob.half().cpu(),
            "obj_logit": obj_logit.half().cpu(),
            "boxes": boxes.cpu(),
        }

    # For each seed: sample support proposals, fit full SVMs, and fit K-fold OOF SVMs.
    seed_state = {}
    for seed in args.seeds:
        support_ids = support_sets[seed]
        rng = torch.Generator().manual_seed(0)
        per_img_picks = {}
        for img_id in support_ids:
            rec = support_raw[img_id]
            anns = [a for a in anns_by_image[img_id]
                    if a["category_id"] in to_query and a["bbox"][2] > 0 and a["bbox"][3] > 0]
            gt_boxes = torch.tensor([[x, y, x + w, y + h] for x, y, w, h in (a["bbox"] for a in anns)],
                                    dtype=torch.float32).reshape(-1, 4)
            labels = [to_query[a["category_id"]] for a in anns]
            props = (
                rec["embeds"].to(device, dtype=torch.float32),
                rec["logits"].to(device, dtype=torch.float32),
                rec["obj_logit"].to(device, dtype=torch.float32),
                rec["boxes"].to(device, dtype=torch.float32),
            )
            states = sample_proposals(props, gt_boxes.to(device), labels, num_classes, rng,
                                      hard_negatives=50, random_negatives=50)
            picks = []
            for s in states:
                idx = torch.cat((s["positive"], s["hard"], s["easy"])).cpu()
                y = torch.cat((torch.ones(len(s["positive"])), torch.zeros(len(s["hard"]) + len(s["easy"])))).to(torch.int8)
                picks.append((idx, y))
            per_img_picks[img_id] = picks

        def fit_bank(train_ids: list[int]):
            svms = []
            for c in range(num_classes):
                xs, ys = [], []
                for img_id in train_ids:
                    idx, y = per_img_picks[img_id][c]
                    if len(idx):
                        xs.append(support_raw[img_id]["embeds"][idx])
                        ys.append(y)
                if not xs:
                    svms.append(None)
                    continue
                y_cat = torch.cat(ys)
                if y_cat.min() == y_cat.max():
                    svms.append(None)
                    continue
                x_cat = torch.cat(xs)
                svms.append(fit_single_svm(
                    x_cat, y_cat, device, args,
                    dino_weight=args.dino_weight if dino is not None else None,
                    class_dim=class_dim,
                ))
            return RBFScorer(svms, device), svms

        t_fit = time.perf_counter()
        full_scorer, full_svms = fit_bank(support_ids)
        full_fit_s = time.perf_counter() - t_fit

        # K-fold OOF on support images
        t_oof = time.perf_counter()
        fold_map = make_stratified_image_folds(support_ids, anns_by_image, to_query, num_folds=args.folds)
        oof_cache = []
        for f in range(args.folds):
            val_ids = [i for i in support_ids if fold_map[i] == f]
            train_ids = [i for i in support_ids if fold_map[i] != f]
            if not val_ids or not train_ids:
                continue
            fold_scorer, _ = fit_bank(train_ids)
            with torch.inference_mode():
                for img_id in val_ids:
                    rec = support_raw[img_id]
                    emb = rec["embeds"].to(device, dtype=torch.float32)
                    m_oof = fold_scorer(emb).half().cpu()
                    oof_cache.append({
                        "image_id": img_id,
                        "logits": rec["logits"],
                        "margins": m_oof,
                        "obj": rec["obj"],
                        "boxes": rec["boxes"],
                    })
            del fold_scorer
        oof_fit_s = time.perf_counter() - t_oof
        print(f"seed {seed}: full SVM {full_fit_s:.1f}s, {args.folds}-fold OOF {oof_fit_s:.1f}s "
              f"({len(support_ids)} imgs)", flush=True)

        support_gt = build_support_gt(support_ids, support_meta, anns_by_image, categories, to_query)
        seed_state[seed] = {
            "scorer": full_scorer,
            "oof_cache": oof_cache,
            "support_gt": support_gt,
            "support_ids": support_ids,
        }

    # Free raw support embeddings before eval streaming.
    del support_raw
    torch.cuda.empty_cache()

    # Stream dev & test ONCE across all seeds, caching only compact (logits, margins, obj, boxes).
    eval_caches = {split: {seed: [] for seed in args.seeds} for split in ("dev", "test")}
    for split, spec in (("dev", dev_spec), ("test", test_spec)):
        for img in tqdm(spec["images"], desc=f"extract+score {split}"):
            embeds, logits, obj_prob, _, boxes = extract_image(spec["root"] / img["file_name"])
            logits_cpu = logits.half().cpu()
            obj_cpu = obj_prob.half().cpu()
            boxes_cpu = boxes.cpu()
            with torch.inference_mode():
                for seed in args.seeds:
                    m = seed_state[seed]["scorer"](embeds).half().cpu()
                    eval_caches[split][seed].append({
                        "image_id": img["id"],
                        "logits": logits_cpu,
                        "margins": m,
                        "obj": obj_cpu,
                        "boxes": boxes_cpu,
                    })

    # Free models/scorers from GPU memory now that all logits & margins are cached.
    for seed in args.seeds:
        del seed_state[seed]["scorer"]
    del model, dino
    torch.cuda.empty_cache()

    # Now evaluate all global alphas, oracles, and support-only per-class methods!
    ones = np.ones(num_classes, dtype=np.float32)
    zeros = np.zeros(num_classes, dtype=np.float32)

    all_results = {split: defaultdict(dict) for split in ("dev", "test")}
    diagnostics = {}

    for seed in args.seeds:
        oof_cache = seed_state[seed]["oof_cache"]
        support_gt = seed_state[seed]["support_gt"]
        dev_cache = eval_caches["dev"][seed]
        test_cache = eval_caches["test"][seed]

        # 1. Sweep global alphas on OOF support, dev, and test.
        oof_global_res = {}
        dev_global_res = {}
        test_global_res = {}
        for alpha in ALPHAS:
            a_vec = np.full(num_classes, alpha, dtype=np.float32)
            oof_global_res[alpha] = score_cached_split(oof_cache, support_gt, device, ones, a_vec, zeros)
            dev_global_res[alpha] = score_cached_split(dev_cache, dev_spec["gt"], device, ones, a_vec, zeros)
            test_global_res[alpha] = score_cached_split(test_cache, test_spec["gt"], device, ones, a_vec, zeros)
            tag = f"global_a{alpha:g}"
            all_results["dev"][tag][seed] = dev_global_res[alpha]
            all_results["test"][tag][seed] = test_global_res[alpha]

        best_global_dev = max(ALPHAS, key=lambda a: dev_global_res[a]["map"])
        best_global_oof = max(ALPHAS, key=lambda a: oof_global_res[a]["map"])
        best_global_test = max(ALPHAS, key=lambda a: test_global_res[a]["map"])

        # Per-class AP matrices [C, len(ALPHAS)]
        def per_class_best(res_by_alpha, fallback_alpha):
            best_a = np.full(num_classes, fallback_alpha, dtype=np.float32)
            best_ap = np.zeros(num_classes, dtype=np.float32)
            ref_ap = np.zeros(num_classes, dtype=np.float32)
            for c, name in enumerate(names):
                r_ap = res_by_alpha[fallback_alpha]["per_class"].get(name)
                if r_ap is None:
                    continue
                ref_ap[c] = r_ap
                vals = [(res_by_alpha[a]["per_class"].get(name), a) for a in ALPHAS]
                vals = [(v, a) for v, a in vals if v is not None]
                if not vals:
                    continue
                # Tie-break closest to fallback_alpha
                max_v = max(v for v, _ in vals)
                tied = [a for v, a in vals if v >= max_v - 1e-6]
                best_a[c] = min(tied, key=lambda a: abs(a - fallback_alpha))
                best_ap[c] = max_v
            return best_a, best_ap, ref_ap

        oof_a_best, oof_ap_best, oof_ap_ref = per_class_best(oof_global_res, best_global_oof)
        dev_a_best, dev_ap_best, dev_ap_ref = per_class_best(dev_global_res, best_global_dev)
        test_a_best, test_ap_best, test_ap_ref = per_class_best(test_global_res, best_global_dev)

        zs_sup_ap = np.array([
            oof_global_res[0.0]["per_class"].get(name) or 0.0 for name in names
        ], dtype=np.float32)
        zs_sup_mean = float(zs_sup_ap.mean())

        # Theoretical independent per-class oracle on test (upper bound ignoring cross-class coupling)
        valid_test_c = [c for c, name in enumerate(names) if test_global_res[0.0]["per_class"].get(name) is not None]
        oracle_test_indep_map = float(np.mean([test_ap_best[c] for c in valid_test_c]))
        oracle_dev_indep_map = float(np.mean([
            dev_ap_best[c] for c, name in enumerate(names) if dev_global_res[0.0]["per_class"].get(name) is not None
        ]))

        # Build all candidate (a, b, d) arms to evaluate jointly on dev & test!
        arms: dict[str, tuple[np.ndarray, np.ndarray, np.ndarray]] = {}

        def add_alpha_arm(tag: str, alpha_vec: np.ndarray, ref_alpha: float, align: bool = False):
            arms[tag] = (ones, alpha_vec.astype(np.float32), zeros)
            if align:
                arms[f"{tag}_zalign"] = compute_oof_logit_alignment(oof_cache, alpha_vec, ref_alpha, "zalign")
                arms[f"{tag}_qalign"] = compute_oof_logit_alignment(oof_cache, alpha_vec, ref_alpha, "qalign")

        # Baselines (dev-picked global and OOF-picked global)
        add_alpha_arm("global_dev_best", np.full(num_classes, best_global_dev), best_global_dev)
        add_alpha_arm("oof_global", np.full(num_classes, best_global_oof), best_global_oof)

        # Oracles & dev-selected per-class upper bounds
        add_alpha_arm("oracle_test_joint", test_a_best, best_global_dev, align=True)
        add_alpha_arm("dev_per_class", dev_a_best, best_global_dev, align=True)
        add_alpha_arm("dev_shrunk_0.5", 0.5 * best_global_dev + 0.5 * dev_a_best, best_global_dev, align=True)
        dev_m02 = np.where((dev_ap_best - dev_ap_ref) > 0.02, dev_a_best, best_global_dev)
        add_alpha_arm("dev_margin_0.02", dev_m02, best_global_dev, align=True)

        # Honest support-only Method A: Zero-shot support AP heuristics
        add_alpha_arm("zs_ap_8to1", np.clip(8.0 * (1.0 - 1.5 * zs_sup_ap), 1.0, 8.0), best_global_oof, align=True)
        add_alpha_arm("zs_ap_exp", np.clip(10.0 * np.exp(-3.5 * zs_sup_ap), 0.5, 12.0), best_global_oof, align=True)
        # Anchored around OOF global alpha, tilting up for weak ZS classes and down for strong ZS classes
        for slope in (1.0, 2.0, 3.0):
            tilted = np.clip(best_global_oof * np.exp(slope * (zs_sup_mean - zs_sup_ap)), 0.5, 16.0)
            add_alpha_arm(f"zs_tilt_s{slope:g}", tilted, best_global_oof, align=(slope == 2.0))

        # Honest support-only Method B: OOF support AP per-class
        add_alpha_arm("oof_per_class", oof_a_best, best_global_oof, align=True)
        for beta in (0.25, 0.5, 0.75):
            add_alpha_arm(f"oof_shrunk_{beta:g}", (1.0 - beta) * best_global_oof + beta * oof_a_best,
                          best_global_oof, align=(beta in (0.25, 0.5)))
        for delta in (0.02, 0.05):
            gated = np.where((oof_ap_best - oof_ap_ref) > delta, oof_a_best, best_global_oof)
            add_alpha_arm(f"oof_margin_{delta:g}", gated, best_global_oof, align=True)

        # Honest support-only Method C: OOF regularized 3D Platt calibration
        for reg in (5.0, 20.0):
            a3, b3, d3 = fit_oof_logistic_calibration(
                oof_cache, anns_by_image, to_query, num_classes, best_global_oof, mode="3d", reg_lambda=reg
            )
            arms[f"oof_platt3d_r{reg:g}"] = (a3, b3, d3)

        # Score every arm on dev and test
        ml_tags = {
            "global_dev_best", "oof_global",
            "oracle_test_joint", "oracle_test_joint_qalign",
            "dev_per_class", "dev_per_class_qalign",
            "dev_shrunk_0.5", "dev_shrunk_0.5_qalign",
            "oof_per_class_qalign", "oof_shrunk_0.25_qalign", "oof_shrunk_0.5_qalign",
        }
        for tag, (a_v, b_v, d_v) in arms.items():
            all_results["dev"][tag][seed] = score_cached_split(dev_cache, dev_spec["gt"], device, a_v, b_v, d_v)
            all_results["test"][tag][seed] = score_cached_split(test_cache, test_spec["gt"], device, a_v, b_v, d_v)
            if tag in ml_tags:
                all_results["dev"][f"ml|{tag}"][seed] = score_cached_split(
                    dev_cache, dev_spec["gt"], device, a_v, b_v, d_v, multi_label=True)
                all_results["test"][f"ml|{tag}"][seed] = score_cached_split(
                    test_cache, test_spec["gt"], device, a_v, b_v, d_v, multi_label=True)

        # Record independent ceiling explicitly
        all_results["dev"]["oracle_dev_indep"][seed] = {"map": oracle_dev_indep_map}
        all_results["test"]["oracle_test_indep"][seed] = {"map": oracle_test_indep_map}

        # Correlations & per-class table for seed
        corr_zs_test = spearman_corr([zs_sup_ap[c] for c in valid_test_c], [test_a_best[c] for c in valid_test_c])
        corr_oof_test = spearman_corr([oof_a_best[c] for c in valid_test_c], [test_a_best[c] for c in valid_test_c])
        corr_dev_test = spearman_corr([dev_a_best[c] for c in valid_test_c], [test_a_best[c] for c in valid_test_c])

        per_class_diag = []
        for c, name in enumerate(names):
            per_class_diag.append({
                "name": name,
                "zs_sup_ap": round(float(zs_sup_ap[c]), 4),
                "oof_alpha": float(oof_a_best[c]),
                "dev_alpha": float(dev_a_best[c]),
                "test_alpha": float(test_a_best[c]),
                "test_ap_global_dev": round(float(test_ap_ref[c]), 4),
                "test_ap_oracle_indep": round(float(test_ap_best[c]), 4),
                "delta_oracle": round(float(test_ap_best[c] - test_ap_ref[c]), 4),
            })

        diagnostics[seed] = {
            "best_global_oof": best_global_oof,
            "best_global_dev": best_global_dev,
            "best_global_test": best_global_test,
            "spearman_zs_sup_vs_test_alpha": corr_zs_test,
            "spearman_oof_vs_test_alpha": corr_oof_test,
            "spearman_dev_vs_test_alpha": corr_dev_test,
            "per_class": per_class_diag,
        }

    # Summarize across seeds
    def summarize(split: str):
        out = {}
        for tag, per_seed in all_results[split].items():
            row = {"per_seed": {str(s): m for s, m in per_seed.items()}}
            for k in ("map", "map_50", "map_75", "map_small", "map_medium", "map_large"):
                vals = [m[k] for m in per_seed.values() if k in m and m[k] is not None]
                if vals:
                    row[f"mean_{k}"] = float(np.mean(vals))
            out[tag] = row
        return out

    summary = {"dev": summarize("dev"), "test": summarize("test")}

    # Print clean report
    ref_dev_test_map = summary["test"]["global_dev_best"]["mean_map"]
    ref_a8_test_map = summary["test"]["global_a8"]["mean_map"]
    print(f"\n==================== {args.preset.upper()} (owlv2-{args.owl_model}"
          + (f" + {args.dino_model}" if args.dino_model else "")
          + f", {len(args.seeds)} seeds) ====================")
    print("OOF/dev/test best global alphas per seed:",
          [(s, diagnostics[s]["best_global_oof"], diagnostics[s]["best_global_dev"], diagnostics[s]["best_global_test"])
           for s in args.seeds])
    print("Spearman corr with test optimal alpha (zs_sup / oof / dev):",
          [(s,
            round(diagnostics[s]["spearman_zs_sup_vs_test_alpha"] or 0.0, 3),
            round(diagnostics[s]["spearman_oof_vs_test_alpha"] or 0.0, 3),
            round(diagnostics[s]["spearman_dev_vs_test_alpha"] or 0.0, 3))
           for s in args.seeds])

    order = [
        "global_a0", "global_a1", "global_a2", "global_a4", "global_a6", "global_a8", "global_a12", "global_a16",
        "global_dev_best", "oof_global",
        "oracle_test_indep", "oracle_test_joint", "oracle_test_joint_zalign", "oracle_test_joint_qalign",
        "dev_per_class", "dev_per_class_zalign", "dev_per_class_qalign",
        "dev_shrunk_0.5", "dev_shrunk_0.5_zalign", "dev_shrunk_0.5_qalign",
        "dev_margin_0.02", "dev_margin_0.02_zalign", "dev_margin_0.02_qalign",
        "zs_ap_8to1", "zs_ap_8to1_zalign", "zs_ap_8to1_qalign",
        "zs_ap_exp", "zs_ap_exp_zalign", "zs_ap_exp_qalign",
        "zs_tilt_s1", "zs_tilt_s2", "zs_tilt_s2_zalign", "zs_tilt_s2_qalign", "zs_tilt_s3",
        "oof_per_class", "oof_per_class_zalign", "oof_per_class_qalign",
        "oof_shrunk_0.25", "oof_shrunk_0.25_zalign", "oof_shrunk_0.25_qalign",
        "oof_shrunk_0.5", "oof_shrunk_0.5_zalign", "oof_shrunk_0.5_qalign",
        "oof_shrunk_0.75",
        "oof_margin_0.02", "oof_margin_0.02_zalign", "oof_margin_0.02_qalign",
        "oof_margin_0.05", "oof_margin_0.05_zalign", "oof_margin_0.05_qalign",
        "oof_platt3d_r5", "oof_platt3d_r20",
        "ml|global_dev_best", "ml|oof_global",
        "ml|oracle_test_joint", "ml|oracle_test_joint_qalign",
        "ml|dev_per_class", "ml|dev_per_class_qalign",
        "ml|dev_shrunk_0.5", "ml|dev_shrunk_0.5_qalign",
        "ml|oof_per_class_qalign", "ml|oof_shrunk_0.25_qalign", "ml|oof_shrunk_0.5_qalign",
    ]
    print(f"\n{'arm':26s} | {'dev mAP':>8s} | {'test mAP':>8s} | {'Δ vs devGlob':>12s} | {'Δ vs a8':>8s} | per-seed test")
    print("-" * 105)
    for tag in order:
        if tag not in summary["test"]:
            continue
        dm = summary["dev"][tag]["mean_map"] if tag in summary["dev"] else float("nan")
        tm = summary["test"][tag]["mean_map"]
        d_glob = tm - ref_dev_test_map
        d_a8 = tm - ref_a8_test_map
        ps = " ".join(f"{summary['test'][tag]['per_seed'][str(s)]['map']:.4f}" for s in args.seeds)
        print(f"{tag:26s} | {dm:8.4f} | {tm:8.4f} | {d_glob:+12.4f} | {d_a8:+8.4f} | {ps}")

    # Show top-10 classes with largest oracle headroom on seed 0
    print("\nTop 10 classes by test oracle headroom (seed 0):")
    s0 = sorted(diagnostics[args.seeds[0]]["per_class"], key=lambda r: -r["delta_oracle"])[:10]
    for r in s0:
        print(f"  {r['name']:28s} zs_sup={r['zs_sup_ap']:.3f}  a_oof={r['oof_alpha']:4.1f}  "
              f"a_dev={r['dev_alpha']:4.1f}  a_test={r['test_alpha']:4.1f}  "
              f"AP={r['test_ap_global_dev']:.3f}->{r['test_ap_oracle_indep']:.3f} ({r['delta_oracle']:+.3f})")

    payload = {
        "protocol": {
            "preset": args.preset,
            "owl_model": args.owl_model,
            "owl_backend": args.owl_backend,
            "blur": blur,
            "pad_drop": True,
            "dino_model": args.dino_model,
            "dino_long_side": dino_long_side if args.dino_model else None,
            "dino_weight": args.dino_weight if args.dino_model else None,
            "seeds": args.seeds,
            "support_images": args.support_images,
            "folds": args.folds,
            "alphas": ALPHAS,
            "limit": args.limit,
            "elapsed_seconds": time.perf_counter() - t0,
            "gpu": torch.cuda.get_device_name(device),
        },
        "diagnostics": {str(k): v for k, v in diagnostics.items()},
        "results": summary,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(payload, indent=1, allow_nan=False) + "\n")
    print(f"\nWrote {args.output} ({payload['protocol']['elapsed_seconds']:.1f}s)")


if __name__ == "__main__":
    main()
