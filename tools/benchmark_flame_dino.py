"""FLAME with DINOv2 region features pooled under each OWLv2 proposal.

For every OWLv2 proposal box, DINOv2 (run on the whole image) is ROI-aligned
into a 2x2 grid of patch features. Classifiers are fitted on the same support
rows (IoU >= 0.7 positives, 50 hard + 50 random negatives per image and query)
for several feature sets, and every variant is scored on identical proposals:

* ``class``: the original FLAME SVM on OWLv2's class embeddings (512-d base, 768-d large) (control).
* ``d1`` / ``d2``: an SVM on L2-normalized DINO features, mean-pooled (768-d)
  or the flattened 2x2 grid (3072-d). Alone they replace the OWL margin.
* ``late_d{1,2}_b{beta}``: a second SVM, margin ``m_class + beta * m_dino``.
* ``cat{1,2}_w{w}``: one SVM on [class | dino], DINO block weight ``w`` after
  per-channel standardization (as ``Flame``'s ``combined`` mode).

``<svm>+hnm`` (``--mine``): hard-negative mining. After the first fit, the
support images are scored again and every negative (IoU < 0.3 with the class's
boxes) that the fitted SVM puts inside the margin (``m > -1``, at most
``--mine-per-image`` per image and class, highest margin first) joins the
negatives; the SVM is then refitted. Negatives outside the margin cannot change
the solution, so only violators are added.

``<svm>+rotsup`` (``--rot-support``): the same SVM fitted on the support images
as they are plus rotated by 90/180/270 degrees (boxes rotated with them).
``--tta rot`` scores every eval image in those four views, maps boxes back and
fuses the views per (image, class) by WBF ``model_avg`` at IoU 0.55, top 100
(``dior_flame_tta.py``'s rule); results are reported for ``identity`` and ``rot``.

Scores are ``sigmoid(zs_logit + alpha * margin) * sigmoid(objectness)``; with
``--alphas`` every variant is scored at each alpha in the same pass. OWLv2
runs the torch path with padding drop and fp16 accumulation (the padding-free
TensorRT engine returns no class embeddings); support and eval share it. SVMs
use the exact torch backend. Feature rows stay in memory. ``--dino-backend trt``
builds or reuses a DINOv2 engine in ``--dino-trt-dir``. ``--dino-roi-backend triton``
accelerates adaptive 2x2 pooling on CUDA.

    .venv/bin/python tools/benchmark_flame_dino.py --preset coco --output logs/flame_dino/coco.json
    .venv/bin/python tools/benchmark_flame_dino.py --preset dior --output logs/flame_dino/dior.json
    .venv/bin/python tools/benchmark_flame_dino.py --preset dior --dino-backend trt --output logs/flame_dino/dior_trt.json
"""

from __future__ import annotations

import argparse
import os as _os

_os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
import json
import math
import os
import random
import sys
import time
from collections import defaultdict
from multiprocessing import get_context
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from torchvision.ops import box_iou, roi_align
from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).resolve().parent))
from benchmark_flame_features import metrics  # noqa: E402
from dior_flame_tta import VIEW_SETS, fuse_rows, map_boxes, view_image  # noqa: E402

from OWLv2torch import OwlV2  # noqa: E402
from OWLv2torch.torch_version.flame import select_detections  # noqa: E402
from OWLv2torch.torch_version.flame_sampling import sample_proposals  # noqa: E402
from OWLv2torch.torch_version.flame_svm import RBFScorer, fit_rbf, sum_rbf_margin  # noqa: E402
from OWLv2torch.utils.tokenizer import tokenize  # noqa: E402

PRESETS = {
    "coco": dict(
        annotations="/mnt/datasets/coco/annotations/instances_val2017.json",
        support_image_root="/mnt/datasets/coco/val2017",
        evals=["dev=/mnt/datasets/coco/annotations/instances_val2017_dev300.json=/mnt/datasets/coco/val2017",
               "test=/mnt/datasets/coco/annotations/instances_val2017_mini500.json=/mnt/datasets/coco/val2017"],
        query_template="a photo of a {name}", blur=0.5, dino_long_side=896, support_manifest=None),
    "dior": dict(
        annotations="/mnt/datasets/sat/dior_coco/train/annotations.json",
        support_image_root="/mnt/datasets/sat/dior_coco/train/images",
        evals=["dev=/mnt/datasets/sat/dior_coco/validation/annotations_mini300.json="
               "/mnt/datasets/sat/dior_coco/validation/images",
               "test=/mnt/datasets/sat/dior_coco/test/annotations_mini500.json=/mnt/datasets/sat/dior_coco/test/images"],
        query_template="a satellite photo of a {name}", blur=0.0, dino_long_side=1120,
        support_manifest="data/flame_ape_dior/support_5.json"),
}

DINO_REPO = Path("~/.cache/torch/hub/facebookresearch_dinov2_main").expanduser()
MEAN = torch.tensor([0.485, 0.456, 0.406]).view(3, 1, 1)
STD = torch.tensor([0.229, 0.224, 0.225]).view(3, 1, 1)


def sdpa_attention(self, x, attn_bias=None):
    """DINOv2 attention through SDPA (the hub code falls back to naive attention without xFormers)."""
    if attn_bias is not None:
        raise AssertionError("nested tensors need xFormers")
    B, N, C = x.shape
    qkv = self.qkv(x).reshape(B, N, 3, self.num_heads, C // self.num_heads).permute(2, 0, 3, 1, 4)
    x = F.scaled_dot_product_attention(qkv[0], qkv[1], qkv[2]).transpose(1, 2).reshape(B, N, C)
    return self.proj_drop(self.proj(x))


class DinoRegions:
    """A DINO backbone on the whole image; per-box 2x2 ROI-Align of the final normalized patch tokens.

    ``name`` is a DINOv2 hub entry (``dinov2_vitl14``) or ``timm:<model>`` (e.g.
    ``timm:vit_large_patch16_dinov3.sat493m``), which uses that checkpoint's own mean/std.

    ``timm:convnext_*`` (e.g. ``timm:convnext_tiny.dinov3_lvd1689m``) pools the stage maps at
    ``convnext_stages`` strides (16 and/or 32), each layer-normalized over channels (the
    stride-32 stage with the checkpoint's head norm, DINOv3 ConvNeXt's dense output; other
    stages parameter-free), ROI-aligned 2x2 separately and concatenated channel-wise.
    """

    def __init__(self, name, long_side, device, backend="torch", trt_dir="trt_engines", *, roi_backend="torchvision",
                 convnext_stages=(16, 32)):
        self.long_side, self.device = long_side, torch.device(device)
        self.mean, self.std = MEAN, STD
        self.strides = None
        self._resize_rgb = None
        self._normalization = None
        if self.device.type == "cuda":
            try:
                from OWLv2torch.torch_version.pillow_resize_triton import resize_normalize_rgb
            except ImportError:
                pass  # Pillow remains available on installations without Triton.
            else:
                self._resize_rgb = resize_normalize_rgb
        self._adaptive_roi_align = None
        if roi_backend == "triton":
            if self.device.type != "cuda" or not torch.cuda.is_available():
                raise ValueError("Triton DINO ROIAlign requires CUDA")
            try:
                from OWLv2torch.torch_version.roi_align_triton import adaptive_roi_align_2x2
            except ImportError as exc:
                raise RuntimeError("Triton DINO ROIAlign requires the triton package") from exc
            self._adaptive_roi_align = adaptive_roi_align_2x2
        if backend == "trt":
            from OWLv2torch.torch_version.dinov2_tensorrt import DinoV2TRT, is_dinov2_hub_vit

            if not is_dinov2_hub_vit(name):
                raise ValueError(f"TensorRT requires a stock DINOv2 hub ViT, got {name}")
        if name.startswith("timm:convnext"):
            if roi_backend != "torchvision":
                raise ValueError("ConvNeXt regions use torchvision ROIAlign")
            self._init_convnext(name[5:], convnext_stages)
            return
        if name.startswith("timm:"):
            import timm

            self.model = timm.create_model(name[5:], pretrained=True, dynamic_img_size=True).eval().to(device)
            config = timm.data.resolve_data_config({}, model=self.model)
            self.mean = torch.tensor(config["mean"]).view(3, 1, 1)
            self.std = torch.tensor(config["std"]).view(3, 1, 1)
            self.patch = self.model.patch_embed.patch_size[0]
            self.dim = self.model.embed_dim
            prefix = self.model.num_prefix_tokens
            self.patch_tokens = lambda x: self.model.forward_features(x)[:, prefix:]
            return
        os.environ.setdefault("XFORMERS_DISABLED", "1")
        self.model = torch.hub.load(str(DINO_REPO), name, source="local").eval()
        from dinov2.layers.attention import Attention, MemEffAttention

        Attention.forward = sdpa_attention
        MemEffAttention.forward = sdpa_attention
        self.patch = self.model.patch_size
        self.dim = self.model.embed_dim
        if backend == "trt":
            self.patch_tokens = DinoV2TRT(name, self.model, long_side, device, trt_dir)
            # The engine holds the transformer weights. Only token preparation runs in torch.
            self.model.blocks = torch.nn.ModuleList()
        else:
            self.patch_tokens = lambda x: self.model.forward_features(x)["x_norm_patchtokens"]
        self.model.to(device)

    def _init_convnext(self, model_name, stages):
        import copy

        import timm

        model = timm.create_model(model_name, pretrained=True, num_classes=0)
        config = timm.data.resolve_data_config({}, model=model)
        self.mean = torch.tensor(config["mean"]).view(3, 1, 1)
        self.std = torch.tensor(config["std"]).view(3, 1, 1)
        reductions = [f["reduction"] for f in model.feature_info]
        if set(stages) - set(reductions):
            raise ValueError(f"{model_name} has strides {reductions}, asked for {list(stages)}")
        self.strides = sorted(stages)
        indices = [max(i for i, r in enumerate(reductions) if r == s) for s in self.strides]
        channels = [model.feature_info[i]["num_chs"] for i in indices]
        head_norm = getattr(getattr(model, "head", None), "norm", None)
        self.stage_norms = []
        for i, c in zip(indices, channels):
            if (i == len(reductions) - 1 and isinstance(head_norm, torch.nn.LayerNorm)
                    and head_norm.normalized_shape == (c,)):
                norm = copy.deepcopy(head_norm).to(self.device)
                self.stage_norms.append((norm.weight.detach().float(), norm.bias.detach().float()))
            else:
                self.stage_norms.append((None, None))
        model.prune_intermediate_layers(indices=indices, prune_norm=True, prune_head=True)
        self.model = model.eval().to(self.device)
        self.patch = max(self.strides)  # input alignment only
        self.dim = sum(channels)
        self.patch_tokens = lambda x: self.model.forward_intermediates(x, indices=indices, intermediates_only=True)

    def _pool_maps(self, maps, input_hw, image_wh, boxes):
        h, w = input_hw
        W, H = image_wh
        pixel_boxes = (boxes * boxes.new_tensor([w / W, h / H, w / W, h / H])).float()
        rois = torch.cat((pixel_boxes.new_zeros(len(pixel_boxes), 1), pixel_boxes), dim=1)
        pooled = []
        for fmap, stride, (weight, bias) in zip(maps, self.strides, self.stage_norms):
            x = fmap.float().permute(0, 2, 3, 1)
            x = F.layer_norm(x, x.shape[-1:], weight, bias, eps=1e-6).permute(0, 3, 1, 2)
            pooled.append(roi_align(x, rois, output_size=2, spatial_scale=1 / stride, sampling_ratio=-1, aligned=True))
        return torch.cat(pooled, dim=1).flatten(1)

    def preprocess(self, image: Image.Image, *, fast: bool = True) -> torch.Tensor:
        """Patch-aligned bicubic resize and checkpoint normalization, with a Pillow reference path."""
        W, H = image.size
        scale = self.long_side / max(W, H)
        w = max(self.patch, round(W * scale / self.patch) * self.patch)
        h = max(self.patch, round(H * scale / self.patch) * self.patch)
        if fast and self._resize_rgb is not None and image.mode == "RGB":
            if self._normalization is None:
                levels = torch.from_numpy(np.arange(256, dtype=np.float32) / 255)
                table = (levels[:, None] - self.mean.flatten()) / self.std.flatten()
                self._normalization = table.to(self.device)
            return self._resize_rgb(image, (w, h), self._normalization)
        x = torch.from_numpy(np.asarray(image.resize((w, h), Image.BICUBIC), dtype=np.float32) / 255)
        return ((x.permute(2, 0, 1) - self.mean) / self.std).unsqueeze(0).to(self.device)

    def pool(self, tokens, input_hw, image_wh, boxes):
        if self.strides is not None:
            return self._pool_maps(tokens, input_hw, image_wh, boxes)
        h, w = input_hw
        W, H = image_wh
        grid_h, grid_w = h // self.patch, w // self.patch
        # Patch-unit coordinates; aligned=True treats patch k as covering [k, k+1).
        factor = boxes.new_tensor([w / W, h / H, w / W, h / H]) / self.patch
        scaled_boxes = boxes * factor
        if self._adaptive_roi_align is not None:
            return self._adaptive_roi_align(tokens, scaled_boxes, grid_h, grid_w)
        fmap = tokens.float().reshape(1, grid_h, grid_w, self.dim).permute(0, 3, 1, 2)
        rois = torch.cat((scaled_boxes.new_zeros(len(scaled_boxes), 1), scaled_boxes), dim=1)
        pooled = roi_align(fmap, rois, output_size=2, spatial_scale=1.0, sampling_ratio=-1, aligned=True)
        return pooled.flatten(1)

    @torch.inference_mode()
    def __call__(self, image: Image.Image, boxes: torch.Tensor) -> torch.Tensor:
        """``[P, dim * 4]`` raw (unnormalized) pooled features, cell-minor (``view(P, dim, 4)``)."""
        pixels = self.preprocess(image)
        with torch.autocast(self.device.type, dtype=torch.float16):
            tokens = self.patch_tokens(pixels)
        return self.pool(tokens, pixels.shape[-2:], image.size, boxes)


def dino_block(kind, pooled):
    pooled = pooled.float()
    if kind == "d1":
        return F.normalize(pooled.view(len(pooled), -1, 4).mean(-1), dim=-1)
    return F.normalize(pooled, dim=-1)


def features(kind, class_rows, pooled_rows):
    return class_rows.float() if kind == "class" else dino_block(kind, pooled_rows)


def fit_svm(blocks, y, device, args):
    """``blocks``: list of (x [N, d], weight). Mirrors ``Flame.fit``'s torch path and its combined-mode weighting."""
    x = torch.cat([b for b, _ in blocks], dim=1).to(device)
    mean, std = x.mean(0), x.std(0) + 1e-6
    if len(blocks) > 1:
        total, start = x.shape[1], 0
        for block, weight in blocks:
            d = block.shape[1]
            std[start:start + d] *= math.sqrt(d / (weight * total))
            start += d
    z = (x - mean) / std
    variance = float(z.var(correction=0))  # float32: a float64 copy OOMs the 3060 on COCO-sized banks
    gamma = 1.0 / (z.shape[1] * variance) if variance else 1.0
    fitted = fit_rbf(z, y.to(device), gamma=gamma, c=args.svm_c, device=device, max_iter=args.svm_max_iter,
                     tol=args.svm_tol, cache_size_mb=args.svm_cache_size_mb, working_set_size=512)
    return {"mean": mean.cpu(), "std": std.cpu(), **fitted}


def fit_sum_svm(blocks, y, device, args):
    """``blocks``: list of (x [N, d], weight, bandwidth scale). One SVM on the weighted *sum* of per-block RBF
    kernels (each block standardized per channel, gamma = scale / (d * var)), instead of concat's product."""
    x = torch.cat([b for b, _, _ in blocks], dim=1).to(device)
    mean, std = x.mean(0), x.std(0) + 1e-6
    z = (x - mean) / std
    kernel_blocks, start = [], 0
    for block, weight, scale in blocks:
        d = block.shape[1]
        variance = float(z[:, start:start + d].var(correction=0))
        kernel_blocks.append((start, start + d, scale / (d * variance) if variance else 1.0, weight))
        start += d
    fitted = fit_rbf(z, y.to(device), gamma=1.0, c=args.svm_c, device=device, max_iter=args.svm_max_iter,
                     tol=args.svm_tol, cache_size_mb=args.svm_cache_size_mb, working_set_size=512,
                     kernel_blocks=kernel_blocks)
    return {"mean": mean.cpu(), "std": std.cpu(), **fitted}


class SumScorer:
    """RBFScorer's interface for sum-kernel heads (direct, unfolded scoring)."""

    def __init__(self, svms, device):
        self.num_classes = len(svms)
        self.classes = tuple(c for c, svm in enumerate(svms) if svm is not None)
        self.heads = [(c, {k: (v.to(device) if torch.is_tensor(v) else v) for k, v in svms[c].items()})
                      for c in self.classes]

    def __call__(self, embeds):
        out = embeds.new_zeros((len(embeds), self.num_classes))
        for c, head in self.heads:
            out[:, c] = sum_rbf_margin(head, embeds)
        return out


def take(bank, idx):
    """Rows ``idx`` of a bank stored as consecutive tensors (support rows, then mined rows)."""
    out = torch.empty((len(idx), bank[0].shape[1]), dtype=bank[0].dtype)
    start = 0
    for part in bank:
        inside = (idx >= start) & (idx < start + len(part))
        out[inside] = part[idx[inside] - start]
        start += len(part)
    return out


SUM_KERNELS = {}  # sum-kernel variant -> [(kind, kernel weight, bandwidth scale)]


def parse_variants(args):
    svms = {"class": [("class", 1.0)], "d1": [("d1", 1.0)], "d2": [("d2", 1.0)]}
    for pool in (1, 2):
        for w in (args.concat_weights if pool == 2 else args.concat_weights_d1):
            svms[f"cat{pool}_w{w:g}"] = [("class", 1 - w), (f"d{pool}", w)]
        # Sum kernels: own-bandwidth blocks (sum), and concat's per-block bandwidths with sum instead of product (sumc).
        for b in (args.sum_betas if pool == 2 else args.sum_betas_d1):
            SUM_KERNELS[f"sum{pool}_b{b:g}"] = [("class", 1 - b, 1.0), (f"d{pool}", b, 1.0)]
        for w in (args.sumc_weights if pool == 2 else []):
            SUM_KERNELS[f"sumc{pool}_w{w:g}"] = [("class", 1 - w, 1 - w), (f"d{pool}", w, w)]
    for name, spec in SUM_KERNELS.items():
        svms[name] = [(kind, weight) for kind, weight, _ in spec]
    scores = {name: [(name, 1.0)] for name in svms}
    for pool in (1, 2):
        for beta in args.late_betas:
            scores[f"late_d{pool}_b{beta:g}"] = [("class", 1.0), (f"d{pool}", beta)]
    return svms, scores


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--preset", choices=sorted(PRESETS), required=True)
    parser.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    parser.add_argument("--evals", nargs="+",
                        help="Override the preset's eval sets: label=annotations.json=image_root (first is dev).")
    parser.add_argument("--support-images", type=int, default=5, help="Images per class (seeded sampling).")
    parser.add_argument("--owl-model", choices=["base", "large"], default="base")
    parser.add_argument("--owl-backend", choices=["torch", "trt"], default="torch",
                        help="trt: square TensorRT tower + heads (OwlV2TRT without pad drop; the padding-free "
                             "engine returns no class embeddings). Only identical to torch on square inputs.")
    parser.add_argument("--owl-trt-suffix", default="_sm120",
                        help="Engine name suffix for --owl-backend trt (owlv2_{vis,heads}_<model><suffix>.engine "
                             "in --dino-trt-dir); engines are GPU-specific.")
    parser.add_argument("--blur", type=float, help="Preset default for base; 0 for large (blur does not help large).")
    parser.add_argument("--dino-model", default="dinov2_vitb14")
    parser.add_argument("--dino-long-side", type=int)
    parser.add_argument("--dino-backend", choices=["torch", "trt"], default="torch")
    parser.add_argument("--dino-trt-dir", type=Path, default=Path("trt_engines"), help="DINOv2 engine cache.")
    parser.add_argument("--dino-roi-backend", choices=["torchvision", "triton"], default="torchvision",
                        help="Backend for adaptive 2x2 DINO ROIAlign.")
    parser.add_argument("--convnext-stages", type=int, nargs="+", default=[16, 32],
                        help="timm:convnext_* only: stage strides to pool and concatenate.")
    parser.add_argument("--concat-weights", type=float, nargs="*", default=[0.1, 0.25, 0.5])
    parser.add_argument("--concat-weights-d1", type=float, nargs="*", default=[0.25, 0.5])
    parser.add_argument("--late-betas", type=float, nargs="*", default=[0.25, 0.5, 1.0])
    parser.add_argument("--sum-betas", type=float, nargs="*", default=[],
                        help="sum2_b<β>: one SVM on (1-β)·k_class + β·k_d2, each RBF at its own default bandwidth.")
    parser.add_argument("--sum-betas-d1", type=float, nargs="*", default=[], help="Same with d1 (sum1_b<β>).")
    parser.add_argument("--sumc-weights", type=float, nargs="*", default=[],
                        help="sumc2_w<w>: (1-w)·k_class + w·k_d2 at cat2_w<w>'s per-block bandwidths (sum vs product).")
    parser.add_argument("--alpha", type=float, default=8.0)
    parser.add_argument("--alphas", type=float, nargs="+", help="Score every variant at each alpha (default: --alpha).")
    parser.add_argument("--mine", nargs="*", default=[], help="SVM variants to refit with mined hard negatives.")
    parser.add_argument("--mine-per-image", type=int, default=20)
    parser.add_argument("--rot-support", action="store_true", help="Add +rotsup variants: support also rotated 90/180/270.")
    parser.add_argument("--rot-only", action="store_true", help="With --rot-support: drop the plain-support SVMs.")
    parser.add_argument("--tta", choices=["identity", "rot"], default="identity", help="Largest eval view set.")
    parser.add_argument("--fuse-workers", type=int, default=8)
    parser.add_argument("--svms", nargs="+", help="Only these base SVM variants (e.g. class cat2_w0.25).")
    parser.add_argument("--shared-eval", action="store_true",
                        help="Fit every seed first, then score all seeds in one eval pass (3x fewer extractions; "
                             "holds every seed's SVMs on the GPU, so pair it with --svms on COCO).")
    parser.add_argument("--svm-c", type=float, default=1.0)
    parser.add_argument("--svm-max-iter", type=int, default=300)
    parser.add_argument("--svm-tol", type=float, default=1e-3)
    parser.add_argument("--svm-cache-size-mb", type=float, default=256)
    parser.add_argument("--limit", type=int, help="Smoke test: first N images of each eval set.")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    preset = PRESETS[args.preset]
    args.alphas = args.alphas or [args.alpha]
    if args.mine and args.rot_support:
        parser.error("--mine and --rot-support are not combined")
    if args.owl_model == "large" and args.blur is None:
        args.blur = 0.0
    for key, value in preset.items():
        if getattr(args, key, None) is None:
            setattr(args, key, value)
    device = torch.device(args.device)
    if args.dino_backend == "trt":
        from OWLv2torch.torch_version.dinov2_tensorrt import is_dinov2_hub_vit

        if not is_dinov2_hub_vit(args.dino_model):
            parser.error("--dino-backend trt requires a stock DINOv2 hub ViT")
        if device.type != "cuda" or not torch.cuda.is_available():
            parser.error("--dino-backend trt requires CUDA")
    torch.backends.cuda.matmul.allow_fp16_accumulation = True
    torch.set_float32_matmul_precision("high")

    full = json.loads(Path(args.annotations).read_text())
    categories = sorted(full["categories"], key=lambda c: c["id"])
    to_query = {c["id"]: i for i, c in enumerate(categories)}
    names = [c["name"] for c in categories]
    queries = [args.query_template.format(name=n.strip().lower().replace("-", " ").replace("_", " "))
               for n in names]
    support_root = Path(args.support_image_root)
    support_meta = {im["id"]: im for im in full["images"]}
    anns_by_image = defaultdict(list)
    for ann in full["annotations"]:
        anns_by_image[ann["image_id"]].append(ann)

    evals = {}
    for spec in args.evals:
        label, ann_path, root = spec.split("=")
        data = json.loads(Path(ann_path).read_text())
        if {c["id"]: c["name"] for c in data["categories"]} != {c["id"]: c["name"] for c in categories}:
            parser.error(f"{label}: categories differ from the support set")
        images = sorted(data["images"], key=lambda im: im["id"])[:args.limit]
        ids = {im["id"] for im in images}
        gt = {**data, "images": images,
              "categories": [{**c, "id": to_query[c["id"]]} for c in categories],
              "annotations": [{**a, "category_id": to_query[a["category_id"]]}
                              for a in data["annotations"] if a["image_id"] in ids]}
        evals[label] = dict(annotations=ann_path, root=Path(root), images=images, gt=gt,
                            all_paths={(Path(root) / im["file_name"]).resolve() for im in data["images"]})

    # Support never shares a physical file with any eval set (IDs are split-scoped).
    excluded = {im["id"] for im in full["images"]
                if any((support_root / im["file_name"]).resolve() in e["all_paths"] for e in evals.values())}
    by_class = defaultdict(set)
    for image_id, anns in anns_by_image.items():
        if image_id in excluded or any(a.get("iscrowd", 0) for a in anns):
            continue
        for a in anns:
            if a["bbox"][2] > 0 and a["bbox"][3] > 0:
                by_class[a["category_id"]].add(image_id)
    support_sets = {}
    if args.support_manifest:
        manifest = json.loads(Path(args.support_manifest).read_text())
        eligible = set().union(*by_class.values())
        for seed in args.seeds:
            ids = sorted(manifest[str(seed)])
            if set(ids) - eligible:
                parser.error(f"Support manifest seed {seed} has images overlapping an eval set or ineligible")
            support_sets[seed] = ids
    else:
        for seed in args.seeds:
            rng, chosen = random.Random(seed), set()
            for c in categories:
                pool = sorted(by_class[c["id"]])
                chosen.update(rng.sample(pool, min(args.support_images, len(pool))))
            support_sets[seed] = sorted(chosen)

    if args.owl_backend == "trt":
        from OWLv2torch.torch_version.owlv2_tensorrt import OwlV2TRT
        stem = f"{args.owl_model}{args.owl_trt_suffix}"
        model = OwlV2TRT(args.dino_trt_dir / f"owlv2_vis_{stem}.engine",
                         heads_engine_path=args.dino_trt_dir / f"owlv2_heads_{stem}.engine",
                         model_type=args.owl_model).eval().to(device)
        model.set_preprocessing(pad_drop=False, blur=args.blur)
        if model.trt is None or model.trt_heads is None:
            parser.error("--owl-backend trt: TensorRT vision or heads engine did not load")
    else:
        model = OwlV2(args.owl_model).eval().to(device)
        model.set_preprocessing(pad_drop=True, blur=args.blur)
    tokens = tokenize(queries, context_length=16, truncate=True).to(device)
    with torch.inference_mode():
        text = model.get_text_features(tokens, tokens == 0).float()
    dino = DinoRegions(args.dino_model, args.dino_long_side, device, args.dino_backend, args.dino_trt_dir,
                       roi_backend=args.dino_roi_backend, convnext_stages=args.convnext_stages)
    timings = defaultdict(float)

    @torch.inference_mode()
    def extract(path, view="identity"):
        with Image.open(path) as im:
            image = view_image(view, im.convert("RGB"))
        start = time.perf_counter()
        with torch.autocast(device.type, dtype=torch.float16):
            pixels = model.preprocess_image([image], device=device)
            logits, objectness, boxes, embeds, _ = model.forward_object_detection_from_embeddings(pixels, text)
        boxes = model.postprocess_boxes(boxes.float(), [(image.height, image.width)])[0]
        torch.cuda.synchronize(device)
        timings["owl_seconds"] += time.perf_counter() - start
        start = time.perf_counter()
        pooled = dino(image, boxes)
        torch.cuda.synchronize(device)
        timings["dino_seconds"] += time.perf_counter() - start
        timings["images"] += 1
        return embeds[0].float(), logits[0].float(), objectness[0].float(), boxes, pooled

    svm_variants, score_variants = parse_variants(args)
    if args.svms:
        if set(args.svms) - set(svm_variants):
            parser.error(f"--svms: unknown variants {sorted(set(args.svms) - set(svm_variants))}")
        svm_variants = {n: b for n, b in svm_variants.items() if n in args.svms}
        score_variants = {n: t for n, t in score_variants.items() if all(part in args.svms for part, _ in t)}
    if set(args.mine) - set(svm_variants):
        parser.error(f"--mine: unknown variants {sorted(set(args.mine) - set(svm_variants))}")
    for name in args.mine:
        svm_variants[f"{name}+hnm"] = svm_variants[name]
        score_variants[f"{name}+hnm"] = [(f"{name}+hnm", 1.0)]
    if args.rot_support:
        for name in [n for n in svm_variants if not n.endswith("+hnm")]:
            svm_variants[f"{name}+rotsup"] = svm_variants[name]
            score_variants[f"{name}+rotsup"] = [(f"{name}+rotsup", 1.0)]
        if args.rot_only:
            svm_variants = {n: b for n, b in svm_variants.items() if n.endswith("+rotsup")}
            score_variants = {n: t for n, t in score_variants.items() if n.endswith("+rotsup")}
    eval_views = VIEW_SETS[args.tta]
    view_sets = [vs for vs in ("identity", "rot") if set(VIEW_SETS[vs]) <= set(eval_views)]
    scored_names = [f"{name}@a{alpha:g}|{vs}" for name in score_variants for alpha in args.alphas for vs in view_sets]
    records = {label: defaultdict(list) for label in evals}
    eval_timing = defaultdict(float)

    def evaluate(seeds, with_zero_shot):
        """Score ``seeds``' classifiers on every eval set in one pass over the images."""
        for label, spec in evals.items():
            start_eval = time.perf_counter()
            for image, v_idx, view in tqdm([(im, i, v) for im in spec["images"] for i, v in enumerate(eval_views)],
                                           desc=f"eval {label} seeds {seeds} x{len(eval_views)} views"):
                with torch.inference_mode():
                    embeds, logits, objectness, boxes, pooled = extract(spec["root"] / image["file_name"], view)
                    obj = torch.sigmoid(objectness)[:, None]
                    feats = {kind: features(kind, embeds, pooled) for kind in ("class", "d1", "d2")}
                    outputs = {"zero_shot": torch.sigmoid(logits) * obj} if with_zero_shot else {}
                    for seed in seeds:
                        margins = {}
                        for name, blocks in svm_variants.items():
                            x = torch.cat([feats[kind] for kind, _ in blocks], dim=1)
                            margins[name] = fitted[(seed, name)](x)
                        for name, terms in score_variants.items():
                            total = sum(weight * margins[part] for part, weight in terms)
                            for alpha in args.alphas:
                                outputs[f"{name}@a{alpha:g}@{seed}"] = torch.sigmoid(logits + alpha * total) * obj
                    source_boxes = map_boxes(view, boxes, image["width"], image["height"], inverse=True)
                    for key, scores in outputs.items():
                        kept_boxes, kept_scores, kept_labels = select_detections(source_boxes, scores, threshold=0.0)
                        # dior_flame_tta's row layout: image id, label, x1, y1, x2, y2, score, view.
                        rows = np.column_stack([np.full(len(kept_scores), image["id"]), kept_labels.cpu().numpy(),
                                                kept_boxes.double().cpu().numpy(), kept_scores.double().cpu().numpy(),
                                                np.full(len(kept_scores), v_idx)])
                        records[label][(key, view)].append(rows)
            eval_timing[label] += time.perf_counter() - start_eval

    fitted = {}  # (seed, svm variant) -> prepared RBF scorer
    fit_log = []
    for seed, support in support_sets.items():
        rng = torch.Generator().manual_seed(0)  # same per-seed sampler stream as benchmark_flame_features
        class_rows, pooled_rows, per_class = [], [], [[] for _ in names]
        per_class_rot = [[] for _ in names]  # identity plus rotated support rows
        picked = {}  # image id -> per-class proposal indices already in the bank
        offset = 0
        # Views outermost: the identity pass consumes the sampler stream exactly as without --rot-support.
        support_views = VIEW_SETS["rot"] if args.rot_support else ("identity",)
        for view, image_id in tqdm([(v, i) for v in support_views for i in support], desc=f"support seed {seed}"):
            meta = support_meta[image_id]
            embeds, logits, objectness, boxes, pooled = extract(support_root / meta["file_name"], view)
            anns = [a for a in anns_by_image[image_id] if a["category_id"] in to_query]
            gt_boxes = torch.tensor([[x, y, x + w, y + h] for x, y, w, h in (a["bbox"] for a in anns)],
                                    dtype=torch.float32).reshape(-1, 4)
            gt_boxes = map_boxes(view, gt_boxes, meta["width"], meta["height"], inverse=False)
            labels = [to_query[a["category_id"]] for a in anns]
            states = sample_proposals((embeds, logits, objectness, boxes), gt_boxes, labels, len(names), rng,
                                      hard_negatives=50, random_negatives=50)
            picks = [(torch.cat((s["positive"], s["hard"], s["easy"])),
                      torch.cat((torch.ones(len(s["positive"])), torch.zeros(len(s["hard"]) + len(s["easy"])))))
                     for s in states]
            union = torch.cat([idx for idx, _ in picks]).unique()
            if view == "identity":
                picked[image_id] = [idx.cpu() for idx, _ in picks]
            class_rows.append(embeds[union].half().cpu())
            pooled_rows.append(pooled[union].half().cpu())
            for c, (idx, y) in enumerate(picks):
                if len(idx):
                    item = (offset + torch.searchsorted(union, idx).cpu(), y.to(torch.int8))
                    per_class_rot[c].append(item)
                    if view == "identity":
                        per_class[c].append(item)
            offset += len(union)
        class_bank, pooled_bank = [torch.cat(class_rows)], [torch.cat(pooled_rows)]
        del class_rows, pooled_rows
        print(f"seed {seed}: {len(support)} support images, {offset} unique rows "
              f"({(class_bank[0].nbytes + pooled_bank[0].nbytes) / 2**30:.2f} GiB)", flush=True)
        counts = []

        def fit_variant(name, blocks, per_class):
            start = time.perf_counter()
            svms = []
            for c, items in enumerate(per_class):
                if not items:
                    svms.append(None)
                    continue
                idx = torch.cat([i for i, _ in items])
                y = torch.cat([t for _, t in items])
                if name == "class":
                    counts.append({"positive": int(y.sum()), "negative": int((y == 0).sum())})
                if y.min() == y.max():
                    svms.append(None)
                    continue
                base = name.split("+")[0]
                rows = (take(class_bank, idx).to(device), take(pooled_bank, idx).to(device))
                if base in SUM_KERNELS:
                    svms.append(fit_sum_svm([(features(kind, *rows), w, g) for kind, w, g in SUM_KERNELS[base]],
                                            y, device, args))
                else:
                    svms.append(fit_svm([(features(kind, *rows), w) for kind, w in blocks], y, device, args))
            seconds = time.perf_counter() - start
            scorer = SumScorer if name.split("+")[0] in SUM_KERNELS else RBFScorer
            fitted[(seed, name)] = scorer(svms, device)
            n_sv = sum(len(s["vectors"]) for s in svms if s)
            unconverged = sum(1 for s in svms if s and s["fit"] and not s["fit"].get("converged", True))
            fit_log.append({"seed": seed, "svm": name, "fit_seconds": seconds, "support_vectors": n_sv,
                            "unconverged": unconverged,
                            "missing": [n for n, s in zip(names, svms) if s is None]})
            print(f"seed {seed} {name}: fitted in {seconds:.1f}s, {n_sv} SVs, {unconverged} unconverged",
                  flush=True)

        for name, blocks in svm_variants.items():
            if not name.endswith("+hnm"):
                fit_variant(name, blocks, per_class_rot if name.endswith("+rotsup") else per_class)

        if args.mine:
            # Mining pass: re-extract each support image, add in-margin negatives per mined variant.
            mined_class, mined_pooled = [], []
            mined_items = {name: [[] for _ in names] for name in args.mine}
            added = defaultdict(int)
            start = time.perf_counter()
            for image_id in tqdm(support, desc=f"mine seed {seed}"):
                with torch.inference_mode():
                    embeds, logits, objectness, boxes, pooled = extract(
                        support_root / support_meta[image_id]["file_name"])
                    anns = [a for a in anns_by_image[image_id] if a["category_id"] in to_query]
                    gt = torch.tensor([[x, y, x + w, y + h] for x, y, w, h in (a["bbox"] for a in anns)],
                                      dtype=torch.float32, device=device).reshape(-1, 4)
                    gt_labels = torch.tensor([to_query[a["category_id"]] for a in anns], device=device)
                    ious = box_iou(boxes, gt) if len(gt) else boxes.new_zeros((len(boxes), 0))
                    feats = {kind: features(kind, embeds, pooled) for kind in ("class", "d1", "d2")}
                    chosen = {}
                    for name in args.mine:
                        x = torch.cat([feats[kind] for kind, _ in svm_variants[name]], dim=1)
                        scorer = fitted[(seed, name)]
                        margins = scorer(x)
                        for c in scorer.classes:
                            own = ious[:, gt_labels == c]
                            eligible = own.max(1).values < 0.3 if own.shape[1] else torch.ones_like(boxes[:, 0], dtype=torch.bool)
                            eligible[picked[image_id][c].to(device)] = False
                            m = margins[:, c]
                            candidates = (eligible & (m > -1)).nonzero()[:, 0]
                            candidates = candidates[m[candidates].argsort(descending=True)[:args.mine_per_image]]
                            if len(candidates):
                                chosen[(name, c)] = candidates
                    if not chosen:
                        continue
                    union = torch.cat(list(chosen.values())).unique()
                    mined_class.append(embeds[union].half().cpu())
                    mined_pooled.append(pooled[union].half().cpu())
                    for (name, c), idx in chosen.items():
                        mined_items[name][c].append((offset + torch.searchsorted(union, idx).cpu(),
                                                     torch.zeros(len(idx), dtype=torch.int8)))
                        added[name] += len(idx)
                    offset += len(union)
            # Second bank, filled chunk by chunk so host memory never holds two copies of it.
            for target, chunks in ((class_bank, mined_class), (pooled_bank, mined_pooled)):
                if chunks:
                    buffer = torch.empty((sum(len(c) for c in chunks), chunks[0].shape[1]), dtype=torch.float16)
                    start_row = 0
                    while chunks:
                        chunk = chunks.pop(0)
                        buffer[start_row:start_row + len(chunk)] = chunk
                        start_row += len(chunk)
                    target.append(buffer)
            mine_seconds = time.perf_counter() - start
            print(f"seed {seed}: mined in {mine_seconds:.0f}s, {offset} rows in the bank; added negatives "
                  + ", ".join(f"{n} {added[n]}" for n in args.mine), flush=True)
            fit_log.append({"seed": seed, "mining": {"seconds": mine_seconds, "added_negatives": dict(added),
                                                     "per_image_cap": args.mine_per_image}})
            for name in args.mine:
                fit_variant(f"{name}+hnm", svm_variants[name],
                            [base + extra for base, extra in zip(per_class, mined_items[name])])
            del mined_items
        fit_log.append({"seed": seed, "support_counts": counts})
        del class_bank, pooled_bank, per_class, per_class_rot, picked
        if not args.shared_eval:
            evaluate([seed], with_zero_shot=seed == args.seeds[0])
            for name in svm_variants:
                del fitted[(seed, name)]
            torch.cuda.empty_cache()
    if args.shared_eval:
        evaluate(args.seeds, with_zero_shot=True)

    results = {}
    for label, spec in evals.items():
        keys = sorted({key for key, _ in records[label]})
        jobs = [(key, vs, np.concatenate([np.concatenate(records[label][(key, v)]) for v in VIEW_SETS[vs]]),
                 len(VIEW_SETS[vs])) for key in keys for vs in view_sets]
        del records[label]
        start = time.perf_counter()
        with get_context("fork").Pool(args.fuse_workers) as pool:
            fused = dict(zip([(key, vs) for key, vs, _, _ in jobs], pool.starmap(fuse_rows, [j[2:] for j in jobs])))
        del jobs
        eval_timing[f"{label}_fuse"] = time.perf_counter() - start
        scored = {}
        for (key, vs), rows in tqdm(fused.items(), desc=f"COCOeval {label}"):
            dets = [{"image_id": int(r[0]), "bbox": [r[2], r[3], r[4] - r[2], r[5] - r[3]], "score": float(r[6]),
                     "category_id": int(r[1])} for r in rows]
            scored[f"{key}|{vs}"] = metrics(spec["gt"], dets)
        summary = {f"zero_shot|{vs}": scored[f"zero_shot|{vs}"] for vs in view_sets}
        for name in scored_names:
            name_alpha, vs = name.split("|")
            per_seed = {seed: scored[f"{name_alpha}@{seed}|{vs}"] for seed in args.seeds}
            summary[name] = {"per_seed": per_seed,
                             **{f"mean_{k}": float(np.mean([m[k] for m in per_seed.values()]))
                                for k in ("map", "map_50", "map_75", "map_small", "map_medium", "map_large")}}
        results[label] = summary
        print(f"\n== {args.preset} {label} ({len(spec['images'])} images): zero-shot "
              + ", ".join(f"{vs} {summary[f'zero_shot|{vs}']['map']:.4f}" for vs in view_sets))
        control_name = next(f"{n}@a{args.alpha:g}|identity" for n in score_variants if n.split("+")[0] == "class")
        control = summary[control_name]
        for name in scored_names:
            row = summary[name]
            seeds = " ".join(f"{row['per_seed'][s]['map']:.4f}" for s in args.seeds)
            print(f"  {name:34s} mAP {row['mean_map']:.4f} ({row['mean_map'] - control['mean_map']:+.4f})  "
                  f"seeds {seeds}", flush=True)

    payload = {"protocol": {"preset": args.preset, "owl": (f"owlv2-{args.owl_model} torch, pad_drop, fp16 accumulation" if args.owl_backend == "torch"
                                    else f"owlv2-{args.owl_model} TensorRT square tower + heads ({args.owl_trt_suffix}), no pad drop"),
                            "blur": args.blur, "dino_model": args.dino_model, "dino_long_side": args.dino_long_side,
                            "dino_backend": args.dino_backend,
                            "dino_preprocessing": "cuda bicubic" if dino._resize_rgb is not None else "pillow bicubic",
                            "dino_roi_backend": args.dino_roi_backend,
                            "pooling": (f"roi_align 2x2 per ConvNeXt stage {dino.strides}, layer-normed, concatenated"
                                        if dino.strides else "roi_align 2x2, sampling_ratio=-1, aligned, x_norm_patchtokens"),
                            "alpha": args.alpha, "alphas": args.alphas, "mine": args.mine,
                            "mine_per_image": args.mine_per_image,
                            "mine_rule": "negatives (IoU < 0.3) with margin > -1, highest first",
                            "rot_support": args.rot_support, "shared_eval": args.shared_eval, "svms": args.svms, "tta": args.tta, "eval_views": list(eval_views),
                            "fusion": "WBF model_avg IoU 0.55, top 100 (dior_flame_tta.fuse_rows)", "svm_c": args.svm_c, "svm_backend": "torch",
                            "svm_scoring": "folded RBF",
                            "annotations": args.annotations, "query_template": args.query_template,
                            "support_manifest": args.support_manifest, "support_image_ids": support_sets,
                            "evals": {k: v["annotations"] for k, v in evals.items()}, "limit": args.limit,
                            "svm_variants": svm_variants, "sum_kernels": SUM_KERNELS, "score_variants": score_variants,
                            "gpu": torch.cuda.get_device_name(device)},
               "timing": {**timings, "eval_seconds": eval_timing}, "fits": fit_log, "results": results}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(payload, indent=1, allow_nan=False) + "\n")
    print(f"Wrote {args.output}")


if __name__ == "__main__":
    main()
