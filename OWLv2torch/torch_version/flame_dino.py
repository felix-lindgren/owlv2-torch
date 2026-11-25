"""DINO region features for FLAME: one DINO pass per image, 2x2 ROIAlign under every OWL box.

Concatenated with OWLv2's class embeddings in FLAME's RBF-SVM (``Flame(..., dino=DinoRegions(...))``),
DINO features add ~+0.015-0.03 mAP on DIOR (see ``docs/flame-dino-features-findings.md``). The fast
configuration is DINOv2-L at a 560 px long side through TensorRT with the Triton ROIAlign:

    dino = DinoRegions("dinov2_vitl14", 560, "cuda", backend="trt", roi_backend="triton")
"""

from __future__ import annotations

import re
import types

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from torchvision.ops import roi_align

MEAN = torch.tensor([0.485, 0.456, 0.406]).view(3, 1, 1)
STD = torch.tensor([0.229, 0.224, 0.225]).view(3, 1, 1)
DINOV2_SIZES = {"s": "small", "b": "base", "l": "large", "g": "giant"}


def dinov2_timm_name(name):
    """The timm checkpoint for a DINOv2 hub-style name (``dinov2_vitl14``, ``dinov2_vitl14_reg``), else None."""
    match = re.fullmatch(r"dinov2_vit([sblg])14(_reg)?", name)
    if match is None:
        return None
    return f"vit_{DINOV2_SIZES[match[1]]}_patch14_{'reg4_' if match[2] else ''}dinov2.lvd142m"


def _hub_pos_embed(self, x):
    """timm ``_pos_embed`` with the DINOv2 hub's resize for the register-free ViTs (bicubic by scale
    factor with a 0.1 offset, no antialiasing), so features match the original hub models.
    ``x`` is the ``[B, H, W, C]`` patch embedding."""
    B, H, W, C = x.shape
    M = self.patch_embed.grid_size[0]
    cls_pos, patch_pos = self.pos_embed[:, :1].float(), self.pos_embed[:, 1:].float()
    if (H, W) != (M, M):
        patch_pos = F.interpolate(patch_pos.reshape(1, M, M, C).permute(0, 3, 1, 2), mode="bicubic",
                                  scale_factor=((H + 0.1) / M, (W + 0.1) / M), antialias=False)
        patch_pos = patch_pos.permute(0, 2, 3, 1).reshape(1, H * W, C)
    x = torch.cat((self.cls_token.expand(B, -1, -1), x.reshape(B, H * W, C)), dim=1)
    return self.pos_drop(x + torch.cat((cls_pos, patch_pos), dim=1))


def load_dinov2(name):
    """A stock DINOv2 ViT from timm (Hugging Face ``timm/vit_*_patch14_*dinov2.lvd142m``), by hub-style name.

    The register variants already resize position embeddings like the hub; the others get the hub's
    resize patched in (timm's default differs slightly off the 518 px square)."""
    import timm

    timm_name = dinov2_timm_name(name)
    if timm_name is None:
        raise ValueError(f"Not a DINOv2 ViT name (dinov2_vit[sblg]14[_reg]): {name}")
    model = timm.create_model(timm_name, pretrained=True, dynamic_img_size=True).eval()
    if not model.no_embed_class:
        model._pos_embed = types.MethodType(_hub_pos_embed, model)
    return model


class DinoRegions:
    """A DINO backbone on the whole image; per-box 2x2 ROI-Align of the final normalized patch tokens.

    ``name`` is a DINOv2 hub-style name (``dinov2_vitl14``, loaded from timm with the hub's
    position-embedding resize, see ``load_dinov2``) or ``timm:<model>`` (e.g.
    ``timm:vit_large_patch16_dinov3.sat493m``). Both use the checkpoint's own mean/std.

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
        if backend == "trt" and dinov2_timm_name(name) is None:
            raise ValueError(f"TensorRT requires a stock DINOv2 ViT (dinov2_vit[sblg]14[_reg]), got {name}")
        if name.startswith("timm:convnext"):
            if roi_backend != "torchvision":
                raise ValueError("ConvNeXt regions use torchvision ROIAlign")
            self._init_convnext(name[5:], convnext_stages)
            return
        import timm

        if name.startswith("timm:"):
            self.model = timm.create_model(name[5:], pretrained=True, dynamic_img_size=True).eval()
        else:
            self.model = load_dinov2(name)
        config = timm.data.resolve_data_config({}, model=self.model)
        self.mean = torch.tensor(config["mean"]).view(3, 1, 1)
        self.std = torch.tensor(config["std"]).view(3, 1, 1)
        self.patch = self.model.patch_embed.patch_size[0]
        self.dim = self.model.embed_dim
        prefix = self.model.num_prefix_tokens
        if backend == "trt":
            from OWLv2torch.torch_version.dinov2_tensorrt import DinoV2TRT

            self.patch_tokens = DinoV2TRT(name, self.model, long_side, device, trt_dir)
            # The engine holds the transformer weights. Only token preparation runs in torch.
            self.model.blocks = torch.nn.Sequential()
        else:
            self.patch_tokens = lambda x: self.model.forward_features(x)[:, prefix:]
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
    """Pooled ``[P, dim * 4]`` regions -> the SVM block: ``d2`` the L2-normalized 2x2 grid, ``d1`` its
    L2-normalized cell mean."""
    pooled = pooled.float()
    if kind == "d1":
        return F.normalize(pooled.view(len(pooled), -1, 4).mean(-1), dim=-1)
    return F.normalize(pooled, dim=-1)
