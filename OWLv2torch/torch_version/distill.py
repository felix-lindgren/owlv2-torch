"""A small CNN student in place of the OWLv2 vision tower.

The student maps the same preprocessed pixels the tower sees to ``image_feats``
(``[B, rows * cols, vision_dim]``, row-major over the stride-16 patch grid, as
``OwlV2._detection_image_features_from_vision`` returns them). Everything else
(text tower, class/objectness/box heads, box bias, pre- and postprocessing)
stays OWLv2's, so the student is trained by distillation against the frozen
tower (``tools/distill/train_distill.py``) and evaluated with the same code
(``tools/ovd_eval.py --student-checkpoint``).

- :class:`StudentTower`: a timm backbone (features at stride 16, and 32 for
  the ``fuse`` neck) plus a light neck to ``vision_dim`` channels.
- :class:`OwlV2Student`: an ``OwlV2`` whose vision path is the student; the
  detection interface (``encode_detection_queries``,
  ``forward_object_detection_from_embeddings``, ``preprocess_image``,
  ``set_preprocessing``, ``postprocess_boxes``, ``select_detections``,
  ``detection_token_index``) is inherited unchanged, so square and
  padding-free inputs get the same box bias and token index as the teacher.
- :class:`DenseTeacher`: the frozen tower's per-token outputs for distillation,
  on a padding-free TensorRT engine (any grid) or on the compiled torch tower.
"""

from __future__ import annotations

import copy
import hashlib
import json
import math
from pathlib import Path
from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F

from OWLv2torch.torch_version.owlv2 import OPENAI_CLIP_MEAN, OPENAI_CLIP_STD, OwlV2

DISTILL_FORMAT = "owlv2-distill-student-v1"
DEFAULT_BACKBONE = "convnext_tiny.dinov3_lvd1689m"
NECKS = ("fuse", "s16")


# --------------------------------------------------------------------------- student


class _LayerNorm2d(nn.LayerNorm):
    """LayerNorm over the channels of an NCHW map."""

    def forward(self, x):
        return F.layer_norm(x.permute(0, 2, 3, 1), self.normalized_shape, self.weight, self.bias,
                            self.eps).permute(0, 3, 1, 2)


def _fold_input_norm(conv: nn.Conv2d, scale: torch.Tensor, shift: torch.Tensor) -> bool:
    """Make ``conv(x)`` compute ``conv_old(scale * x + shift)`` (per input channel).

    Exact only without padding (ConvNeXt's 4x4 stride-4 stem); returns False
    when the conv pads, so the caller applies the affine map instead.
    """
    if any(p != 0 for p in conv.padding) or conv.padding_mode != "zeros" or conv.groups != 1:
        return False
    with torch.no_grad():
        weight = conv.weight.double()
        bias = conv.bias.double() if conv.bias is not None else torch.zeros(weight.shape[0], dtype=torch.float64)
        bias = bias + (weight * shift.double().view(1, -1, 1, 1)).sum(dim=(1, 2, 3))
        weight = weight * scale.double().view(1, -1, 1, 1)
        conv.weight.copy_(weight.to(conv.weight.dtype))
        if conv.bias is None:
            conv.bias = nn.Parameter(bias.to(conv.weight.dtype))
        else:
            conv.bias.copy_(bias.to(conv.bias.dtype))
    return True


class _NeckBlock(nn.Module):
    """ConvNeXt block at the neck width: depthwise 7x7, LN, MLP; the last layer is zero-initialised."""

    def __init__(self, dim: int, mlp_ratio: float = 2.0):
        super().__init__()
        self.dw = nn.Conv2d(dim, dim, 7, padding=3, groups=dim)
        self.norm = nn.LayerNorm(dim, eps=1e-6)
        self.fc1 = nn.Linear(dim, int(dim * mlp_ratio))
        self.act = nn.GELU()
        self.fc2 = nn.Linear(int(dim * mlp_ratio), dim)
        nn.init.zeros_(self.fc2.weight)
        nn.init.zeros_(self.fc2.bias)
        self.mlp_ratio = mlp_ratio

    def forward(self, x):
        y = self.dw(x).permute(0, 2, 3, 1)
        y = self.fc2(self.act(self.fc1(self.norm(y))))
        return x + y.permute(0, 3, 1, 2)


class GlobalContext(nn.Module):
    """Per-image, per-channel modulation of the neck output from pooled stride-32 features.

    The teacher's ``image_feats`` are ``layer_norm(patch * cls)``: every token is
    scaled channel-wise by one per-image vector. This branch gives the student
    the same form: ``y * (1 + gamma) + beta`` before the output LayerNorm, with
    ``gamma, beta = mlp([masked mean of the stride-32 features, content fraction])``.
    The last layer is zero-initialised, so a fresh branch is the identity.

    The mean is over content only: a stride-32 cell is weighted by the fraction
    of its 16 px tokens that are not pure padding (detected from the pixels, so
    the batch-grid padding of a padding-free batch, the square canvas and the
    student's own alignment padding are all excluded). The teacher's CLS is not
    fully padding-invariant (on COCO val its per-image part correlates 0.80
    between the square canvas and the padding-free grid), so the fraction of
    the input grid that holds content is passed in as one extra feature.
    """

    def __init__(self, in_dim: int, out_dim: int, hidden: int = 768, shift: bool = True):
        super().__init__()
        self.fc1 = nn.Linear(in_dim + 1, hidden)
        self.act = nn.GELU()
        self.fc2 = nn.Linear(hidden, out_dim * (2 if shift else 1))
        nn.init.zeros_(self.fc2.weight)
        nn.init.zeros_(self.fc2.bias)
        self.shift = shift
        self.out_dim = out_dim

    def forward(self, feats32: torch.Tensor, weight32: torch.Tensor, content_fraction: torch.Tensor):
        """``feats32`` ``[B, C, h, w]``, ``weight32`` ``[B, 1, h, w]`` content weights, ``content_fraction`` ``[B]``."""
        w = weight32.float()
        pooled = (feats32.float() * w).sum((2, 3)) / w.sum((2, 3)).clamp_min(1e-6)
        h = self.fc2(self.act(self.fc1(torch.cat([pooled, content_fraction.float()[:, None]], dim=1))))
        gamma = h[:, : self.out_dim]
        beta = h[:, self.out_dim:] if self.shift else None
        return gamma, beta


class StudentTower(nn.Module):
    """timm backbone + neck: CLIP-normalised pixels -> ``[B, rows * cols, out_dim]`` tokens.

    Input height and width are multiples of 16 (OWLv2's patch grid, square or
    padding-free). The input is padded at the bottom/right with OWLv2's grey
    padding value to the backbone's largest stride, so the stride-16 map covers
    the grid exactly and the stride-32 map upsamples 2x onto it; the padding is
    cropped off again. Necks:

    - ``fuse``: LN + 1x1 conv on the stride-16 stage, plus LN + 1x1 conv on the
      stride-32 stage upsampled (bilinear) and added.
    - ``s16``: the backbone is cut after its stride-16 stage; LN + 1x1 conv.

    Then a residual depthwise 3x3 conv (zero-initialised; lets neighbouring
    tokens differ after the 2x upsampling, ~0.03 GFLOP), optionally a
    :class:`GlobalContext` modulation (``global_context``, ``fuse`` only), and a
    final LayerNorm, which :meth:`init_output_norm` sets to the teacher's
    ``layer_norm`` so the output starts with the per-channel scale and offset of
    ``image_feats``.

    The backbone's own input normalisation (ImageNet mean/std for DINOv3) is
    folded into its stem, so it takes OWLv2's CLIP-normalised pixels as they are.
    """

    def __init__(self, backbone: str = DEFAULT_BACKBONE, neck: str = "fuse", out_dim: int = 768,
                 pretrained: bool = True, neck_dw: bool = True, drop_path: float = 0.0, patch_size: int = 16,
                 global_context: bool = False, global_hidden: int = 768, neck_blocks: int = 0,
                 neck_mlp_ratio: float = 2.0, neck_pos: bool = False, pos_grid: int = 60):
        super().__init__()
        if neck not in NECKS:
            raise ValueError(f"neck must be one of {NECKS}, got {neck!r}")
        if global_context and neck != "fuse":
            raise ValueError("global_context pools the stride-32 stage; it needs neck='fuse'")
        import timm

        kwargs = {"drop_path_rate": drop_path} if drop_path > 0 else {}
        model = timm.create_model(backbone, pretrained=pretrained, num_classes=0, **kwargs)
        info = getattr(model, "feature_info", None)
        if not info or not hasattr(model, "forward_intermediates"):
            raise NotImplementedError(
                f"{backbone}: only hierarchical timm backbones with feature_info and "
                "forward_intermediates are wired up (ConvNeXt); a plain ViT needs its own branch"
            )
        reductions = [f["reduction"] for f in info]
        if 16 not in reductions or (neck == "fuse" and 32 not in reductions):
            raise ValueError(f"{backbone} has feature reductions {reductions}; need 16 (and 32 for fuse)")
        i16 = max(i for i, r in enumerate(reductions) if r == 16)
        self.indices = [i16]
        if neck == "fuse":
            self.indices.append(max(i for i, r in enumerate(reductions) if r == 32))
        head_norm = getattr(getattr(model, "head", None), "norm", None)
        head_norm_state = copy.deepcopy(head_norm.state_dict()) if isinstance(head_norm, nn.LayerNorm) else None
        model.prune_intermediate_layers(indices=self.indices, prune_norm=True, prune_head=True)
        self.backbone = model
        self.backbone_name = backbone
        self.neck = neck
        self.patch_size = patch_size
        self.align = max(patch_size, max(reductions[i] for i in self.indices))

        # Pixels arrive CLIP-normalised; the backbone was trained on its own mean/std.
        cfg = getattr(model, "pretrained_cfg", {}) or {}
        mean = torch.tensor(cfg.get("mean", OPENAI_CLIP_MEAN), dtype=torch.float64)
        std = torch.tensor(cfg.get("std", OPENAI_CLIP_STD), dtype=torch.float64)
        clip_mean = torch.tensor(OPENAI_CLIP_MEAN, dtype=torch.float64)
        clip_std = torch.tensor(OPENAI_CLIP_STD, dtype=torch.float64)
        scale, shift = clip_std / std, (clip_mean - mean) / std
        stem = self._first_conv(model, cfg)
        folded = stem is not None and _fold_input_norm(stem, scale, shift)
        self.register_buffer("input_scale", torch.ones(3) if folded else scale.float(), persistent=False)
        self.register_buffer("input_shift", torch.zeros(3) if folded else shift.float(), persistent=False)
        self.input_folded = folded
        # OWLv2's padding (0.5 grey) after CLIP normalisation.
        self.register_buffer("pad_value", ((0.5 - clip_mean) / clip_std).float().view(1, 3, 1, 1), persistent=False)

        c16 = info[self.indices[0]]["num_chs"]
        self.norm16 = _LayerNorm2d(c16, eps=1e-6)
        self.proj16 = nn.Conv2d(c16, out_dim, 1)
        if neck == "fuse":
            c32 = info[self.indices[1]]["num_chs"]
            self.norm32 = _LayerNorm2d(c32, eps=1e-6)
            if head_norm_state is not None and head_norm.normalized_shape == (c32,):
                # DINOv3 ConvNeXt's dense features are its last stage after this norm.
                self.norm32.load_state_dict(head_norm_state)
            self.proj32 = nn.Conv2d(c32, out_dim, 1)
        # Nonlinear, full-width part of the neck on the stride-16 grid: the 1x1 projection of the
        # stride-16 stage alone is rank <= c16 (384 for ConvNeXt-T), and the heads read all 768 directions.
        self.neck_pos = nn.Parameter(torch.zeros(1, out_dim, pos_grid, pos_grid)) if neck_pos else None
        self.neck_blocks = nn.ModuleList([_NeckBlock(out_dim, neck_mlp_ratio) for _ in range(neck_blocks)])
        self.dw = None
        if neck_dw:
            self.dw = nn.Conv2d(out_dim, out_dim, 3, padding=1, groups=out_dim)
            nn.init.zeros_(self.dw.weight)
            nn.init.zeros_(self.dw.bias)
        self.global_context = GlobalContext(c32, out_dim, global_hidden) if global_context else None
        self.out_norm = nn.LayerNorm(out_dim, eps=1e-5)
        self.out_dim = out_dim

    @staticmethod
    def _first_conv(model, cfg):
        name = cfg.get("first_conv")
        if not name:
            return None
        module = model
        for part in name.split("."):
            module = getattr(module, part, None)
            if module is None:
                return None
        return module if isinstance(module, nn.Conv2d) else None

    def config(self) -> dict:
        config = {"backbone": self.backbone_name, "neck": self.neck, "out_dim": self.out_dim,
                  "neck_dw": self.dw is not None, "patch_size": self.patch_size}
        if self.global_context is not None:
            config.update(global_context=True, global_hidden=self.global_context.fc1.out_features)
        if len(self.neck_blocks):
            config.update(neck_blocks=len(self.neck_blocks), neck_mlp_ratio=self.neck_blocks[0].mlp_ratio)
        if self.neck_pos is not None:
            config.update(neck_pos=True, pos_grid=self.neck_pos.shape[-1])
        return config

    def _content_weights(self, x: torch.Tensor, rows: int, cols: int):
        """Content weight of each stride-32 cell (fraction of its 16 px tokens that are not
        pure padding) ``[B, 1, H/32, W/32]``, and the content fraction of the ``rows`` x ``cols``
        input grid ``[B]``. ``x`` is the aligned input, before the backbone's own normalisation."""
        dev = (x.float() - self.pad_value).abs().amax(dim=1, keepdim=True)
        content16 = (F.max_pool2d(dev, self.patch_size) > 2e-3).float()
        fraction = content16[:, 0, :rows, :cols].mean((1, 2))
        return F.avg_pool2d(content16, 2), fraction

    def init_output_norm(self, layer_norm: nn.LayerNorm):
        """Start the output LayerNorm at the teacher's ``layer_norm`` affine."""
        self.out_norm.load_state_dict(layer_norm.state_dict())
        return self

    def backbone_parameters(self):
        return self.backbone.parameters()

    def neck_parameters(self):
        backbone = {id(p) for p in self.backbone.parameters()}
        return [p for p in self.parameters() if id(p) not in backbone]

    def forward(self, pixel_values: torch.Tensor) -> torch.Tensor:
        batch, _, height, width = pixel_values.shape
        if height % self.patch_size or width % self.patch_size:
            raise ValueError(f"input {height}x{width} is not a multiple of the {self.patch_size} px patch grid")
        rows, cols = height // self.patch_size, width // self.patch_size
        x = pixel_values
        pad_h, pad_w = (-height) % self.align, (-width) % self.align
        if pad_h or pad_w:
            pad = self.pad_value.to(x.dtype)
            x = F.pad(x - pad, (0, pad_w, 0, pad_h)) + pad
        if self.global_context is not None:
            content32, content_fraction = self._content_weights(x, rows, cols)
        if not self.input_folded:
            x = x * self.input_scale.view(1, 3, 1, 1).to(x.dtype) + self.input_shift.view(1, 3, 1, 1).to(x.dtype)
        feats = self.backbone.forward_intermediates(x, indices=self.indices, intermediates_only=True)
        y = self.proj16(self.norm16(feats[0]))
        if self.neck == "fuse":
            n32 = self.norm32(feats[1])
            y32 = self.proj32(n32)
            y = y + F.interpolate(y32, size=y.shape[-2:], mode="bilinear", align_corners=False)
        if self.neck_pos is not None:
            # Absolute position, as the teacher's position embedding: the content sits top-left.
            y = y + self.neck_pos[:, :, : y.shape[-2], : y.shape[-1]].to(y.dtype)
        for block in self.neck_blocks:
            y = block(y)
        if self.dw is not None:
            y = y + self.dw(y)
        y = y[:, :, :rows, :cols]
        if self.global_context is not None:
            gamma, beta = self.global_context(n32, content32, content_fraction)
            y = y * (1 + gamma.to(y.dtype)[:, :, None, None])
            if beta is not None:
                y = y + beta.to(y.dtype)[:, :, None, None]
        y = y.flatten(2).transpose(1, 2)
        return self.out_norm(y)


class TeacherTowerAsStudent(nn.Module):
    """The teacher's own vision path behind the student interface (``image_feats`` out).

    For checking :class:`OwlV2Student`'s plumbing: with this as the student it
    must reproduce the teacher's detections exactly.
    """

    def __init__(self, teacher: OwlV2):
        super().__init__()
        self.teacher = teacher
        self.patch_size = teacher.patch_size

    def forward(self, pixel_values):
        grid = (pixel_values.shape[-2] // self.patch_size, pixel_values.shape[-1] // self.patch_size)
        _, vision_full = self.teacher.vision_model(pixel_values)
        image_feats, _ = self.teacher._detection_image_features_from_vision(vision_full, grid)
        return image_feats


# --------------------------------------------------------------------------- detector


class _NoEncoder(nn.Module):
    prune = None
    gradient_checkpointing = False

    def active_prune(self):
        return None


class _NoVisionTower(nn.Module):
    """Stands in for ``OwlV2.vision_model``: the student replaces it."""

    def __init__(self):
        super().__init__()
        self.encoder = _NoEncoder()

    def forward(self, *args, **kwargs):
        raise RuntimeError("OwlV2Student has no ViT vision tower; its vision path is .student")


class OwlV2Student(OwlV2):
    """OWLv2 detection with a student network as the vision path.

    The text tower, heads, box bias and pre/postprocessing are OWLv2's (the
    pretrained weights, or a ``teacher_checkpoint``'s). The student returns
    ``image_feats`` directly, so ``forward_object_detection_from_embeddings``
    and ``detection_token_index`` behave as for the padding-free teacher.
    There is no CLS embedding: the CLIP image-text ``forward`` and
    ``get_vision_features`` are not available, and neither are token pruning,
    point slots, window attention, token merging or a resampled input size.
    """

    def __init__(self, student: nn.Module, model_type: str = "base", teacher_checkpoint: Optional[str] = None):
        super().__init__(model_type=model_type)
        if teacher_checkpoint is not None:
            checkpoint = torch.load(teacher_checkpoint, map_location="cpu", weights_only=False)
            self.apply_checkpoint(checkpoint)
            if self.point_slot_head is not None or getattr(self.vision_model.encoder, "prune", None) is not None:
                raise ValueError("The student detector supports neither point slots nor token pruning")
            if self.image_size != (960 if model_type == "base" else 1008):
                raise ValueError("The student detector needs the teacher's original input size")
        self.fine_tuned = True  # the bundled token scorer does not apply
        self.vision_model = _NoVisionTower()
        self.student = student
        self.teacher_checkpoint = teacher_checkpoint
        self.distill_config: dict = {}

    # The student returns image_feats; these two keep the parent's detection path intact.
    def _get_vision_outputs(self, pixel_values):
        """``(None, image_feats)``: no pooled output, and the dense output is already ``image_feats``."""
        return None, self.student(pixel_values)

    def _detection_image_features_from_vision(self, image_feats, grid=None):
        rows, cols = grid or (self.sqrt_num_patches, self.sqrt_num_patches)
        if image_feats.shape[1] != rows * cols:
            raise ValueError(f"student returned {image_feats.shape[1]} tokens for a {rows}x{cols} grid")
        return image_feats, image_feats.view(image_feats.shape[0], rows, cols, image_feats.shape[-1])

    def _image_grid_features(self, pixel_values):
        grid = (pixel_values.shape[-2] // self.patch_size, pixel_values.shape[-1] // self.patch_size)
        _, image_feats = self._get_vision_outputs(pixel_values)
        return self._detection_image_features_from_vision(image_feats, grid)

    def forward_object_detection_from_embeddings(self, pixel_values, query_embeds, query_mask=None,
                                                 keep_idx=None, prune_force=None, key_bias=None):
        if keep_idx is not None or prune_force is not None or key_bias is not None:
            raise NotImplementedError("The student detector runs every token (no keep_idx/prune_force/key_bias)")
        return super().forward_object_detection_from_embeddings(pixel_values, query_embeds, query_mask)

    def _unsupported(self, what):
        raise NotImplementedError(f"OwlV2Student does not support {what}")

    def get_vision_features(self, pixel_values, normalize=True):
        self._unsupported("get_vision_features (the student has no CLS embedding)")

    def forward(self, pixel_values, token_ids, attention_mask):
        self._unsupported("the CLIP image-text forward (the student has no CLS embedding)")

    def enable_token_pruning(self, *args, **kwargs):
        self._unsupported("token pruning")

    def load_token_scorer(self, *args, **kwargs):
        self._unsupported("token pruning")

    def set_token_pruning(self, *args, **kwargs):
        self._unsupported("token pruning")

    def enable_point_slots(self, grid):
        self._unsupported("point slots")

    def set_image_size(self, image_size):
        self._unsupported("set_image_size (the box bias and grid are the teacher's)")

    def enable_window_attention(self, *args, **kwargs):
        self._unsupported("window attention")

    def enable_token_merging(self, *args, **kwargs):
        self._unsupported("token merging")

    def head_modules(self) -> dict[str, nn.Module]:
        return {"class_head": self.class_head, "objectness_head": self.objectness_head, "box_head": self.box_head}

    @classmethod
    def build(cls, backbone: str = DEFAULT_BACKBONE, neck: str = "fuse", model_type: str = "base",
              teacher_checkpoint: Optional[str] = None, pretrained: bool = True, neck_dw: bool = True,
              drop_path: float = 0.0, global_context: bool = False, global_hidden: int = 768,
              neck_blocks: int = 0, neck_mlp_ratio: float = 2.0, neck_pos: bool = False) -> "OwlV2Student":
        """A fresh student (pretrained backbone, neck output norm at the teacher's ``layer_norm``)."""
        dim = 768 if model_type == "base" else 1024
        patch = 16 if model_type == "base" else 14
        if patch != 16:
            raise NotImplementedError("Only OWLv2-base (16 px patches) is wired up")
        tower = StudentTower(backbone, neck, dim, pretrained=pretrained, neck_dw=neck_dw, drop_path=drop_path,
                             patch_size=patch, global_context=global_context, global_hidden=global_hidden,
                             neck_blocks=neck_blocks, neck_mlp_ratio=neck_mlp_ratio, neck_pos=neck_pos)
        model = cls(tower, model_type=model_type, teacher_checkpoint=teacher_checkpoint)
        tower.init_output_norm(model.layer_norm)
        return model

    @classmethod
    def from_checkpoint(cls, path, use_ema: bool = True, map_location="cpu") -> "OwlV2Student":
        """Rebuild a student saved by :func:`save_student_checkpoint`; EMA weights when saved and ``use_ema``."""
        checkpoint = torch.load(path, map_location=map_location, weights_only=False)
        if checkpoint.get("format") != DISTILL_FORMAT:
            raise ValueError(f"{path} is not a {DISTILL_FORMAT} checkpoint (format {checkpoint.get('format')!r})")
        config = checkpoint["config"]
        tower_cfg = config["student"]
        model = cls.build(
            backbone=tower_cfg["backbone"], neck=tower_cfg["neck"], model_type=config.get("model_type", "base"),
            teacher_checkpoint=config.get("teacher_checkpoint"), pretrained=False,
            neck_dw=tower_cfg.get("neck_dw", True), global_context=tower_cfg.get("global_context", False),
            global_hidden=tower_cfg.get("global_hidden", 768), neck_blocks=tower_cfg.get("neck_blocks", 0),
            neck_mlp_ratio=tower_cfg.get("neck_mlp_ratio", 2.0), neck_pos=tower_cfg.get("neck_pos", False),
        )
        state = checkpoint.get("ema_state_dict") if use_ema and checkpoint.get("ema_state_dict") else None
        model.loaded_ema = state is not None
        if state is None and checkpoint.get("student_state_dict") is None:
            raise ValueError(f"{path} holds only EMA weights; load it with use_ema=True")
        model.student.load_state_dict(state or checkpoint["student_state_dict"])
        heads = (checkpoint.get("ema_head_state_dict") if model.loaded_ema else None) or checkpoint.get("head_state_dict")
        if heads:
            for name, module in model.head_modules().items():
                module.load_state_dict({k[len(name) + 1:]: v for k, v in heads.items() if k.startswith(name + ".")})
        model.distill_config = config
        model.checkpoint_step = checkpoint.get("step")
        return model.eval()


def head_state_dict(model: OwlV2) -> dict:
    return {f"{name}.{k}": v.detach().cpu() for name, module in
            (("class_head", model.class_head), ("objectness_head", model.objectness_head), ("box_head", model.box_head))
            for k, v in module.state_dict().items()}


def save_student_checkpoint(path, model: OwlV2Student, config: dict, step: int, ema_tower: Optional[nn.Module] = None,
                            ema_heads: Optional[dict] = None, heads_trained: bool = False, extra: Optional[dict] = None,
                            ema_only: bool = False):
    """Student weights (and EMA), trained head weights, and the run config. ``extra`` adds resume state.

    ``ema_only`` (with an ``ema_tower``) writes just the EMA weights, for evaluation:
    :meth:`OwlV2Student.from_checkpoint` loads them with ``use_ema=True`` (the default).
    """
    if ema_only:
        if ema_tower is None:
            raise ValueError("ema_only needs an EMA tower")
        payload = {
            "format": DISTILL_FORMAT,
            "config": {**config, "student": model.student.config(), "model_type": model.model_type,
                       "teacher_checkpoint": model.teacher_checkpoint, "step": step, "ema_only": True},
            "step": step,
            "student_state_dict": None,
            "ema_state_dict": {k: v.detach().cpu() for k, v in ema_tower.state_dict().items()},
            "head_state_dict": None,
            "ema_head_state_dict": ema_heads if heads_trained else None,
        }
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_name(path.name + ".tmp")
        torch.save(payload, tmp)
        tmp.replace(path)
        return path
    payload = {
        "format": DISTILL_FORMAT,
        "config": {**config, "student": model.student.config(), "model_type": model.model_type,
                   "teacher_checkpoint": model.teacher_checkpoint, "step": step},
        "step": step,
        "student_state_dict": {k: v.detach().cpu() for k, v in model.student.state_dict().items()},
        "ema_state_dict": None if ema_tower is None else {k: v.detach().cpu() for k, v in ema_tower.state_dict().items()},
        "head_state_dict": head_state_dict(model) if heads_trained else None,
        "ema_head_state_dict": ema_heads if heads_trained else None,
    }
    if extra:
        payload.update(extra)
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    torch.save(payload, tmp)
    tmp.replace(path)
    return path


# --------------------------------------------------------------------------- heads


def query_free_outputs(model: OwlV2, image_feats: torch.Tensor, box_bias: torch.Tensor) -> dict:
    """Per-token head outputs that need no text query.

    ``class_embeds`` is ``class_head.dense0`` before L2 normalisation (what the
    text embeddings are dotted with), ``shift`` and ``scale`` are the per-token
    logit shift and ``elu(scale) + 1``, ``obj`` the objectness logit and
    ``boxes`` the sigmoid ``cxcywh`` boxes with ``box_bias`` (``[N, 4]``).
    """
    head = model.class_head
    return {
        "feats": image_feats,
        "class_embeds": head.dense0(image_feats),
        "shift": head.logit_shift(image_feats)[..., 0],
        "scale": F.elu(head.logit_scale(image_feats)[..., 0]) + 1,
        "obj": model.objectness_head(image_feats)[..., 0],
        "boxes": torch.sigmoid(model.box_head(image_feats) + box_bias),
    }


# --------------------------------------------------------------------------- teacher


class PaddingFreeTowerFeatures(nn.Module):
    """Teacher tower to ``image_feats`` for any padding-free grid (for the TensorRT export).

    Same computation as ``export.PaddingFreeDetector`` up to the heads.
    """

    def __init__(self, model: OwlV2):
        super().__init__()
        vision = model.vision_model
        P, dim = model.sqrt_num_patches, model.vision_dim
        self.patch_embedding = vision.patch_embedding
        self.class_embedding = vision.class_embedding
        positions = vision.position_embedding.weight.detach()
        self.register_buffer("position_cls", positions[:1].clone())
        self.register_buffer("position_grid", positions[1:].reshape(P, P, dim).clone())
        self.pre_layernorm = vision.pre_layernorm
        self.layers = vision.encoder.layers
        self.post_layernorm = vision.post_layernorm
        self.layer_norm = model.layer_norm

    def forward(self, image):
        dtype = self.position_grid.dtype
        patches = self.patch_embedding(image.to(dtype))
        rows, cols = patches.shape[-2], patches.shape[-1]
        batch, dim = patches.shape[0], patches.shape[1]
        x = patches.flatten(2).transpose(1, 2) + self.position_grid[:rows, :cols].reshape(1, rows * cols, dim)
        cls = (self.class_embedding.to(dtype) + self.position_cls).expand(batch, 1, dim)
        x = self.pre_layernorm(torch.cat([cls, x], dim=1))
        for layer in self.layers:
            x = layer(x)
        features = self.post_layernorm(x)
        return self.layer_norm(features[:, 1:] * features[:, :1])


def _teacher_fingerprint(model: OwlV2) -> str:
    h = hashlib.sha1()
    with torch.no_grad():
        for name, p in list(model.vision_model.named_parameters()) + list(model.layer_norm.named_parameters()):
            h.update(name.encode())
            h.update(f"{p.double().sum().item():.6e},{p.double().square().sum().item():.6e}".encode())
    return h.hexdigest()


def export_tower_features(model: OwlV2, onnx_path: str, max_batch: int = 16):
    """ONNX of :class:`PaddingFreeTowerFeatures` (fp16), dynamic batch and grid."""
    from OWLv2torch.torch_version.export import _prepare, _save_single_file

    module = _prepare(PaddingFreeTowerFeatures(model), fp16=True)
    side, patch = model.sqrt_num_patches, model.patch_size
    batch = torch.export.Dim("batch", min=1, max=max_batch)
    rows = torch.export.Dim("rows", min=1, max=side)
    cols = torch.export.Dim("cols", min=1, max=side)
    image = torch.rand(2, 3, model.image_size, model.image_size * 3 // 4 // patch * patch)
    with torch.no_grad():
        torch.onnx.export(
            module, (image,), str(onnx_path), input_names=["image"], output_names=["image_feats"],
            dynamic_shapes={"image": {0: batch, 2: patch * rows, 3: patch * cols}}, opset_version=18, dynamo=True,
        )
    _save_single_file(Path(onnx_path))


class DenseTeacher:
    """Frozen OWLv2 teacher: ``image_feats`` and the query-free head outputs for any grid.

    ``backend="trt"`` runs the tower on a padding-free TensorRT engine
    (``owlv2_padfree_feats_<type>[_<ckpt>].engine`` in ``engine_dir``, exported
    and built on first use, fp16, dynamic batch and grid) and the heads in torch;
    the engine records a fingerprint of the weights it holds and is refused if
    they differ. ``backend="torch"`` compiles the encoder in place and runs it
    under fp16 autocast with fp16 GEMM accumulation.
    """

    def __init__(self, model_type: str = "base", checkpoint: Optional[str] = None, backend: str = "trt",
                 engine_dir: str | Path = "trt_engines", max_batch: int = 16, opt_batch: int = 8,
                 device: str = "cuda", compile: bool = True):
        if checkpoint is not None:
            model = OwlV2.from_checkpoint(checkpoint)
            if model.point_slot_head is not None or model.vision_model.encoder.active_prune() is not None:
                raise ValueError("Teacher checkpoints with point slots or token pruning are not supported")
        else:
            model = OwlV2(model_type)
        self.model = model.eval().to(device)
        for p in self.model.parameters():
            p.requires_grad_(False)
        self.device = device
        self.backend = backend
        self.runner = None
        self.engine_path = None
        if backend == "trt":
            self.runner = self._load_engine(Path(engine_dir), checkpoint, max_batch, opt_batch)
        elif backend == "torch":
            torch.backends.cuda.matmul.allow_fp16_accumulation = True
            if compile:
                self.model.vision_model.encoder.compile(dynamic=True)
        else:
            raise ValueError(f"backend must be trt or torch, got {backend!r}")

    def _load_engine(self, engine_dir: Path, checkpoint, max_batch, opt_batch):
        from OWLv2torch.torch_version.build_engine import build_profile_engine
        from OWLv2torch.torch_version.owlv2_tensorrt import TRTRunner

        tag = ""
        if checkpoint is not None:
            tag = "_" + hashlib.sha1(str(Path(checkpoint).resolve()).encode()).hexdigest()[:8]
        stem = f"owlv2_padfree_feats_{self.model.model_type}{tag}_b{max_batch}"
        engine = engine_dir / f"{stem}.engine"
        meta = engine.with_name(engine.name + ".json")
        fingerprint = _teacher_fingerprint(self.model)
        if engine.exists():
            saved = json.loads(meta.read_text()) if meta.exists() else {}
            if saved.get("fingerprint") != fingerprint:
                raise RuntimeError(f"{engine} was built from other teacher weights; delete it (and {meta}) to rebuild")
        else:
            engine_dir.mkdir(parents=True, exist_ok=True)
            onnx_path = engine.with_suffix(".onnx")
            print(f"Exporting the padding-free teacher tower to {onnx_path}")
            export_tower_features(self.model, str(onnx_path), max_batch=max_batch)
            S, patch = self.model.image_size, self.model.patch_size
            print(f"Building {engine} (dynamic batch 1..{max_batch}, grid up to {S // patch}^2)")
            built = build_profile_engine(str(onnx_path), str(engine), {
                "image": ((1, 3, patch, patch), (opt_batch, 3, S, S), (max_batch, 3, S, S)),
            })
            if built is None:
                raise RuntimeError(f"TensorRT build of {engine} failed")
            meta.write_text(json.dumps({"fingerprint": fingerprint, "teacher_checkpoint": checkpoint,
                                        "max_batch": max_batch, "opt_batch": opt_batch}))
            onnx_path.unlink(missing_ok=True)
        self.engine_path = engine
        self.max_batch = max_batch
        return TRTRunner(engine, input_names=["image"], output_names=["image_feats"], reuse_outputs=False)

    @torch.no_grad()
    def image_feats(self, pixel_values: torch.Tensor) -> torch.Tensor:
        """``[B, rows * cols, D]`` (fp16) for fp32 CLIP-normalised pixels."""
        if self.runner is not None:
            if pixel_values.shape[0] > self.max_batch:
                return torch.cat([self.image_feats(chunk) for chunk in pixel_values.split(self.max_batch)])
            return self.runner(image=pixel_values.float().contiguous())[0]
        grid = (pixel_values.shape[-2] // self.model.patch_size, pixel_values.shape[-1] // self.model.patch_size)
        with torch.autocast("cuda", dtype=torch.float16):
            _, vision_full = self.model.vision_model(pixel_values)
            image_feats, _ = self.model._detection_image_features_from_vision(vision_full, grid)
        return image_feats.half()

    @torch.no_grad()
    def outputs(self, pixel_values: torch.Tensor) -> dict:
        rows, cols = pixel_values.shape[-2] // self.model.patch_size, pixel_values.shape[-1] // self.model.patch_size
        feats = self.image_feats(pixel_values)
        with torch.autocast("cuda", dtype=torch.float16):
            return query_free_outputs(self.model, feats, self.model.grid_box_bias(rows, cols))
