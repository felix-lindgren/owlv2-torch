"""
TensorRT runtime wrapper for the OWLv2 vision tower and detection heads.

Replaces the old torch2trt-based implementation with a thin wrapper around the
native TensorRT 11 Python API (``execute_async_v3`` + named-tensor I/O). Torch
tensors' ``.data_ptr()`` is passed directly to TRT, so there is no host copy
and no extra dependency beyond ``tensorrt`` itself.

The runner is ordered on ``torch.cuda.current_stream()``, so downstream
PyTorch ops are serialized without an explicit ``cudaStreamSynchronize`` — CPU
sync only happens when the caller actually pulls data back to host (``.cpu()``,
``.item()``, etc.). When that is the legacy default stream, which TensorRT
syncs around, it launches on a private stream joined to it by events.

Two engines are used: the vision tower, and a small engine for the
class/box/objectness heads. The heads are kept separate so a fine-tuned head
checkpoint only needs the (seconds-long) heads rebuild, not the vision tower.
Both are fixed to the square input; cropped inputs (``set_preprocessing``
``pad_drop``/``long_side``) and pruned towers run on a third, padding-free
engine holding tower and heads together (``export.PaddingFreeDetector``).
A tower pruned with a per-image threshold, or one with point slots, runs as two
engines instead, split at the prune block, with the token choice between them
in torch (``export.PrunedDetectorFront`` / ``PrunedDetectorBack``).
"""

import argparse
from contextlib import contextmanager
import json
import warnings
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from OWLv2torch.torch_version.owlv2 import OwlV2, select_tokens
from OWLv2torch.torch_version.trt_presets import preset_path, register_plugins, validate_preset
from EzLogger import Timer

try:
    import tensorrt as trt
    TRT_AVAILABLE = True
except ImportError:  # pragma: no cover - optional dep
    trt = None
    TRT_AVAILABLE = False

timer = Timer()

HEAD_OUTPUTS = ["pred_logits", "objectness_logits", "pred_boxes", "class_embeds", "image_feats"]
BACK_OUTPUTS = ["pred_logits", "objectness_logits", "pred_boxes", "class_embeds", "image_feats"]


if TRT_AVAILABLE:
    _TRT_TO_TORCH = {
        trt.float32: torch.float32,
        trt.float16: torch.float16,
        trt.int8: torch.int8,
        trt.int32: torch.int32,
        trt.bool: torch.bool,
    }

    class TRTRunner:
        """Minimal TensorRT runtime for a serialized engine.

        With ``reuse_outputs`` (the default) output buffers are allocated lazily
        and reused while the resolved output shape does not change, so each call
        overwrites the tensors returned by the previous one. Pass
        ``reuse_outputs=False`` when outputs are handed back to callers who may
        keep them around.
        """

        def __init__(self, engine_path, input_names, output_names, device="cuda",
                     reuse_outputs=True):
            self.logger = trt.Logger(trt.Logger.WARNING)
            self.runtime = trt.Runtime(self.logger)

            with open(engine_path, "rb") as f:
                self.engine = self.runtime.deserialize_cuda_engine(f.read())
            if self.engine is None:
                raise RuntimeError(
                    f"Failed to deserialize TRT engine: {engine_path}. Engines only "
                    f"load on the TensorRT version (now {trt.__version__}) and GPU "
                    "they were built with; delete the engine to rebuild it. Delete "
                    "its ONNX too if it was exported before TensorRT 11, since an "
                    "fp32 ONNX now builds an fp32 engine."
                )

            self.context = self.engine.create_execution_context()
            self.input_names = list(input_names)
            self.output_names = list(output_names)
            self.device = torch.device(device)
            self.reuse_outputs = reuse_outputs
            self._output_buffers: dict[str, torch.Tensor] = {}
            self._stream = torch.cuda.Stream(self.device)

        @staticmethod
        def _torch_dtype(trt_dtype):
            try:
                return _TRT_TO_TORCH[trt_dtype]
            except KeyError as e:
                raise TypeError(f"Unsupported TRT dtype: {trt_dtype}") from e

        def tensor_names(self) -> set[str]:
            """Every input and output tensor the engine declares."""
            return {self.engine.get_tensor_name(i) for i in range(self.engine.num_io_tensors)}

        def max_shape(self, name: str) -> tuple:
            """Largest shape the engine's optimization profile accepts for input ``name``."""
            return tuple(self.engine.get_tensor_profile_shape(name, 0)[2])

        def _bind_input(self, name: str, tensor: torch.Tensor) -> torch.Tensor:
            t = tensor.to(self.device, non_blocking=True).contiguous()
            expected = self._torch_dtype(self.engine.get_tensor_dtype(name))
            if t.dtype != expected:
                t = t.to(expected)
            self.context.set_input_shape(name, tuple(t.shape))
            self.context.set_tensor_address(name, t.data_ptr())
            return t

        def _bind_output(self, name: str) -> torch.Tensor:
            shape = tuple(self.context.get_tensor_shape(name))
            buf = self._output_buffers.get(name)
            if buf is None or tuple(buf.shape) != shape or not self.reuse_outputs:
                dtype = self._torch_dtype(self.engine.get_tensor_dtype(name))
                buf = torch.empty(shape, dtype=dtype, device=self.device)
                if self.reuse_outputs:
                    self._output_buffers[name] = buf
            self.context.set_tensor_address(name, buf.data_ptr())
            return buf

        def __call__(self, *args, **inputs):
            # Allow positional-by-order as well as keyword-by-name.
            if args:
                if inputs:
                    raise ValueError("Pass inputs either positionally or by name, not both.")
                if len(args) != len(self.input_names):
                    raise ValueError(
                        f"Expected {len(self.input_names)} inputs, got {len(args)}")
                inputs = dict(zip(self.input_names, args))

            # Inputs first (sets shapes so output shapes can resolve).
            kept = [self._bind_input(name, inputs[name]) for name in self.input_names]  # noqa: F841

            outs = [self._bind_output(name) for name in self.output_names]

            current = torch.cuda.current_stream(self.device)
            # TensorRT syncs around launches on the legacy default stream (and
            # warns), so run on a private stream ordered after and before torch's.
            stream = self._stream if current.cuda_stream == 0 else current
            if stream is not current:
                stream.wait_stream(current)
            ok = self.context.execute_async_v3(stream.cuda_stream)
            if stream is not current:
                current.wait_stream(stream)
            if not ok:
                raise RuntimeError("TensorRT execute_async_v3 returned False.")
            # No explicit sync: downstream torch ops on the same stream are
            # ordered w.r.t. this launch; a CPU sync will occur automatically
            # when the caller pulls data back to host.
            return outs

else:  # pragma: no cover - only hit when tensorrt isn't installed
    TRTRunner = None


class PaddingFreeDetectorTRT:
    """Runs an engine built from ``export.export_padding_free_detector``.

    Takes padding-free (or square) images and shared query embeddings
    ``[num_queries, text_dim]``; returns ``pred_logits``, ``objectness_logits``,
    ``pred_boxes``, ``token_index``, ``class_embeds`` and ``image_feats`` for the
    tokens that reach the heads (all of them, or the pruned subset the engine was
    exported with). Engines exported before the last two outputs existed return
    None in their places (``has_embeddings`` is False).
    """

    OUTPUTS = ["pred_logits", "objectness_logits", "pred_boxes", "token_index", "class_embeds", "image_feats"]

    def __init__(self, engine_path, device="cuda"):
        if TRTRunner is None:
            raise RuntimeError("TensorRT is not installed")
        self.runner = TRTRunner(
            engine_path,
            input_names=["image", "query_embeds"],
            output_names=self.OUTPUTS,
            device=device,
            reuse_outputs=False,
        )
        present = self.runner.tensor_names()
        self.runner.output_names = [name for name in self.OUTPUTS if name in present]
        self.has_embeddings = len(self.runner.output_names) == len(self.OUTPUTS)

    def __call__(self, pixel_values: torch.Tensor, query_embeds: torch.Tensor):
        outputs = self.runner(image=pixel_values.float(), query_embeds=query_embeds.float())
        return (*outputs, None, None) if not self.has_embeddings else tuple(outputs)


def _fingerprints_match(current, saved) -> bool:
    return len(current) == len(saved) and bool(np.allclose(current, saved, rtol=1e-6, atol=1e-6))


def _onnx_has_fp16_weights(path: Path) -> bool:
    import onnx

    model = onnx.load(str(path), load_external_data=False)
    return any(t.data_type == onnx.TensorProto.FLOAT16 for t in model.graph.initializer)


class OwlV2TRT(OwlV2):
    """OWLv2 variant that runs the vision tower and heads with TensorRT when available.

    The heads engine is used for shared ``[num_queries, text_dim]`` queries
    outside autograd. It bakes in the head weights it was built from: if the
    model's head weights change afterwards (e.g. a fine-tuned checkpoint is
    loaded), detection falls back to the torch heads with a warning until
    :meth:`build_trt_heads` rebuilds the engine from the current weights.

    Inputs with their padding cropped off and pruned towers
    (:meth:`load_token_scorer`, :meth:`from_checkpoint`) use the padding-free
    engine instead, under the same conditions. :meth:`set_preprocessing`,
    :meth:`load_token_scorer` and :meth:`set_token_pruning` build it when
    missing, next to the vision engine unless ``detector_engine_path`` says
    otherwise. Each fixed keep is its own engine; an adaptive threshold (and any
    pruned tower with point slots) uses one front/back pair that serves every
    threshold and keep. Current engines also return ``class_embeds`` and the
    heads' input features (None only for legacy engines exported before they
    were added); ``detection_token_index`` maps the tokens to the full grid.

    :meth:`from_checkpoint` is the short way to a fine-tuned model: it keeps the
    checkpoint's engines in their own directory and builds the ones it needs.

    The default engine_preset keeps the standard engines. For large on SM120,
    "fp8", "balanced", "fast" and "max" select progressively faster batch-one
    detector plans. These use the combined detector even for square inputs.
    """

    def __init__(
        self,
        engine_path: str | Path | None = None,
        *,
        onnx_path: str | Path | None = None,
        heads_engine_path: str | Path | None = None,
        heads_onnx_path: str | Path | None = None,
        detector_engine_path: str | Path | None = None,
        trt_heads: bool = True,
        output_dir: str | Path = ".",
        model_type: str = "base",
        build_missing: bool = True,
        min_batch: int = 1,
        opt_batch: int = 1,
        max_batch: int = 8,
        max_queries: int = 256,
        workspace_gb: int = 8,
        fp16: bool = True,
        engine_preset: str = "default",
    ):
        validate_preset(engine_preset, model_type, fp16)
        if engine_preset != "default" and not trt_heads:
            raise ValueError("Mixed TensorRT presets require the combined detector with trt_heads=True")
        self._engine_preset = engine_preset
        self.output_dir = Path(output_dir)
        self.engine_path = self._artifact_path(
            engine_path, self.output_dir / f"owlv2_vis_{model_type}.engine"
        )
        self.onnx_path = self._artifact_path(
            onnx_path,
            self.engine_path.with_suffix(".onnx")
            if engine_path is not None
            else self.output_dir / f"owlv2_vis_{model_type}.onnx",
        )
        # Heads artifacts sit next to the vision engine unless given explicitly.
        self.heads_engine_path = self._artifact_path(
            heads_engine_path, self.engine_path.parent / f"owlv2_heads_{model_type}.engine"
        )
        self.heads_onnx_path = self._artifact_path(
            heads_onnx_path, self.heads_engine_path.with_suffix(".onnx")
        )
        # owlv2_vis_base_sm120.engine -> owlv2_padfree_base_sm120.engine; pruned
        # settings append their own suffix (see _detector_paths).
        stem = self.engine_path.stem
        stem = stem.replace("_vis_", "_padfree_", 1) if "_vis_" in stem else stem + "_padfree"
        if engine_preset != "default" and engine_path is None:
            stem += "_sm120"
        self.detector_engine_path = self._artifact_path(
            detector_engine_path, self.engine_path.with_name(stem + ".engine")
        )
        self._trt_detectors = {}
        self.use_trt_heads = trt_heads
        self.build_missing = build_missing
        self.fp16 = fp16
        self.engine_build_kwargs = {
            "min_batch": min_batch,
            "opt_batch": opt_batch,
            "max_batch": max_batch,
            "max_queries": max_queries,
            "workspace_gb": workspace_gb,
        }
        self.trt = None
        self.trt_heads = None
        super().__init__(model_type=model_type)

    @property
    def engine_preset(self):
        return self._engine_preset

    @staticmethod
    def _artifact_path(path: str | Path | None, default: Path) -> Path:
        return Path(path) if path is not None else default

    def _can_build(self) -> bool:
        if not TRT_AVAILABLE:
            print("TensorRT is not installed; ONNX was exported but engine build was skipped.")
            return False
        if not torch.cuda.is_available():
            print("CUDA is not available; ONNX was exported but engine build was skipped.")
            return False
        return True

    def _ensure_engine(self, onnx_path: Path, engine_path: Path, export_fn, what: str) -> bool:
        """Export/build what is missing; True if the engine was built from a fresh export."""
        if engine_path.exists():
            return False

        onnx_path.parent.mkdir(parents=True, exist_ok=True)
        engine_path.parent.mkdir(parents=True, exist_ok=True)

        exported = not onnx_path.exists()
        if exported:
            print(f"Exporting OWLv2 {what} ONNX to {onnx_path}")
            export_fn(str(onnx_path))
        elif self.fp16 and not _onnx_has_fp16_weights(onnx_path):
            warnings.warn(
                f"{onnx_path} has fp32 weights; TensorRT 11 will build an fp32 engine "
                "from it. Delete it to re-export in fp16.",
                stacklevel=3,
            )

        if not self._can_build():
            return False

        from OWLv2torch.torch_version.build_engine import build_engine

        print(f"Building OWLv2 {what} TensorRT engine to {engine_path}")
        build_engine(
            onnx_file_path=str(onnx_path),
            engine_file_path=str(engine_path),
            **self.engine_build_kwargs,
        )
        return exported and engine_path.exists()

    def _ensure_artifacts(self):
        from OWLv2torch.torch_version.export import export_detection_heads, export_vision_tower

        with torch.inference_mode(False):
            if self._ensure_engine(
                self.onnx_path,
                self.engine_path,
                lambda path: export_vision_tower(self.vision_model, path, self.image_size, fp16=self.fp16),
                "vision",
            ):
                self._vision_fingerprint_path().write_text(
                    json.dumps({"fingerprint": self._vision_fingerprint()})
                )
            if self.use_trt_heads and self.point_slot_head is None:
                # Only a fresh export is known to hold the current head weights; an
                # engine built from a pre-existing ONNX gets no fingerprint (trusted).
                with self._stock_logit_scale():
                    built = self._ensure_engine(
                        self.heads_onnx_path,
                        self.heads_engine_path,
                        lambda path: export_detection_heads(self, path, fp16=self.fp16),
                        "heads",
                    )
                if built:
                    self._write_heads_fingerprint()

    def _load_model(self, model_path):
        super()._load_model(model_path)

        if self.engine_preset != "default":
            # Wait for the scorer/checkpoint before choosing the detector plan.
            return
        if self.build_missing:
            self._ensure_artifacts()

        self._load_trt_vision()
        self._load_trt_heads()

    # ------------------------------------------------------------------ heads

    def _head_parameters(self):
        for module in (
            self.vision_model.post_layernorm,
            self.layer_norm,
            self.class_head,
            self.objectness_head,
            self.box_head,
        ):
            yield from module.parameters()

    def _heads_fingerprint(self) -> list[float]:
        """Per-parameter sum and sum of squares; cheap, and changes with any fine-tune."""
        with torch.no_grad():
            stats = [
                torch.stack([p.double().sum(), p.double().square().sum()])
                for p in self._head_parameters()
            ]
            return torch.stack(stats).flatten().cpu().tolist()

    def _heads_state(self):
        return self.parameter_state("heads", self._head_parameters)

    def _fingerprint_path(self) -> Path:
        return self.heads_engine_path.with_name(self.heads_engine_path.name + ".json")

    def _write_heads_fingerprint(self):
        self._fingerprint_path().write_text(json.dumps({"fingerprint": self._heads_fingerprint()}))

    def _load_trt_heads(self):
        self.trt_heads = None
        if not (self.use_trt_heads and TRT_AVAILABLE and torch.cuda.is_available()
                and self.heads_engine_path.exists()):
            return
        self.trt_heads = TRTRunner(
            self.heads_engine_path,
            input_names=["vision_full", "query_embeds"],
            output_names=HEAD_OUTPUTS,
            reuse_outputs=False,
        )
        self._trt_heads_max_batch = self.trt_heads.max_shape("vision_full")[0]
        self._trt_heads_max_queries = self.trt_heads.max_shape("query_embeds")[0]
        # An engine without a fingerprint is trusted to match the current weights.
        fp_path = self._fingerprint_path()
        if fp_path.exists():
            self._trt_heads_fingerprint = json.loads(fp_path.read_text())["fingerprint"]
        else:
            self._trt_heads_fingerprint = self._heads_fingerprint()
        self._trt_heads_state = None
        self._trt_heads_stale = False

    def build_trt_heads(self):
        """Re-export and rebuild the heads engine from the current head weights."""
        from OWLv2torch.torch_version.export import export_detection_heads

        for path in (self.heads_engine_path, self.heads_onnx_path):
            path.unlink(missing_ok=True)
        self.heads_onnx_path.parent.mkdir(parents=True, exist_ok=True)
        with torch.inference_mode(False), self._stock_logit_scale():
            export_detection_heads(self, str(self.heads_onnx_path), fp16=self.fp16)
        if not self._can_build():
            return
        from OWLv2torch.torch_version.build_engine import build_engine

        build_engine(
            onnx_file_path=str(self.heads_onnx_path),
            engine_file_path=str(self.heads_engine_path),
            **self.engine_build_kwargs,
        )
        self._write_heads_fingerprint()
        self._load_trt_heads()

    def _trt_heads_match_weights(self) -> bool:
        state = self._heads_state()
        if state != self._trt_heads_state:
            current = self._heads_fingerprint()
            self._trt_heads_stale = not _fingerprints_match(current, self._trt_heads_fingerprint)
            self._trt_heads_state = state
            if self._trt_heads_stale:
                warnings.warn(
                    f"Head weights differ from those in {self.heads_engine_path}; using "
                    "the torch heads. Call build_trt_heads() to rebuild the engine.",
                    stacklevel=3,
                )
        return not self._trt_heads_stale

    def _use_trt_heads_for(self, pixel_values, query_embeds) -> bool:
        return (
            self.trt_heads is not None
            and self.point_slot_head is None  # the heads engine has no slot layer
            and not torch.is_grad_enabled()
            and query_embeds.ndim == 2
            and query_embeds.shape[-1] == self.text_dim
            and 0 < query_embeds.shape[0] <= self._trt_heads_max_queries
            and pixel_values.shape[0] <= self._trt_heads_max_batch
            and query_embeds.device == pixel_values.device
            and self._trt_heads_match_weights()
        )

    def forward_object_detection_from_embeddings(
        self,
        pixel_values: torch.Tensor,
        query_embeds: torch.Tensor,
        query_mask: torch.Tensor | None = None,
        keep_idx: torch.Tensor | None = None,
        prune_force: torch.Tensor | None = None,
        key_bias: torch.Tensor | None = None,
    ):
        # The heads engine scores the full patch grid, so token selection and
        # key masking go through the torch path.
        token_args = keep_idx is not None or prune_force is not None or key_bias is not None
        if not token_args:
            detector = self._trt_detector_for(pixel_values, query_embeds)
            if detector is not None:
                return self._detect_with_trt_detector(detector, pixel_values, query_embeds, query_mask)
        if token_args or self._needs_trt_detector(pixel_values) \
                or not self._use_trt_heads_for(pixel_values, query_embeds):
            return super().forward_object_detection_from_embeddings(
                pixel_values, query_embeds, query_mask, keep_idx=keep_idx,
                prune_force=prune_force, key_bias=key_bias,
            )

        batch_size = pixel_values.shape[0]
        _, vision_full = self._get_vision_outputs(pixel_values)
        pred_logits, objectness_logits, pred_boxes, class_embeds, image_feats = self.trt_heads(
            vision_full=vision_full, query_embeds=query_embeds
        )
        if self.class_head.constant_logit_scale is not None:
            pred_logits = self._constant_scale_logits(class_embeds, image_feats, query_embeds)
        pred_logits = self._mask_shared_queries(pred_logits, query_mask)
        self.detection_token_index = None

        P = self.sqrt_num_patches
        feature_map = image_feats.view(batch_size, P, P, image_feats.shape[-1])
        text_features = query_embeds.to(pred_logits.dtype).unsqueeze(0).expand(batch_size, -1, -1)
        return pred_logits, objectness_logits, pred_boxes, class_embeds, (feature_map, text_features)

    @contextmanager
    def _stock_logit_scale(self):
        """Suspend constant_logit_scale while exporting shared TRT engines."""
        saved = self.class_head.constant_logit_scale
        self.class_head.constant_logit_scale = None
        try:
            yield
        finally:
            self.class_head.constant_logit_scale = saved

    def _constant_scale_logits(self, class_embeds, image_feats, query_embeds):
        """Recompute class logits with ``class_head.constant_logit_scale`` from TRT features."""
        scale = self.class_head.constant_logit_scale
        q = query_embeds.to(device=class_embeds.device, dtype=torch.float32)
        q = q / (torch.linalg.norm(q, dim=-1, keepdim=True) + 1e-6)
        cos = torch.matmul(class_embeds.float(), q.transpose(0, 1))
        shift_layer = self.class_head.logit_shift
        w = shift_layer.weight.to(device=image_feats.device, dtype=torch.float32)
        b = shift_layer.bias.to(device=image_feats.device, dtype=torch.float32)
        shift = torch.nn.functional.linear(image_feats.float(), w, b)
        return ((cos + shift) * scale).to(class_embeds.dtype)

    @staticmethod
    def _mask_shared_queries(pred_logits, query_mask):
        if query_mask is None:
            return pred_logits
        num_queries = pred_logits.shape[-1]
        if query_mask.shape != (num_queries,):
            raise ValueError(
                "A shared query_mask must have shape "
                f"[{num_queries}], got {tuple(query_mask.shape)}"
            )
        keep = query_mask.to(device=pred_logits.device, dtype=torch.bool)
        return torch.where(keep, pred_logits, torch.finfo(pred_logits.dtype).min)

    # ------------------------------------------------------- padding-free detector

    # Like the other engines, it bakes in the weights it was built from (tower,
    # scorer and heads), and is skipped with a warning once they change.

    def _detector_config(self):
        """What the padding-free engine is built for ({} for no pruning), or None if it cannot export.

        A fixed keep without point slots is one engine with the keep baked in.
        ``parts`` is the front/back pair, where torch picks the tokens: any
        threshold or keep, and point slots.
        """
        prune = self._trt_prune()
        slots = self.point_slot_grid
        if self.engine_preset != "default":
            if self.image_size != 1008 or self.patch_size != 14:
                raise ValueError("Mixed TensorRT presets require the native large 1008-pixel canvas")
            if slots != 1 or (prune and (prune.get("threshold") is not None or prune.get("mode", "drop") != "drop")):
                raise ValueError("Mixed TensorRT presets support no pruning or a fixed keep without point slots")
        if prune is None:
            return {} if slots == 1 else None
        if prune.get("mode", "drop") != "drop":
            return None
        config = {"after": prune["after"], "registers": prune.get("registers", 0)}
        if prune.get("threshold") is None and slots == 1:
            return {**config, "keep": prune["keep"]}
        return {**config, "parts": True, "slots": slots}

    def _trt_prune(self):
        """The pruning the engines run: the one in force, or, for a point-slot model
        with pruning switched off, its front/back pair keeping every token (the
        square heads engine has no slot layer)."""
        encoder = self.vision_model.encoder
        prune = encoder.active_prune()
        stored = getattr(encoder, "prune", None)
        if prune is None and stored is not None and self.point_slot_grid > 1:
            return {**stored, "keep": 1.0, "threshold": None}
        return prune

    def _detector_engines(self, config) -> list[Path]:
        engine = self.detector_engine_path
        if not config:
            return [preset_path(engine, self.engine_preset)]
        suffix = f"_b{config['after']}"
        if "keep" in config:
            suffix += f"_k{round(config['keep'] * 100)}"
        if config["registers"]:
            suffix += f"_r{config['registers']}"
        if not config.get("parts"):
            return [preset_path(engine.with_name(engine.stem + suffix + engine.suffix), self.engine_preset)]
        if config["slots"] > 1:
            suffix += f"_s{config['slots']}"
        return [engine.with_name(f"{engine.stem}{suffix}_{part}{engine.suffix}") for part in ("front", "back")]

    def _detector_parameters(self, config):
        yield from self._vision_parameters()
        yield from self._head_parameters()
        if config:
            yield from self.vision_model.encoder.token_scorer.parameters()
        if self.point_slot_head is not None:
            yield from self.point_slot_head.parameters()

    def _detector_fingerprint(self, config) -> list[float]:
        with torch.no_grad():
            stats = [
                torch.stack([p.double().sum(), p.double().square().sum()])
                for p in self._detector_parameters(config)
            ]
            return torch.stack(stats).flatten().cpu().tolist()

    def _detector_weights_state(self, config):
        key = "detector" + json.dumps(config, sort_keys=True)
        return self.parameter_state(key, lambda: self._detector_parameters(config))

    def _load_trt_detector(self, config, build: bool, _rebuilt: bool = False):
        engines = self._detector_engines(config)
        register_plugins(self.engine_preset)
        if not all(path.exists() for path in engines) and build and self._can_build():
            self._build_trt_detector(config, engines)
        if not all(path.exists() for path in engines):
            return None
        if config.get("parts"):
            front = TRTRunner(engines[0], input_names=["image"], output_names=["tokens", "priority"])
            back = TRTRunner(
                engines[1],
                input_names=["tokens", "token_index", "query_embeds"],
                output_names=BACK_OUTPUTS,
                reuse_outputs=False,
            )
            present = back.tensor_names()
            back.output_names = [name for name in BACK_OUTPUTS if name in present]
            has_embeddings = len(back.output_names) == len(BACK_OUTPUTS)
            image_runner, query_runner = front, back
            runner = (front, back)
        else:
            runner = PaddingFreeDetectorTRT(engines[0])
            has_embeddings = runner.has_embeddings
            image_runner = query_runner = runner.runner
        if not has_embeddings and build and not _rebuilt and self._can_build():
            # Exported before the engines returned class embeddings and head inputs (FLAME needs them).
            print(f"{engines[-1].name} predates the class_embeds/image_feats outputs; rebuilding it")
            del runner, image_runner, query_runner
            for path in engines:
                path.unlink(missing_ok=True)
            return self._load_trt_detector(config, build, _rebuilt=True)
        fp_path = engines[-1].with_name(engines[-1].name + ".json")
        # An engine without a fingerprint is trusted, as for the other engines.
        if fp_path.exists():
            fingerprint = json.loads(fp_path.read_text())["fingerprint"]
        else:
            fingerprint = self._detector_fingerprint(config)
        return {
            "runner": runner,
            "config": config,
            "path": engines[-1],
            "fingerprint": fingerprint,
            "state": None,
            "stale": False,
            "max_batch": image_runner.max_shape("image")[0],
            "max_queries": query_runner.max_shape("query_embeds")[0],
            "has_embeddings": has_embeddings,
        }

    def _build_trt_detector(self, config, engines: list[Path]):
        from OWLv2torch.torch_version.build_engine import build_detector_engine, build_pruned_detector_engines
        from OWLv2torch.torch_version.export import export_padding_free_detector, export_pruned_detector_parts

        onnx_paths = [path.with_suffix(".onnx") for path in engines]
        for path in (*engines, *onnx_paths):
            path.unlink(missing_ok=True)
        engines[0].parent.mkdir(parents=True, exist_ok=True)
        kwargs = self.engine_build_kwargs
        S = self.image_size
        shared = {"max_batch": kwargs["max_batch"], "max_queries": kwargs["max_queries"],
                  "workspace_gb": kwargs["workspace_gb"]}
        what = "pruned detector (front and back)" if config.get("parts") else "padding-free detector"
        print(f"Exporting OWLv2 {what} ONNX to {onnx_paths[0].parent}")
        with torch.inference_mode(False), self._stock_logit_scale():
            if config.get("parts"):
                export_pruned_detector_parts(
                    self, str(onnx_paths[0]), str(onnx_paths[1]), fp16=self.fp16, max_batch=kwargs["max_batch"]
                )
            else:
                # The ONNX exporter traces a dynamic batch using a two-image example.
                export_padding_free_detector(self, str(onnx_paths[0]), fp16=self.fp16,
                                             max_batch=max(2, kwargs["max_batch"]))
        print(f"Building OWLv2 {what} TensorRT engine to {engines[0].parent}")
        if config.get("parts"):
            prune = self._trt_prune()
            build_pruned_detector_engines(
                str(onnx_paths[0]), str(onnx_paths[1]), str(engines[0]), str(engines[1]),
                image_size=S, patch_size=self.patch_size, vision_dim=self.vision_dim, text_dim=self.text_dim,
                opt_keep=prune["keep"] if prune.get("threshold") is None else 0.25, **shared,
            )
        else:
            engine = build_detector_engine(
                onnx_file_path=str(onnx_paths[0]), engine_file_path=str(engines[0]),
                image_size=S, patch_size=self.patch_size, opt_hw=(S, S),
                engine_preset=self.engine_preset, **shared,
            )
            if engine is None and self.engine_preset != "default":
                raise RuntimeError(f"Failed to build {engines[0]}")
        if all(path.exists() for path in engines):
            engines[-1].with_name(engines[-1].name + ".json").write_text(
                json.dumps({"fingerprint": self._detector_fingerprint(config), "engine_preset": self.engine_preset})
            )

    def prepare_trt_detector(self, rebuild: bool = False):
        """Load the padding-free engine(s) for the current pruning, building them if missing.

        ``rebuild`` re-exports from the current weights (after a fine-tune).
        Returns False when there is none (no TensorRT, kv-mode pruning, or point
        slots without pruning, which do not export).
        """
        config = self._detector_config()
        if config is None or not (TRT_AVAILABLE and torch.cuda.is_available()):
            return False
        key = json.dumps(config, sort_keys=True)
        if rebuild:
            for path in self._detector_engines(config):
                path.unlink(missing_ok=True)
        elif self._trt_detectors.get(key) is not None:
            return True
        self._trt_detectors[key] = self._load_trt_detector(config, build=self.build_missing or rebuild)
        return self._trt_detectors[key] is not None

    def build_trt_detector(self):
        """Re-export and rebuild the padding-free engine(s) from the current weights."""
        return self.prepare_trt_detector(rebuild=True)

    def _needs_trt_detector(self, pixel_values) -> bool:
        """The fixed-size engines cannot serve this input or this tower."""
        if self.engine_preset != "default":
            return True
        cropped = tuple(pixel_values.shape[-2:]) != (self.image_size, self.image_size)
        no_square_engines = self.preprocess_pad_drop and (self.trt is None or self.trt_heads is None)
        return cropped or self._trt_prune() is not None or no_square_engines

    def _trt_detector_for(self, pixel_values, query_embeds):
        if not self._needs_trt_detector(pixel_values) or torch.is_grad_enabled():
            return None
        config = self._detector_config()
        if config is None or not (TRT_AVAILABLE and torch.cuda.is_available()):
            return None
        if self.engine_preset != "default":
            rows, cols = (side // self.patch_size for side in pixel_values.shape[-2:])
            if rows * cols < config.get("registers", 0):
                raise ValueError("Too few patches for the token scorer's registers. Increase long_side or disable pruning.")
            if pixel_values.shape[0] != 1:
                return None
        key = json.dumps(config, sort_keys=True)
        if key not in self._trt_detectors:
            self._trt_detectors[key] = self._load_trt_detector(
                config, build=self.engine_preset != "default" and self.build_missing
            )
        detector = self._trt_detectors[key]
        usable = (
            detector is not None
            and query_embeds.ndim == 2
            and query_embeds.shape[-1] == self.text_dim
            and 0 < query_embeds.shape[0] <= detector["max_queries"]
            and pixel_values.shape[0] <= detector["max_batch"]
            and pixel_values.is_cuda
            and query_embeds.device == pixel_values.device
            and (self.class_head.constant_logit_scale is None or detector["has_embeddings"])
            and self._trt_detector_matches_weights(detector)
        )
        return detector if usable else None

    def _trt_detector_matches_weights(self, detector) -> bool:
        state = self._detector_weights_state(detector["config"])
        if state != detector["state"]:
            current = self._detector_fingerprint(detector["config"])
            detector["stale"] = not _fingerprints_match(current, detector["fingerprint"])
            detector["state"] = state
            if detector["stale"]:
                warnings.warn(
                    f"Weights differ from those in {detector['path']}; using torch. "
                    "Call build_trt_detector() to rebuild the engine.",
                    stacklevel=4,
                )
        return not detector["stale"]

    def _detect_with_trt_detector(self, detector, pixel_values, query_embeds, query_mask):
        """Outputs as the torch path's: ``class_embeds`` and, in the extras, the heads' input features
        (``[B, rows, cols, D]`` for a padding-free grid, ``[B, tokens, D]`` when pruned). Both are
        None for an engine exported before it returned them."""
        batch_size = pixel_values.shape[0]
        if detector["config"].get("parts"):
            outputs = self._detect_with_trt_parts(detector["runner"], pixel_values, query_embeds)
        else:
            outputs = detector["runner"](pixel_values, query_embeds)
            self.detection_token_index = outputs[3].long()
            outputs = (*outputs[:3], *outputs[4:])
        pred_logits, objectness_logits, pred_boxes = outputs[:3]
        class_embeds, image_feats = (outputs[3], outputs[4]) if len(outputs) == 5 else (None, None)
        if not detector["config"].get("parts") and self.class_head.constant_logit_scale is not None:
            pred_logits = self._constant_scale_logits(class_embeds, image_feats, query_embeds)
        if image_feats is not None and not detector["config"]:
            rows, cols = (side // self.patch_size for side in pixel_values.shape[-2:])
            image_feats = image_feats.view(batch_size, rows, cols, image_feats.shape[-1])
        pred_logits = self._mask_shared_queries(pred_logits, query_mask)
        text_features = query_embeds.to(pred_logits.dtype).unsqueeze(0).expand(batch_size, -1, -1)
        return pred_logits, objectness_logits, pred_boxes, class_embeds, (image_feats, text_features)

    def _detect_with_trt_parts(self, runners, pixel_values, query_embeds):
        """Front engine, token choice in torch, back engine.

        With a threshold the images of a batch keep different numbers of tokens,
        so the back engine runs once per image and the outputs are padded to the
        widest, as the torch tower's are.
        """
        front, back = runners
        prune = self._trt_prune()
        tokens, priority = front(image=pixel_values.float())
        top, valid = select_tokens(priority, prune)
        full_index = self.full_grid_index(top, pixel_values.shape[-1] // self.patch_size)
        gather = torch.cat([torch.zeros_like(top[:, :1]), top + 1], dim=1)
        tokens = tokens.gather(1, gather.unsqueeze(-1).expand(-1, -1, tokens.shape[-1]))
        queries = query_embeds.float()
        self.detection_token_index = full_index if self.point_slot_head is None else None
        if valid is None:
            outputs = back(tokens=tokens, token_index=full_index.int(), query_embeds=queries)
            if self.class_head.constant_logit_scale is not None:
                outputs = list(outputs)
                outputs[0] = self._constant_scale_logits(outputs[3], outputs[4], queries)
            return tuple(outputs)
        outputs = []
        slots = self.point_slot_grid ** 2
        for image, count in enumerate(valid.sum(1).tolist()):
            part = back(
                tokens=tokens[image:image + 1, :1 + count],
                token_index=full_index[image:image + 1, :count].int(),
                query_embeds=queries,
            )
            pad = (top.shape[1] - count) * slots
            outputs.append([torch.nn.functional.pad(out, (0, 0) * (out.ndim - 2) + (0, pad)) for out in part])
        outputs = [torch.cat(outs) for outs in zip(*outputs)]
        if self.class_head.constant_logit_scale is not None:
            outputs[0] = self._constant_scale_logits(outputs[3], outputs[4], queries)
        outputs[0], outputs[1] = self.mask_padded_tokens(outputs[0], outputs[1], valid)
        return tuple(outputs)

    def load_token_scorer(self, path=None, keep=None, threshold=None, registers=None, min_keep=None):
        super().load_token_scorer(
            path, keep=keep, threshold=threshold, registers=registers, min_keep=min_keep
        )
        self.prepare_trt_detector()
        return self

    def set_token_pruning(self, threshold=None, keep=None, min_keep=0.02, registers=None, enabled=True):
        super().set_token_pruning(
            threshold=threshold, keep=keep, min_keep=min_keep, registers=registers, enabled=enabled
        )
        self.prepare_trt()
        return self

    @classmethod
    def from_checkpoint(cls, path, **kwargs) -> "OwlV2TRT":
        """:meth:`OwlV2.from_checkpoint` with TensorRT engines built from the checkpoint's weights.

        The engines live in ``trt_<checkpoint name>/`` next to the checkpoint unless
        ``output_dir`` (or explicit engine paths) say otherwise, so they never mix
        with the pretrained model's. Missing ones are built here, which takes a
        minute or two the first time; pass ``build_missing=False`` to only load.
        """
        path = Path(path)
        kwargs.setdefault("output_dir", path.parent / f"trt_{path.stem}")
        build_missing = kwargs.pop("build_missing", True)
        checkpoint = torch.load(path, map_location="cpu", weights_only=False)
        # Engines are built after the weights are in, never from the pretrained ones.
        model = cls(model_type=checkpoint.get("model_type", "base"), build_missing=False, **kwargs)
        model.apply_checkpoint(checkpoint).eval()
        model.build_missing = build_missing
        # Engines found at construction were checked against the pretrained weights.
        model.trt = model.trt_heads = None
        model.prepare_trt()
        return model

    def prepare_trt(self):
        """Build (if allowed) and load the engines the current configuration runs on."""
        if self.engine_preset != "default" or self._trt_prune() is not None or self.preprocess_pad_drop:
            self.prepare_trt_detector()
            return self
        if self.build_missing:
            self._ensure_artifacts()
        if self.trt is None:
            self._load_trt_vision()
        if self.trt_heads is None:
            self._load_trt_heads()
        return self

    # ------------------------------------------------------------------ vision

    # The vision engine is guarded like the heads engine: it bakes in the tower
    # it was exported from, so a checkpoint that fine-tunes vision blocks would
    # otherwise be scored with pretrained features, silently.

    def _vision_parameters(self):
        # The token scorer is not in the vision engine; the pruned engines add it.
        for name, parameter in self.vision_model.named_parameters():
            if "token_scorer." not in name:
                yield parameter

    def _vision_fingerprint(self) -> list[float]:
        with torch.no_grad():
            stats = [
                torch.stack([p.double().sum(), p.double().square().sum()])
                for p in self._vision_parameters()
            ]
            return torch.stack(stats).flatten().cpu().tolist()

    def _vision_state(self):
        return self.parameter_state("vision", self._vision_parameters)

    def _vision_fingerprint_path(self) -> Path:
        return self.engine_path.with_name(self.engine_path.name + ".json")

    def _load_trt_vision(self):
        self.trt = None
        if not (TRT_AVAILABLE and torch.cuda.is_available() and self.engine_path.exists()):
            return
        self.trt = TRTRunner(
            self.engine_path,
            input_names=["image"],
            output_names=["cls_emb", "full_output"],
        )
        # An engine without a fingerprint is trusted to match the weights at load
        # time (the pretrained ones here), so a checkpoint loaded later still trips it.
        fp_path = self._vision_fingerprint_path()
        if fp_path.exists():
            self._trt_vision_fingerprint = json.loads(fp_path.read_text())["fingerprint"]
        else:
            self._trt_vision_fingerprint = self._vision_fingerprint()
        self._trt_vision_state = None
        self._trt_vision_stale = False

    def build_trt_vision(self):
        """Re-export and rebuild the vision engine from the current vision weights."""
        from OWLv2torch.torch_version.export import export_vision_tower

        for path in (self.engine_path, self.onnx_path):
            path.unlink(missing_ok=True)
        self.onnx_path.parent.mkdir(parents=True, exist_ok=True)
        print(f"Exporting OWLv2 vision ONNX to {self.onnx_path}")
        with torch.inference_mode(False):
            export_vision_tower(self.vision_model, str(self.onnx_path), self.image_size, fp16=self.fp16)
        if not self._can_build():
            return
        from OWLv2torch.torch_version.build_engine import build_engine

        print(f"Building OWLv2 vision TensorRT engine to {self.engine_path}")
        build_engine(
            onnx_file_path=str(self.onnx_path),
            engine_file_path=str(self.engine_path),
            **self.engine_build_kwargs,
        )
        self._vision_fingerprint_path().write_text(
            json.dumps({"fingerprint": self._vision_fingerprint()})
        )
        self._load_trt_vision()

    def trt_vision_matches_weights(self) -> bool:
        """False when the vision weights changed since the engine was built."""
        if self.trt is None:
            return False
        state = self._vision_state()
        if state != self._trt_vision_state:
            current = self._vision_fingerprint()
            self._trt_vision_stale = not _fingerprints_match(current, self._trt_vision_fingerprint)
            self._trt_vision_state = state
            if self._trt_vision_stale:
                warnings.warn(
                    f"Vision weights differ from those in {self.engine_path}; using "
                    "the torch vision tower. Call build_trt_vision() to rebuild the engine.",
                    stacklevel=3,
                )
        return not self._trt_vision_stale

    @timer("trt_inference")
    def trt_inference(self, pixel_data: torch.Tensor):
        pooled_output, full_vision = self.trt(image=pixel_data)
        # The engine was exported from VisionTower directly, so shapes should
        # already be (B, D) and (B, num_positions, D). Reshapes below are
        # defensive against engines built before shape metadata was preserved.
        if pooled_output.dim() != 2:
            pooled_output = pooled_output.reshape(pixel_data.shape[0], -1)
        if full_vision.dim() != 3:
            full_vision = full_vision.reshape(
                pixel_data.shape[0], self.vision_model.num_positions, self.vision_dim
            )
        return pooled_output, full_vision

    def set_preprocessing(self, blur: float = 0.0, long_side: int | None = None, pad_drop: bool = False):
        super().set_preprocessing(blur=blur, long_side=long_side, pad_drop=pad_drop)
        if self.preprocess_pad_drop:
            self.prepare_trt_detector()
        return self

    def _get_vision_outputs(self, pixel_values):
        square = tuple(pixel_values.shape[-2:]) == (self.image_size, self.image_size)
        fits = (
            self.trt is not None
            and not torch.is_grad_enabled()
            and pixel_values.is_cuda
            and pixel_values.shape[0] <= self.trt.max_shape("image")[0]
        )
        if square and fits and self.trt_vision_matches_weights():
            return self.trt_inference(pixel_values)
        return self.vision_model(pixel_values)


def _parse_args():
    p = argparse.ArgumentParser(description="Run OWLv2 with an optional TensorRT vision tower.")
    p.add_argument("--output-dir", default=".")
    p.add_argument("--onnx", default=None)
    p.add_argument("--engine", default=None)
    p.add_argument("--heads-engine", default=None)
    p.add_argument("--no-trt-heads", action="store_true")
    p.add_argument("--model-type", default="base", choices=["base", "large"])
    p.add_argument("--image", default="img.jpg")
    p.add_argument("--min-batch", type=int, default=1)
    p.add_argument("--opt-batch", type=int, default=1)
    p.add_argument("--max-batch", type=int, default=8)
    p.add_argument("--max-queries", type=int, default=256)
    p.add_argument("--workspace-gb", type=int, default=8)
    p.add_argument("--no-fp16", action="store_true", help="export fp32 ONNX (fp32 engine)")
    p.add_argument("--no-build", action="store_true")
    return p.parse_args()


if __name__ == "__main__":
    args = _parse_args()
    model = OwlV2TRT(
        engine_path=args.engine,
        onnx_path=args.onnx,
        heads_engine_path=args.heads_engine,
        trt_heads=not args.no_trt_heads,
        output_dir=args.output_dir,
        model_type=args.model_type,
        build_missing=not args.no_build,
        min_batch=args.min_batch,
        opt_batch=args.opt_batch,
        max_batch=args.max_batch,
        max_queries=args.max_queries,
        workspace_gb=args.workspace_gb,
        fp16=not args.no_fp16,
    )

    if not Path(args.image).exists():
        print(f"No image found at {args.image}; artifact setup is complete.")
        raise SystemExit(0)

    img = Image.open(args.image)
    img_array = np.array(img.resize((model.image_size, model.image_size)))
    inputs = img_array.transpose(2, 0, 1)  # (3, H, W)

    model.eval()
    model.cuda()
    print(inputs.shape, inputs.dtype)

    im_pt = torch.from_numpy(inputs).unsqueeze(0).float().cuda()
    res = model.get_vision_features(im_pt)
    print([t.shape for t in res])

    # Quick micro-benchmark of the vision tower.
    for _ in range(10):
        with timer("infer"):
            model.get_vision_features(im_pt)
    torch.cuda.synchronize()
    timer.print_metrics()
