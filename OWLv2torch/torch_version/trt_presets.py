"""Optional batch-one detector presets. Keep TensorRT and Triton imports lazy."""

from contextlib import contextmanager
from pathlib import Path
from tempfile import TemporaryDirectory

# Preserve the filenames of the original SM120 benchmark plans.
_SUFFIXES = {
    "default": "",
    "fp8": "_mixed_fp8",
    "balanced": "_mixed_fp8_nv4_late",
    "fast": "_mixed_fp8_nv4_all_had",
    "max": "_mixed_fp8_nv4_all",
}
ENGINE_PRESETS = tuple(_SUFFIXES)


def validate_preset(preset, model_type, fp16=True):
    if preset not in ENGINE_PRESETS:
        raise ValueError(
            f"Unknown engine_preset {preset!r}. Choose from {ENGINE_PRESETS}"
        )
    if preset != "default" and (model_type != "large" or not fp16):
        raise ValueError(
            "Mixed TensorRT presets require model_type='large' and fp16=True"
        )


def preset_path(path, preset):
    path = Path(path)
    return path.with_name(path.stem + _SUFFIXES[preset] + path.suffix)


def register_plugins(preset):
    if preset == "default":
        return
    import torch

    if not torch.cuda.is_available() or torch.cuda.get_device_capability() != (12, 0):
        raise RuntimeError("Mixed TensorRT presets require an SM120 CUDA device")
    try:
        if preset == "fp8":
            from ._trt_fp8 import register
        else:
            from ._trt_nvfp4 import register
    except ImportError as exc:
        raise RuntimeError(
            "Mixed TensorRT presets require TensorRT and Triton"
        ) from exc
    register()


@contextmanager
def detector_graph(source, preset):
    """Transform a standard detector export without changing the source ONNX."""
    if preset == "default":
        yield source
        return
    register_plugins(preset)
    from . import _trt_fp8

    with TemporaryDirectory() as work:
        graph = Path(work) / "fp8.onnx"
        _trt_fp8.rewrite(source, graph)
        if preset != "fp8":
            from . import _trt_nvfp4

            output = Path(work) / "detector.onnx"
            _trt_nvfp4.rewrite(
                graph,
                output,
                first=16 if preset == "balanced" else 0,
                rot=preset == "fast",
            )
            graph = output
        yield graph
