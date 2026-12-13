"""Experimental OWLv2 large TensorRT FP8 + NVFP4 MLP sweep on SM120.

Run from the repo root with the existing pruned large FP16 and FP8 plans
and FP16 ONNX export from trt_fp8_attention.py.
    uv run python tools/arch_speedup/trt_nvfp4_mlp.py --build --eval

Omit --build for cached plans. Call register() before loading these plans in
another Python process. Requires TensorRT 11.3, Triton and CUDA PyTorch with
torch._scaled_mm and torch._C._construct_storage_from_data_pointer.
All plans use batch 1, 60% keep and patch-aligned crops (at least 16 patches).
Late covers blocks 17-24. Had variants use signed blockwise Hadamard rotations
on both sides of each NVFP4 GEMM. FP8 attention skips block 23.
"""

import argparse
import statistics
import sys
import tempfile
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from OWLv2torch.torch_version._trt_nvfp4 import register, rewrite
from tools.arch_speedup import trt_fp8_attention as fp8


def path(mode):
    ref, mixed = fp8.paths(True)
    if mode == "ref":
        return ref
    if mode == "fp8":
        return mixed
    return mixed.with_name(mixed.stem + "_nv4_" + mode + ".engine")


def build(modes):
    with tempfile.TemporaryDirectory() as work:
        src = Path(work) / "mixed.onnx"
        fp8.rewrite(path("ref").with_suffix(".onnx"), src)
        for mode in modes:
            dst = Path(work) / "nv4.onnx"
            rewrite(
                src, dst, 16 if mode.startswith("late") else 0, mode.endswith("had")
            )
            print("building", mode)
            engine = fp8.build_detector_engine(
                str(dst),
                str(path(mode)),
                image_size=1008,
                patch_size=14,
                opt_hw=(1008, 1008),
                max_batch=1,
            )
            if engine is None:
                raise RuntimeError("build failed")
            print("built", mode)
            del engine


MODES = ("ref", "fp8", "late", "late_had", "all", "all_had")


@torch.inference_mode()
def benchmark(runners):
    from tools.bench_trt_inference import profile_kernels

    q = torch.randn(80, 768, device="cuda")
    start = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    for h in (574, 756, 1008):
        x = torch.randn(1, 3, h, 1008, device="cuda")
        times = {mode: [] for mode in runners}
        for r in runners.values():
            for _ in range(3):
                out = r(x, q)
            if not torch.isfinite(out[0]).all():
                raise ValueError("nonfinite logits")
        for j in range(8):
            for mode in list(runners) if j % 2 == 0 else list(reversed(runners)):
                start.record()
                for _ in range(4):
                    runners[mode](x, q)
                end.record()
                end.synchronize()
                times[mode].append(start.elapsed_time(end) / 4)
        print(
            h,
            "x 1008 ms",
            {mode: round(statistics.median(v), 3) for mode, v in times.items()},
        )
        if h == 756:
            for mode, r in runners.items():
                if mode in ("ref", "fp8"):
                    continue
                _, kernels = profile_kernels(lambda x=x, r=r: r(x, q), 4)
                print(
                    mode,
                    [
                        (name[:80], round(us, 1), calls // 4)
                        for name, (us, calls) in kernels.items()
                        if name in ("_pack_act", "_finish", "_attention")
                        or "fp4" in name.lower()
                        or "e2m1" in name.lower()
                    ],
                )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--modes", nargs="+", choices=MODES, default=MODES)
    parser.add_argument("--build", action="store_true")
    parser.add_argument("--eval", action="store_true")
    parser.add_argument("--coco", type=Path, default=Path("/mnt/datasets/coco"))
    args = parser.parse_args()
    print(torch.cuda.get_device_name())
    register()
    if args.build:
        build([m for m in args.modes if m not in ("ref", "fp8")])
    runners = {mode: fp8.PaddingFreeDetectorTRT(str(path(mode))) for mode in args.modes}
    benchmark(runners)
    if args.eval:
        fp8.evaluate(runners.values(), args.coco, runners.keys())
