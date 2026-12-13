"""Experimental large OWLv2 plugin for TensorRT 11.3 on SM120.

Run from the repo root on the 5070 Ti with the existing large FP16 exports.
    uv run python tools/arch_speedup/trt_fp8_attention.py --build --eval
    uv run python tools/arch_speedup/trt_fp8_attention.py --pruned --build --eval

Omit --build to reuse the separate mixed engines. In Python call register()
on the target device before loading PaddingFreeDetectorTRT(paths(pruned)[1]).
These plans need the Python plugin in the loading process. Batch one only.
Use patch-aligned crops up to 1008 square with at least 16 patches for the
pruned export. Layer 23 stays in FP16 due to its high quantization error.
"""

import argparse
import statistics
import sys
import tempfile
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from OWLv2torch.torch_version._trt_fp8 import register, rewrite
from OWLv2torch.torch_version.build_engine import build_detector_engine
from OWLv2torch.torch_version.owlv2_tensorrt import PaddingFreeDetectorTRT


def paths(pruned):
    name = "owlv2_padfree_large_sm120" + ("_b8_k60_r16" if pruned else "")
    base = Path("trt_engines") / name
    return base.with_suffix(".engine"), base.with_name(name + "_mixed_fp8.engine")


def build(pruned):
    ref, dst = paths(pruned)
    with tempfile.TemporaryDirectory() as work:
        graph = Path(work) / "mixed.onnx"
        rewrite(ref.with_suffix(".onnx"), graph)
        engine = build_detector_engine(
            str(graph),
            str(dst),
            image_size=1008,
            patch_size=14,
            opt_hw=(1008, 1008),
            max_batch=1,
        )
        if engine is None:
            raise RuntimeError("TensorRT build failed")
        print(dst)


@torch.inference_mode()
def bench(runners):
    from tools.bench_trt_inference import profile_kernels

    q = torch.randn(80, 768, device="cuda")
    for h in (574, 756, 1008):
        x = torch.randn(1, 3, h, 1008, device="cuda")

        def timed(r, x=x):
            start, end = (
                torch.cuda.Event(enable_timing=True),
                torch.cuda.Event(enable_timing=True),
            )
            start.record()
            for _ in range(4):
                r(x, q)
            end.record()
            end.synchronize()
            return start.elapsed_time(end) / 4

        for r in runners:
            timed(r)
            if not torch.isfinite(r(x, q)[0]).all():
                raise ValueError("nonfinite logits")
        times = [[], []]
        for j in range(8):
            for i in (0, 1) if j % 2 == 0 else (1, 0):
                times[i].append(timed(runners[i]))
        print(
            h,
            "x 1008 ms FP16 / mixed",
            *(round(statistics.median(t), 3) for t in times),
        )
        if h == 756:
            _, kernels = profile_kernels(lambda x=x: runners[1](x, q), 5)
            print(
                [
                    (name, round(us, 1), calls // 5)
                    for name, (us, calls) in kernels.items()
                    if name in ("_attention", "pack") or "mha" in name
                ]
            )


def evaluate(runners, root, labels=("ref", "mixed")):
    from OWLv2torch import OwlV2, tokenize
    from tools.ovd_eval import (
        CocoFileDetectionDataset,
        coco_eval_with_custom_sizes,
        run_detection_inference,
    )

    ds = CocoFileDetectionDataset(
        root / "annotations/instances_val2017_mini500.json", root / "val2017"
    )
    model = OwlV2("large").cuda().eval()
    model.set_preprocessing(pad_drop=True)
    tokens = tokenize(
        ["a photo of " + n for n in ds.class_names], context_length=16, truncate=True
    ).cuda()
    with torch.inference_mode():
        queries, _ = model.encode_detection_queries(tokens, tokens == 0)
    for mode, r in zip(labels, runners, strict=True):

        def predict(m, x, engine=r):
            return engine(x, queries)[:3]

        det = run_detection_inference(
            model,
            ds,
            "cuda",
            score_threshold=0.0,
            top_k=300,
            batch_size=1,
            fast_preprocess=True,
            use_autocast=False,
            num_workers=2,
            desc=mode,
            predict_fn=predict,
            postprocess_model=model,
            multi_label=True,
        )
        print(
            coco_eval_with_custom_sizes(ds.build_coco_gt(), det, ds.class_names, mode)
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--build", action="store_true")
    parser.add_argument("--pruned", action="store_true")
    parser.add_argument("--eval", action="store_true")
    parser.add_argument("--coco", type=Path, default=Path("/mnt/datasets/coco"))
    args = parser.parse_args()
    print(torch.cuda.get_device_name())
    register()
    if args.build:
        build(args.pruned)
    runners = [PaddingFreeDetectorTRT(str(p)) for p in paths(args.pruned)]
    bench(runners)
    if args.eval:
        evaluate(runners, args.coco)
