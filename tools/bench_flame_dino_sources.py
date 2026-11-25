"""Latency of FLAME's DINO-source stage: preprocessing, encoder and 2x2 ROI pooling, batch one.

ConvNeXt (timm DINOv3) trunks are exported with the same stage maps and norms as
``benchmark_flame_dino.py --dino-model timm:convnext_* --convnext-stages ...`` to an fp16 ONNX and a
static-shape TensorRT engine (square ``long_side``: DIOR's 800x800 images all map to one shape).
DINOv2 ViTs (timm) use the repo's TensorRT engine (``DinoV2TRT``) and the Triton ROIAlign, as in the
fast path. Every source pools the same proposal boxes from a real DIOR image. Stages are timed with
CUDA events after warm-up; p50 over ``--iters``.

    .venv/bin/python tools/bench_flame_dino_sources.py --output logs/flame_dino/convnext/latency_5070ti.json
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent))
from benchmark_flame_dino import DinoRegions  # noqa: E402

from OWLv2torch.torch_version.build_engine import build_profile_engine  # noqa: E402
from OWLv2torch.torch_version.owlv2_tensorrt import TRTRunner, trt  # noqa: E402

DEFAULT_SOURCES = [
    "timm:convnext_tiny.dinov3_lvd1689m@1280:16,32",
    "timm:convnext_small.dinov3_lvd1689m@1280:16,32",
    "timm:convnext_base.dinov3_lvd1689m@1280:16,32",
    "timm:convnext_base.dinov3_lvd1689m@1280:16",
    "timm:convnext_base.dinov3_lvd1689m@800:16,32",
    "dinov2_vitl14@560",
    "dinov2_vitl14@1120",
]


class Trunk(torch.nn.Module):
    """ConvNeXt stage maps after the same per-stage layer norm as ``DinoRegions._pool_maps``."""

    def __init__(self, regions: DinoRegions, indices):
        super().__init__()
        self.model, self.indices = regions.model, indices
        self.norms = [(None if w is None else w.half(), None if b is None else b.half()) for w, b in regions.stage_norms]

    def forward(self, x):
        maps = self.model.forward_intermediates(x, indices=self.indices, intermediates_only=True)
        out = []
        for fmap, (weight, bias) in zip(maps, self.norms):
            y = fmap.permute(0, 2, 3, 1)
            out.append(F.layer_norm(y, y.shape[-1:], weight, bias, eps=1e-6).permute(0, 3, 1, 2).contiguous())
        return tuple(out)


def convnext_engine(regions: DinoRegions, name: str, side: int, out_dir: Path, device):
    reductions = [f["reduction"] for f in regions.model.feature_info]
    indices = [max(i for i, r in enumerate(reductions) if r == s) for s in regions.strides]
    gpu = re.sub(r"[^a-z0-9]+", "_", torch.cuda.get_device_name(device).lower())
    stem = f"{name.split(':')[1].replace('.', '_')}_s{'+'.join(map(str, regions.strides))}_{side}"
    onnx_path, engine_path = out_dir / f"{stem}.onnx", out_dir / f"{stem}_fp16_{gpu}_trt{trt.__version__}.engine"
    outputs = [f"s{s}" for s in regions.strides]
    if not engine_path.exists():
        out_dir.mkdir(parents=True, exist_ok=True)
        trunk = Trunk(regions, indices).half().eval()
        dummy = torch.zeros(1, 3, side, side, device=device, dtype=torch.float16)
        with torch.inference_mode():
            torch.onnx.export(trunk, (dummy,), str(onnx_path), input_names=["pixels"], output_names=outputs,
                              opset_version=18, dynamo=False)
        print(f"Building {engine_path}", flush=True)
        shape = (1, 3, side, side)
        if build_profile_engine(str(onnx_path), str(engine_path), {"pixels": (shape, shape, shape)}) is None:
            raise RuntimeError(f"TensorRT build failed for {onnx_path}")
    return TRTRunner(engine_path, ["pixels"], outputs, device=device)


def timed(fn, iters, warmup):
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    times = []
    for _ in range(iters):
        start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        start.record()
        fn()
        end.record()
        end.synchronize()
        times.append(start.elapsed_time(end))
    return {"p50": float(np.median(times)), "p95": float(np.percentile(times, 95)), "mean": float(np.mean(times))}


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--sources", nargs="+", default=DEFAULT_SOURCES,
                   help="<model>@<long side>[:<convnext strides>] (model as benchmark_flame_dino's --dino-model).")
    p.add_argument("--image", default="/mnt/datasets/sat/dior_coco/test/images/10.jpg")
    p.add_argument("--boxes", type=int, default=3600, help="Proposal boxes pooled per image (OWL-base's grid).")
    p.add_argument("--iters", type=int, default=200)
    p.add_argument("--warmup", type=int, default=30)
    p.add_argument("--engine-dir", type=Path, default=Path("trt_engines/convnext_dino"))
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args()
    device = torch.device(args.device)
    torch.cuda.set_device(device)  # CUDA events record on the current device
    image = Image.open(args.image).convert("RGB")
    W, H = image.size
    g = torch.Generator().manual_seed(0)
    centre = torch.rand(args.boxes, 2, generator=g) * torch.tensor([W, H])
    size = torch.exp(torch.empty(args.boxes, 2).uniform_(np.log(8), np.log(400), generator=g))
    boxes = torch.cat((centre - size / 2, centre + size / 2), 1).clamp(min=0).clamp(max=float(max(W, H))).to(device)

    results = {}
    for spec in args.sources:
        name, _, rest = spec.partition("@")
        side, _, strides = rest.partition(":")
        side = int(side)
        if name.startswith("timm:convnext"):
            stages = [int(s) for s in strides.split(",")]
            regions = DinoRegions(name, side, device, convnext_stages=stages)
            regions.model.half()
            runner = convnext_engine(regions, name, side, args.engine_dir, device)
            pixels = regions.preprocess(image)
            if tuple(pixels.shape[-2:]) != (side, side):
                raise ValueError(f"{spec}: preprocessing gives {tuple(pixels.shape)}, engine is static {side}x{side}")
            encoder = lambda: runner(pixels.half())  # noqa: E731
            maps = [m.clone() for m in encoder()]
            # Agreement with the fp32 torch maps behind the FLAME numbers (same per-stage norm).
            reductions = [f["reduction"] for f in regions.model.feature_info]
            indices = [max(i for i, r in enumerate(reductions) if r == s) for s in regions.strides]
            with torch.inference_mode():
                regions.model.float()
                reference = regions.model.forward_intermediates(pixels.float(), indices=indices, intermediates_only=True)
                regions.model.half()
                cos = []
                for fmap, ref, (w, b) in zip(maps, reference, regions.stage_norms):
                    y = ref.permute(0, 2, 3, 1)
                    ref = F.layer_norm(y, y.shape[-1:], w, b, eps=1e-6).permute(0, 3, 1, 2)
                    cos.append(F.cosine_similarity(fmap.float(), ref, dim=1).mean().item())
            agreement = {"trt_vs_torch_fp32_map_cos": cos}
            del reference
            from torchvision.ops import roi_align

            h, w = pixels.shape[-2:]
            pixel_boxes = (boxes * boxes.new_tensor([w / W, h / H, w / W, h / H])).float()
            rois = torch.cat((pixel_boxes.new_zeros(len(pixel_boxes), 1), pixel_boxes), 1)

            def pool_torchvision():
                return torch.cat([roi_align(m.float(), rois, 2, 1 / s, -1, True) for m, s in zip(maps, regions.strides)],
                                 1).flatten(1)

            from OWLv2torch.torch_version.roi_align_triton import adaptive_roi_align_2x2

            stage_tokens = [m.flatten(2).transpose(1, 2).contiguous() for m in maps]  # [1, h*w, C] per stage
            stage_boxes = [pixel_boxes / s for s in regions.strides]

            def pool():
                # The engine's maps are already normed, so pooling is ROIAlign alone (Triton, as the ViT path).
                return torch.cat([adaptive_roi_align_2x2(t, b, m.shape[-2], m.shape[-1]).view(len(b), -1, 4)
                                  for t, b, m in zip(stage_tokens, stage_boxes, maps)], 1).flatten(1)

            pooled = pool()
            reference_pool = pool_torchvision()
            agreement["triton_vs_torchvision_pool_max_abs"] = float((pooled - reference_pool).abs().max())
            agreement["torchvision_roi_ms"] = timed(pool_torchvision, 20, 5)["p50"]
            backend = "TensorRT fp16 static, Triton ROIAlign per stage"
        else:
            regions = DinoRegions(name, side, device, backend="trt", trt_dir="trt_engines", roi_backend="triton")
            pixels = regions.preprocess(image)
            encoder = lambda: regions.patch_tokens(pixels)  # noqa: E731
            tokens = encoder()
            pool = lambda: regions.pool(tokens, pixels.shape[-2:], image.size, boxes)  # noqa: E731
            pooled = pool()
            agreement = None
            backend = "DinoV2TRT fp16, Triton ROIAlign"
        stages = {"preprocess": timed(lambda: regions.preprocess(image), args.iters, args.warmup),
                  "encoder": timed(encoder, args.iters, args.warmup),
                  "roi_align": timed(pool, args.iters, args.warmup)}
        total = sum(s["p50"] for s in stages.values())
        results[spec] = {"backend": backend, "input": list(pixels.shape), "pooled_dim": pooled.shape[1],
                         "stages_ms": stages, "total_p50_ms": total, "agreement": agreement}
        print(f"{spec:52s} input {tuple(pixels.shape[-2:])} pre {stages['preprocess']['p50']:6.2f}  enc "
              f"{stages['encoder']['p50']:6.2f}  roi {stages['roi_align']['p50']:5.2f}  total {total:6.2f} ms"
              + (f"  {agreement}" if agreement else ""), flush=True)
        del regions, encoder, pool
        torch.cuda.empty_cache()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps({"gpu": torch.cuda.get_device_name(device), "torch": torch.__version__,
                                       "tensorrt": trt.__version__, "image": args.image, "boxes": args.boxes,
                                       "iters": args.iters, "results": results}, indent=1) + "\n")
    print(f"Wrote {args.output}")


if __name__ == "__main__":
    main()
