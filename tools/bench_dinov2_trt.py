"""Compare DINOv2 FP32, FLAME's torch AMP, and TensorRT on the same images."""

import argparse
from statistics import median
from time import perf_counter

import torch
import torch.nn.functional as F
from PIL import Image

from benchmark_flame_dino import DinoRegions


def measure(fn, device, warmup, iters):
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize(device)
    times = []
    for _ in range(iters):
        start = perf_counter()
        output = fn()
        torch.cuda.synchronize(device)
        times.append((perf_counter() - start) * 1000)
    return output, median(times)


def agreement(reference, result):
    reference, result = reference.float(), result.float()
    cosine = F.cosine_similarity(reference, result, dim=-1)
    relative_l2 = (result - reference).norm() / reference.norm()
    return f"cos mean/min {cosine.mean():.7f}/{cosine.min():.7f}, rel L2 {relative_l2:.4%}"


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default="dinov2_vitb14")
    parser.add_argument("--long-side", type=int, default=896)
    parser.add_argument("--images", nargs="+", default=["img.jpg"])
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--trt-dir", default="trt_engines")
    parser.add_argument("--warmup", type=int, default=5)
    parser.add_argument("--iters", type=int, default=15)
    args = parser.parse_args()
    device = torch.device(args.device)
    if device.type != "cuda" or not torch.cuda.is_available():
        parser.error("the comparison requires CUDA")
    if args.warmup < 0 or args.iters < 1:
        parser.error("--warmup must be nonnegative and --iters must be positive")
    torch.set_float32_matmul_precision("highest")
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_fp16_accumulation = True  # Match FLAME.
    trt_dino = DinoRegions(args.model, args.long_side, device, "trt", args.trt_dir)
    torch_dino = DinoRegions(args.model, args.long_side, device)
    print(f"{torch.cuda.get_device_name(device)} | {args.model} | median of {args.iters} synchronized runs")

    def torch_amp(pixels):
        with torch.autocast("cuda", dtype=torch.float16):
            return torch_dino.patch_tokens(pixels)

    for path in args.images:
        with Image.open(path) as opened:
            image = opened.convert("RGB")
        pixels = torch_dino.preprocess(image)
        w, h = image.size
        boxes = pixels.new_tensor([[0, 0, 1, 1], [0.1, 0.1, 0.3, 0.35], [0.4, 0.2, 0.8, 0.45],
                                   [0.25, 0.45, 0.45, 0.8], [0.75, 0.8, 0.9, 0.95]])
        boxes *= boxes.new_tensor([w, h, w, h])

        ref, ref_ms = measure(lambda: torch_dino.patch_tokens(pixels), device, args.warmup, args.iters)
        amp, amp_ms = measure(lambda: torch_amp(pixels), device, args.warmup, args.iters)
        trt, trt_ms = measure(lambda: trt_dino.patch_tokens(pixels), device, args.warmup, args.iters)
        ref_roi = torch_dino.pool(ref, pixels.shape[-2:], image.size, boxes)
        amp_roi = torch_dino.pool(amp, pixels.shape[-2:], image.size, boxes)
        trt_roi = torch_dino.pool(trt, pixels.shape[-2:], image.size, boxes)
        print(f"\n{path} | input {pixels.shape[-1]}x{pixels.shape[-2]} | {ref.shape[1]} patch tokens")
        print(f"  torch FP32: {ref_ms:.2f} ms")
        print(f"  torch AMP:  {amp_ms:.2f} ms")
        print(f"  TRT FP16:   {trt_ms:.2f} ms  ({amp_ms / trt_ms:.2f}x vs AMP, {ref_ms / trt_ms:.2f}x vs FP32)")
        for label, ref_tokens, other, ref_pooled, pooled in (
            ("torch AMP vs FP32", ref, amp, ref_roi, amp_roi),
            ("TRT FP16 vs FP32", ref, trt, ref_roi, trt_roi),
            ("TRT FP16 vs AMP", amp, trt, amp_roi, trt_roi),
        ):
            print(f"  {label:18s} patches {agreement(ref_tokens, other)} | ROI {agreement(ref_pooled, pooled)}")


if __name__ == "__main__":
    main()
