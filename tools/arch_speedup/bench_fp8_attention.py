"""Experimental SM120 OWLv2 attention, batch one, no mask, 64 channels per head.

Run from the repo root with 'uv run python tools/arch_speedup/bench_fp8_attention.py'.
Times a potential plugin boundary (contiguous FP16 [N,3,H,64] to [N,H,64]).
The baseline profiles actual fused MHA kernels inside existing padding-free TRT
engines. This does not measure the effect of plugin insertion on adjacent layers.
"""

import argparse
import sys
from pathlib import Path
from types import MethodType

import torch
import triton
import triton.language as tl

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from OWLv2torch import OwlV2
from OWLv2torch.torch_version.owlv2_tensorrt import PaddingFreeDetectorTRT
from tools.bench_trt_inference import profile_kernels


# Pack head-major Q/K and transposed V in a single pass, zero padding the tail.
# Small power-of-two scales preserve range for FP16 tensor core accumulators.
@triton.jit
def pack(X, Y, N, H: tl.constexpr, S):
    b = tl.program_id(0)
    h = tl.program_id(1)
    i = b * 64 + tl.arange(0, 64)
    j = tl.arange(0, 64)
    for a in tl.static_range(3):
        x = tl.load(
            X + ((i[:, None] * 3 + a) * H + h) * 64 + j[None, :], i[:, None] < N, 0.0
        )
        dst = Y + ((a * H + h) * S * 64)
        y = (x * 2.0).to(tl.float8e4nv)
        if a == 2:
            tl.store(dst + j[:, None] * S + i[None, :], tl.trans(y))
        else:
            tl.store(dst + i[:, None] * 64 + j[None, :], y)


@triton.jit
def _attention(
    X,
    O,
    N,
    H: tl.constexpr,
    S,
    M: tl.constexpr,
    B: tl.constexpr,
):
    h = tl.program_id(1)
    i = tl.program_id(0) * M + tl.arange(0, M)
    j = tl.arange(0, 64)
    k = tl.arange(0, B)
    q = tl.load(X + (h * S + i[:, None]) * 64 + j[None, :])
    m = tl.full((M,), -float("inf"), tl.float32)
    denom = tl.full((M,), 0.0, tl.float32)
    acc = tl.full((M, 64), 0.0, tl.float32)
    for z in range(tl.cdiv(N, B)):
        r = z * B + k
        key = tl.load(X + ((H + h) * S + r[:, None]) * 64 + j[None, :])
        val = tl.load(X + (2 * H + h) * S * 64 + j[None, :] * S + r[:, None])
        score = tl.dot(q, tl.trans(key), out_dtype=tl.float16).to(tl.float32)
        # Undo both input scales and divide by sqrt(64) before base-2 softmax.
        score = tl.where(r[None, :] < N, score * (1.44269504 / 32.0), -float("inf"))
        mx = tl.maximum(m, tl.max(score, 1))
        alpha = tl.exp2(m - mx)
        p = tl.exp2(score - mx[:, None])
        denom = denom * alpha + tl.sum(p, 1)
        # P is scaled by 16 and V by 2. Undo both after online normalization.
        acc = acc * alpha[:, None] + tl.dot(
            (p * 16.0).to(tl.float8e4nv), val, out_dtype=tl.float16
        ).to(tl.float32)
        m = mx
    tl.store(
        O + (i[:, None] * H + h) * 64 + j[None, :],
        acc / (denom[:, None] * 32.0),
        i[:, None] < N,
    )


def prepare(x):
    n, three, h, d = x.shape
    assert x.is_contiguous() and x.dtype == torch.half and three == 3 and d == 64
    s = triton.cdiv(n, 64) * 64
    y = torch.empty(3, h, s, 64, device=x.device, dtype=torch.float8_e4m3fn)
    o = torch.empty(n, h, 64, device=x.device, dtype=torch.half)

    def convert():
        pack[(s // 64, h)](x, y, n, h, s)

    def attention():
        _attention[(s // 64, h)](y, o, n, h, s, 64, 64, num_warps=4, num_stages=2)

    def combined():
        convert()
        attention()
        return o

    return convert, attention, combined


def micros(fn):
    return 1000 * triton.testing.do_bench(fn, warmup=20, rep=100, return_mode="median")


@torch.inference_mode()
def measure(size, side):
    model = OwlV2(size).eval().cuda()
    model.set_preprocessing(
        pad_drop=True, blur=0.5 if size == "base" else 0.0, long_side=side
    )
    pixels = model.preprocess_image("img.jpg", device="cuda")
    engine = PaddingFreeDetectorTRT(f"trt_engines/owlv2_padfree_{size}_sm120.engine")
    queries = torch.randn(80, model.text_dim, device="cuda")

    def detect():
        return engine(pixels, queries)

    for _ in range(20):
        detect()
    _, kernels = profile_kernels(detect, 10)
    layers = model.vision_model.encoder.layers
    mha = [
        (us, count) for name, (us, count) in kernels.items() if "mha" in name.lower()
    ]
    assert sum(count for _, count in mha) == 10 * len(layers), mha
    baseline = sum(us for us, _ in mha) / len(layers)
    errors = []
    with torch.autocast("cuda"):
        hidden = model.vision_model.embed_patches(pixels)
        for layer in layers:
            a = layer.self_attn
            z = layer.layer_norm1(hidden)
            x = torch.stack(
                [proj(z) for proj in (a.q_proj, a.k_proj, a.v_proj)], dim=2
            ).reshape(z.shape[1], 3, a.num_heads, 64)
            convert, attention, combined = prepare(x)
            q, k, v = x.transpose(0, 2).unbind(1)
            ref = (
                torch.nn.functional.scaled_dot_product_attention(q, k, v)
                .transpose(0, 1)
                .float()
            )
            errors.append((combined().float() - ref).norm() / ref.norm())
            hidden = layer(hidden)
    errors = torch.stack(errors)
    print(size, tuple(pixels.shape), x.shape[0], "tokens", flush=True)
    print(
        "Relative L2 vs SDPA, median/max", errors.median().item(), errors.max().item()
    )
    print(
        "us/layer TRT, pack, FP8, combined",
        baseline,
        micros(convert),
        micros(attention),
        micros(combined),
    )


def evaluate_large(root, mode):
    """Accuracy only. Torch materializes the stacked projections in this adapter."""
    from OWLv2torch import tokenize
    from tools.ovd_eval import (
        CocoFileDetectionDataset,
        coco_eval_with_custom_sizes,
        run_detection_inference,
    )

    @torch.library.custom_op("owlbench::fp8", mutates_args=())
    def fp8(x: torch.Tensor) -> torch.Tensor:
        _, _, combined = prepare(x)
        return combined()

    @fp8.register_fake
    def _(x):
        return x.new_empty((x.shape[0], x.shape[2], 64))

    def forward(self, x, mask=None, extra=None, window=None, lengths=None):
        assert x.shape[0] == 1 and mask is extra is window is lengths is None
        qkv = torch.stack((self.q_proj(x), self.k_proj(x), self.v_proj(x)), dim=2)
        out = fp8(qkv.reshape(x.shape[1], 3, self.num_heads, 64))
        return self.out_proj(out.reshape_as(x)), None

    ds = CocoFileDetectionDataset(
        root / "annotations/instances_val2017_mini500.json", root / "val2017"
    )
    model = OwlV2("large").cuda().eval()
    model.set_preprocessing(pad_drop=True)
    model.load_token_scorer()
    tokens = tokenize(
        ["a photo of " + n for n in ds.class_names], context_length=16, truncate=True
    ).cuda()
    with torch.inference_mode():
        bank = model.encode_detection_queries(tokens, tokens == 0)

    def predict(m, x):
        return m.forward_object_detection_from_embeddings(x, *bank)[:3]

    enc = model.vision_model.encoder
    if mode != "ref":
        for i, layer in enumerate(enc.layers):
            # Layer 23 had the highest relative error on img.jpg.
            if mode == "mixed" and i == 22:
                continue
            a = layer.self_attn
            a.forward = MethodType(forward, a)
    enc.compile(dynamic=True)
    det = run_detection_inference(
        model,
        ds,
        "cuda",
        score_threshold=0.0,
        top_k=300,
        batch_size=1,
        fast_preprocess=True,
        use_autocast=True,
        num_workers=2,
        desc=mode,
        predict_fn=predict,
        postprocess_model=model,
        multi_label=True,
    )
    print(coco_eval_with_custom_sizes(ds.build_coco_gt(), det, ds.class_names, mode))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--eval-large",
        choices=["ref", "fp8", "mixed"],
        help="Run COCO mini500 instead of timing. Mixed retains SDPA in layer 23.",
    )
    parser.add_argument("--coco", type=Path, default=Path("/mnt/datasets/coco"))
    args = parser.parse_args()
    print(torch.cuda.get_device_name())
    torch.backends.cuda.matmul.allow_fp16_accumulation = True
    if args.eval_large:
        evaluate_large(args.coco, args.eval_large)
    else:
        for config in [("base", 768), ("base", 960), ("large", 1008)]:
            measure(*config)
