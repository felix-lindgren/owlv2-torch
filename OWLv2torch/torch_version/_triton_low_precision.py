"""Batch-one FP8 attention and NVFP4 weight packing for SM120."""

import torch
import triton
import triton.language as tl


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


# Move the small weight scales into the normal E4M3 range, undo after GEMM.
WEIGHT_GAIN = 64.0


@triton.jit
def _pack(X, Y, S, M, K: tl.constexpr):
    row = tl.program_id(0) * 16 + tl.arange(0, 16)
    group = tl.program_id(1) * 8 + tl.arange(0, 8)
    block = row[:, None] * (K // 16) + group[None, :]
    x = tl.load(
        X + block[:, :, None] * 16 + tl.arange(0, 16)[None, None, :],
        row[:, None, None] < M,
        0.0,
    ).to(tl.float32)
    scale = tl.maximum(tl.max(tl.abs(x), 2) / 6.0, 1.0 / 512.0).to(tl.float8e4nv)
    # cuBLAS scale layout in 128 by 4 tiles
    idx = (
        (row[:, None] // 128 * (K // 64) + group[None, :] // 4) * 512
        + (row[:, None] % 32) * 16
        + (row[:, None] // 32 % 4) * 4
        + group[None, :] % 4
    )
    tl.store(S + idx, scale)
    z = x / scale.to(tl.float32)[:, :, None]
    a, b = tl.split(tl.reshape(z, (16, 8, 8, 2)))
    packed = tl.inline_asm_elementwise(
        "{ .reg .b8 tmp; cvt.rn.satfinite.e2m1x2.f32 tmp, $2, $1; cvt.u32.u8 $0, tmp; }",
        constraints="=r,f,f",
        args=[a, b],
        dtype=tl.int32,
        is_pure=True,
        pack=1,
    )
    tl.store(
        Y + block[:, :, None] * 8 + tl.arange(0, 8)[None, None, :], packed.to(tl.uint8)
    )


def pack_nvfp4(x):
    m, k = x.shape
    assert k % 128 == 0 and x.is_contiguous()
    y = torch.empty(((m + 15) // 16 * 16, k // 2), device=x.device, dtype=torch.uint8)
    s = torch.empty(
        ((m + 127) // 128 * 32, k // 4), device=x.device, dtype=torch.float8_e4m3fn
    )
    _pack[(triton.cdiv(m, 16), k // 128)](x, y, s, m, k)
    return y, s
