"""Pillow-style bicubic RGB resize and normalization on CUDA."""

import functools
import math
import warnings

import numpy as np
import torch
import triton
import triton.language as tl
from PIL import __version__ as pillow_version


_PILLOW_13 = int(pillow_version.split(".", 1)[0]) >= 13


@functools.lru_cache(maxsize=64)
def _bicubic_axis(size, output_size, device):
    if size == output_size:
        starts = np.arange(size, dtype=np.int32)
        weights = np.full((size, 1), 1 << 22, dtype=np.int32)
    else:
        scale = size / output_size
        filter_scale = max(1.0, scale)
        support = 2 * filter_scale
        centers = (np.arange(output_size) + 0.5) * scale
        starts = (centers - support + 0.5).astype(np.int32).clip(0, size)
        ends = (centers + support + 0.5).astype(np.int32).clip(0, size)
        indices = starts[:, None] + np.arange(2 * math.ceil(support) + 1)
        x = np.abs((indices - centers[:, None] + 0.5) * (1 / filter_scale))
        inner = (1.5 * x - 2.5) * x * x + 1
        outer = -0.5 * (((x - 5) * x + 8) * x - 4)
        weights = np.where(x < 1, inner, np.where(x < 2, outer, 0))
        weights[indices >= ends[:, None]] = 0
        weights /= np.cumsum(weights, axis=1)[:, -1:]
        weights *= 1 << 22
        weights = (weights + np.copysign(0.5, weights)).astype(np.int32)
    return torch.from_numpy(starts).to(device), torch.from_numpy(weights).to(device)


@triton.jit(do_not_specialize=["in_h", "in_w", "out_h", "out_w", "taps"])
def _resize_axis(Input, Starts, Weights, Table, Output, in_h, in_w, out_h, out_w, taps, HORIZONTAL: tl.constexpr,
                 NORMALIZE: tl.constexpr, BLOCK: tl.constexpr):
    index = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    valid = index < out_h * out_w * 3
    channel = index % 3
    y = index // 3 // out_w
    x = index // 3 - y * out_w
    coord = x if HORIZONTAL else y
    start = tl.load(Starts + coord, valid, 0)
    acc = tl.full((BLOCK,), 1 << 21, tl.int32)
    for tap in range(taps):
        source = start + tap
        if HORIZONTAL:
            offset = (y * in_w + source) * 3 + channel
            in_bounds = source < in_w
        else:
            offset = (source * in_w + x) * 3 + channel
            in_bounds = source < in_h
        pixel = tl.load(Input + offset, valid & in_bounds, 0).to(tl.int32)
        weight = tl.load(Weights + coord * taps + tap, valid, 0)
        acc += pixel * weight
    # Pillow quantizes and clips to 8 bits after each separable pass.
    pixel = tl.clamp(acc >> 22, 0, 255)
    if NORMALIZE:
        pixel = tl.load(Table + pixel * 3 + channel, valid, 0)
    tl.store(Output + index, pixel, valid)


def resize_normalize_rgb(image, size, normalization):
    """Resize a PIL RGB image to (width, height) using a CUDA [256, 3] normalization table."""
    w, h = size
    device = normalization.device
    with warnings.catch_warnings():
        # The read-only PIL byte view is only used for the upload.
        warnings.filterwarnings("ignore", message="The given NumPy array is not writable")
        pixels = torch.from_numpy(np.asarray(image)).to(device)
    height, width, _ = pixels.shape
    axes = [(axis, length) for axis, length, current in ((True, w, width), (False, h, height))
            if length != current]
    # Pillow 13 can resize height first on tall inputs. The order matters
    # because Pillow rounds the intermediate result to bytes.
    if _PILLOW_13 and height > h and height - h > 2 * (width - w):
        axes.reverse()
    if not axes:
        axes = [(False, h)]  # Apply the normalization table on an identity pass.
    block = 256
    with torch.cuda.device(device):
        for i, (horizontal, length) in enumerate(axes):
            out_h, out_w = (height, length) if horizontal else (length, width)
            starts, weights = _bicubic_axis(width if horizontal else height, length, device)
            final = i == len(axes) - 1
            dtype = torch.float32 if final else torch.uint8
            output = torch.empty((out_h, out_w, 3), device=device, dtype=dtype)
            _resize_axis[(triton.cdiv(output.numel(), block),)](
                pixels, starts, weights, normalization, output,
                height, width, out_h, out_w, weights.shape[1], horizontal, final, block,
            )
            pixels, height, width = output, out_h, out_w
    return pixels.permute(2, 0, 1).unsqueeze(0)
