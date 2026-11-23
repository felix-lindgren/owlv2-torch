"""Adaptive, aligned 2×2 ROIAlign for a single channel-last feature map."""

import torch
import triton
import triton.language as tl


@triton.jit
def _axis_sample(start, bin_size, grid_size, bin_index, sample, size: tl.constexpr):
    coord = start + bin_index * bin_size + (sample + 0.5) * bin_size / grid_size
    valid = (coord >= -1.0) & (coord <= size)
    coord = tl.minimum(tl.maximum(coord, 0.0), size - 1.0)
    low = coord.to(tl.int32)
    high = tl.minimum(low + 1, size - 1)
    return low, high, coord - low, valid


@triton.jit
def _pool(Tokens, Boxes, Output, HEIGHT: tl.constexpr, WIDTH: tl.constexpr,
          CHANNELS: tl.constexpr, BLOCK: tl.constexpr):
    roi = tl.program_id(0)
    channels = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
    cells = tl.arange(0, 4)
    x1 = tl.load(Boxes + roi * 4) - 0.5
    y1 = tl.load(Boxes + roi * 4 + 1) - 0.5
    x2 = tl.load(Boxes + roi * 4 + 2) - 0.5
    y2 = tl.load(Boxes + roi * 4 + 3) - 0.5
    bin_w, bin_h = (x2 - x1) * 0.5, (y2 - y1) * 0.5
    grid_w = tl.maximum(tl.ceil(bin_w).to(tl.int32), 0)
    grid_h = tl.maximum(tl.ceil(bin_h).to(tl.int32), 0)
    count = grid_w * grid_h
    safe_w = tl.maximum(grid_w, 1)
    safe_h = tl.maximum(grid_h, 1)

    # Adjacent lanes load adjacent channels at each of the four spatial neighbors.
    base = Tokens + channels[None, :]
    acc = tl.full((4, BLOCK), 0.0, tl.float32)
    for sample in range(count):
        xl, xh, dx, valid_x = _axis_sample(x1, bin_w, safe_w, cells % 2, sample % safe_w, WIDTH)
        yl, yh, dy, valid_y = _axis_sample(y1, bin_h, safe_h, cells // 2, sample // safe_w, HEIGHT)
        valid = (valid_x & valid_y)[:, None] & (channels[None, :] < CHANNELS)
        top_left = tl.load(base + (yl * WIDTH + xl)[:, None] * CHANNELS, valid, 0).to(tl.float32)
        top_right = tl.load(base + (yl * WIDTH + xh)[:, None] * CHANNELS, valid, 0).to(tl.float32)
        bottom_left = tl.load(base + (yh * WIDTH + xl)[:, None] * CHANNELS, valid, 0).to(tl.float32)
        bottom_right = tl.load(base + (yh * WIDTH + xh)[:, None] * CHANNELS, valid, 0).to(tl.float32)
        acc += (
            ((1.0 - dy) * (1.0 - dx))[:, None] * top_left
            + ((1.0 - dy) * dx)[:, None] * top_right
            + (dy * (1.0 - dx))[:, None] * bottom_left
            + (dy * dx)[:, None] * bottom_right
        )
    acc /= tl.maximum(count, 1).to(tl.float32)
    offsets = (roi * CHANNELS + channels[None, :]) * 4 + cells[:, None]
    tl.store(Output + offsets, acc, channels[None, :] < CHANNELS)


def adaptive_roi_align_2x2(tokens, boxes, height, width):
    """Pool [1, height*width, channels] tokens under [N, 4] XYXY boxes in patch units.

    Output is [N, channels*4] with the four cells contiguous within a channel.
    The input and output stay on CUDA, with interpolation and accumulation in FP32.
    """
    channels = tokens.shape[-1]
    output = torch.empty((len(boxes), channels * 4), device=tokens.device, dtype=torch.float32)
    if len(boxes):
        block = 64
        with torch.cuda.device(tokens.device):
            _pool[(len(boxes), triton.cdiv(channels, block))](
                tokens.contiguous(), boxes.contiguous(), output, height, width, channels, block,
                num_warps=4, enable_fp_fusion=True,
            )
    return output
