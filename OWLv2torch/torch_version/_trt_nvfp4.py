"""NVFP4 MLP plugin with optional signed block Hadamard transforms for SM120."""

import onnx
import tensorrt as trt
import torch
import triton
import triton.language as tl
from onnx import helper, numpy_helper

from . import _trt_fp8 as fp8
from ._triton_low_precision import WEIGHT_GAIN, pack_nvfp4

creators = []


@triton.jit
def _pack_act(X, Bias, Sign, Had, Y, S, M, K: tl.constexpr, ROT: tl.constexpr):
    row = tl.program_id(0) * 32 + tl.arange(0, 32)
    col = tl.program_id(1) * 128 + tl.arange(0, 128)
    x = tl.load(X + row[:, None] * K + col[None, :], row[:, None] < M, 0.0)
    if K == 4096:
        x = x.to(tl.float32) / 64.0 + tl.load(Bias + col)[None, :]
        x = (x * tl.sigmoid(1.702 * x)).to(tl.float16)
    if ROT:
        # Weight packing applies the same D H / sqrt(128) to each row of W.
        # Orthogonality preserves X W^T before quantization.
        r = tl.arange(0, 128)
        h = tl.load(Had + r[:, None] * 128 + r[None, :])
        x = tl.dot(x * tl.load(Sign + col)[None, :], h) * 0.08838834764831845
    x = tl.reshape(x, (32, 8, 16)).to(tl.float32)
    group = tl.program_id(1) * 8 + tl.arange(0, 8)
    block = row[:, None] * (K // 16) + group[None, :]
    scale = tl.maximum(tl.max(tl.abs(x), 2) / 6.0, 1.0 / 512.0).to(tl.float8e4nv)
    idx = (
        (row[:, None] // 128 * (K // 64) + group[None, :] // 4) * 512
        + (row[:, None] % 32) * 16
        + (row[:, None] // 32 % 4) * 4
        + group[None, :] % 4
    )
    tl.store(S + idx, scale)
    a, b = tl.split(tl.reshape(x / scale.to(tl.float32)[:, :, None], (32, 8, 8, 2)))
    packed = tl.inline_asm_elementwise(
        "{ .reg .b8 tmp; cvt.rn.satfinite.e2m1x2.f32 tmp, $2, $1; cvt.u32.u8 $0, tmp; }",
        constraints="=r,f,f",
        args=[a, b],
        dtype=tl.int32,
        is_pure=True,
        pack=1,
    )
    tl.store(
        Y + block[:, :, None] * 8 + tl.arange(0, 8)[None, None, :],
        packed.to(tl.uint8),
        row[:, None, None] < ((M + 15) // 16 * 16),
    )


@triton.jit
def _finish(X, B, Y, M):
    i = tl.program_id(0) * 1024 + tl.arange(0, 1024)
    tl.store(Y + i, tl.load(X + i) / 64.0 + tl.load(B + i % 1024))


def tensor(ptr, shape, dtype=torch.half):
    """Non-owning contiguous view valid only during the TRT enqueue."""
    dev = torch.device("cuda", torch.cuda.current_device())
    t = torch.empty(0, dtype=dtype, device=dev)
    size = shape[0] * shape[1] * t.element_size()
    storage = torch._C._construct_storage_from_data_pointer(ptr, dev, size)
    return t.set_(storage, 0, shape)


def matmul(x, bias, sign, w, sc, rot):
    m, k = x.shape
    y = torch.empty(((m + 15) // 16 * 16, k // 2), device=x.device, dtype=torch.uint8)
    s = torch.empty(
        ((m + 127) // 128 * 32, k // 4), device=x.device, dtype=torch.float8_e4m3fn
    )
    _pack_act[(triton.cdiv(m, 32), k // 128)](x, bias, sign, HAD, y, s, m, k, rot)
    return torch._scaled_mm(
        y.view(torch.float4_e2m1fn_x2),
        w.view(torch.float4_e2m1fn_x2).T,
        s,
        sc,
        out_dtype=torch.half,
    )[:m]


def name(rot):
    return "OwlNVFP4Had128" if rot else "OwlNVFP4"


class MLP(fp8.Attention):
    def __init__(self, rot):
        super().__init__()
        self.rot = rot
        self.plugin_name = name(rot)

    def clone(self):
        return MLP(self.rot)

    def get_workspace_size(self, inputs, outputs):
        return 0

    def supports_format_combination(self, pos, io, num_inputs):
        d = io[pos].desc
        dtype = trt.int8 if pos in (1, 2, 5, 6) else trt.float16
        return d.format == trt.TensorFormat.LINEAR and d.type == dtype

    def enqueue(self, idesc, odesc, inputs, outputs, workspace, stream):
        b, m, c = idesc[0].dims
        if b != 1 or c != 1024 or not 1 <= m <= 5185:
            raise ValueError((b, m, c))
        # Packed weight and scale bytes travel as INT8 constants. Validate
        # their shapes before reinterpreting the addresses passed by TRT.
        for i, k, n in [(1, 1024, 4096), (5, 4096, 1024)]:
            expected = [(n, k // 2), (n // 4, k // 4), (k,), (n,)]
            if [tuple(d.dims) for d in idesc[i : i + 4]] != expected:
                raise ValueError("Unexpected packed MLP constants")
        with (
            torch.cuda.stream(torch.cuda.ExternalStream(stream)),
            torch.inference_mode(),
        ):
            x = tensor(inputs[0], (m, c))
            bias = None
            for i, k, n in [(1, 1024, 4096), (5, 4096, 1024)]:
                w = tensor(inputs[i], (n, k // 2), torch.uint8)
                sc = tensor(inputs[i + 1], (n // 4, k // 4), torch.float8_e4m3fn)
                sign = tensor(inputs[i + 2], (1, k))
                x = matmul(x, bias, sign, w, sc, self.rot)
                bias = tensor(inputs[i + 3], (1, n))
            _finish[(m,)](x, bias, tensor(outputs[0], (m, c)), m)


class Creator(fp8.Creator):
    def __init__(self, rot):
        super().__init__()
        self.rot = rot
        self.name = name(rot)

    def create_plugin(self, *args):
        return MLP(self.rot)


def register():
    global HAD, creators
    fp8.register()
    if creators:
        return
    h = torch.ones(1, 1)
    for _ in range(7):
        h = torch.cat([torch.cat([h, h], 1), torch.cat([h, -h], 1)], 0)
    HAD = h.cuda().half()
    creators = [Creator(False), Creator(True)]
    for creator in creators:
        if not trt.get_plugin_registry().register_creator(creator, fp8.NS):
            raise RuntimeError("registration failed")
    torch.cuda.synchronize()


def rewrite(src, dst, first, rot):
    model = onnx.load(src)
    g = model.graph
    weights = {a.name: a for a in g.initializer}
    nodes = []
    for node in g.node:
        if node.op_type == "Add" and node.input[1].endswith(".mlp.2.bias"):
            prefix = node.input[1].removesuffix("2.bias")
            layer = int(prefix.split(".")[1])
            if layer >= first:
                ops = nodes[-6:] + [node]
                if [a.op_type for a in ops] != [
                    "MatMul",
                    "Add",
                    "Mul",
                    "Sigmoid",
                    "Mul",
                    "MatMul",
                    "Add",
                ]:
                    raise ValueError(prefix)
                del nodes[-6:]
                args = [ops[0].input[0]]
                for j in (0, 5):
                    w = (
                        torch.tensor(
                            numpy_helper.to_array(weights[ops[j].input[1]]),
                            device="cuda",
                        )
                        .T.contiguous()
                        .float()
                    )
                    n, k = w.shape
                    sign = torch.ones(k, dtype=torch.half)
                    if rot:
                        sign.random_(
                            0,
                            2,
                            generator=torch.Generator().manual_seed(
                                4200 + layer * 10 + j
                            ),
                        ).mul_(2).sub_(1)
                        w = ((w * sign.cuda()).view(-1, 128) @ HAD.float()).view(
                            n, k
                        ) * (128**-0.5)
                    packed, scale = pack_nvfp4(w * WEIGHT_GAIN)
                    for key, data in [
                        ("w", packed.view(torch.int8)),
                        ("sc", scale.view(torch.int8)),
                        ("sign", sign),
                    ]:
                        key = prefix + str(j) + key
                        g.initializer.append(
                            numpy_helper.from_array(data.cpu().numpy(), key)
                        )
                        args.append(key)
                    args.append(ops[j + 1].input[1])
                node = helper.make_node(
                    name(rot),
                    args,
                    list(node.output),
                    name=prefix + "nvfp4",
                    domain=fp8.NS,
                    plugin_namespace=fp8.NS,
                    plugin_version="1",
                )
        nodes.append(node)
    if sum(a.op_type == name(rot) for a in nodes) != 24 - first:
        raise ValueError("unexpected MLP count")
    del g.node[:]
    g.node.extend(nodes)
    used = {i for node in nodes for i in node.input}
    keep = [a for a in g.initializer if a.name in used]
    del g.initializer[:]
    g.initializer.extend(keep)
    onnx.save(model, dst)
