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
import tempfile
from pathlib import Path

import numpy as np
import onnx
import tensorrt as trt
import torch
from onnx import helper, numpy_helper

if __package__:
    from .bench_fp8_attention import _attention, pack
else:
    from bench_fp8_attention import _attention, pack
from OWLv2torch.torch_version.build_engine import build_detector_engine
from OWLv2torch.torch_version.owlv2_tensorrt import PaddingFreeDetectorTRT

NAME = "OwlFP8Attention"
NS = "owlbench"
H = 16
MAX_TOKENS = 72 * 72 + 1
_registered_device = None


class Attention(
    trt.IPluginV3, trt.IPluginV3OneCore, trt.IPluginV3OneBuild, trt.IPluginV3OneRuntime
):
    def __init__(self):
        for cls in Attention.__bases__:
            cls.__init__(self)
        self.plugin_name = NAME
        self.plugin_namespace = NS
        self.plugin_version = "1"
        self.num_outputs = 1

    def get_capability_interface(self, kind):
        return self

    def get_output_data_types(self, types):
        return [types[0]]

    def get_output_shapes(self, inputs, shape_inputs, builder):
        y = trt.DimsExprs(3)
        y[0] = inputs[0][0]
        y[1] = inputs[0][1]
        y[2] = builder.constant(1024)
        return [y]

    def supports_format_combination(self, pos, io, num_inputs):
        d = io[pos].desc
        return d.format == trt.TensorFormat.LINEAR and d.type == trt.float16

    def set_tactic(self, tactic):
        pass

    def configure_plugin(self, inputs, outputs):
        pass

    def get_workspace_size(self, inputs, outputs):
        # Q, K and transposed V in FP8, padded to whole 64-token tiles.
        return 3 * ((MAX_TOKENS + 63) // 64 * 64) * H * 64

    def on_shape_change(self, inputs, outputs):
        pass

    def clone(self):
        return Attention()

    def attach_to_context(self, context):
        return self.clone()

    def get_fields_to_serialize(self):
        return trt.PluginFieldCollection([])

    def enqueue(self, idesc, odesc, inputs, outputs, workspace, stream):
        b, n, c = idesc[0].dims
        if b != 1 or c != 3072 or not 1 <= n <= MAX_TOKENS:
            raise ValueError((b, n, c))
        s = (n + 63) // 64 * 64
        grid = (s // 64, H, 1)
        convert[grid](inputs[0], workspace, n, H, s, stream=stream)
        attend[grid](workspace, outputs[0], n, H, s, 64, 64, stream=stream)


class Creator(trt.IPluginCreatorV3One):
    def __init__(self):
        super().__init__()
        self.name = NAME
        self.plugin_namespace = NS
        self.plugin_version = "1"
        self.field_names = trt.PluginFieldCollection([])

    def create_plugin(self, *args):
        return Attention()


def register():
    """Compile once and keep the creator alive for the lifetime of the plans."""
    global convert, attend, creator, _registered_device
    device = torch.cuda.current_device()
    if _registered_device == device:
        return
    if _registered_device is not None:
        raise RuntimeError("Use a separate process for each plugin device")
    # Odd N avoids specializing on divisibility by 16. S is always tile aligned.
    x = torch.zeros(2701, 3, H, 64, device="cuda", dtype=torch.half)
    y = torch.empty(3, H, 2752, 64, device="cuda", dtype=torch.float8_e4m3fn)
    o = torch.empty(2701, H, 64, device="cuda", dtype=torch.half)
    convert = pack[(43, H)](x, y, 2701, H, 2752)
    attend = _attention[(43, H)](y, o, 2701, H, 2752, 64, 64, num_warps=4, num_stages=2)
    creator = Creator()
    if not trt.get_plugin_registry().register_creator(creator, NS):
        raise RuntimeError("registration failed")
    _registered_device = device


def rewrite(src, dst):
    """Fuse the three linears into [B,N,3072] and replace each SDPA subgraph."""
    model = onnx.load(src)
    g = model.graph
    weights = {a.name: a for a in g.initializer}
    producers = {out: n for n in g.node for out in n.output}
    nodes = []
    for n in g.node:
        if (
            n.op_type == "Add"
            and n.input[1].endswith("self_attn.out_proj.bias")
            and not n.input[1].startswith("layers.22.")
        ):
            prefix = n.input[1].removesuffix("out_proj.bias")
            output = producers[n.input[0]].input[0]
            projs = [
                next(
                    a
                    for a in g.node
                    if a.op_type == "Add" and a.input[1] == prefix + t + "_proj.bias"
                )
                for t in "qkv"
            ]
            mm = [producers[a.input[0]] for a in projs]
            if len({a.input[0] for a in mm}) != 1 or any(
                a.op_type != "MatMul" for a in mm
            ):
                raise ValueError(f"Unexpected QKV projection at {prefix}")
            for suffix, ops in [("weight", mm), ("bias", projs)]:
                data = np.concatenate(
                    [numpy_helper.to_array(weights[a.input[1]]) for a in ops], axis=-1
                )
                if data.dtype != np.float16 or data.shape[-1] != 3072:
                    raise ValueError(f"Expected large FP16 export at {prefix}")
                g.initializer.append(numpy_helper.from_array(data, prefix + suffix))
            nodes.extend(
                [
                    helper.make_node(
                        "MatMul", [mm[0].input[0], prefix + "weight"], [prefix + "mm"]
                    ),
                    helper.make_node(
                        "Add", [prefix + "mm", prefix + "bias"], [prefix + "packed"]
                    ),
                    helper.make_node(
                        NAME,
                        [prefix + "packed"],
                        [output],
                        name=prefix + "fp8",
                        domain=NS,
                        plugin_namespace=NS,
                        plugin_version="1",
                    ),
                ]
            )
            nodes.append(producers[n.input[0]])
        nodes.append(n)
    # Keep only live producers, preferring the replacement for each attention.
    needed = {a.name for a in g.output}
    live = []
    for n in reversed(nodes):
        if needed.intersection(n.output):
            needed.difference_update(n.output)
            needed.update(n.input)
            live.append(n)
    if sum(a.op_type == NAME for a in live) != 23:
        raise ValueError("Expected 23 replaced attention blocks in OWLv2 large")
    del g.node[:]
    g.node.extend(reversed(live))
    keep = [a for a in g.initializer if a.name in needed]
    del g.initializer[:]
    g.initializer.extend(keep)
    del g.value_info[:]
    model.opset_import.append(helper.make_opsetid(NS, 1))
    onnx.save(model, dst)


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


def evaluate(runners, root):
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
    for mode, r in zip(("ref", "mixed"), runners):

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
