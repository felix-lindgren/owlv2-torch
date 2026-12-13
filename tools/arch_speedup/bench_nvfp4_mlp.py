"""COCO mini500 accuracy sweep for OWLv2 large using native NVFP4 MLP GEMMs.

Run on SM120 with uv run python tools/arch_speedup/bench_nvfp4_mlp.py.
Both operands use E2M1 with per-16 E4M3 scales. Weights are packed once,
activations dynamically. Attention, QuickGELU and biases stay on the reference
path. Early, middle and late cover blocks 1-8, 9-16 and 17-24 respectively.
"""

import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

# Interleave the expansion and contraction indices in encoder order.
MODES = {
    "ref": (),
    "both": range(48),
    "up": range(0, 48, 2),
    "down": range(1, 48, 2),
    "early": range(16),
    "middle": range(16, 32),
    "late": range(32, 48),
}
from OWLv2torch.torch_version._triton_low_precision import WEIGHT_GAIN
from OWLv2torch.torch_version._triton_low_precision import pack_nvfp4 as pack


def gemm(x, w, scale):
    y, s = pack(x)
    return torch._scaled_mm(
        y.view(torch.float4_e2m1fn_x2),
        w.view(torch.float4_e2m1fn_x2).T,
        s,
        scale,
        out_dtype=torch.half,
    )[: x.shape[0]]


def main():
    import argparse

    from OWLv2torch import OwlV2, tokenize
    from tools.ovd_eval import (
        CocoFileDetectionDataset,
        coco_eval_with_custom_sizes,
        run_detection_inference,
    )

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--coco", type=Path, default=Path("/mnt/datasets/coco"))
    parser.add_argument("--modes", nargs="+", choices=MODES, default=list(MODES))
    args = parser.parse_args()
    print(torch.cuda.get_device_name())
    torch.backends.cuda.matmul.allow_fp16_accumulation = True
    ds = CocoFileDetectionDataset(
        args.coco / "annotations/instances_val2017_mini500.json", args.coco / "val2017"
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

    # Keep one compiled graph for all modes. Route each projection at runtime.
    enabled = set()

    @torch.library.custom_op("owlbench::projection", mutates_args=())
    def project(
        x: torch.Tensor,
        w: torch.Tensor,
        b: torch.Tensor,
        qw: torch.Tensor,
        sw: torch.Tensor,
        index: int,
    ) -> torch.Tensor:
        if index not in enabled:
            return torch.nn.functional.linear(x, w, b)
        out = gemm(x.reshape(-1, x.shape[-1]).contiguous(), qw, sw)
        return (out * (1.0 / WEIGHT_GAIN) + b).view(*x.shape[:-1], w.shape[0])

    @project.register_fake
    def _(x, w, b, qw, sw, index):
        return x.new_empty((*x.shape[:-1], w.shape[0]))

    class Projection(torch.nn.Module):
        def __init__(self, layer, index):
            super().__init__()
            self.index = index
            self.register_buffer("w", layer.weight.detach().half())
            self.register_buffer("b", layer.bias.detach().half())
            qw, sw = pack(self.w.float() * WEIGHT_GAIN)
            self.register_buffer("qw", qw)
            self.register_buffer("sw", sw)

        def forward(self, x):
            return project(x.half(), self.w, self.b, self.qw, self.sw, self.index)

    enc = model.vision_model.encoder
    for i, layer in enumerate(enc.layers):
        for j, pos in enumerate((0, 2)):
            layer.mlp[pos] = Projection(layer.mlp[pos], 2 * i + j)
    enc.compile(dynamic=True)
    for mode in args.modes:
        enabled.clear()
        enabled.update(MODES[mode])
        print(mode, len(enabled))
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
        print(
            mode,
            coco_eval_with_custom_sizes(ds.build_coco_gt(), det, ds.class_names, mode),
        )


if __name__ == "__main__":
    main()
