"""Is an intermediate layer a more forgiving distillation target than ``image_feats``? (eval only)

The teacher's residual stream is degraded after block ``k`` (``k = 12``: after the
last block, before ``post_layernorm``), in that layer's per-channel standardised
space, and the remaining teacher blocks, ``post_layernorm``, the CLS product,
``layer_norm`` and the heads run unchanged; scored on COCO mini500 with the
training script's ``coco_map``. This is the hybrid student "CNN replaces blocks
1..k, the teacher's last 12 - k blocks are kept" with an imperfect CNN.

- ``noise``: per-token orthogonal noise at an exact cosine, patch tokens only.
- ``noise+cls``: the same on the CLS token as well.
- ``rank``: patch tokens projected on the layer's top-k principal directions.

python tools/distill/calibrate_noise_layers.py --out text_checkpoints/distill/ref/noise_calibration_layers.json
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader

REPO = Path(__file__).resolve().parents[2]
for path in (REPO, REPO / "tools", Path(__file__).resolve().parent):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

import train_distill as T  # noqa: E402
from OWLv2torch.torch_version.distill import OwlV2Student, PaddingFreeTowerFeatures  # noqa: E402
from OWLv2torch.torch_version.owlv2 import OwlV2  # noqa: E402
from distill_data import BatchBuilder, BatchCounter, ImageStream, assemble_batch, image_sizes, split_sources  # noqa: E402


class LayerDegradedTeacher(nn.Module):
    """The teacher tower (padding-free, any grid) with a degradation after block ``layer``."""

    def __init__(self, model: OwlV2):
        super().__init__()
        self.tower = PaddingFreeTowerFeatures(model)
        self.stats = {}
        self.mode, self.value, self.layer = "clean", None, None
        self.generator = torch.Generator(device="cuda")
        self.collect = None  # {layer: [n, sum, outer]} while gathering statistics
        self.valid = None

    def set(self, mode, layer=None, value=None):
        self.mode, self.layer, self.value = mode, layer, value
        self.generator.manual_seed(0)

    def degrade(self, x):
        mean, std, basis = self.stats[self.layer]
        z = (x.float() - mean) / std
        if self.mode == "rank":
            b = basis[:, : self.value]
            out = torch.cat([z[:, :1], (z[:, 1:] @ b) @ b.T], dim=1)
        else:
            u = torch.randn(z.shape, device=z.device, generator=self.generator)
            zn = F.normalize(z, dim=-1)
            u = F.normalize(u - (u * zn).sum(-1, keepdim=True) * zn, dim=-1)
            c = self.value
            out = c * z + (1 - c * c) ** 0.5 * z.norm(dim=-1, keepdim=True) * u
            if self.mode == "noise":
                out = torch.cat([z[:, :1], out[:, 1:]], dim=1)
        return (out * std + mean).to(x.dtype)

    def _visit(self, k, x):
        if self.collect is not None and k in self.collect:
            f = x[:, 1:].float()[self.valid].double()
            acc = self.collect[k]
            acc[0] += f.shape[0]
            acc[1] += f.sum(0)
            acc[2] += f.T @ f
        if self.mode != "clean" and k == self.layer:
            x = self.degrade(x)
        return x

    def forward(self, pixel_values):
        t = self.tower
        with torch.autocast("cuda", dtype=torch.float16):
            patches = t.patch_embedding(pixel_values.float())
            batch, dim, rows, cols = patches.shape
            x = patches.flatten(2).transpose(1, 2) + t.position_grid[:rows, :cols].reshape(1, rows * cols, dim)
            cls = (t.class_embedding + t.position_cls).expand(batch, 1, dim)
            x = t.pre_layernorm(torch.cat([cls.to(x.dtype), x], dim=1))
            for i, layer in enumerate(t.layers):
                x = self._visit(i + 1, layer(x))
            features = t.post_layernorm(x)
            return t.layer_norm(features[:, 1:] * features[:, :1])


@torch.no_grad()
def gather_stats(tower: LayerDegradedTeacher, loader, batches, layers, device="cuda"):
    tower.collect = {k: [0, torch.zeros(768, dtype=torch.float64, device=device),
                         torch.zeros(768, 768, dtype=torch.float64, device=device)] for k in layers}
    for i, batch in enumerate(loader):
        if i >= batches:
            break
        pixels, tower.valid = assemble_batch(batch, device)
        tower(pixels)
    for k, (n, s1, s2) in tower.collect.items():
        mean = s1 / n
        cov = s2 / n - torch.outer(mean, mean)
        std = cov.diagonal().clamp_min(1e-8).sqrt()
        evals, evecs = torch.linalg.eigh(cov / torch.outer(std, std))
        order = evals.argsort(descending=True)
        tower.stats[k] = (mean.float(), std.float(), evecs[:, order].float())
        cum = evals[order].cumsum(0) / evals.sum()
        print(f"layer {k}: std min/median/max {std.min():.3f}/{std.median():.3f}/{std.max():.3f}, "
              f"top-384 directions hold {cum[383]:.3f} of the standardised variance")
    tower.collect, tower.valid = None, None


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--layers", type=int, nargs="*", default=[12, 11, 10, 9, 8, 6])
    p.add_argument("--cos", type=float, nargs="*", default=[0.95, 0.9, 0.8, 0.7])
    p.add_argument("--cls-cos", type=float, nargs="*", default=[0.9, 0.7])
    p.add_argument("--ranks", type=int, nargs="*", default=[384])
    p.add_argument("--stats-batches", type=int, default=30)
    p.add_argument("--out", type=Path, default=None)
    args = p.parse_args()
    device = "cuda"
    torch.backends.cuda.matmul.allow_fp16_accumulation = True

    tower = LayerDegradedTeacher(OwlV2("base").eval()).to(device).eval()
    train_paths, _ = split_sources(T.DEFAULT_SOURCES, 256, 0)
    sizes = image_sizes(train_paths, REPO / "text_checkpoints" / "distill" / "image_sizes.json")
    loader = DataLoader(ImageStream(train_paths, sizes, 1, 8), batch_sampler=BatchCounter(8, 0), num_workers=8,
                        collate_fn=BatchBuilder(1, None, padding_free=True))
    gather_stats(tower, loader, args.stats_batches, args.layers)
    del loader

    detector = OwlV2Student(tower).to(device).eval()
    import ovd_eval as E
    coco = E.CocoFileDetectionDataset(T.COCO_ANN, T.COCO_IMAGES)

    conditions = [("clean", None, None)]
    for k in args.layers:
        conditions += [("noise", k, c) for c in args.cos] + [("noise+cls", k, c) for c in args.cls_cos] \
            + [("rank", k, r) for r in args.ranks]
    results = []
    for mode, layer, value in conditions:
        tower.set(mode, layer, value)
        metrics = T.coco_map(detector, coco, 16)
        results.append({"mode": mode, "layer": layer, "value": value, **metrics})
        print(f"{mode:9s} layer {str(layer):>4s} {str(value):>5s} | mAP {metrics['map']:.4f} AP50 {metrics['map_50']:.4f} "
              f"AP75 {metrics['map_75']:.4f} S/M/L {metrics['map_small']:.4f}/{metrics['map_medium']:.4f}/"
              f"{metrics['map_large']:.4f}", flush=True)
        if args.out is not None:
            args.out.parent.mkdir(parents=True, exist_ok=True)
            args.out.write_text(json.dumps({"results": results}, indent=1))


if __name__ == "__main__":
    main()
