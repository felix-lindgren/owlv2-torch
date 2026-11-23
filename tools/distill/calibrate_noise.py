"""How much feature agreement does zero-shot mAP need? (eval only, no training)

The teacher's own ``image_feats`` are degraded in the per-channel standardised
space the distillation loss uses, then run through the unchanged OWLv2 heads
and scored on COCO mini500 with the training script's ``coco_map``:

- ``noise``: ``z' = c z + sqrt(1 - c^2) |z| u`` with ``u`` a random unit vector
  orthogonal to ``z``, independently per token: cosine exactly ``c``, norm kept.
- ``shared``: the same, with one ``u`` direction per image (before the per-token
  orthogonalisation): a spatially coherent error.
- ``rank``: ``z`` projected on the top-k principal directions of the teacher's
  standardised features (what a rank-k linear neck could carry at best).

python tools/distill/calibrate_noise.py --out text_checkpoints/distill/ref/noise_calibration.json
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
from OWLv2torch.torch_version.distill import DenseTeacher, OwlV2Student  # noqa: E402
from distill_data import BatchBuilder, BatchCounter, ImageStream, assemble_batch, image_sizes, split_sources  # noqa: E402


class DegradedTeacher(nn.Module):
    """The teacher tower behind the student interface, with a switchable degradation."""

    def __init__(self, teacher: DenseTeacher, mean, std, basis):
        super().__init__()
        self.teacher, self.mean, self.std, self.basis = teacher, mean, std, basis
        self.mode, self.value = "clean", None
        self.generator = torch.Generator(device=mean.device)
        self.reset()

    def set(self, mode: str, value=None):
        self.mode, self.value = mode, value
        self.reset()

    def reset(self):
        self.generator.manual_seed(0)
        self.cos_sum, self.cos_n = 0.0, 0

    def forward(self, pixel_values):
        f = self.teacher.image_feats(pixel_values.float()).float()
        if self.mode == "clean":
            return f
        z = (f - self.mean) / self.std
        if self.mode in ("noise", "shared"):
            shape = z.shape if self.mode == "noise" else (z.shape[0], 1, z.shape[2])
            u = torch.randn(shape, device=z.device, generator=self.generator).expand_as(z)
            zn = F.normalize(z, dim=-1)
            u = F.normalize(u - (u * zn).sum(-1, keepdim=True) * zn, dim=-1)
            c = self.value
            out = c * z + (1 - c * c) ** 0.5 * z.norm(dim=-1, keepdim=True) * u
        elif self.mode == "rank":
            basis = self.basis[:, : self.value]
            out = (z @ basis) @ basis.T
        else:
            raise ValueError(self.mode)
        cos = F.cosine_similarity(out, z, dim=-1)
        self.cos_sum += cos.sum().item()
        self.cos_n += cos.numel()
        return out * self.std + self.mean


@torch.no_grad()
def feature_moments(teacher, loader, batches, device="cuda"):
    n, s1, s2 = 0, None, None
    for i, batch in enumerate(loader):
        if i >= batches:
            break
        pixels, valid = assemble_batch(batch, device)
        f = teacher.image_feats(pixels).float()[valid].double()
        s1 = f.sum(0) if s1 is None else s1 + f.sum(0)
        s2 = f.T @ f if s2 is None else s2 + f.T @ f
        n += f.shape[0]
    mean = s1 / n
    cov = s2 / n - torch.outer(mean, mean)
    std = cov.diagonal().clamp_min(1e-8).sqrt()
    corr = cov / torch.outer(std, std)
    evals, evecs = torch.linalg.eigh(corr)
    order = evals.argsort(descending=True)
    return mean.float(), std.float(), evecs[:, order].float(), evals[order].float()


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--cos", type=float, nargs="*", default=[0.99, 0.97, 0.95, 0.9, 0.85, 0.8, 0.7])
    p.add_argument("--shared-cos", type=float, nargs="*", default=[0.95, 0.9, 0.8, 0.7])
    p.add_argument("--ranks", type=int, nargs="*", default=[512, 384, 256, 128, 64])
    p.add_argument("--stats-batches", type=int, default=50)
    p.add_argument("--out", type=Path, default=None)
    args = p.parse_args()
    device = "cuda"

    teacher = DenseTeacher(backend="trt", engine_dir=str(REPO / "trt_engines"), max_batch=16, opt_batch=8)
    train_paths, _ = split_sources(T.DEFAULT_SOURCES, 256, 0)
    sizes = image_sizes(train_paths, REPO / "text_checkpoints" / "distill" / "image_sizes.json")
    loader = DataLoader(ImageStream(train_paths, sizes, 1, 8), batch_sampler=BatchCounter(8, 0), num_workers=8,
                        collate_fn=BatchBuilder(1, None, padding_free=True))
    mean, std, basis, evals = feature_moments(teacher, loader, args.stats_batches)
    del loader
    cum = (evals.cumsum(0) / evals.sum()).tolist()
    print("standardised variance held by the top-k directions: "
          + ", ".join(f"{k}: {cum[k - 1]:.3f}" for k in (16, 64, 128, 256, 384, 512)))

    tower = DegradedTeacher(teacher, mean, std, basis)
    detector = OwlV2Student(tower).to(device).eval()
    import ovd_eval as E
    coco = E.CocoFileDetectionDataset(T.COCO_ANN, T.COCO_IMAGES)

    conditions = [("clean", None)] + [("noise", c) for c in args.cos] + [("shared", c) for c in args.shared_cos] \
        + [("rank", k) for k in args.ranks]
    results = []
    for mode, value in conditions:
        tower.set(mode, value)
        metrics = T.coco_map(detector, coco, 16)
        cos = tower.cos_sum / tower.cos_n if tower.cos_n else 1.0
        results.append({"mode": mode, "value": value, "cos": cos, **metrics})
        print(f"{mode:6s} {str(value):>5s} | cos {cos:.4f} | mAP {metrics['map']:.4f} AP50 {metrics['map_50']:.4f} "
              f"AP75 {metrics['map_75']:.4f} S/M/L {metrics['map_small']:.4f}/{metrics['map_medium']:.4f}/"
              f"{metrics['map_large']:.4f}", flush=True)
    if args.out is not None:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps({"variance_top_k": cum, "results": results}, indent=1))
        print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
