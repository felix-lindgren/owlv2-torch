"""Frozen OWLv2 garment vectors on DeepFashion2, for the ergani re-ID probe.

For every garment row of ergani's SigLIP cache meta (``--rows user`` keeps the consumer
photos the pseudo-closets draw from), run the zero-shot tower once per image
(padding drop, fp16 autocast with fp16 GEMM accumulation, each block compiled) and pool:

- ``L{k}_mask`` / ``L{k}_box``: residual stream after block k, patch tokens averaged with
  the garment's polygon (box) coverage of each patch as weight;
- ``L{k}_best``: the token whose predicted box has the best IoU with the garment's box;
- ``feat_*``: the detection features (post-LN, class-token-multiplied) the heads read;
- ``cls_*``: the class head's image class embedding (``dense0``), the text-aligned space.

Writes ``<out>/<model>_<rows>.npz`` with ``rows`` (index into meta) and one float16
array per variant.

    .venv/bin/python tools/reid/owl_df2_cache.py --model base
"""

import argparse
import json
import math
import time
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageDraw
from torch.utils.data import DataLoader, Dataset

from OWLv2torch.torch_version.owlv2 import OwlV2

ROOT = Path("/mnt/datasets/fashion/deepfashion2")
META = ROOT / "cache/google--siglip2-so400m-patch16-384/{split}/meta.npz"
LAYERS = {"base": (6, 9, 12), "large": (12, 18, 24)}


def coverage(polys, size, rows, cols, patch):
    """[rows, cols] fraction of each patch covered by the polygons (canvas coords)."""
    canvas = Image.new("L", (cols * patch, rows * patch), 0)
    draw = ImageDraw.Draw(canvas)
    for poly in polys:
        if len(poly) >= 3:
            draw.polygon(poly, fill=255)
    a = np.asarray(canvas, dtype=np.float32).reshape(rows, patch, cols, patch) / 255
    return a.mean((1, 3))


class Images(Dataset):
    def __init__(self, split_dir, images, rows_by_image, item, model):
        self.split_dir, self.images, self.rows_by_image, self.item = split_dir, images, rows_by_image, item
        self.side, self.patch = model.image_size, model.patch_size

    def __len__(self):
        return len(self.images)

    def __getitem__(self, i):
        name = f"{self.images[i]:06d}"
        anno = json.loads((self.split_dir / "annos" / f"{name}.json").read_text())
        img = Image.open(self.split_dir / "image" / f"{name}.jpg").convert("RGB")
        w, h = img.size
        P = self.side // self.patch  # as OwlV2.padding_free_grid
        rows, cols = (max(1, math.ceil(v * P / max(h, w) - 1e-6)) for v in (h, w))
        s = self.side / max(h, w)
        out = []
        for r in self.rows_by_image[i]:
            it = anno[f"item{self.item[r]}"]
            polys = [[(x * s, y * s) for x, y in zip(p[::2], p[1::2])] for p in it["segmentation"]]
            x0, y0, x1, y1 = (v * s for v in it["bounding_box"])
            mask = coverage(polys, None, rows, cols, self.patch)
            box = coverage([[(x0, y0), (x1, y0), (x1, y1), (x0, y1)]], None, rows, cols, self.patch)
            if mask.sum() == 0:
                mask = box
            gt = np.array([(x0 + x1) / 2, (y0 + y1) / 2, x1 - x0, y1 - y0], np.float32) / self.side
            out.append((r, mask, box, gt))
        return torch.from_numpy(np.asarray(img).copy()).permute(2, 0, 1), out


def cxcywh_iou(a, b):
    def xyxy(t):
        return torch.cat([t[..., :2] - t[..., 2:] / 2, t[..., :2] + t[..., 2:] / 2], -1)
    a, b = xyxy(a), xyxy(b)
    lt = torch.maximum(a[:, None, :2], b[None, :, :2])
    rb = torch.minimum(a[:, None, 2:], b[None, :, 2:])
    inter = (rb - lt).clamp(min=0).prod(-1)
    area = lambda t: (t[..., 2:] - t[..., :2]).prod(-1)
    return inter / (area(a)[:, None] + area(b)[None] - inter)


@torch.no_grad()
def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--model", default="base", choices=["base", "large"])
    p.add_argument("--split", default="validation")
    p.add_argument("--rows", default="user", choices=["user", "all"])
    p.add_argument("--limit", type=int)
    p.add_argument("--kinds", default="mask,box,best", help="pooling kinds to keep")
    p.add_argument("--workers", type=int, default=12)
    p.add_argument("--out", type=Path, default=ROOT / "cache/owlv2-probe")
    args = p.parse_args()

    torch.backends.cuda.matmul.allow_fp16_accumulation = True
    model = OwlV2(args.model).eval().cuda()
    model.set_preprocessing(pad_drop=True)
    layers = LAYERS[args.model]
    vt = model.vision_model
    blocks = [torch.compile(b, dynamic=True) for b in vt.encoder.layers]

    meta = dict(np.load(str(META).format(split=args.split)))
    rows = np.flatnonzero(meta["user"] == 1) if args.rows == "user" else np.arange(len(meta["image"]))
    images, inv = np.unique(meta["image"][rows], return_inverse=True)
    rows_by_image = [[] for _ in images]
    for r, i in zip(rows, inv):
        rows_by_image[i].append(int(r))
    if args.limit:
        images, rows_by_image = images[: args.limit], rows_by_image[: args.limit]
    ds = Images(ROOT / args.split, images, rows_by_image, meta["item"], model)
    loader = DataLoader(ds, batch_size=None, num_workers=args.workers, prefetch_factor=4)

    store, done = {}, []
    kinds = set(args.kinds.split(","))
    t0 = time.time()
    for n, (img, items) in enumerate(loader):
        px = model.preprocess_image([img], device="cuda")
        with torch.autocast("cuda", dtype=torch.float16):
            pe = vt.patch_embedding(px)
            gr, gc = pe.shape[-2:]
            x = torch.cat([vt.class_embedding.expand(1, 1, -1), pe.flatten(2).transpose(1, 2)], 1)
            x = vt.pre_layernorm(x + vt.grid_position_embedding(gr, gc))
            hidden = {}
            for k, block in enumerate(blocks, 1):
                x = block(x)
                if k in layers:
                    hidden[f"L{k}"] = x[0, 1:]
            feats, _ = model._detection_image_features_from_vision(x, (gr, gc))
            hidden["feat"] = feats[0]
            hidden["cls"] = model.class_head.dense0(feats)[0]
            boxes = torch.sigmoid(model.box_head(feats) + model.grid_box_bias(gr, gc))[0]
        hidden = {k: v.float() for k, v in hidden.items()}
        masks = torch.from_numpy(np.stack([m for _, m, _, _ in items])).cuda().flatten(1)
        bmasks = torch.from_numpy(np.stack([b for _, _, b, _ in items])).cuda().flatten(1)
        gt = torch.from_numpy(np.stack([g for _, _, _, g in items])).cuda()
        best = cxcywh_iou(gt, boxes.float()).argmax(1)
        mw = masks / masks.sum(1, keepdim=True)
        bw = bmasks / bmasks.sum(1, keepdim=True).clamp(min=1e-6)
        for name, h in hidden.items():
            for kind, v in (("mask", mw @ h), ("box", bw @ h), ("best", h[best])):
                if kind not in kinds:
                    continue
                if not torch.isfinite(v).all():
                    raise RuntimeError(f"non-finite {name}_{kind} in image {ds.images[n]}")
                store.setdefault(f"{name}_{kind}", []).append(v.half().cpu().numpy())
        done += [r for r, _, _, _ in items]
        if n % 1000 == 0:
            print(f"{n}/{len(ds)} images, {(n + 1) / (time.time() - t0):.1f} img/s", flush=True)

    args.out.mkdir(parents=True, exist_ok=True)
    tag = "" if kinds == {"mask", "box", "best"} else "_" + "-".join(sorted(kinds))
    out = args.out / f"{args.model}_{args.split}_{args.rows}{tag}{'_lim' if args.limit else ''}.npz"
    np.savez(out, rows=np.array(done), **{k: np.concatenate(v) for k, v in store.items()})
    print(f"{len(done)} garments from {len(ds)} images in {time.time() - t0:.0f}s -> {out}")


if __name__ == "__main__":
    main()
