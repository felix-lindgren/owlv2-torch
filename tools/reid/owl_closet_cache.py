"""OWLv2 mask-pooled vectors of every confirmed sighting in ergani's database.

Same features as owl_df2_cache.py (``--kinds mask``): the photo goes through the tower once
(padding drop, fp16, fp16 accumulation), and each sighting's stored full-resolution mask
weights the patch tokens by coverage.

    .venv/bin/python tools/reid/owl_closet_cache.py --model base

Writes ``<probe>/closet_<model>.npz`` with ``sighting`` ids and one float16 array per variant.
"""

import argparse
import json
import math
import sqlite3
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from OWLv2torch.torch_version.owlv2 import OwlV2

ERGANI = Path("/home/fellin/repos/ergani/data")
PROBE = Path("/mnt/datasets/fashion/deepfashion2/cache/owlv2-probe")
LAYERS = {"base": (6, 9, 12), "large": (12, 18, 24)}


def rle_decode(rle):  # ergani.masks.rle_decode
    h, w = rle["size"]
    return np.repeat(np.arange(len(rle["counts"])) % 2, rle["counts"]).astype(bool).reshape(h, w)


def coverage(mask, side, patch, rows, cols):
    """[rows, cols] share of each patch inside the mask, in the resized top-left canvas."""
    h, w = mask.shape
    s = side / max(h, w)
    small = Image.fromarray(mask.astype(np.uint8) * 255).resize((max(1, round(w * s)), max(1, round(h * s))), Image.BOX)
    canvas = np.zeros((rows * patch, cols * patch), np.float32)
    a = np.asarray(small, np.float32)[: rows * patch, : cols * patch] / 255
    canvas[: a.shape[0], : a.shape[1]] = a
    return canvas.reshape(rows, patch, cols, patch).mean((1, 3))


@torch.no_grad()
def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--model", default="base", choices=["base", "large"])
    args = p.parse_args()

    torch.backends.cuda.matmul.allow_fp16_accumulation = True
    model = OwlV2(args.model).eval().cuda()
    model.set_preprocessing(pad_drop=True)
    vt, layers = model.vision_model, LAYERS[args.model]

    db = sqlite3.connect(f"file:{ERGANI / 'ergani.db'}?mode=ro", uri=True)
    rows = db.execute(
        "SELECT s.id, s.mask, p.path FROM sighting s JOIN photo p ON p.id = s.photo_id "
        "WHERE s.review = 'confirmed' AND s.mask IS NOT NULL ORDER BY p.path, s.id"
    ).fetchall()
    db.close()

    by_photo = {}
    for sid, mask, path in rows:
        by_photo.setdefault(path, []).append((sid, mask))
    ids, store = [], {}
    for path, items in by_photo.items():
        img = Image.open(ERGANI / "images" / path).convert("RGB")
        px = model.preprocess_image([img], device="cuda")
        with torch.autocast("cuda", dtype=torch.float16):
            pe = vt.patch_embedding(px)
            gr, gc = pe.shape[-2:]
            x = torch.cat([vt.class_embedding.expand(1, 1, -1), pe.flatten(2).transpose(1, 2)], 1)
            x = vt.pre_layernorm(x + vt.grid_position_embedding(gr, gc))
            hidden = {}
            for k, block in enumerate(vt.encoder.layers, 1):
                x = block(x)
                if k in layers:
                    hidden[f"L{k}"] = x[0, 1:]
            feats, _ = model._detection_image_features_from_vision(x, (gr, gc))
            hidden["feat"] = feats[0]
            hidden["cls"] = model.class_head.dense0(feats)[0]
        for sid, rle in items:
            mask = rle_decode(json.loads(rle))
            if mask.shape != (img.height, img.width):
                raise SystemExit(f"sighting {sid}: mask {mask.shape} vs photo {img.size}")
            w = torch.from_numpy(coverage(mask, model.image_size, model.patch_size, gr, gc)).cuda().flatten()
            if w.sum() == 0:
                raise SystemExit(f"sighting {sid}: empty mask on the token grid")
            w = w / w.sum()
            for name, h in hidden.items():
                store.setdefault(f"{name}_mask", []).append((w @ h.float()).half().cpu().numpy())
            ids.append(sid)
    out = PROBE / f"closet_{args.model}.npz"
    np.savez(out, sighting=np.array(ids), **{k: np.stack(v) for k, v in store.items()})
    print(f"{len(ids)} sightings from {len(by_photo)} photos -> {out}")


if __name__ == "__main__":
    main()
