"""Lay cached OWLv2 garment vectors out as ergani re-ID caches, one per variant.

    .venv/bin/python tools/reid/owl_to_ergani_cache.py base cls_mask L12_mask

reads ``<probe>/<model>_{train,validation}_all_mask.npz`` (from owl_df2_cache.py) and writes
``<probe>/ergani/<model>-<variant>/{train,validation}/{meta.npz,emb_00000.npy}`` with the rows in
the SigLIP cache's meta order, so ``ergani.reid.train --cache`` and ``ergani.reid.pseudo
--cache`` read them unchanged (no patch tokens: MLP heads only).
"""

import shutil
import sys
from pathlib import Path

import numpy as np

PROBE = Path("/mnt/datasets/fashion/deepfashion2/cache/owlv2-probe")
SIGLIP = Path("/mnt/datasets/fashion/deepfashion2/cache/google--siglip2-so400m-patch16-384")


def main():
    model, variants = sys.argv[1], sys.argv[2:]
    for split in ("train", "validation"):
        meta_path = SIGLIP / split / "meta.npz"
        n = len(np.load(meta_path)["image"])
        z = np.load(PROBE / f"{model}_{split}_all_mask.npz")
        rows = z["rows"]
        if len(rows) != n or len(np.unique(rows)) != n:
            raise SystemExit(f"{split}: {len(rows)} cached rows for {n} garments")
        order = np.argsort(rows)
        for v in variants:
            d = PROBE / "ergani" / f"{model}-{v}" / split
            d.mkdir(parents=True, exist_ok=True)
            shutil.copy(meta_path, d / "meta.npz")
            np.save(d / "emb_00000.npy", z[v][order].astype(np.float16))
            print(f"{d}: {z[v].shape}")


if __name__ == "__main__":
    main()
