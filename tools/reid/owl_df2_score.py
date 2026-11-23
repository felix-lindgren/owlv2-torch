"""Score cached OWLv2 garment vectors on ergani's DeepFashion2 pseudo-closets.

Runs in ergani's venv (it imports ergani.reid.pseudo):

    /home/fellin/repos/ergani/.venv/bin/python tools/reid/owl_df2_score.py \
        /mnt/datasets/fashion/deepfashion2/cache/owlv2-probe/base_validation_user.npz

Every variant is L2-normalised raw, and again after subtracting the mean over the
cached consumer rows ("c", a transductive centring, mild). SigLIP zero-shot is scored on
the same closets and every variant gets a paired difference against it.
"""

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, "/home/fellin/repos/ergani/src")
from ergani.reid import cache as cache_mod, pseudo  # noqa: E402

SIGLIP = Path("/mnt/datasets/fashion/deepfashion2/cache/google--siglip2-so400m-patch16-384")


def norm(x):
    return x / np.maximum(np.linalg.norm(x, axis=1, keepdims=True), 1e-12)


def main():
    emb, meta = cache_mod.load(SIGLIP, "validation")
    closets = pseudo.sample(meta, pseudo.Spec())
    ref = pseudo.queries(closets, norm(emb.astype(np.float32)))
    results = {"siglip": pseudo.summary(ref)}
    for path in map(Path, sys.argv[1:]):
        z = np.load(path)
        rows = z["rows"]
        missing = np.setdiff1d(closets.rows, rows)
        if len(missing):
            raise SystemExit(f"{path}: {len(missing)} closet rows not cached")
        for key in sorted(k for k in z.files if k != "rows"):
            v = z[key].astype(np.float32)
            for tag, x in (("", v), ("c", v - v.mean(0))):
                full = np.zeros((len(meta["image"]), v.shape[1]), np.float32)
                full[rows] = norm(x)
                q = pseudo.queries(closets, full)
                s = pseudo.metrics(q)
                d = pseudo.paired(q, ref)
                name = f"{path.stem.split('_')[0]}:{key}{'+' + tag if tag else ''}"
                cats = " ".join(f"{c}:{v:.2f}" for c, v in pseudo.top1_by_category(q).items())
                print(f"{name:28} top1 {s['top1']:.3f}  d {d['top1']:+.3f}±{d['top1_se']:.3f}  "
                      f"auroc {s['accept_auroc']:.3f}  acc {s['best_accuracy']:.3f}  [{cats}]", flush=True)
    r = results["siglip"]
    cats = " ".join(f"{c}:{v:.2f}" for c, v in r["top1_by_category"].items())
    print(f"{'siglip':28} top1 {r['top1']:.3f}±{r['top1_se']:.3f}  auroc {r['accept_auroc']:.3f}  "
          f"acc {r['best_accuracy']:.3f}  [{cats}]")


if __name__ == "__main__":
    main()
