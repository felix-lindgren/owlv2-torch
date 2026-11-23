"""ergani's real-closet leave-one-out with OWLv2 vectors in place of SigLIP's (ergani venv).

    cd /home/fellin/repos/ergani && .venv/bin/python /home/fellin/repos/openvocab/owlv2-torch/tools/reid/owl_closet_score.py
"""
import dataclasses
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, "/home/fellin/repos/ergani/src")
from ergani.reid import personal  # noqa: E402

D = Path("/mnt/datasets/fashion/deepfashion2")
PROBE = D / "cache/owlv2-probe"
SIGLIP = D / "cache/google--siglip2-so400m-patch16-384"
RUNS = D / "runs"


def nrm(x):
    return x / np.linalg.norm(x, axis=-1, keepdims=True)


base = personal.load_sightings(Path("data/ergani.db"), SIGLIP / "closet.npz")
owl = {m: np.load(PROBE / f"closet_{m}.npz") for m in ("base", "large")}


def swap(model, key):
    z = owl[model]
    row = {int(s): k for k, s in enumerate(z["sighting"])}
    if key == "concat":
        v = np.concatenate([nrm(z[k].astype(np.float32)) for k in ("L6_mask", "L9_mask", "L12_mask", "cls_mask")], 1)
    else:
        v = z[key].astype(np.float32)
    return [dataclasses.replace(s, vec=nrm(v[row[s.id]]), tokens=None) for s in base]


results, hits = {}, {}


def run(name, sightings, head=None):
    t = personal.head_transform(head) if head else None
    results[name] = personal.leave_one_out(sightings, t)
    q = personal.queries(sightings, personal.embed(sightings, t))
    hits[name] = q["accept"][q["has_match"]]


run("siglip", base)
run("siglip+head", base, RUNS / "sweep1/vec-h4096-o512-bn-lr0.0003/head.pt")
for m, k in [("base", "cls_mask"), ("base", "L12_mask"), ("base", "concat"), ("large", "cls_mask"), ("large", "L18_mask")]:
    run(f"{m}:{k}", swap(m, k))
for k, run_name in [("cls_mask", "base-cls_mask"), ("L12_mask", "base-L12_mask"), ("concat", "base-concat-e60")]:
    run(f"base:{k}+head", swap("base", k), RUNS / "owl1" / run_name / "head.pt")
print(personal.report(results))
print("\nright of the match queries:", {n: f"{int(h.sum())}/{len(h)}" for n, h in hits.items()})
ref = hits["siglip+head"]
for n, h in hits.items():
    print(f"  {n:22} vs siglip+head: both {int((h & ref).sum())}, only this {int((h & ~ref).sum())}, only siglip+head {int((~h & ref).sum())}")
