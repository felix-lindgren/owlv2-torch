"""Paired pseudo-closet comparison of trained re-ID heads on different caches (ergani venv).

    /home/fellin/repos/ergani/.venv/bin/python tools/reid/owl_df2_paired.py NAME=CACHE:HEAD ...

The first NAME is the reference. Every head is scored on the same closets (seed 0, 300).
"""
import sys
from pathlib import Path

sys.path.insert(0, "/home/fellin/repos/ergani/src")
from ergani.reid import cache as cache_mod, pseudo  # noqa: E402

results, closets = {}, None
for arg in sys.argv[1:]:
    name, rest = arg.split("=", 1)
    cache, head = (Path(p) for p in rest.split(":"))
    emb, meta = cache_mod.load(cache, "validation")
    closets = closets or pseudo.sample(meta, pseudo.Spec())
    results[name] = pseudo.queries(closets, pseudo.head_embeddings(head, emb, closets.rows, cache, "cuda"))
names = list(results)
print(pseudo.report({n: pseudo.summary(q) for n, q in results.items()},
                    {names[0]: {n: pseudo.paired(results[n], results[names[0]]) for n in names[1:]}}))
