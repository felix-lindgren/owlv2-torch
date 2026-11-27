"""Grid FLAME's score fusion (alpha, objectness power) and negatives budget on detection mAP.

SVMs are fitted once per (support seed, negatives budget). Margins and box-head
corrected boxes are computed once per image, then every (alpha, power) cell is
scored from them: sigmoid(logit + alpha * margin) * sigmoid(objectness) ** power.
Evaluation is multi-class: per-patch best class, class-wise NMS 0.5, top 100,
threshold 0. Caches are full class+visual proposal caches under --cache-root.

Development (selects the cell, seed 0 by default):
    .venv/bin/python -u tools/benchmark_flame_scores.py --protocol P.json --output dev.json \
        --selection-output sel.json --seeds 0
Held-out (reads the selected cell, scores the whole grid, reports per-seed numbers):
    .venv/bin/python -u tools/benchmark_flame_scores.py --protocol P.json --output held.json \
        --selection sel.json --seeds 0 1 2

The protocol JSON follows tools/prepare_flame_voc.py: classes, query_template,
annotations, eval_annotations, support_image_root, eval_image_root,
support_image_ids {seed: [ids]}, eval_image_ids.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from tqdm import tqdm

from OWLv2torch import Flame, OwlV2
from OWLv2torch.torch_version.flame import select_detections
from benchmark_flame_features import metrics, synchronize

NEGATIVES = [50, 200]
ALPHAS = [1, 2, 4, 8, 12, 16]
POWERS = [0.0, 0.5, 1.0]
BASELINE = (50, 8, 1.0)


def cell_name(neg, alpha, power):
    return f"neg{neg}_a{alpha:g}_p{power:g}"


def cache_directory(root, image_root, queries):
    identity = json.dumps({"image_root": str(Path(image_root).resolve()), "queries": queries})
    path = Path(root) / hashlib.sha256(identity.encode()).hexdigest()[:16]
    path.mkdir(parents=True, exist_ok=True)
    return path


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--protocol", type=Path, required=True)
    parser.add_argument("--cache-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--selection-output", type=Path)
    parser.add_argument("--selection", type=Path)
    parser.add_argument("--seeds", type=int, nargs="+", default=[0])
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--svm-max-iter", type=int, default=300)
    parser.add_argument("--extract-only", action="store_true")
    parser.add_argument("--limit-eval", type=int)
    args = parser.parse_args()
    if bool(args.selection) == bool(args.selection_output):
        parser.error("Give exactly one of --selection-output (development) or --selection (held-out)")
    torch.set_num_threads(6)
    torch.set_float32_matmul_precision("highest")
    device = torch.device(args.device)
    protocol = json.loads(args.protocol.read_text())
    full = json.loads(Path(protocol["annotations"]).read_text())
    evaluation = json.loads(Path(protocol["eval_annotations"]).read_text())
    names = protocol["classes"]
    categories = sorted(full["categories"], key=lambda c: c["id"])
    all_names = [c["name"] for c in categories]

    def query(name):
        return protocol["query_template"].format(name=name.strip().lower().replace("-", " ").replace("_", " "))

    to_query = {c["id"]: names.index(c["name"]) for c in categories if c["name"] in names}
    query_columns = [all_names.index(n) for n in names]
    eval_ids = set(protocol["eval_image_ids"])
    eval_images = sorted((im for im in evaluation["images"] if im["id"] in eval_ids), key=lambda im: im["id"])
    if args.limit_eval:
        eval_images = eval_images[:args.limit_eval]
        eval_ids = {im["id"] for im in eval_images}
    if len(eval_images) != len(eval_ids) or not eval_images:
        parser.error("Evaluation IDs do not match annotations")
    selected = sorted((c for c in categories if c["id"] in to_query), key=lambda c: to_query[c["id"]])
    gt = {**evaluation, "images": eval_images,
          "categories": [{**c, "id": to_query[c["id"]]} for c in selected],
          "annotations": [{**a, "category_id": to_query[a["category_id"]]} for a in evaluation["annotations"]
                          if a["image_id"] in eval_ids and a["category_id"] in to_query]}
    anns_by_image = defaultdict(list)
    for ann in full["annotations"]:
        if ann["category_id"] in to_query:
            anns_by_image[ann["image_id"]].append(ann)
    images = {im["id"]: im for im in full["images"]}
    support_root, eval_root = Path(protocol["support_image_root"]), Path(protocol["eval_image_root"])
    eval_paths = {(eval_root / im["file_name"]).resolve() for im in evaluation["images"]}
    support_ids = sorted({i for s in args.seeds for i in protocol["support_image_ids"][str(s)]})
    for i in support_ids:
        if (support_root / images[i]["file_name"]).resolve() in eval_paths:
            parser.error(f"Support/evaluation overlap: image {i}")
    if args.selection:
        sel = json.loads(args.selection.read_text())
        if set(sel["development_image_paths"]) & {str(p) for p in eval_paths}:
            parser.error("Held-out images overlap the development images")

    model = OwlV2("base").eval().to(device)
    queries_all = [query(n) for n in all_names]
    caches = {"support": cache_directory(args.cache_root, support_root, queries_all),
              "eval": cache_directory(args.cache_root, eval_root, queries_all)}
    extractor = Flame(model, queries_all, batch_size=args.batch_size, box_refinement=False)
    extraction_start = time.perf_counter()
    for split, root, meta, needed in [("support", support_root, images, support_ids),
                                      ("eval", eval_root, {im["id"]: im for im in evaluation["images"]},
                                       sorted(eval_ids))]:
        missing = [i for i in needed if not (caches[split] / f"{i}.pt").exists()]
        print(f"{split}: {len(missing)} of {len(needed)} uncached in {caches[split]}", flush=True)
        for start in tqdm(range(0, len(missing), args.batch_size), desc=f"extract {split}"):
            ids = missing[start:start + args.batch_size]
            batch = []
            for i in ids:
                with Image.open(root / meta[i]["file_name"]) as image:
                    batch.append(image.convert("RGB"))
            for i, tensors in zip(ids, extractor.proposal_features(batch)):
                tmp = caches[split] / f"{i}.pt.tmp"
                torch.save(tuple(t.cpu().clone() for t in tensors), tmp)
                tmp.replace(caches[split] / f"{i}.pt")
    extraction_seconds = time.perf_counter() - extraction_start
    print(f"extraction {extraction_seconds:.1f}s", flush=True)
    if args.extract_only:
        return

    def load(i, split):
        tensors = torch.load(caches[split] / f"{i}.pt", weights_only=True, map_location="cpu")
        embeds, visual, logits, objectness, boxes = tensors
        return embeds, visual, logits[:, query_columns], objectness, boxes

    support_records = {}
    for i in tqdm(support_ids, desc="load support"):
        anns = anns_by_image[i]
        boxes = [[x, y, x + w, y + h] for x, y, w, h in (a["bbox"] for a in anns)]
        support_records[i] = (load(i, "support"), boxes, [to_query[a["category_id"]] for a in anns])

    queries = [query(n) for n in names]
    flames, fit_info = {}, {}
    for seed in args.seeds:
        for neg in NEGATIVES:
            flame = Flame(model, queries, svm_backend="torch", box_refinement=True, alpha=8.0, objectness_power=1.0,
                          svm_c=1.0, svm_max_iter=args.svm_max_iter, svm_tol=1e-3,
                          svm_cache_size_mb=256, svm_working_set_size=512)
            synchronize(device)
            start = time.perf_counter()
            flame.fit_support([support_records[i] for i in protocol["support_image_ids"][str(seed)]],
                              hard_negatives=neg, random_negatives=neg)
            synchronize(device)
            seconds = time.perf_counter() - start
            solver = flame.sampling_stats["initial_fit"]["solver"]
            counts = flame.sampling_stats["initial_counts"]
            # A class without any positive proposal keeps no classifier and stays zero-shot.
            no_classifier = [c for c, h in enumerate(solver) if h is None and counts[c]["positive"] == 0]
            unconverged = [c for c, h in enumerate(solver)
                           if (h is None and c not in no_classifier) or (h is not None and not h["converged"])]
            print(f"fit seed={seed} neg={neg}: {seconds:.1f}s unconverged={unconverged} no_positive_classes={no_classifier} "
                  f"box_head={flame.box_refiner is not None}", flush=True)
            if unconverged:
                raise RuntimeError(f"Incomplete Torch SVM fit seed={seed} neg={neg} classes={unconverged}")
            flame.examples = [[] for _ in queries]  # sampled banks are not needed after the fit; frees host RAM
            flame.box_examples = []
            flames[seed, neg] = flame
            fit_info[f"seed{seed}_neg{neg}"] = dict(
                fit_seconds=seconds, svm_fit_seconds=flame.sampling_stats["initial_fit"]["fit_seconds"],
                no_classifier_classes=[names[c] for c in no_classifier],
                initial_counts=flame.sampling_stats["initial_counts"],
                iterations=[h.get("iterations") if h else None for h in solver])

    del support_records  # free host RAM before scoring

    cells = [(n, a, p) for n in NEGATIVES for a in ALPHAS for p in POWERS]
    detections = defaultdict(list)  # (seed, cell, boxes_kind) -> list of arrays
    margin_seconds = score_seconds = 0.0

    def record(key, image_id, boxes, scores):
        b, s, label = select_detections(boxes, scores, threshold=0.0)
        n = len(s)
        detections[key].append(torch.cat([torch.full((n, 1), float(image_id), dtype=torch.float64),
                                          label[:, None].double().cpu(), s[:, None].double().cpu(),
                                          b.double().cpu()], 1))

    for im in tqdm(eval_images, desc="score"):
        embeds, visual, logits, objectness, boxes = (t.to(device) for t in load(im["id"], "eval"))
        sig_obj = torch.sigmoid(objectness)
        weights = {p: (sig_obj[:, None] if p == 1 else sig_obj.pow(p)[:, None]) for p in POWERS}
        with torch.inference_mode():
            for seed in args.seeds:
                for neg in NEGATIVES:
                    flame = flames[seed, neg]
                    synchronize(device)
                    t0 = time.perf_counter()
                    margin = flame.margins(embeds)
                    refined = flame.refine_boxes(visual, boxes)
                    synchronize(device)
                    margin_seconds += time.perf_counter() - t0
                    t0 = time.perf_counter()
                    for alpha in ALPHAS:
                        base = logits + alpha * margin
                        for p in POWERS:
                            scores = torch.sigmoid(base) * weights[p]
                            record((seed, (neg, alpha, p), "box"), im["id"], refined, scores)
                            if (neg, alpha, p) == (neg, 8, 1.0):
                                record((seed, (neg, alpha, p), "nobox"), im["id"], boxes, scores)
                    synchronize(device)
                    score_seconds += time.perf_counter() - t0

    def to_records(chunks):
        data = torch.cat(chunks).numpy() if chunks else np.zeros((0, 7))
        return [{"image_id": int(r[0]), "category_id": int(r[1]), "bbox": [float(r[3]), float(r[4]),
                 float(r[5] - r[3]), float(r[6] - r[4])], "score": float(r[2])} for r in data]

    keep = ("map", "map_50", "map_75", "map_small", "map_medium", "map_large")
    results = []
    eval_start = time.perf_counter()
    for key in tqdm(sorted(detections, key=str), desc="coco eval"):
        seed, cell, kind = key
        m = metrics(gt, to_records(detections[key]))
        results.append(dict(seed=seed, neg=cell[0], alpha=cell[1], power=cell[2], boxes=kind,
                            name=cell_name(*cell), **{k: m[k] for k in keep}))
    eval_seconds = time.perf_counter() - eval_start
    for seed in args.seeds:
        for kind, key in (("box", "box head"), ("nobox", "no box head")):
            r = next(x for x in results if x["seed"] == seed and x["boxes"] == kind
                     and (x["neg"], x["alpha"], x["power"]) == BASELINE)
            print(f"BASELINE seed={seed} {key}: mAP={r['map'] * 100:.3f}", flush=True)
    payload = dict(protocol_file=str(args.protocol), cache_directories={k: str(v) for k, v in caches.items()},
                   device=str(device), gpu=torch.cuda.get_device_name(device), seeds=args.seeds,
                   negatives=NEGATIVES, alphas=ALPHAS, powers=POWERS, baseline=dict(zip(("neg", "alpha", "power"), BASELINE)),
                   num_eval_images=len(eval_images), extraction_seconds=extraction_seconds,
                   margin_box_seconds=margin_seconds, score_nms_seconds=score_seconds, coco_eval_seconds=eval_seconds,
                   svm_max_iter=args.svm_max_iter, fits=fit_info, results=results)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    if args.selection_output:
        dev = [r for r in results if r["boxes"] == "box"]
        by_cell = defaultdict(list)
        for r in dev:
            by_cell[(r["neg"], r["alpha"], r["power"])].append(r["map"])
        best_cell = max(by_cell, key=lambda c: (sum(by_cell[c]) / len(by_cell[c]), -cells.index(c)))
        best_map = sum(by_cell[best_cell]) / len(by_cell[best_cell])
        best_name = cell_name(*best_cell)
        selection = dict(criterion="highest mean development mAP, box head on, support seeds " + str(args.seeds),
                         development_results=str(args.output),
                         development_image_paths=sorted(str(p) for p in eval_paths if p in
                                                        {(eval_root / im["file_name"]).resolve() for im in eval_images}),
                         selected=dict(neg=best_cell[0], alpha=best_cell[1], power=best_cell[2], name=best_name,
                                       development_map=best_map))
        args.selection_output.parent.mkdir(parents=True, exist_ok=True)
        args.selection_output.write_text(json.dumps(selection, indent=2) + "\n")
        print(f"SELECTED {best_name} development mAP={best_map * 100:.3f}", flush=True)
    else:
        payload["selected"] = sel["selected"]
    args.output.write_text(json.dumps(payload, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
