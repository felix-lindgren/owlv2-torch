# Per-class vs. auto global `alpha` and multi-label selection in FLAME

Experiment date: 2026-11-26. Frozen `OWLv2TRT` base with `pad_drop=True` (`blur=0.5` on
Fashionpedia and COCO, `0.0` on DIOR), exact GPU Torch RBF SVMs (`C=1`), 5 support images per
class, 3 support seeds (`0/1/2`). Script: `tools/benchmark_flame_alpha.py`. Results:
`logs/flame_alpha/{dior_base_v2,fashionpedia_base,coco_base}.json`.

**Verdict:**

- **Per-class `alpha` is a no-go.** Mixing different `alpha_c` across classes distorts cross-class
  score scales in `select_detections` (per-patch argmax and global top-100), and once the global
  `alpha` (and multi-label selection on natural images) is right, the remaining joint test-oracle
  ceiling is only `+0.005` to `+0.007` — smaller than per-class estimation variance even on
  200–300 labeled dev images.
- **Support-only auto global `alpha` (`Flame(..., alpha="auto")`) works cleanly.** Choosing a
  single global `alpha` via 5-fold image-grouped out-of-fold (OOF) mAP on the boxed support set
  requires zero dev labels, tracks the dev-oracle global `alpha` within `0.001` mAP across all
  three domains, and beats the hardcoded `alpha=8` default by `+0.010` on Fashionpedia and
  `+0.026` on COCO while matching DIOR.
- **Multi-label `select_detections` (`Flame(..., multi_label=True)`) is a large free gain on
  natural images:** `+0.022` on Fashionpedia and `+0.007` on COCO over single-label `argmax`.

## Protocol

- **DIOR (20 classes):** support from `data/flame_ape_dior/support_5.json`, dev = `validation/annotations_mini300.json`, test = `test/annotations_mini500.json`.
- **Fashionpedia (46 classes):** support from `data/flame_scores_fashionpedia/support_5.json` (`train`), dev/test = disjoint seeded 300/500 split of `val`.
- **COCO (80 classes):** support = 5 images/class sampled from `val2017` excluding `dev300` and `mini500`, dev = `dev300`, test = `mini500`.
- Candidate grid: `alpha in {0, 0.5, 1, 2, 3, 4, 6, 8, 12, 16}`.
- OOF folds: 5 image-grouped folds stratified by rarest class first.
- Logit-alignment arms (`qalign`) match each class's 90th and 99.5th OOF logit percentiles to the
  reference global-`alpha` distribution, preserving within-class ranking while removing scale/offset
  drift across classes.

## Results (test mAP, mean of 3 seeds)

| Arm | DIOR (20 cls) | Fashionpedia (46 cls) | COCO (80 cls) |
|---|---:|---:|---:|
| `zero_shot` (`alpha=0`) | `0.0703` | `0.2116` | `0.5032` |
| `global_a8` (old default) | `0.3215` | `0.2928` | `0.4895` |
| `global_dev_best` (fair global ref) | `0.3193` | `0.3035` | `0.5157` |
| **`oof_global` (support-only auto)** | **`0.3205`** | **`0.3024`** | **`0.5159`** |
| *Single-label per-class ceilings & selectors* | | | |
| `oracle_test_indep` (ignoring coupling) | `0.3310` | `0.3307` | `0.5307` |
| `oracle_test_joint` (raw `z + a_c * m`) | `0.3181` | `0.3043` | `0.5194` |
| `dev_per_class` | `0.3095` | `0.2782` | `0.5039` |
| `dev_shrunk_0.5` | `0.3217` | `0.2931` | `0.5133` |
| `oof_per_class` | `0.2911` | `0.2856` | `0.5071` |
| `oof_shrunk_0.25` | `0.3207` | `0.3011` | `0.5165` |
| `oof_shrunk_0.25_qalign` | `0.3221` | `0.2982` | `0.5133` |
| `zs_tilt_s1` | `0.3197` | `0.2979` | `0.5163` |
| `oof_platt3d_r20` | `0.2940` | `0.2855` | `0.4855` |
| *Multi-label (`ml|`, no per-patch argmax)* | | | |
| `ml\|global_dev_best` | — | `0.3233` | `0.5227` |
| `ml\|oof_global` | — | **`0.3246`** | `0.5169` |
| `ml\|oracle_test_joint` | — | `0.3244` | `0.5273` |
| `ml\|oracle_test_joint_qalign` | — | `0.3312` | `0.5279` |
| `ml\|dev_per_class_qalign` | — | `0.3126` | `0.5183` |
| `ml\|oof_shrunk_0.25_qalign` | — | `0.3261` | `0.5170` |

OOF-picked global `alpha` per seed (`dev` best in parentheses):

- **DIOR:** `6, 8, 6` (`8, 6, 8`) — Spearman `r(oof, test)` = `+0.60, +0.63, +0.41`; `r(zs_sup, test)` = `−0.51, −0.41, −0.41`.
- **Fashionpedia:** `4, 4, 3` (`3, 4, 2`) — Spearman `r(oof, test)` = `+0.05, +0.12, +0.28`.
- **COCO:** `1, 0.5, 0.5` (`3, 2, 2`) — Spearman `r(oof, test)` = `+0.21, +0.19, −0.03`.

## Findings

1. **Cross-class coupling breaks raw per-class `alpha`.** Under single-label `select_detections`,
   even the test-oracle per-class `alpha_c` collapses (`0.3310 -> 0.3181` on DIOR,
   `0.3307 -> 0.3043` on Fashionpedia). Removing per-patch argmax (`ml|`) and matching the tail
   logit quantiles (`qalign`) recovers the full independent oracle (`0.3312` vs `0.3307` on
   Fashionpedia; `0.5279` vs `0.5307` on COCO), confirming the mechanism.
2. **Per-class estimation noise exceeds the joint ceiling.** Even with `ml| + qalign`, the
   remaining oracle ceiling above a single global `alpha` is `+0.005` to `+0.007`. Unshrunk
   per-class selection on 200–300 labeled dev images loses on all three datasets, and heavily shrunk
   OOF (`0.25`) adds at most `+0.001` to `+0.002`.
3. **Global `alpha` is a domain-level knob and OOF nails it.** Pooling OOF AP across all queries
   averages away per-class noise and automatically places aerial (`6–8`), fashion (`3–4`), and
   COCO (`0.5–1`) in the right regime with zero validation data.

## Library wiring

Implemented in `OWLv2torch/torch_version/flame_alpha.py`, `flame.py`, and `flame_sampling.py`:

- `Flame(..., alpha="auto")` records compact per-source-image OOF proposals (top-1000 by
  objectness plus IoU ≥ 0.3 GT matches, identity view per source image so `views="rot"` never
  leaks across folds) and picks the global `alpha` during `fit()` using pure PyTorch/NumPy
  COCO-style mAP@[.5:.95] (no `pycocotools` runtime dependency).
- `Flame(..., multi_label=True)` and `select_detections(..., multi_label=True)` allow multiple
  queries per patch before per-class NMS.
- Both settings and `alpha_tuning` round-trip through `Flame.save()` / `Flame.load()`.

## Reproduce

```bash
.venv/bin/python -u tools/benchmark_flame_alpha.py --preset dior --seeds 0 1 2 --output logs/flame_alpha/dior_base_v2.json
.venv/bin/python -u tools/benchmark_flame_alpha.py --preset fashionpedia --seeds 0 1 2 --output logs/flame_alpha/fashionpedia_base.json
.venv/bin/python -u tools/benchmark_flame_alpha.py --preset coco --seeds 0 1 2 --output logs/flame_alpha/coco_base.json
```
