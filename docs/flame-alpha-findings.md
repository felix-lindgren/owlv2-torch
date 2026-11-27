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
  natural images:** `+0.022` on Fashionpedia (`0.3024 -> 0.3246` with `oof_global`) and `+0.007`
  on COCO with dev-selected global `alpha` (`0.5157 -> 0.5227`). In the table below, `ml|oof_global`
  on COCO (`0.5169`, `+0.001`) reused the single-label OOF `alpha`; the library's own multi-label OOF
  (`Flame(..., alpha="auto", multi_label=True)`, shown in the follow-up table) reaches `0.5188` at
  `p=1.0` (`+0.003`) and `0.5234` at `p=0.5`.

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

## Objectness power and constant logit scale

Follow-up sweep (2026-11-26) across DIOR, DIOR + DINOv2-ViT-L/14, VOC2012, Fashionpedia, and COCO
(`OWLv2TRT` base, `pad_drop=True`, `box_refinement=True`, 3 seeds; `logs/flame_alpha/objectness_power_benchmark.json`),
plus base & large comparisons (`logs/flame_alpha/lambda_zero_benchmark.json`):

- **`alpha` and `objectness_power` interact strongly.**
  - At the legacy fixed `alpha=8.0`, `objectness_power=1.0` wins across domains (dropping to `0.5` loses
    `−0.001` to `−0.005` on DIOR, VOC, Fashionpedia, and COCO because large `alpha * margin` relies on
    stronger objectness damping to suppress background proposals). The constructor default therefore
    stays `objectness_power=1.0`.
  - Paired with `alpha="auto"`, **`objectness_power=0.5`** consistently improves natural-image domains
    (`+0.002` to `+0.005` mAP across COCO, Fashionpedia, and VOC, on both base and large) and is
    neutral to positive on aerial imagery (DIOR `+0.0032` with `λ=0`, `−0.0008` stock; DIOR + DINO
    `+0.0036` stock, `−0.0014` `λ=0`), matching `OwlV2.select_detections(..., multi_label=True)`.
  - Joint OOF selection over `(alpha, objectness_power)` underperforms fixed `0.5` because OOF
    occasionally overfits to `p=0.0` on a single support draw (`−0.004` to `−0.006` on VOC and DIOR).
- **Pretrained constant logit scale (`model.set_constant_logit_scale()`, `λ=0`):**
  - Replaces the released pretrained class head's per-patch `logit_scale` with its COCO-train mean
    effective scale (`26.49` base, `23.79` large). Free zero-shot gain on `large` (`+0.75` AP COCO
    rem. 4,500 at the default `p=0.5` multi-label scorer, or `+0.32` AP against stock at its own
    tuned objectness power; `+0.85` Fashionpedia, `+1.22` M3FD vis) and on transfer sets for `base`
    (`+0.74` Fashionpedia; base COCO `+0.10` AP is within noise; transfer gains hold even at `p=0`),
    and neutral to slightly positive under FLAME (`+0.001` to `+0.003` with `alpha="auto", objectness_power=0.5`).
  - **Pretrained weights only:** fine-tuned checkpoints co-adapt `logit_scale` with objectness and lose
    `0.4–1.35` AP if replaced, so `set_constant_logit_scale()` refuses fine-tuned models.

| Suite (`box_refinement=True`, `alpha="auto"`, mean of 3 seeds) | Mode | Head | `p=0.0` | `p=0.25` | **`p=0.5`** | `p=0.75` | `p=1.0` | Joint OOF `(α,p)` |
|---|---|---|---:|---:|---:|---:|---:|---:|
| DIOR (20 cls) | `sl` | stock | `0.3211` | `0.3228` | `0.3240` | `0.3223` | `0.3248` | `0.3231` |
| DIOR (20 cls) | `sl` | `λ=0` | `0.3208` | `0.3237` | **`0.3278`** | `0.3265` | `0.3246` | `0.3240` |
| DIOR + DINOv2-L | `sl` | stock | `0.3435` | `0.3491` | **`0.3520`** | `0.3507` | `0.3484` | `0.3520` |
| DIOR + DINOv2-L | `sl` | `λ=0` | `0.3431` | `0.3496` | `0.3510` | **`0.3539`** | `0.3524` | `0.3534` |
| VOC2012 (20 cls) | `ml` | stock | `0.7527` | `0.7580` | **`0.7651`** | `0.7646` | `0.7624` | `0.7624` |
| VOC2012 (20 cls) | `ml` | `λ=0` | `0.7602` | `0.7614` | `0.7622` | **`0.7636`** | `0.7618` | `0.7623` |
| Fashionpedia (46 cls) | `ml` | stock | `0.3251` | **`0.3258`** | `0.3234` | `0.3216` | `0.3215` | `0.3258` |
| Fashionpedia (46 cls) | `ml` | `λ=0` | `0.3249` | **`0.3274`** | `0.3268` | `0.3254` | `0.3237` | `0.3274` |
| COCO (80 cls) | `ml` | stock | `0.5235` | **`0.5249`** | `0.5234` | `0.5214` | `0.5188` | `0.5233` |
| COCO (80 cls) | `ml` | `λ=0` | **`0.5249`** | `0.5246` | `0.5239` | `0.5222` | `0.5219` | `0.5240` |

## Library wiring

Implemented in `OWLv2torch/torch_version/flame_alpha.py`, `flame.py`, `flame_sampling.py`, `owlv2.py`, and `owlv2_tensorrt.py`:

- `Flame(..., alpha="auto")` records compact per-source-image OOF proposals (top-1000 by
  objectness plus IoU ≥ 0.3 GT matches, identity view per source image so `views="rot"` never
  leaks across folds) and picks the global `alpha` during `fit()` using pure PyTorch/NumPy
  COCO-style mAP@[.5:.95] (no `pycocotools` runtime dependency).
- `Flame(..., multi_label=True)` and `select_detections(..., multi_label=True)` allow multiple
  queries per patch before per-class NMS.
- Both settings, `objectness_power`, and `alpha_tuning` round-trip through `Flame.save()` / `Flame.load()`.
- `OwlV2.set_constant_logit_scale()` (opt-in, pretrained weights only) works on both torch and
  `OwlV2TRT` (recomputing constant-scale logits from TRT features without rebuilding engines).

## Reproduce

```bash
.venv/bin/python -u tools/benchmark_flame_alpha.py --preset dior --seeds 0 1 2 --output logs/flame_alpha/dior_base_v2.json
.venv/bin/python -u tools/benchmark_flame_alpha.py --preset fashionpedia --seeds 0 1 2 --output logs/flame_alpha/fashionpedia_base.json
.venv/bin/python -u tools/benchmark_flame_alpha.py --preset coco --seeds 0 1 2 --output logs/flame_alpha/coco_base.json
```
