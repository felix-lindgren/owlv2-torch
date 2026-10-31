# FLAME spatial sampling: corrected paired DIOR comparison

The corrected rerun preserves baseline random priorities and removes fallback
positive/prototype source cells from negative pools. The accuracy pattern
remains: best and mean reduce mean mAP by 0.093 and 0.105 points, respectively;
exclusion reduces it by 0.377 points. All fallback variants reach 100% support
coverage. Both options remain off by default.

## What changed

The [initial experiment](flame-spatial-sampling-findings.md) exposed two
problems: filtering a pool perturbed the shared RNG stream, and mean prototype
source cells could also be sampled as negatives. This rerun fixes both:

- Each image/query builds the original IoU-based negative pool and its original
  hard-negative selection. The sampler draws the entire baseline random order
  before spatial filtering, consuming exactly the original RNG stream. Each
  variant filters that same order using its eligible random pool and fills
  vacancies from later entries. Every baseline random anchor that remains
  eligible is retained, including in later classes and images.
- Best protects its promoted proposal index. Mean protects **all contributing
  source cells** from negative sampling, including a containing-cell fallback
  whose centre falls outside a tiny object's box. This removes source-label
  conflicts for both single-cell and multi-cell prototypes. Protected indices
  stay outside the pool used by subsequent mining.

The default sampler still reproduces the original positive/hard/random indices
and RNG stream. Both spatial options retain their previous defaults and public
arguments. Sampling stats now record changes to hard/random negatives relative
to baseline and flag any unnecessary random-anchor changes. The benchmark
requires that last count to be zero and records the sampling policies.

Mean source protection removes more candidates than just the exact one-cell
conflicts: its sources from all uncovered objects are protected. This is part
of the corrected mean variant, rather than an additional tuned configuration.

## Protocol

Exactly the same cached proposals, annotations, support draws and evaluation
images as the initial comparison: all 20 DIOR classes, five fully annotated
train images per class pooled into 100 images per draw, support seeds 0/1/2,
and 500 test images. All six configurations are rerun without selecting a
variant or tuning hyperparameters. The evaluation set is reused.

All fits use the full-kernel Torch SVM on an RTX 5070 Ti, C=1, alpha=8,
balanced penalties, gamma="scale", KKT tolerance 1e-3, at most 300 working-set
solves, 512-variable working sets and a 256 MiB kernel-row cache. Features are
the original normalized class embeddings. Positive capping, mining and box
refinement are disabled. Original objectness and boxes, best class per patch,
NMS 0.5, threshold 0.0 and top 100 detections are unchanged.

The baseline reproduces every saved metric from the initial run exactly.
Each final bank has 200,000 negative rows. All 360 class fits converge and all
queries have classifiers.

## Accuracy

AP values are percentages; changes are percentage points against the paired
baseline. Means weight the three support seeds equally.

| Variant | Seed 0 mAP | Seed 1 mAP | Seed 2 mAP | Mean mAP | Mean change | Mean small-object AP |
|---|---:|---:|---:|---:|---:|---:|
| Baseline | 32.616 | 31.405 | 32.592 | **32.204** | — | **13.655** |
| Exclude | 32.391 | 31.203 | 31.887 | 31.827 | -0.377 | 13.148 |
| Best | 32.739 | 31.007 | 32.588 | 32.112 | -0.093 | 13.521 |
| Mean | 32.709 | 31.073 | 32.517 | 32.100 | -0.105 | 13.394 |
| Best + exclude | 32.383 | 30.752 | 31.961 | 31.699 | -0.506 | 13.048 |
| Mean + exclude | 32.296 | 30.957 | 31.781 | 31.678 | -0.526 | 12.896 |

Best's paired mAP changes are +0.123/-0.398/-0.004 points; mean's are
+0.092/-0.332/-0.074. Exclusion loses 0.226/0.202/0.705 points. Adding exclusion
to either fallback reduces mAP on every seed compared with that fallback alone.
No variant improves mean small-object AP.

| Variant | Mean AP50 | Mean AP75 | Mean mAP, initial run | Mean mAP, corrected run |
|---|---:|---:|---:|---:|
| Baseline | 52.768 | 31.914 | 32.204 | 32.204 |
| Exclude | 52.159 | 31.533 | 31.815 | 31.827 |
| Best | 52.761 | 31.923 | 32.065 | 32.112 |
| Mean | 52.668 | 31.933 | 32.093 | 32.100 |
| Best + exclude | 51.990 | 31.557 | 31.612 | 31.699 |
| Mean + exclude | 51.968 | 31.471 | 31.587 | 31.678 |

The fixes improve the aggregate numbers for the modified variants slightly,
but do not reverse the result. This comparison changes both the RNG handling
and mean source protection; it does not isolate their individual AP effects.

## Pairing and coverage checks

Counts below sum occurrences across all three support draws. There are 300,000
random-negative occurrences in each variant's sampled banks.

| Variant | Hard negatives replaced vs baseline | Random negatives replaced vs baseline | Still-eligible baseline random anchors lost |
|---|---:|---:|---:|
| Baseline | 0 | 0 | 0 |
| Exclude | 4,007 | 2,309 | 0 |
| Best | 18 | 1 | 0 |
| Mean | 235 | 74 | 0 |
| Best + exclude | 4,015 | 2,310 | 0 |
| Mean + exclude | 4,015 | 2,310 | 0 |

Best now replaces one random negative rather than the initial run's 276,368;
exclusion replaces 2,309 rather than 294,851. Replacements occur only when a
baseline anchor is filtered out or becomes a hard negative. There is no
unrelated random resampling.

Coverage and positive counts are unchanged by the fixes:

| Seed | Objects | Baseline / exclude coverage | Either fallback coverage | Positive rows: baseline → fallback |
|---|---:|---:|---:|---:|
| 0 | 1,106 | 73.327% | 100% | 5,980 → 6,275 |
| 1 | 626 | 78.754% | 100% | 5,860 → 5,993 |
| 2 | 807 | 79.926% | 100% | 6,380 → 6,542 |
| Pooled draws | 2,539 | 76.763% | 100% | 18,220 → 18,810 |

## Interpretation and verification

This cleaner comparison supports the original accuracy observation. It does
not establish a unique cause. The localization mismatch from the audit remains:
249/590 uncovered objects have a best inside-cell proposal below IoU 0.5;
158/590 are below IoU 0.3. Higher scores cannot correct their unchanged boxes.
Exclusion also removes hard negatives with poor localization despite their
cells lying inside the object. These remain plausible explanations for why
more support coverage does not improve detection AP.

All 25 synthetic checks pass, including original RNG/index compatibility,
paired anchors across repeated images/classes, source protection for tiny
objects, and retaining that protection through two mining rounds with or
without geometric exclusion. A cached-image CUDA smoke check confirms the
final sampler's optimized selection path matches the benchmark selection
exactly for all six variants, including indices, prototypes and RNG state.

## Reproduction

```bash
.venv/bin/python tools/benchmark_flame_sampling.py --device cuda:0 \
  --sampling-suite spatial \
  --reference-results data/flame_visual_dior/heldout500.json \
  --output data/flame_spatial_dior/heldout500_paired.json

.venv/bin/python -m pytest tests/test_flame_sampling.py -o addopts='' -q
```

The corrected JSON contains all 18 results, exact image IDs and configurations,
overall/size/per-class AP, coverage, per-class sampling diagnostics and solver
convergence. The original `data/flame_spatial_dior/heldout500.json` remains
unchanged for comparison. Raw JSON and caches are local ignored artifacts.
