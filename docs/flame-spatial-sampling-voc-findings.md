# FLAME spatial sampling on VOC2012

The six-variant VOC comparison follows the corrected DIOR pattern. Baseline
mean mAP is 73.056; best and mean reach 72.927 and 72.895, changes of -0.129
and -0.161 points. Exclusion reaches 72.850, down 0.206 points. No variant
improves mean mAP, AP50 or small-object AP. Both options remain off by default.

VOC support coverage is already 98.274%, compared with 76.763% on DIOR.
Fallback positives cover only 13 additional object occurrences across all
three support draws. This leaves little uncovered-object supervision to add.

## Protocol

- Local VOC2012 official **train** split for support and **val** split for
  evaluation. Images containing any `difficult` annotation are excluded from
  both selections, so every retained image uses all its annotated instances.
- All 20 classes. Five eligible train images sampled independently per class,
  pooled into 99 images for each support seed 0/1/2. The draws share 286 unique
  support images in total. Train and validation images are disjoint.
- One fixed 500-image validation subset, selected with seed 0 using the existing
  class-covering subset helper. Every class has at least 12 images in the final
  subset. It contains 1,061 objects: 61 small, 242 medium and 758 large.
- COCO AP@[0.50:0.95], COCO AP50 and COCO area buckets, evaluated on this VOC2012
  subset. AP50 uses COCO interpolation. Small-object results have only 61
  annotated instances and should be read with that sample size in mind.
- OWLv2 base at its default 960-pixel input, full 60×60 grid, normalized class
  embeddings and query template `a photo of a {name}`. VOC labels use natural
  names in prompts: airplane, dining table, motorcycle, potted plant and
  tv monitor for the corresponding compact VOC labels. All other names match.
- Same setup as the [corrected DIOR comparison](flame-spatial-sampling-paired-findings.md):
  full-kernel Torch SVM, C=1, alpha=8, balanced penalties, gamma="scale", KKT
  tolerance 1e-3, at most 300 working-set solves, 512-variable working sets and
  a 256 MiB kernel-row cache. RTX 5070 Ti. No sklearn fits.
- No positive capping, mining or box refinement. Original objectness and boxes,
  best class per patch, NMS 0.5, threshold 0.0 and top 100 detections.
- Fixed baseline random priorities across variants; best/prototype source cells
  protected from negative sampling. No per-dataset hyperparameter tuning or
  variant selection.

Fresh float32 proposals were extracted once for the 786 distinct required
images, then shared by all six configurations and all support draws. The
preparation tool writes converted annotations, exact image IDs, a support
manifest and a cache protocol. The benchmark can now accept `--protocol`
directly, without requiring a previously fitted sklearn reference.

## Accuracy

Values are percentages; changes are percentage points relative to baseline.
Means give each support seed equal weight.

| Variant | Mean mAP | Mean change | Mean AP50 | Mean small-object AP |
|---|---:|---:|---:|---:|
| Baseline | **73.056** | — | **91.248** | **30.655** |
| Exclude | 72.850 | -0.206 | 91.204 | 29.942 |
| Best | 72.927 | -0.129 | 91.107 | 29.963 |
| Mean | 72.895 | -0.161 | 91.069 | 29.567 |
| Best + exclude | 72.779 | -0.277 | 91.126 | 29.500 |
| Mean + exclude | 72.758 | -0.298 | 91.075 | 29.458 |

| Variant | Seed 0 mAP | Seed 1 mAP | Seed 2 mAP |
|---|---:|---:|---:|
| Baseline | 73.472 | 73.500 | 72.197 |
| Exclude | 73.229 | 73.318 | 72.003 |
| Best | 73.188 | 73.387 | 72.207 |
| Mean | 73.125 | 73.361 | 72.199 |
| Best + exclude | 73.069 | 73.260 | 72.007 |
| Mean + exclude | 73.045 | 73.225 | 72.005 |

Best's paired changes are -0.284/-0.113/+0.010; mean's are
-0.347/-0.139/+0.003. Exclusion reduces mAP on each seed by
0.244/0.182/0.193 points. Adding exclusion to either positive fallback also
reduces mAP on every seed relative to that fallback alone.

## Coverage and pairing

| Support seed | Objects | Baseline represented | Uncovered | Baseline / exclude coverage | Fallback coverage | Positive rows: baseline → fallback |
|---|---:|---:|---:|---:|---:|---:|
| 0 | 257 | 250 | 7 | 97.276% | 100% | 9,861 → 9,868 |
| 1 | 259 | 254 | 5 | 98.069% | 100% | 9,690 → 9,695 |
| 2 | 237 | 236 | 1 | 99.578% | 100% | 11,739 → 11,740 |
| Pooled draws | 753 | 740 | 13 | 98.274% | 100% | 31,290 → 31,303 |

Pooled draws count an object again when it appears in more than one draw.
Fallback coverage guarantees a training row, without changing its proposal box.
The 13 additions increase the positive bank by only 0.042%.

Counts below sum sampled negative occurrences across all three support draws.

| Variant | Hard negatives replaced vs baseline | Random negatives replaced vs baseline | Still-eligible random anchors lost |
|---|---:|---:|---:|
| Baseline | 0 | 0 | 0 |
| Exclude | 11,309 | 5,606 | 0 |
| Best | 0 | 0 | 0 |
| Mean | 43 | 2 | 0 |
| Best + exclude | 11,309 | 5,606 | 0 |
| Mean + exclude | 11,309 | 5,606 | 0 |

Best therefore compares identical negative banks against baseline, adding only
its fallback positives. All runs retain every baseline random anchor that is
still eligible. The exclusion variants have a larger effect on sampled hard
negatives than either positive fallback.

Sampling requests up to 50 hard and 50 random negatives per image/query.
Baseline and positive-only banks contain 198,000 negatives per seed. Exclusion
variants contain 198,000 on seeds 0/1 and 197,958 on seed 2 because a filtered
pool cannot fill the entire requested budget. No replacement from another
image is used to fill that shortage.

## Verification and interpretation

All 18 evaluations completed; all 360 class fits converged at the unchanged
tolerance, with a classifier for every query. Protocol checks confirmed split
disjointness, absence of difficult annotations in selected images, all-class
coverage and complete caches. Sampled cache checks confirmed shapes, float32
dtype, finite tensors and normalized embeddings. Syntax/import and diff checks
passed.

Proposal extraction took 23.6 seconds. Mean adaptation was 2.7–3.1 seconds
depending on the variant; cached scoring of 500 images was about 5.0–5.2
seconds. These fit/scoring measurements exclude encoder extraction and COCO
evaluation. One-off GPU solver warmup was 1.133 seconds.

This second dataset provides no accuracy reason to enable the options by
default under the measured protocol. It offers limited evidence about learning
many uncovered objects, since almost all support objects already have tight
proposals. The result does not identify a unique cause of the small regressions.

## Reproduction

```bash
.venv/bin/python tools/prepare_flame_voc.py --device cuda:0

.venv/bin/python tools/benchmark_flame_sampling.py --device cuda:0 \
  --sampling-suite spatial \
  --protocol data/flame_spatial_voc/protocol.json \
  --output data/flame_spatial_voc/val500_paired.json
```

The results retain exact image IDs, prompts, sampler policies, per-seed and
per-class AP, size metrics, coverage, bank counts, pairing diagnostics, solver
diagnostics and timings. Converted annotations, manifests, raw JSON and proposal
caches remain local ignored artifacts.
