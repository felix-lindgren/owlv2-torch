# FLAME spatial sampling on DIOR

This document records the initial implementation and comparison. The
[corrected paired rerun](flame-spatial-sampling-paired-findings.md) fixes RNG
pairing and prototype source conflicts and reports the current results.

Adding one positive for every uncovered support object raised coverage from
76.763% to 100%, pooled over three support draws. It did not improve held-out
accuracy: the best-patch and mean-feature variants reduced mean mAP by 0.139
and 0.111 points. Excluding cells inside a query's own boxes from its negative
pool reduced mAP on every support seed, both alone and with either fallback.
Both options remain off by default.

A follow-up audit found substantial random-negative changes in the best and
exclusion comparisons, plus conflicting labels for some mean prototypes.
These measurements do not cleanly establish the effect of each proposed rule;
see the diagnostic qualifications below.

## Implementation

`Flame.patch_centers(height, width)` caches the full square grid's cell centres
in original-image `(x, y)` pixels. For grid side G and S = max(height, width),
row r, column c has centre `((c + 0.5) * S / G, (r + 0.5) * S / G)`.
The sampler checks the proposal count and centre layout; cropped or pruned
grids cannot silently reuse full-grid coordinates. Cache keys also include G
so changing the model's input grid cannot reuse stale centres.

The optional sampler rules are:

- `exclude_own_negatives=True`: remove eligible IoU < 0.3 negatives whose cell
  centre lies in any box of that query. Other queries retain those cells in
  their pools. Filtering precedes hard/random selection, and subsequent mining
  uses the same filtered pool. Boxes use half-open bounds, so a centre on the
  image's right/bottom edge belongs to padding.
- `uncovered_positive="best"`: for each object with no proposal at IoU >= 0.7,
  append the inside cell's proposal with the highest IoU to that object. Objects
  with tight proposals keep their original positive selection and cap.
- `uncovered_positive="mean"`: for each such object, append one feature row:
  the float32 mean of all inside cells, normalized to unit L2 length. These
  rows are returned as `prototypes`, separately from positive indices.

If an uncovered box contains no cell centres, both positive modes use the cell
containing the box centre. With normalized class embeddings, a single-cell
mean gives the same feature as that cell's best-patch row. Each uncovered
object contributes one row, even if several objects share a cell.

A real index promoted by `"best"` is removed from the negative pool to avoid
assigning both labels to that proposal. Mean prototypes are separate rows;
their source cells retain their original negative eligibility unless the
exclusion rule removes them. The six configurations therefore include this
positive-label precedence for best-patch sampling.

States report `uncovered_objects` before adding fallback positives and
`excluded_negatives` removed by the exclusion rule, alongside the existing
object/positive counts. `fit_support` totals these per query. Prototype rows
are appended by both training paths, preserved through mining, and saved as
ordinary example rows. Sampling configuration records both options. The box
head and checkpoint format are unchanged.

## Protocol

This comparison reuses the exact held-out protocol and caches from
[the earlier sampling experiment](flame-sampling-findings.md):

- All 20 DIOR classes, five fully annotated train images per class, pooled into
  100 images per support draw. Support seeds 0/1/2 use the saved image IDs.
- The same 500 held-out test images and fresh float32 proposal caches, including
  normalized 512-dimensional class embeddings. No image encoder passes.
- Full-kernel Torch C-SVC, C=1, alpha=8, balanced penalties, gamma="scale",
  KKT tolerance 1e-3, at most 300 working-set solves, 512-variable working sets,
  and 256 MiB kernel-row cache. All six variants use the Torch backend.
- No positive capping or mining in the accuracy comparison; 50 hard plus 50
  random negatives per support image/query. Each final bank has 200,000
  negative rows, including after spatial filtering.
- Original boxes and objectness, box refinement disabled, best class per patch,
  NMS 0.5, threshold 0.0 and top 100 detections.
- All six configurations were fixed before the comparison. There was no
  development tuning or selection among variants.

The GPU was an RTX 5070 Ti, accessed outside the execution sandbox. The new
Torch baseline exactly reproduces each seed's mAP from the earlier Torch
sampling run, with identical label counts. Its largest difference from the
saved sklearn reference is 0.0013 mAP points; no sklearn models were fitted.

## Held-out accuracy

AP values are percentages. Changes are percentage points against the paired
Torch baseline. Means give each of the three support seeds equal weight.

| Variant | Seed 0 mAP | Seed 1 mAP | Seed 2 mAP | Mean mAP | Mean change | Mean small-object AP |
|---|---:|---:|---:|---:|---:|---:|
| Baseline | 32.616 | 31.405 | 32.592 | **32.204** | — | **13.655** |
| Exclude own negatives | 32.378 | 31.143 | 31.923 | 31.815 | -0.390 | 13.049 |
| Best | 32.716 | 30.990 | 32.489 | 32.065 | -0.139 | 13.445 |
| Mean | 32.734 | 31.096 | 32.448 | 32.093 | -0.111 | 13.467 |
| Best + exclude | 32.387 | 30.588 | 31.860 | 31.612 | -0.592 | 12.978 |
| Mean + exclude | 32.263 | 30.803 | 31.695 | 31.587 | -0.617 | 12.779 |

Best's paired changes are +0.099/-0.415/-0.103; mean's are
+0.118/-0.309/-0.143. Both help overall AP on seed 0 but lose on the other
two draws. Exclusion alone loses 0.239/0.262/0.668 points. Adding exclusion to
either fallback worsens every seed relative to that fallback alone.

Mean small-object AP also falls in every nonbaseline configuration. Improving
support coverage therefore does not establish better small-object detection
on this protocol. The experiment does not isolate a cause for the regressions.

## Support coverage

Coverage is `represented_objects / objects`, measured in the support bank.
Fallback coverage denotes an added training row, rather than a newly accurate
proposal box. Evaluation boxes are unchanged.

| Support seed | Objects | Baseline represented | Uncovered objects | Baseline / exclude coverage | Either fallback coverage | Positive rows: baseline → fallback |
|---|---:|---:|---:|---:|---:|---:|
| 0 | 1,106 | 811 | 295 | 73.327% | 100% | 5,980 → 6,275 |
| 1 | 626 | 493 | 133 | 78.754% | 100% | 5,860 → 5,993 |
| 2 | 807 | 645 | 162 | 79.926% | 100% | 6,380 → 6,542 |
| Pooled draws | 2,539 | 1,949 | 590 | 76.763% | 100% | 18,220 → 18,810 |

Pooled draws count an image/object again if it appears in more than one support
draw. Exclusion removes 47,768/51,573/48,855 eligible negative-pool entries for
seeds 0/1/2, summed across images and queries. The fixed sampling budgets still
fill completely. Those counts describe the full eligible pools, not the number
of removed rows that would otherwise have entered a sampled bank.

## Timing and verification

Means in seconds on the same GPU:

| Variant | Total adaptation | SVM fit | Cached scoring, 500 images |
|---|---:|---:|---:|
| Baseline | 2.648 | 1.080 | 5.001 |
| Exclude | 2.688 | 1.021 | 4.946 |
| Best | 2.770 | 1.064 | 5.256 |
| Mean | 2.775 | 1.065 | 5.215 |
| Best + exclude | 2.932 | 1.055 | 5.293 |
| Mean + exclude | 2.894 | 1.058 | 5.186 |

Adaptation includes sampling, transfers and fitting. Scoring uses preloaded CPU
caches and includes transfers and postprocessing. Both exclude encoder work,
initial cache loading and evaluation. One-off GPU solver warmup was 1.082 s.
All 360 class fits converged at the unchanged tolerance; all queries had heads.

The 18 synthetic sampler/plumbing tests pass without model weights or datasets.
They cover unchanged default indices and RNG state, covered/uncovered objects,
multiple fallback rows, normalized means, tiny objects, empty annotations,
padding, class-specific exclusion, missing dimensions, invalid grids, and
retention through two mining rounds. Syntax checks pass. A separate small
Torch fit/save/load smoke check preserves prototype rows, sampling configuration
and margins without changing serialization.

## Usage and reproduction

The API below is unchanged. The benchmark invocation records the initial run;
current code includes the subsequent fixes. Use the corrected rerun document's
output path to preserve the original results when reproducing the experiment.

```python
flame.add_example(image, boxes, labels,
                  uncovered_positive="mean", exclude_own_negatives=True)

# Cached records need the original image dimensions when either option is on.
support = [(proposals, boxes, labels, (height, width)), ...]
flame.fit_support(support, uncovered_positive="best",
                  exclude_own_negatives=True)
```

Three-element support records remain valid with both options off. Missing
dimensions or patch centres raise an error when a spatial option is enabled.

```bash
.venv/bin/python tools/benchmark_flame_sampling.py --device cuda:0 \
  --sampling-suite spatial \
  --reference-results data/flame_visual_dior/heldout500.json \
  --output data/flame_spatial_dior/heldout500.json

.venv/bin/python -m pytest tests/test_flame_sampling.py -o addopts='' -q
```

The results JSON retains exact support/evaluation IDs, all six configurations,
per-seed overall/small/per-class AP, aggregate/per-class coverage, counts,
solver diagnostics and timing components. Raw JSON and proposal caches remain
local ignored artifacts, as in the earlier experiment.

## Follow-up audit: interpreting the regressions

An audit of all three cached support draws reproduced the sampler selections
and inspected the 590 uncovered object occurrences. These are observations
about training inputs, rather than proof of what caused each AP change.

**Cell location and box quality differ.** The best inside-cell proposal has
IoU below 0.5 for 249/590 uncovered objects (42.2%), and below 0.3 for 158/590
(26.8%). By comparison, allowing any proposal location gives IoU >= 0.5 for
410/590; the inside-cell restriction gives this for only 341/590. Thus some
useful boxes originate from cells outside the annotated box. For 193/590
objects, no cell centre is inside, so the containing-cell fallback is used.
Coverage of 100% only guarantees a training row for each object.

All runs retain original proposal boxes and disable box refinement. Promoting
a feature with a poor predicted box can increase the score of a false detection
without correcting its localization. Conversely, exclusion removes 4,007
baseline-selected hard negatives across the three draws: these proposals have
IoU < 0.3 despite their centres lying inside a class box. Such rows can be
useful negatives for detection. This is a plausible explanation, not a measured
causal attribution of the AP losses.

**The random-negative comparisons are confounded.** Each image/query draws
`randperm(len(rest))` from one shared generator. Changing an earlier pool's
length changes subsequent draws, including for classes whose pools are
unchanged. The same initial seed therefore does not preserve random anchors
across spatial variants. Out of 300,000 sampled random-negative occurrences
across the three support draws:

| Variant | Random negatives replaced vs baseline | Replacements in image/query pairs with identical eligible pools | Hard negatives replaced |
|---|---:|---:|---:|
| Best | 276,368 (92.1%) | 274,352 | 18 |
| Exclude | 294,851 (98.3%) | 269,855 | 4,007 |

These comparisons mix the intended sampling change with extensive random
resampling. A cleaner comparison would preserve random priorities for every
image/query/proposal and reselect under each eligibility mask. Mean alone
leaves all negative pools and random draws identical to baseline; its small
mean regression cannot be attributed to this RNG effect.

**Some mean positives conflict with sampled negatives.** Of 590 mean
prototypes, 343 use a single cell, including the no-centre fallbacks. In 22
cases that same cell is also sampled as a baseline negative for the class.
The mean-only bank therefore contains essentially the same feature with both
labels. Fourteen of these cases use a cell whose centre is outside the box,
so geometric exclusion alone does not guarantee removal of this conflict.
Best explicitly removes promoted indices; mean does not remove source rows.
This asymmetry needs to be controlled before interpreting the prototype idea.

**Object coverage and training weight differ.** The 590 added rows increase
the positive bank by only 3.24% (18,220 to 18,810). A covered object may have
many positive rows, while each newly represented object gets one. Class-balanced
SVM penalties balance binary labels, not individual objects, and the fitter
also recomputes feature standardization after changing the bank.

The results show that these implementations did not improve aggregate AP in
this run. The audit supports repeating the comparison with stable random
anchors and explicit handling of prototype/negative conflicts before drawing
a stronger conclusion about spatial supervision.
