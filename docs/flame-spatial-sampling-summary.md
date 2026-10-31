# FLAME spatial sampling: DIOR and VOC summary

Adding positives for objects without a tight proposal improved support coverage
but did not improve mean detection accuracy on either dataset. Excluding cells
inside a class's own boxes from that class's negative pool also reduced mean
mAP. Keep the existing defaults: `uncovered_positive=None` and
`exclude_own_negatives=False`.

## Results

Each comparison uses three support draws, five fully annotated images per class,
all 20 classes, frozen OWLv2-base and the full-kernel Torch SVM. DIOR uses 500
test images; VOC2012 uses 500 validation images without difficult annotations.
Metrics are COCO AP@[0.50:0.95], averaged equally over support seeds. Values
are percentages; changes in parentheses are percentage points from baseline.

| Variant | DIOR mean mAP | VOC2012 mean mAP |
|---|---:|---:|
| Baseline | **32.204** | **73.056** |
| Exclude own negatives | 31.827 (-0.377) | 72.850 (-0.206) |
| Best inside-cell positive | 32.112 (-0.093) | 72.927 (-0.129) |
| Normalized mean positive | 32.100 (-0.105) | 72.895 (-0.161) |
| Best + exclude | 31.699 (-0.506) | 72.779 (-0.277) |
| Mean + exclude | 31.678 (-0.526) | 72.758 (-0.298) |

No variant improves mean small-object AP. Exclusion reduces overall mAP on
every support seed in both datasets. The positive-only variants have mixed
paired changes, with small negative means.

Best and mean raise pooled support coverage from **76.763% to 100% on DIOR**
and **98.274% to 100% on VOC**. They add 590 and 13 positive rows, respectively,
across the three draws. Coverage counts an object's training row; its predicted
box remains unchanged. VOC offers limited evidence about adding supervision
for many uncovered objects because almost all are already covered.

## Controls and interpretation

The final comparisons use fixed baseline random priorities across variants
and protect fallback positive/prototype source cells from negative sampling.
Every still-eligible baseline random anchor is retained. The default sampler
preserves its original indices and RNG stream. All **720 class fits** in the
two corrected comparisons converge, with a head for every query.

The initial DIOR run exposed RNG resampling and prototype label conflicts.
Repairing these issues did not reverse the aggregate result. The tables above
use only the corrected comparisons.

A plausible explanation is the difference between cell location and detection
quality: 42% of DIOR's uncovered objects have a best inside-cell proposal below
IoU 0.5. Raising that feature's score cannot repair its box. Exclusion can also
discard useful hard negatives whose cells lie inside an object while their
predicted boxes miss it. These are hypotheses, not established causes.

The accuracy experiments disable box refinement, capping and mining to isolate
the spatial sampler. Existing model, SVM, box-refinement and sampling defaults
are preserved. The new spatial options remain available for explicit experiments.

## Detailed findings and reproduction

- [Corrected DIOR comparison](flame-spatial-sampling-paired-findings.md):
  seed-level AP, size metrics, coverage, pairing diagnostics and commands.
- [VOC2012 comparison](flame-spatial-sampling-voc-findings.md):
  dataset preparation, seed-level results, counts and commands.
- [Initial DIOR run and diagnostic audit](flame-spatial-sampling-findings.md):
  historical results and the evidence that motivated the corrections.

The implementation includes 25 requested synthetic sampler/plumbing checks.
Checkpoint and cached-image CUDA smoke checks also passed. Large proposal
caches and raw run JSON remain ignored local artifacts; findings and
reproduction tools are versioned.
