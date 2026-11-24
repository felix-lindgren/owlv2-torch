# Few-shot ROI-aligned box refinement for FLAME

## Motivation

Oracle decompositions in `docs/mavrec-flame-oracle-findings.md` show that localization tightness dominates the remaining error across all three tested domains:

| Ceiling gain (base) | COCO | DIOR | MAVREC |
|---|---:|---:|---:|
| mAP / AP50 | 0.72 | 0.64 | 0.51 |
| Class oracle | +0.040 | +0.011 | +0.039 |
| Box oracle | **+0.192** | **+0.215** | **+0.284** |
| Miss @0.5 / @0.75 | 6.3% / 27% | 18% / 42% | 16% / 60% |

Furthermore, SAM 3 box blending helped on DIOR (+0.007–0.009) but *hurt* on MAVREC (−0.002 to −0.015), whereas FLAME's support-fitted linear box head gained **+0.033** at `strength=1.0` on MAVREC. Annotation conventions (tight masks vs. looser/shadow-inclusive boxes, oblique viewpoints) are dataset-specific, so localization gains must be **support-adapted**.

## Why the current `BoxRefiner` saturates

In `OWLv2torch/torch_version/flame_boxes.py`, `BoxRefiner` predicts:

```python
offsets = self._design(visual) @ self.weight
```

from a single L2-normalized stride-16 token vector `visual[i]`. That design has four structural bottlenecks:

1. **Blind to actual box borders:** One center-ish patch token cannot see where the current proposal's left/right/top/bottom edges land relative to the visible object boundary. It mostly learns a dataset-level mean bias rather than edge snapping.
2. **No proposal geometry input:** The regressor does not see the box's width, height, aspect ratio, or sub-patch offset.
3. **Stride 16 is too coarse for small/medium objects:** Median MAVREC objects are ~30 px in a 1024 px tile (<2 patches wide at stride 14/16). That matches why concatenating stride-14 DINO into the linear box head tied visual-only on MAVREC.
4. **Tiny support sample size:** Only the ≤4 OWL proposals overlapping each GT box (`max_proposals_per_object=4`) are used for fitting, leaving most shift/scale error directions sparsely covered.

## Proposed upgrades (still fast, still closed-form / few-shot)

### 1. Context-expanded ROIAlign on stride-8 (+ stride-16) features
- Expand each proposal box by a context factor (e.g., `1.3×` to `1.5×`) and pool a **3×3** (or **inner 2×2 + 4 outer edge strips**) grid using `OWLv2torch/torch_version/roi_align_triton.py`.
- **Why expand?** A proposal that is too tight clips the true boundary; pooling strictly inside `[x1, y1, x2, y2]` cannot see object pixels (or margins/shadows) lying just outside the box.
- **Why stride-8 matters:** A `ConvNeXt` backbone (`StudentTower`) already computes stride-4 and stride-8 maps on the way to stride-16. On a 30 px object, stride-8 provides ~4 feature cells across the box instead of <2, for minimal extra compute.
- **Latency:** Only run refinement on the **top-K scored candidates** (e.g., top 200–300 per image), not all 3,600 grid tokens. Since `roi_align_triton.py` pools 5,184 proposals in 1.65 ms on a 5070 Ti, 300 proposals take **<0.2 ms**.

### 2. Free synthetic jittering of support GT boxes
- Because ROI-aligned features depend on the box coordinates, each support GT box can be synthetically perturbed into **20–50 jittered boxes** (random center shifts and log-scale changes covering IoU 0.4–0.9) and pooled from the already computed feature map.
- 50 support objects immediately yield **1,000–2,500 balanced `(ROI_features -> exact_GT_offset)` pairs** covering all misalignment directions and scales, with zero extra labels and zero extra encoder passes.
- Optionally mix real matched OWL proposals with synthetically jittered GT boxes so the distribution includes realistic OWL failure modes.

### 3. Low-overfitting regressors for few-shot support
Flattening a 3×3×C grid into 4 unconstrained linear outputs has $4 \times 9 \times C$ weights and will overfit on 5-shot support (the same reason per-class box heads underperformed on MAVREC). Two clean alternatives:

- **Edge-factorized (symmetry-sharing) ridge head:**
  - Predict each edge offset (`dx1`, `dx2`, `dy1`, `dy2`) from its local border strip + center feature + box size (`log w`, `log h`, `log(w/h)`).
  - Share weights between `dx1` and `-dx2` (horizontal reflection symmetry) and between `dy1` and `-dy2` (vertical symmetry, when view orientation allows; on oblique cameras like MAVREC, keep horizontal sharing and allow separate top/bottom weights).
  - Cuts parameter count by 4×–8× while enforcing geometric equivariance.
- **Closed-form RBF Kernel Ridge Regression (KRR):**
  - On 1k–3k jittered support ROIs, RBF KRR solves in milliseconds on GPU (`torch.linalg.solve`) and captures nonlinear, appearance-conditioned edge offsets (e.g., tightening vehicles differently from pedestrians or streetlights) without splitting into starved per-class heads.

### 4. Two-step cascade refinement
Once features depend on box coordinates via ROIAlign, iteration gives real visual feedback (unlike iterating single-token `BoxRefiner`):
- **Stage 1** (fitted on wide jitter, IoU 0.4–0.9): moves rough boxes into alignment ($b^{(0)} \to b^{(1)}$).
- **Stage 2** (re-pools ROI features at $b^{(1)}$, fitted on tight jitter, IoU 0.65–0.95): snaps borders into the IoU ≥ 0.75 regime where AP75 and mAP are decided.
- Two Triton ROIAlign + compact ridge/KRR passes on 300 boxes remain **<1 ms/image**.

## Experiment results — MAVREC dev (2026-11-24): NEGATIVE for frozen-feature linear ROI heads

Tested in `tools/flame_roi_boxes.py` on the MAVREC levers cache (base TRT, C α4, hflip TTA, 3 seeds, 1,602 dev tiles; full log and JSON in `logs/mavrec_flame/roi_boxes/` and summary in `docs/mavrec-flame-oracle-findings.md`).

| MAVREC dev (mean of 3 seeds) | mAP | Δ vs `agn_s1` |
|---|---:|---:|
| `none` / `agn` (0.5) / **`agn_s1` (current single-token head)** | 0.1892 / 0.2035 / **0.2087** | −0.020 / −0.005 / 0 |
| `tok32_s1` (single token, 32 proposals/object) | 0.2084 | −0.000 |
| `geom` (log box size + intercept only) | 0.1937 | −0.015 |
| `owl` / `dino` / `cnx8` / `owl+cnx8` (`real`, s1, 3×3 @ 1.5×) | 0.2039 / 0.1943 / 0.2054 / 0.2070 | −0.005 / −0.015 / −0.003 / −0.002 |
| same heads + Gaussian GT jitter (`jit`, s1) | worse for every source (−0.005 to −0.019) | |
| 2-stage cascade (`s2`) | worse than `s1` for every source | |
| box oracle (in this pipeline) | 0.3768 | +0.168 |

### Real takeaways (what this falsifies)

1. **Frozen pretrained ROI features do not linearly encode signed edge offsets in 5-shot.** Unlike OWLv2's own proposing token `vis[i]`—which was trained end-to-end with an L1+GIoU box head and holds up even when trained on 32 proposals/object (`tok32_s1`: 0.2084)—raw frozen DINO/ConvNeXt/OWL pooled maps cannot tell how misaligned a box is. Training ROI heads on loose proposals (`IoU ≥ 0.3`) pulled even tight `IoU ≥ 0.85` boxes toward the mean offset.
2. **Isotropic Gaussian jitter around GT mismatches real OWL proposal errors.** Real proposals make structured errors (e.g., snapping to roofs, windshields, or shadows); random Gaussian shifts place borders on arbitrary background and degrade transfer.
3. **MAVREC specifically fights visual edge-snapping.** Combined with SAM 3 hurting on MAVREC (−0.002 to −0.015) while `agn_s1` gained +0.020 (+0.033 on test), MAVREC's boxes reflect a loose annotation convention rather than tight visible edges.

### Implementation caveats in `tools/flame_roi_boxes.py`

While the negative conclusion on frozen-feature linear ROI heads is likely robust, five implementation choices in the script also penalized the ROI arms and should be noted before over-generalizing:

1. **Unconstrained high-dimensional linear heads (no edge factorization / KRR):** Flattening 3×3 cells produced 6,915-d (`owl`), 8,643-d (`owl+cnx8`), and 9,219-d (`dino`, 36,876 weights) linear heads fitted on ~45 tiles from 7 scenes (with Fold 0 in seeds 0 and 2 containing only a single scene, `scene 3`). Predictably, the highest-dimensional source (`dino`) won support OOF and finished worst on dev, while the lowest-dimensional (`cnx8`, 1,731-d) beat `dino` by +0.011.
2. **Ridge-scaling bug in `solve()` (Stage 2 was *not* "do nothing" for ROI heads):** `solve()` scaled ridge by `mean(gram.diagonal()[:-1])`. Because 9 L2-normalized cells have total squared norm 9 spread over `9*C` dims, `scale ≈ 9 / (9*C) = 1/C` (~0.001 for `dino`/`owl`), so `r = 1000` only added ~1.0–1.3 against top Gram eigenvalues of ~5–8. In `support_oof.json`, `geom` ($D=2$) stayed flat in Stage 2 (`0.3367 → 0.3367`), whereas `owl|real` (`0.3402 → 0.3228`) and `dino|real` (`0.3484 → 0.3268`) still dropped sharply at `r2 = 1000`.
3. **Dropped OWL's originating token `vis[i]`:** The ROI arms replaced `vis[i]` with a 1.5× 3×3 blur instead of fitting a residual on top of `agn_s1`. Even without `vis[i]` and at 8,643-d, `owl+cnx8` landed only 0.0017 below `agn_s1`.
4. **Wide jitter + un-tightened Stage 2:** `jit` gave 50% object weight to wide Gaussian draws down to `IoU = 0.3` (`log-scale sd ≈ 0.32`), reintroducing the loose-proposal pull; Stage 2 also trained on all `min_iou = 0.3` rows rather than tighter proposals (`IoU ≥ 0.65`).
5. **MAVREC-only + early ConvNeXt stage 1:** Only tested on MAVREC's loose-box regime (not a tight-box dataset like DIOR where SAM 3 gained +0.008) and using raw `convnext_tiny` stage 1 features.

### Verification of caveats 1–2 (2026-11-24, from `logs/mavrec_flame/roi_boxes/support_oof.json`)

- **Caveat 1 confirmed.** In seed 0, the scene folds are `{3}` (24 tiles) vs `{4, 5, 6, 7, 8, 10}` (21
  tiles), so one fold holds a single scene. Out-of-fold ridge selection rests on one scene against
  six.
- **Caveat 2 confirmed. The ridge grid was capped and stage 2 was still active.** Seed 0, `real`,
  stage-2 out-of-fold loc at r = 100 / 300 / 1000, against the stage-1 output it starts from:

  | source | stage-1 output | r 100 | r 300 | r 1000 |
  |---|---:|---:|---:|---:|
  | `owl` | 0.3402 | 0.3115 | 0.3169 | 0.3228 |
  | `dino` | 0.3484 | 0.3099 | 0.3189 | 0.3268 |
  | `cnx8` | 0.3402 | 0.3183 | 0.3226 | 0.3289 |
  | `geom` | 0.3367 | 0.3362 | 0.3365 | 0.3367 |

  The ROI stage-2 curves are still rising at the largest ridge, while `geom` is already flat (no
  change). With a wider grid, stage 2 would shrink toward identity: **no gain rather than a loss**.
  The earlier "stage 2 wants to do nothing" line in `docs/mavrec-flame-oracle-findings.md` is
  corrected. Stage 1 is not capped: `owl` and `dino` peak at r 300 (`dino` 0.3484 vs 0.3420 at 1000), and
  `cnx8` peaks at r 100.

### What the existing SAM evidence says about learned ROI refiners (no new runs)

A learned class-agnostic ROI refiner (Option A, or Track A) can at best approach a strong
visible-edge localizer. SAM 3 is a reasonable stand-in for one, and it already bounds this direction:

- **DIOR:** the SAM 3 box blend gained +0.007–0.009 out of a +0.215 box-oracle gap (~4%).
- **MAVREC:** the blend lost −0.002 (0.5) to −0.015 (SAM boxes only), on every seed.
- The box oracle snaps every hit to its GT box, so its gain is about AP50 − mAP. Part of that gap is
  annotation noise that no localizer recovers.

So most of the gap is not edge precision. The open question is whether MAVREC's convention is a
**consistent** transform of the visible edge (e.g., edge + margin). SAM has only ever been
blended in raw, never with a support-fitted style correction.

**Go/no-go for Option A / Track A (run 2026-11-24, no-go; see the result section below):** fit a small ridge correction from SAM box to GT
box (inputs: log size, aspect ratio, class) and compare with `agn_s1`. The inputs already exist:
`/mnt/datasets/uav/MAVREC/flame_tiles1024_scene025/dumps/sam/base_s{0,1,2}_hflip_a4_C.npz`, with
rows `[image_id, label, x1, y1, x2, y2, score, sx1, sy1, sx2, sy2, sam_iou]` for every fused test
detection.
- For an upper bound, fit on half the test scenes and evaluate on the other half.
- If that bound cannot clearly beat `agn_s1`, a COCO/LVIS-trained ROI refiner plus calibration
  cannot either, and the box track should be dropped for MAVREC.
- If it does beat `agn_s1`, run SAM on the support tiles (`dior_sam_boxes.py shots`) to fit the
  correction honestly.

### Updated direction

Do **not** invest further in unconstrained ridge heads over frozen ROI features—even fixing the caveats above is unlikely to recover a large fraction of the +0.168 oracle gap. Instead:
- Keep `BoxRefiner` (`agn_s1` on `vis[i]`) as the frozen few-shot baseline.
- Move localization work to **learned ROI edge features**: either a **pretrained class-agnostic ROI box refiner** (trained on COCO/LVIS over `StudentTower`'s stride-8 + stride-16 maps, paired with a tiny few-shot bias/scale calibration head for dataset annotation style) or **Track A** in [flame-in-the-loop.md](flame-in-the-loop.md) (differentiable Cholesky-ridge-in-the-loop training of a compact ROI edge projector).

### SAM + style-correction result (2026-11-24)

`tools/mavrec_sam_box_correction.py` on the three `base_s{0,1,2}_hflip_a4_C.npz` SAM dumps. The original
boxes there are C α4 with the box head at strength 0.5 (0.2857). Training rows are test detections matched
to same-class GT at IoU ≥ 0.5 by the original box (~73k per seed). Ridge: global intercept, per-class
deviations, log w/h and centre y (+ SAM-minus-original edges and SAM IoU for `sam+orig`). Features are
clamped to the fit range, with a penalty of λ·n. Test labels are used, so this is an upper bound.

The test split has only two scenes, and they hold different classes. Classes 1, 3, 4 and 9 have no
matched rows in one scene, so the scene cross-fit is unstable at a weak penalty. It is reported beside a
frame split: early vs late half of every scene's frames, with both scenes in each fit. That split is
optimistic from temporal leakage, but the leakage is the same for every arm.

| mean of 3 seeds (change vs 0.2857) | scene fold, λ 1 | frames fold, λ 0.001 |
|---|---:|---:|
| uncorrected SAM | −0.015 | −0.015 |
| corrected FLAME boxes (`orig`) | +0.013 | +0.026 |
| corrected SAM boxes (`sam`) | +0.020 | +0.034 |
| corrected SAM + SAM–FLAME deltas (`sam+orig`) | **+0.023** | **+0.037** |
| `sam+orig` − `orig` (per seed) | **+0.0097** (+0.010/+0.010/+0.009) | **+0.0112** (+0.012/+0.012/+0.010) |

- A style correction turns SAM from a loss into a gain, so MAVREC's convention is partly a consistent
  transform of the visible edge.
- But a strong visible-edge localizer adds only ~+0.01 over a purely geometric correction of FLAME's own
  boxes (~6% of the +0.168 oracle gap, close to DIOR's ~4% for the raw SAM blend). With a single global
  shift (λ 100), SAM is worse than FLAME's boxes (−0.007 / −0.001).
- The oracle-fitted geometric correction alone is worth +0.013–0.026 over strength 0.5, consistent with
  `agn_s1` (+0.012 test in the levers protocol). That cheap lever is where the box gain lives.
- **Verdict: no-go for a learned ROI box refiner (Option A / Track A) on MAVREC.** Its ceiling, even
  matching SAM-quality edges with an oracle style fit, is ~+0.01. DIOR (tight boxes, raw SAM +0.008)
  is untested by this check.

### DIOR SAM + style-correction result (2026-11-24)

`tools/dior_sam_box_correction.py` on the existing DIOR SAM dumps
(`/mnt/datasets/sat/dior_coco/tta_dumps/sam/base_s0_rot_a4_C_{val,test}.npz`: base, 10-shot stack, C α4, rot
support + rot TTA, seed 0 only, full test split of 3,463 images). DIOR has a labelled validation split, so the
correction is fitted on validation and applied to test: this is an **honest** number, not an upper bound. The
penalty is picked by a two-fold cross-fit on validation. Features are log w/h, a global intercept and shrunk
class deviations (no centre y). Log and JSON: `logs/rs_frozen/sam_correction/dior_base_s0.{log,json}`.

| DIOR test, change vs FLAME 0.3891 | mAP | AP75 |
|---|---:|---:|
| SAM box alone, no fit | +0.003 | |
| 50/50 SAM blend, no fit (the known lever) | **+0.007** | |
| corrected FLAME boxes (`orig`, λ 0.01) | +0.003 | +0.007 |
| corrected SAM boxes (`sam`, λ 0.01) | **+0.008** | +0.008 |
| corrected SAM + SAM–FLAME deltas (`sam+orig`, λ 1) | +0.007 | +0.008 |
| best test cross-fit, any λ (in-distribution upper bound) | +0.003 / +0.006 / +0.008 | |

- A fitted style correction of SAM ties the free 50/50 blend (+0.008 vs +0.007). SAM over a geometric
  correction of FLAME's own boxes is worth about **+0.005**, against a ~+0.2 box-oracle gap (about 2–3%).
- Mean IoU of matched detections only moves 0.761 → 0.777. DIOR boxes are already near SAM-quality edges;
  the box-oracle gap is not edge precision here either.
- **Verdict: no-go on DIOR as well.** With MAVREC (+0.010), a strong visible-edge localizer plus a fitted style
  correction is worth ≤ +0.01 on both aerial datasets. That ceiling does not justify training a learned ROI
  refiner (pretrained or Track A). Keep the 50/50 SAM blend on DIOR, and `agn_s1` (strength 1.0) on MAVREC.
