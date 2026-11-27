# Run plan — remaining few-shot levers on DIOR

Written 2026-11-15 as an upfront plan (later executed in the Nov 16–24 runs;
see `docs/flame-dino-features-findings.md` and `logs/rs_frozen/`). Time figures
marked "measured" come from `logs/rs_frozen/*.log`; the rest are estimates.

## Baseline to beat

DIOR test, base, TensorRT, 10 shots per class (199 images), from
`logs/rs_frozen/{base_shots10,teacher_shots10}.json`. Pretrained rows are the
mean of shot seeds 0/1/2; teacher rows are seed 0 only:

| | identity | rot TTA | rot support + rot TTA |
|---|---|---|---|
| pretrained + FLAME α8 | 0.324 | 0.365 | 0.378 |
| teacher (10-shot tune) | 0.315 | 0.366 | |
| teacher + FLAME α2 | 0.360 | 0.409 | **0.412** |

Seed spread on the pretrained rows is 0.004–0.008, so a delta under ~0.005 on
one seed is not a finding. Small-object AP is 0.09–0.12 everywhere.

## What is already done (do not redo)

- **Frozen box regressor**: `Flame.fit_box_refiner`, default for boxed support
  since 2026-10-30. +0.003 mAP, +0.013 AP75, +0.005 small
  (`docs/flame-boxes-findings.md`). `dior_flame_tta.py` scores original boxes
  unless `--stack` is on, so the 0.412 above does not include it.
- **Box fusion**: rot TTA already fuses views by WBF at IoU 0.55.
- **Second feature space from OWL itself**: pre-projection visual features,
  +0.001 as a 10% blend (`docs/flame-visual-features-findings.md`).
- **GDA / Tip-Adapter**, capped positives, mined negatives: no adopted gain.

## Step 1 — finish the stack run (unattended, ~1.5 h GPU)

The 2026-11-10 `--stack` runs used the torch tower at ~10 s/batch and stopped
at about 40% with no metrics written. Rerun with TensorRT on the 10-shot
support. Configurations: A = current scoring, B = A + box head, C = B +
objectness^0.5 + 200/200 negatives (the audit setting).

```bash
cd ~/repos/openvocab/owlv2-torch
COMMON="--model-size base --tensorrt --support-shots 10 --support-views none rot --tta rot --stack"
CUDA_VISIBLE_DEVICES=0 .venv/bin/python tools/dior_flame_tta.py $COMMON --seeds 0 1 2 --alphas 2 4 8 \
  --save-metrics logs/rs_frozen/base_shots10_stack.json --save-dump /mnt/datasets/sat/dior_coco/tta_dumps/base_shots10_stack.npz \
  > logs/rs_frozen/base_shots10_stack.log 2>&1
CUDA_VISIBLE_DEVICES=0 .venv/bin/python tools/dior_flame_tta.py $COMMON --seeds 0 --alphas 1.5 2 4 \
  --checkpoint text_checkpoints/dior_T0_teacher_10shot_vb2_seed0/best.pth \
  --save-metrics logs/rs_frozen/teacher_shots10_stack.json --save-dump /mnt/datasets/sat/dior_coco/tta_dumps/teacher_shots10_stack.npz \
  > logs/rs_frozen/teacher_shots10_stack.log 2>&1
```

- Time: the non-stack versions took 19.5 min and 9 min of eval (measured).
  `--stack` triples the scorers, so expect roughly 60 min and 25 min, plus
  about 10 min of SVM fits.
- `--stack` with `--tensorrt` and `--support-shots` has not been run together;
  smoke it first with `--limit 64`.
- Read: B − A is the box head on the full stack; C − B is the audit scoring.
  Alpha and the objectness power interact, so compare each configuration at
  its own best alpha.

## Step 2 — oracle decomposition (~1 h to write, minutes to run)

A small script over the step 1 dumps, fused as in the tool, reporting mAP after
each substitution:

1. **Class oracle**: every detection with IoU ≥ 0.5 to a ground-truth box takes
   that box's class. This is the ceiling for any rescoring (steps 3 and 4).
2. **Box oracle**: every correctly classed detection at IoU ≥ 0.5 takes the
   ground-truth box. This is the ceiling for localization work.
3. **Miss rate**: share of ground-truth boxes with no detection of any class at
   IoU ≥ 0.5 in the top 100, split by size. This is what only proposal or
   objectness work can recover.

Decision rule: if the class oracle adds under ~0.03, skip steps 3 and 4 and go
to step 5. If the box oracle adds over ~0.03, add SAM box-prompted tightening
(sam3 is already in the HF cache) for the compact classes as an extra arm.

Known prior: on the 500-image cache only 48% of small boxes have a proposal at
IoU ≥ 0.75 (83% at 0.5), so small objects are at least partly box-limited.

## Step 3 — transductive FLAME (~2 h to write, ~1.5 h GPU)

Self-train the SVM instead of the detector.

1. Fit FLAME on the 199 shots as now.
2. Score N unlabeled DIOR train images (start with 2,000; identity view).
3. Per class, take the top-K detections above a per-class score quantile as
   extra positives, and high-objectness proposals that score low for every
   class as extra negatives. Per-class quantiles, not a global threshold: the
   global threshold is what zeroed the weak classes in the student runs.
4. Refit, evaluate with rot TTA on test.

Arms: K ∈ {5, 20} pseudo-positives per class, with and without the extra
negatives, pretrained and teacher weights. One round only at first.

- Implementation: a `--transductive-images N` option in `dior_flame_tta.py`
  that calls `add_example`-style insertion with pseudo boxes; use
  `svm_backend="torch"`.
- Time: scoring 2,000 images is a few minutes; each refit is 1–2 min
  (measured for 100–400 support views); each evaluated arm costs about
  3 min of eval per scorer (measured: 18 scorers in 19.5 min).
- Risk: confirmation bias on confused pairs (overpass/bridge, harbor/ship).
  Check those per-class rows first.

## Step 4 — DINO features as a second SVM (~3 h to write, ~1 h GPU)

1. Run DINO on the whole image at 2x (1600 px for DIOR's 800 px), ROI-align a
   2x2 grid under each kept proposal, flatten, L2-normalize.
2. Fit a second RBF SVM on those features with the same positives and
   negatives as FLAME; add its margin with its own weight.
3. Boxes under ~2 patches: mean-pool the covering patches (no crop arm in the
   first pass).

- Do the first pass in `benchmark_flame_features.py` as a new feature source,
  on its existing protocol (200 dev / 500 held-out images, support seeds
  0/1/2), identity view. It already compares feature sources on identical
  proposals. Only move to `dior_flame_tta.py` if it gains over ~0.01 there.
- Pool at extraction time and cache only the pooled rows; full 1600 px feature
  maps would be roughly 20 MB per image.
- Backbones: DINOv3 ViT-L satellite weights first, web weights second. The
  DINOv3 repos on Hugging Face are gated; confirm access tonight. Only
  `vit_small_patch14_dinov2` and `convnext_tiny.dinov3` are cached locally,
  and the DINOv2 small one is a usable fallback for wiring.
- Time: ViT-L at 1600 px is about 10k tokens; guess 0.3–0.5 s per image on the
  5070 Ti, so about 5 min for 800 images. Not measured.
- Prior against: OWL's own second feature space gave +0.001. The case for DINO
  is a different backbone and satellite pretraining, not more dimensions.

## Step 5 — self-training retry (second day, ~2 h to write, ~3 h GPU)

Changes against the 2026-10-18 runs, where every student lost to the 0.303
teacher:

1. **Labeller**: teacher + FLAME α2 + rot TTA (0.41) instead of the teacher
   alone (0.30). Needs `dior_flame_tta.py` to run over the train split and
   write `pseudo_label.py`'s COCO-with-score format.
2. **Per-class thresholds** set from recall on the human shots.
3. **Dilution fix**: oversample the 199 shot images to about 25% of each
   batch, and as a second arm paste shot objects into pseudo-labelled images.
4. Init from the teacher, as before.

- Time: labelling 18k train images with 4 views is about 50 min (scaled from
  the measured 9 min for 3,463 test images, one scorer). Each 1,000-step
  student is about 10 min plus evals; four arms about 1 h.
- Success bar: beat the teacher's 0.315 on test first, then check whether
  student + FLAME + rot TTA beats 0.412.

## Optional — heads-only teacher

Train only the objectness and box heads on the shots (backbone frozen), then
FLAME on top. Run only if step 2 shows a large miss rate. About 30 min to wire
through `train_text.py` freeze flags, 10 min per run.

## Order and total

| Step | Writing | GPU | Depends on |
|---|---|---|---|
| 1 stack run | none | ~1.5 h, unattended | |
| 2 oracle | ~1 h | minutes | step 1 dumps |
| 3 transductive | ~2 h | ~1.5 h | step 2 says class error matters |
| 4 DINO | ~3 h | ~1 h | same; HF access |
| 5 self-training | ~2 h | ~3 h | independent, second day |

Steps 1–4 fit in one day if step 1 starts first and runs in the background.
The 3060 (`CUDA_VISIBLE_DEVICES=1`) can take the step 4 feature extraction
while the 5070 Ti evaluates.

All selection so far (alpha, views) was done on DIOR test. For steps 3–5 pick
settings on the validation split or the 200-image dev set and report test once.
