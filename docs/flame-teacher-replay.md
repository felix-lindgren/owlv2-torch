# DIOR teacher training with cached augmented views

## Protocol

OWLv2 base, seed 0, ten shots per class (199 images). Train the final two
vision blocks, normalizations and detection heads. Cache the outputs of
the first ten frozen blocks on the GPU, including the class token. The
first N epochs populate the bank while training. Each new view passes
through FP16 storage even on its first use. Later epochs reshuffle stored
views and their targets without replacement, one pass over the bank every
N epochs. Text prompts continue to vary. No cache is shared across runs.

A 24-batch epoch contributes 192 views after dropping the last partial
batch. Four epochs cover all 199 images and give 768 views (3.96 GiB).
Eight epochs give 1,536 views (7.91 GiB). The training transform uses the
standard 960 px square, rotations, flips, scale augmentation and GPU color
jitter. No token pruning or mosaic. A two-image check on the 3060 matched
unsplit logits, objectness and boxes exactly with FP32 storage. FP16
storage changed normalized box coordinates by 0.000048 on average.

## Running a trial

From the repository root, choose a fresh name for each run. These commands
reproduce the three exploratory settings.

```bash
tools/dior_run_teacher_trial.sh screen_800
STEPS=400 CACHE_EPOCHS=4 tools/dior_run_teacher_trial.sh screen_400
STEPS=400 CACHE_EPOCHS=0 tools/dior_run_teacher_trial.sh live_400
```

The launcher defaults to the local 5070 Ti, 800 steps, 5% warmup and
eight cache epochs. It honors an existing `CUDA_VISIBLE_DEVICES`.
Override `SEED`, `HEAD_LR`, `VISION_LR`, `MAX_TARGETS` or `DIOR_ROOT` as
needed. The default 256 target slots cover seed 0. Check the densest
image when changing seeds. The seed and train annotations are shared
between training and FLAME support selection.

Each run writes checkpoints, `train.log`, `validation.log` and
`validation.json` in `text_checkpoints/RUN_NAME/`. Rank trials by
`summary["none_a2|identity"]["map"]` in the JSON file. The trainer's
embedded checkpoint mAP covers only one batch.

The launcher scores `final.pth` with `tools/dior_flame_tta.py` using
`--compile-fp16-accumulation --pad-drop` and identity views. This matches
the original local evaluation copy, which compiled the torch vision encoder
in place and enabled FP16 matmul accumulation after loading the checkpoint.
FLAME uses
the torch SVM backend, original boxes, objectness power 1 and the same
preprocessing on support and evaluation images. The teacher column uses
the text head in this same evaluation. All metrics cover 2,000 validation
images. The test split was left untouched.

The reference is the existing `dior_T0_teacher_10shot_vb2_seed0/best.pth`,
re-evaluated with this same scoring pipeline. Its training used the older
per-image loss and periodic validation. Only the two 400-step trials
isolate the cache change. Local logs and full metrics are under
`logs/dior_cached400/`.

## Timing

Measured wall time on one RTX 5070 Ti includes startup, compilation,
bank construction, the trainer's one-batch check and checkpoint writes.
Full validation and fitting FLAME are separate. The live 400-step run
took 123.69 s. Four cache epochs and 400 steps took 92.29 s, a 25.4%
reduction. Eight cache epochs and 800 steps took 123.59 s. Compilation
was warmer for the 800-step run. The first step took 6.7 s live, 21.9 s
in the first cached trial and 6.7 s in the second.

Median throughput at the end of full epochs was 5.22 steps/s live
and 11.09 steps/s during replay, based on the rolling progress display.
Including worker startup and stalls at epoch boundaries, the median
full-epoch rate was 3.89 steps/s live and 11.09 during replay.
The 800-step run spent its first 192 steps building the bank and
608 steps replaying features at 11.10 steps/s.

## DIOR validation results

| Training | Wall seconds | Teacher mAP | FLAME mAP | FLAME AP small | FLAME AP75 |
|---|---:|---:|---:|---:|---:|
| Existing 1,000-step reference | — | 0.3239 | 0.3713 | 0.1115 | 0.3842 |
| Live 400 | 123.69 | 0.2401 | 0.3410 | 0.1060 | 0.3502 |
| Cached 400, four epochs | 92.29 | 0.2326 | 0.3366 | 0.1105 | 0.3445 |
| Cached 800, eight epochs | 123.59 | 0.2980 | 0.3611 | 0.1075 | 0.3694 |

At essentially the same wall time as live 400, cached 800 gained 0.0201
FLAME mAP and trailed the reference by 0.0102. Use cached 800 for quick
screening when that tradeoff is acceptable. Keep the existing teacher
for final comparisons. The 400-step cache cost 0.0044 relative to live
training at the same schedule. These are single-seed observations.
The longer cached run changes both bank size and schedule length.

New checkpoints are under `text_checkpoints/dior_{live400,cached400,cached800}_seed0/final.pth`.
Their local metrics files are `live.json`, `cached.json` and `cached800.json`,
alongside `reference.json`.
