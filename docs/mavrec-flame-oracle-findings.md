# FLAME and oracle decomposition on MAVREC aerial

Experiment date: 2026-11-23. Frozen OWLv2-base (TensorRT), FLAME, scene-split MAVREC
aerial. Purpose: check whether DIOR's oracle decomposition (localization is the large
remaining gap, class rescoring is not) holds on a second aerial dataset.

## Setup

- Data: `train_subset_scene025` (whole scenes in train or val). Support from the 10
  train scenes; evaluation on the 2 val scenes (2 and 11, 357 frames).
- Frames are cut into overlapping 1024 px tiles (`tools/make_mavrec_tiles.py`; 3x2 on
  2704x1520, 4x3 on 3840x2160), and every tile is an image: 12,900 train and 3,234 eval
  tiles. Max 89 boxes per tile, so the top-100 cap does not bind. A box keeps its
  clipped part in a tile when at least half of it is inside; boxes cut more than that
  are dropped from that tile. Metrics are per tile, so they are not comparable to the
  evals harness's per-frame numbers.
- Dataset `mavrec` in `test_dior_flame.py`'s `DATASETS` (template "an aerial photo of
  a {name}", class `other` renamed `other object`). Val has no tram or bus, so mAP is
  over 8 classes.
- `tools/dior_flame_tta.py --dataset mavrec --model-size base --tensorrt --support-views
  none hflip --tta hflip --alphas 4 8 --stack`, 3 seeds, 5 support tiles per class. The
  camera is oblique, so only hflip is used: in the evals harness rotation TTA cost
  0.05–0.08 mAP on MAVREC.
- Stack configurations as on DIOR: A (plain FLAME), B (A + class-agnostic linear box
  head), C (B + objectness^0.5, 200/200 negatives).
- Oracle: `tools/dior_oracle.py --dataset mavrec --tta hflip` on seed 0.
- Logs: `logs/mavrec_flame/`. Dump: `/mnt/datasets/uav/MAVREC/flame_tiles1024_scene025/dumps/`.

## FLAME results (mean of 3 seeds, hflip TTA)

| Scorer | mAP | AP75 | per seed |
|---|---:|---:|---|
| zero-shot (identity / hflip) | 0.2140 / 0.2205 | | |
| A, α 8, hflip support | 0.2549 | 0.2148 | 0.258 / 0.254 / 0.253 |
| A, α 4, hflip support | 0.2592 | 0.2186 | 0.264 / 0.259 / 0.255 |
| B, α 4 (+ box head) | 0.2849 | 0.2495 | 0.289 / 0.286 / 0.280 |
| **C, α 4** | **0.2857** | 0.2490 | 0.291 / 0.286 / 0.280 |

- FLAME lifts zero-shot by +0.065 (0.221 → 0.286).
- **The box head is worth +0.026 here** (AP75 +0.031, every seed). On DIOR the same
  head gave +0.002 (0.378 → 0.380). C's extra settings add only +0.001.
- α 4 beats α 8 by ~0.004 everywhere. hflip support adds +0.001 to +0.002, and hflip TTA
  adds ~+0.009.

## Oracle decomposition (seed 0, hflip TTA), compared with DIOR

DIOR: base, 10-shot, rot TTA, config C α 4 (`logs/rs_frozen/base_shots10_oracle.log`).

| Ceiling gain | DIOR | MAVREC C α 4 | MAVREC zero-shot |
|---|---:|---:|---:|
| base mAP / AP50 / AP75 | 0.389 / 0.604 / 0.416 | 0.291 / 0.575 / 0.254 | 0.221 / 0.439 / 0.202 |
| mAP / AP50 | 0.64 | **0.51** | 0.50 |
| class | +0.011 | **+0.039** | +0.048 |
| class + background | +0.107 | +0.074 | +0.101 |
| box | +0.215 | **+0.284** | +0.218 |
| class + box | +0.239 | +0.381 | +0.331 |
| miss any class @0.5 | 18.3% | 16.2% | 21.0% |
| miss any class @0.75 | 42.2% | **60.5%** | 65.9% |

Miss rate by GT size, C α 4 (any class / right class, IoU 0.5; then any class, IoU 0.75):

| GT size | n | @0.5 any | @0.5 right class | @0.75 any |
|---|---:|---:|---:|---:|
| <16 px | 2,250 | 47% | 47% | 88% |
| 16–32 | 23,291 | 21% | 22% | 79% |
| 32–96 | 51,279 | 14% | 20% | 53% |
| ≥96 | 7,206 | 5.5% | 20% | 42% |

- **MAVREC is a box-tightness problem, more than DIOR is.** Recall at IoU 0.5 is
  slightly better than on DIOR (16% missed against 18%). At IoU 0.75, though, 60% of
  objects are missed (DIOR 42%), and mAP is only half of AP50. Car shows it most:
  AP 0.435, but 0.868 with oracle boxes. Person goes 0.165 → 0.560. This matches the
  box head's +0.026 here against ~0 on DIOR. Whether the cause is OWL's boxes on oblique
  views or MAVREC's annotation style is not separated.
- **Tiny objects are not the issue:** under 16 px is only 3% of GT. Most objects are
  16–96 px, and at IoU 0.5 they are mostly found.
- **Class confusion is real here** (+0.039 against +0.011 on DIOR). It is almost all
  van (0.315 → 0.498) and `other object` (0.191 → 0.273). For objects of 96 px and up,
  5.5% are missed by every class, but 20% by the right class, so large vehicles are
  found and labelled with the wrong type. DINO features or better class prompts could
  plausibly help here, unlike on DIOR.
- Background rejection (+0.074) is smaller than on DIOR (+0.107). Streetlight and
  traffic light gain most from it.
- Zero-shot `other object` and `traffic_light` are ~0. FLAME brings them to 0.19 / 0.12.

## Implications

- Box refinement is the lever on MAVREC. The class-agnostic linear head already gives
  +0.026; a per-class correction, within-view box merging, or a box-quality score are
  the obvious next steps, and the box oracle leaves +0.28.
- Class rescoring among vehicle types (van / car / other) is worth up to +0.04, which
  is where DINO concatenation could pay off.

## Levers (2026-11-23)

`tools/flame_levers.py`: OWLv2-base (TensorRT) and DINOv2-L (TensorRT, 1120 px, mean-pooled
ROI) run once, and every lever is fitted and scored on the same cached proposals. The cache
keeps the top 1,000 of 3,600 proposals per view by objectness. Zero-shot test reproduces
0.2205 exactly, so the cut is lossless. Cache:
`/mnt/datasets/uav/MAVREC/flame_tiles1024_scene025/levers` (~45 GB). Logs:
`logs/mavrec_flame/levers{,_r2}_{dev,test}.*`.

- Protocol: dev = train scenes 1 and 12 (every 2nd frame, 1,602 tiles); support = 5 tiles
  per class from the other 8 train scenes; test = val scenes 2 and 11 as above.
  Settings are picked on dev. FLAME C at α 4 (objectness^0.5, 200+200 negatives),
  hflip support + hflip TTA, 3 seeds.
- The control here is 0.2564 on test, against 0.2857 in the run above. Every seed is lower.
  The only intended difference is that support comes from 8 train scenes instead of 10.
  Scenes 1 and 12, now dev, hold most of the bicycle and person support and part of the
  traffic-light support. Compare levers with this run's control only.

| Variant (change vs control `class|-|agn|nms|-`) | dev | test |
|---|---:|---:|
| control: FLAME + linear box head, strength 0.5 | 0.2035 | 0.2564 |
| no box head | −0.014 | −0.021 |
| **box head strength 1.0** | **+0.005** | **+0.012** (every seed) |
| box head strength 1.5 / 2.0 | +0.000 / −0.013 | +0.013 / +0.004 |
| box head clamps doubled | identical (clamps never bind) | identical |
| box head on [visual \| DINO], strength 0.5 / 1.0 | +0.003 / +0.006 | +0.002 / +0.011 |
| per-class box heads, strength 0.5 / 1.0 | +0.002 / −0.005 | 0.000 / −0.002 |
| class-agnostic head + per-class mean residual | −0.008 | −0.003 |
| box voting within a view, IoU 0.6/0.7/0.8 | −0.001 / 0.000 / +0.000 | −0.004 / −0.003 / −0.003 |
| box-quality score (visual), β 0.5/1/2 | ≤0.000 | ≤0.000 |
| box-quality score ([visual \| DINO]), β 0.5/1/2 | −0.000 / −0.001 / −0.003 | +0.002 / +0.003 / +0.002 |
| DINO concat in the SVM, w 0.1 / 0.25 / 0.5 | −0.001 / −0.001 / −0.003 | +0.002 / +0.002 / −0.001 |
| shared foreground SVM on class features, λ 1/2/4 | +0.001 / +0.002 / +0.001 | +0.002 / +0.001 / +0.000 |
| shared foreground SVM on [class \| DINO], λ 1/2/4 | +0.001 / +0.000 / +0.000 | +0.002 / +0.002 / +0.001 |
| **dev pick: foreground SVM (class, λ 2) + box head strength 1.0** | **+0.007** | **+0.015** → 0.2711 (every seed) |

- **Box correction is the only lever that pays clearly.** The shared linear head on visual
  features gives +0.021 at FLAME's default strength 0.5 and +0.033 at strength 1.0 (test).
  The 0.5 default was chosen on DIOR, where the head did almost nothing. Above 1.0, dev
  drops. The correction clamps never bind.
- Richer box heads do not beat it. DINO inputs tie (dev +0.006 vs +0.005). Per-class heads
  overfit (5 support tiles per class), and the per-class mean residual hurts.
- DINO concat does not carry over from DIOR (+0.02 there; −0.001 dev / +0.002 test here),
  although the class oracle has +0.039 of van / car / other-object confusion. DINO's
  ROI-pooled features at this object size (median ~30 px in a 1024 tile, ~2 DINO patches)
  probably cannot tell vans from cars better than OWL's.
- Box voting, box-quality scoring and the foreground SVM are all within ±0.003. Quality
  scoring is negative on dev.
- The final pick closes only ~0.015 of the +0.28 box-oracle gap. AP75 0.230 → 0.245.

## Cross-dataset checks (2026-11-23)

Three follow-ups to compare MAVREC with DIOR and COCO. Logs: `logs/box_strength_coco_oracle/`,
`logs/mavrec_flame/sam*.{log,json}`.

**Box head strength on DIOR** (`dior_flame_tta.py --box-strengths`, base TRT, 10 shots, rot support +
rot TTA, α 4, 3 seeds; same protocol as `logs/rs_frozen/base_shots10_stack*`). A stronger head hurts
on every seed, in validation and test, the opposite of MAVREC:

| C, rot TTA | val | test | test AP75 |
|---|---:|---:|---:|
| strength 0.5 (default) | 0.4027 | 0.3876 | 0.414 |
| 1.0 | 0.3900 | 0.3768 (−0.011) | 0.406 |
| 1.5 | 0.3681 | 0.3568 | 0.384 |
| 2.0 | 0.3402 | 0.3309 | 0.342 |

**SAM 3 box blend on MAVREC** (`dior_sam_boxes.py`, base_stack dump, C α4 hflip, 3 seeds; 3060).
Change vs the original boxes (0.2857): blend 0.25 +0.000, **blend 0.5 (DIOR's setting) −0.002**, 0.75
−0.006, SAM boxes only −0.015 (every seed; AP75 drops too). On DIOR the 0.5 blend was +0.007–0.009.
SAM's mask boxes move away from MAVREC's ground truth. A plausible but unchecked reading: MAVREC
boxes are drawn looser than the visible object (shadow, margin), which the support-fitted box head
learns and SAM cannot.

**COCO oracle** (`tools/make_coco_flame_split.py` → `--dataset coco`: val2017 mini500 test, support 5
images/class from val2017 minus dev300/mini500; base TRT, blur 0.5, no pad drop because
`Flame.proposal_features` needs the square grid; 3 seeds).

| COCO mini500 | identity | hflip TTA |
|---|---:|---:|
| zero-shot | 0.4980 | 0.5071 |
| FLAME A α8 | 0.4893 | 0.4970 |
| **FLAME A α4** | **0.5066** (every seed) | **0.5138** |
| B α4 (box head 0.5) / strength 1.0 | 0.5068 / 0.5049 | 0.5130 / 0.5125 |
| C α4 | 0.5063 | 0.5129 |

- **FLAME is not below zero-shot on COCO at α 4.** Every earlier COCO FLAME number
  (`benchmark_flame_dino.py`) was at α 8, which is below zero-shot here too. α 4 is +0.009 over
  zero-shot on every seed. Caveat: α was compared on test (no dev run).
- The box head, at either strength, and C's settings do nothing on COCO.

Oracle, seed 0, identity (base = C α4 0.504; zero-shot in brackets):

| Ceiling gain | COCO | DIOR | MAVREC |
|---|---:|---:|---:|
| mAP / AP50 | **0.72** | 0.64 | 0.51 |
| class | +0.040 (+0.031) | +0.011 | +0.039 |
| class + background | +0.123 (+0.135) | +0.107 | +0.074 |
| box | +0.192 (+0.193) | +0.215 | +0.284 |
| miss any class @0.5 / @0.75 | 6.3% / 27% | 18% / 42% | 16% / 60% |

- The box oracle snaps a hit to the exact GT box, so its gain is about AP50 − mAP on any dataset;
  compare box tightness by mAP/AP50. COCO's boxes are the tightest (0.72), MAVREC's the loosest.
- COCO's gap is class confusion (+0.04, as on MAVREC) plus background (+0.08 over class), with high
  recall (6% missed at IoU 0.5). DINO concat on COCO was only ever measured at α 8.

## ROI box heads: expanded ROIAlign, jittered support, cascade (2026-11-24)

`tools/flame_roi_boxes.py` on the levers cache (base TRT, C α4, hflip TTA, 3 seeds, dev 1602 tiles;
log and JSON in `logs/mavrec_flame/roi_boxes/`). It replaces FLAME's single-token linear box head
with a ridge head on a 3×3 ROIAlign over the 1.5×-expanded box (cells L2-normalized, plus log box
size). Dense sources: OWL tokens (60×60), DINOv2-L at 1120 (80×80), and DINOv3 ConvNeXt-tiny
stride 8. Training rows are the 4 tightest support proposals per object (`real`), optionally plus 16
jittered GT boxes drawn from those proposals' error distribution (`jit`). The 2-stage cascade trains
stage 2 on stage 1's out-of-fold outputs. Ridge strength is picked on support only, using two
folds split by scene. The oracle row snaps every proposal with IoU ≥ 0.5 to its GT box in this
pipeline.

| dev, mean of 3 seeds | mAP | Δ vs agn_s1 | AP75 | S | L |
|---|---:|---:|---:|---:|---:|
| none / agn (0.5) / **agn_s1** | 0.1892 / 0.2035 / **0.2087** | −0.020 / −0.005 / 0 | 0.199 | 0.093 | 0.267 |
| agn_s1 with 32 proposals per object | 0.2084 | −0.000 | 0.198 | 0.093 | 0.267 |
| geom only (log size + intercept, no image) | 0.1937 | −0.015 | 0.175 | 0.100 | 0.235 |
| owl / dino / cnx8 / owl+cnx8, `real`, s1 | 0.2039 / 0.1943 / 0.2054 / 0.2070 | −0.005 / −0.015 / −0.003 / −0.002 | 0.190–0.192 (dino 0.175) | ~0.097 | 0.239–0.264 |
| same, `jit`, s1 | 0.2007 / 0.1897 / 0.2023 / 0.2039 | −0.008 / −0.019 / −0.007 / −0.005 | | | |
| cascade s2 | below s1 for every source and data arm | | | | |
| box oracle | 0.3768 | +0.168 | | | |

- **No ROI head beats FLAME's token head.** The best, owl+cnx8 `real` s1, is −0.002 and below it on
  every seed. Its share of the +0.168 oracle gap is 0%.
- **The cascade and synthetic jitter both hurt**, for every source. Stage 2's out-of-fold score was
  still rising at the largest ridge tried (1000; e.g. owl 0.3115 / 0.3169 / 0.3228 at 100 / 300 /
  1000, vs 0.3402 without stage 2). The grid was capped, so the stage-2 heads were still active and
  harmful. With a wider grid, stage 2 would shrink toward identity: no gain, not a loss. In seeds 0
  and 2, scene fold 0 holds a single scene (3), so out-of-fold selection is weak. Gaussian jitter
  around the GT box does not look like OWL proposals in feature space.
- **Support out-of-fold ranks the arms the wrong way.** On support, DINO `jit` is best (out-of-fold
  loc 0.35 vs agn_s1 0.34, every seed). On dev it is the worst image source (−0.019). Ridge
  selection always picks 100–300 × mean diagonal: the features barely transfer across scenes.
- **Box size explains most of the support-side gain.** On support, geom alone reaches loc 0.339 vs
  agn_s1 0.343. On dev, geom is −0.015, so OWL's token carries real box information, which ROI pooling
  does not add to.
- **Training on loose proposals is the main trap.** With 32 random IoU ≥ 0.3 proposals per object
  (first attempt, 20 dev tiles), every ROI head pulls boxes toward an average correction. Support
  out-of-fold IoU for inputs ≥ 0.85 dropped 0.888 → 0.785, and AP75 collapsed. With 32 proposals
  per object, the token head (`tok32`) ties: the token knows how far off its box is, and the pooled
  features do not.
- The ROI and geom heads raise AP small slightly (0.093 → 0.097–0.100) but lose AP large
  (0.267 → 0.235–0.264).
