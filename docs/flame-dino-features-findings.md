# DINOv2 region features for FLAME

Experiment date: 2026-11-21. Frozen OWLv2-base + frozen DINOv2 ViT-B/14 (`dinov2_vitb14`,
no registers). Script: `tools/benchmark_flame_dino.py`. Results: `logs/flame_dino/*.json`.

**Result:** concatenating DINO features pooled under each OWL box into the FLAME SVM
adds **+0.019 mAP on DIOR** (0.321 → 0.340, every support seed), about 10x the +0.001
from OWL's own pre-projection features ([visual-features findings](flame-visual-features-findings.md)).
On COCO it adds only +0.003, and FLAME itself is below zero-shot there.

## Method

- DINOv2 runs once on the whole image (long side 1120 px on DIOR, 896 px on COCO, about
  1.4x native). The final normalized patch tokens are ROI-aligned (2x2, adaptive
  sampling, `aligned=True`) under every OWL proposal box. `d2` is the flattened 2x2 grid
  (3072-d), `d1` its cell mean (768-d), each L2-normalized.
- Support rows are identical across variants (one `sample_proposals` call per image:
  IoU ≥ 0.7 positives, 50 hard + 50 random negatives per image and query).
- Variants, all on the exact torch RBF SVM, alpha 8, C 1:
  - `class`: the FLAME control.
  - `d1`/`d2`: DINO alone.
  - `cat{1,2}_w{w}`: one SVM on [class | DINO], DINO block weight `w` after
    standardization, as in `Flame`'s `combined` mode.
  - `late_d{1,2}_b{β}`: `m_class + β·m_dino` from two SVMs.
- OWL: torch path, `pad_drop`, fp16 accumulation, blur 0.5 on COCO only. The
  padding-free TensorRT engine returns no class embeddings, so it cannot serve FLAME.
- Selection on a dev set, report on held-out test:
  - DIOR: dev is validation mini300, test is test mini500 (the historical
    `test_mini500`). Support is `data/flame_ape_dior/support_5.json` (train,
    seeds 0/1/2).
  - COCO: dev is val2017 dev300, test is val2017 mini500. Support is 5 images per
    class sampled from the rest of val2017.

## Results (mean of support seeds 0/1/2)

| | DIOR dev | DIOR test | COCO dev | COCO test |
|---|---:|---:|---:|---:|
| zero-shot | 0.0698 | 0.0704 | 0.4909 | **0.5028** |
| FLAME `class` (control) | 0.3231 | 0.3213 | 0.4859 | 0.4889 |
| DINO alone `d2` | 0.2566 | 0.2547 | 0.4114 | 0.4028 |
| `cat2_w0.1` | 0.3369 | 0.3344 | 0.4884 | 0.4941 |
| `cat2_w0.25` | **0.3383** | **0.3400** | 0.4874 | 0.4922 |
| `cat1_w0.25` | 0.3381 | 0.3411 | **0.4890** | 0.4922 |
| `cat2_w0.5` | 0.3314 | 0.3332 | 0.4845 | 0.4827 |
| `late_d2_b0.5` | 0.3296 | 0.3379 | 0.4701 | 0.4732 |
| `late_d2_b0.25` | 0.3303 | 0.3346 | 0.4797 | 0.4832 |

Dev picks: DIOR `cat2_w0.25`, test change +0.0187 (per seed +0.010/+0.025/+0.021);
COCO `cat1_w0.25`, test change +0.0033 (per seed +0.007/−0.000/+0.004).

- **DIOR, size buckets (pick vs control):** small +0.003, medium +0.028, large +0.021.
  Small objects do not move, consistent with proposal coverage being the small-object
  limit.
- **DIOR, largest per-class gains:** expressway toll station +0.105, chimney +0.087,
  stadium +0.066, baseball field +0.029, ground track field +0.026.
- **DIOR, losses:** airport −0.024. Windmill, tennis court and harbor are around −0.005.
- **COCO:** the +0.003 is mostly small objects (+0.011). Every FLAME variant is still
  below zero-shot (0.503).
- Late fusion of a second SVM is weaker than concatenation on DIOR and hurts on COCO.
  The weight is the lever, not the pooling: 2x2 and mean-pool tie.

### DINO resolution (DIOR, `cat2_w0.25`)

| Long side | dev | test | DINO ms/img (5070 Ti) |
|---|---:|---:|---:|
| 812 | +0.0127 | +0.0218 | 55 |
| 1120 | +0.0152 | +0.0187 | ~107 |
| 1610 | +0.0095 | +0.0111 | — |

812 and 1120 are within noise of each other. 812 is half the cost, and 1610 is worse.

## Cost

Per-image extraction: OWL 16 ms, DINO 55–107 ms on DIOR (5070 Ti). On COCO (3060), OWL
41 ms and DINO 173 ms. The `d2` concat SVMs have ~0.85x the class SVM's support vectors
on DIOR, but each is 3584-d instead of 512-d.

## DINOv2 TensorRT backend

Pass `--dino-backend trt` to `tools/benchmark_flame_dino.py` to use the same TensorRT
backend for support and evaluation. The first run builds a batch-one engine in
`trt_engines/`. The engine covers rectangular patch grids up to the patch count
of the configured square long side. PyTorch handles patch embedding, positional
interpolation, and ROIAlign. TensorRT runs the transformer blocks using FP16
projections and fused attention with FP32 layer norms, LayerScale, and residuals.
On supported GPUs with TensorRT 11.3 or newer, fused attention accumulates in
FP32. [NVIDIA fused attention documentation](https://docs.nvidia.com/deeplearning/tensorrt/latest/inference-library/transformers-fused-attention.html#example-for-accuracy-improvement-using-fp32-accumulation-for-fp16-fused-attention)

```sh
.venv/bin/python tools/benchmark_flame_dino.py --preset dior --dino-backend trt --output logs/flame_dino/dior_trt.json
.venv/bin/python tools/bench_dinov2_trt.py --model dinov2_vitb14 --long-side 896 --images img.jpg
```

RTX 5070 Ti, TensorRT 11.3, batch size 1. Times are medians of 15 synchronized
runs from preprocessed GPU pixels through normalized patch tokens. Relative L2
error is measured against PyTorch FP32.

| Model and input | PyTorch FP32 | PyTorch AMP | TensorRT FP16 | AMP speedup | AMP patch error | TRT patch error | TRT pooled error |
|---|---:|---:|---:|---:|---:|---:|---:|
| ViT-B, 672×896, `img.jpg` | 55.87 ms | 11.37 ms | 9.68 ms | 1.17× | 0.75% | 0.59% | 0.25% |
| ViT-B, 896×672, COCO `296224` | 55.90 ms | 11.45 ms | 9.64 ms | 1.19× | 1.10% | 1.04% | 0.28% |
| ViT-L, 1120×1120, DIOR `1145` | 487.66 ms | 88.52 ms | 81.29 ms | 1.09× | 0.69% | 0.71% | 0.24% |
| ViT-L, 840×1120, `img.jpg` | 320.11 ms | 58.47 ms | 52.13 ms | 1.12× | 0.64% | 0.66% | 0.23% |

Mean TRT patch cosine versus FP32 was 0.99994–0.99998. The lowest single-patch
cosine was 0.9317 on the COCO image. The five sampled ROIs per image had mean
cosine of at least 0.99999.

On the RTX 3060, ViT-B on the same COCO image took 188.24 ms in PyTorch FP32,
42.68 ms in PyTorch AMP, and 29.38 ms in TensorRT with FP16 attention accumulation
(1.45× over AMP). TensorRT's relative L2 error versus FP32 was 2.76% for patches
and 1.13% after pooling. A DIOR smoke run on that GPU fitted the support SVMs,
scored the eval images, and wrote the results JSON. A full FLAME mAP comparison
remains open.

### Adaptive ROIAlign at 560 px

On the RTX 5070 Ti, the ViT-L TensorRT stage spent about 7.1 ms on resize,
normalization, and upload, 11.9 ms on the encoder, and 15.2 ms on ROIAlign.
Torchvision's adaptive grid used 6–9 samples per bin for a median proposal and
up to 400 for the largest proposals. [Torchvision ROIAlign](https://docs.pytorch.org/vision/main/generated/torchvision.ops.roi_align.html)

With `--dino-roi-backend triton`, the kernel reads contiguous channels directly
from the patch tokens and keeps the adaptive sample grid and FP32 accumulation.
Across eight views of two DIOR images, with 5,184 proposals per view, pooling went
from 15.16 to 1.65 ms and the full TensorRT DINO stage went from 34.79 to 21.08 ms.
Pooled relative L2 error against torchvision was at most 6.5e-8. The ROI backend
flag works with either DINO encoder backend and is recorded in the run JSON.

## Not done

- ~~DINOv2 with registers~~: done 2026-11-25 via `timm` (see "DINOv2 with registers" below; ties register-free).
- ~~Full DIOR test~~: done 2026-11-24 (see "Full DIOR test" below).
- ~~mAP through OWL in TensorRT~~: done 2026-11-24, lossless within noise (see "OWL in TensorRT" below).
- Fashionpedia mAP with DINO (only its latency is measured).

## DINOv2-L (`dinov2_vitl14`), same protocol and resolutions

Each run carries its own control. fp16 OWL outputs differ slightly between the 3060 and
the 5070 Ti (about 0.04% of support rows change), so compare changes relative to each
run's control, not absolute values across runs.

| Test change vs own control (3 seeds) | ViT-B | ViT-L |
|---|---:|---:|
| DIOR `cat2_w0.25` (dev pick for both) | +0.0187 (+0.010/+0.025/+0.021) | **+0.0238** (+0.017/+0.027/+0.028) → 0.3463 |
| DIOR AP small / medium / large | +0.003 / +0.028 / +0.021 | +0.003 / +0.032 / +0.027 |
| COCO `cat1_w0.25` (dev pick for both) | +0.0033 | **+0.0070** (+0.012/+0.002/+0.007) → 0.4959 |
| COCO zero-shot (this run) | 0.5028 | 0.5015 |
| DIOR DINO alone | −0.067 | −0.052 |

- Every DIOR DINO-L arm is positive on dev and test, weight 0.5 and late fusion included,
  so L is less sensitive to the weight than B.
- The airport loss shrinks from −0.024 to −0.008. Chimney is +0.107 and toll station +0.098.
- COCO FLAME with DINO-L is still below zero-shot (0.4959 vs 0.5015).
- DINO-L extraction: 65 ms/img at 896 px on the 5070 Ti. 1.2 s at 1120 px on the 3060
  is not a fair speed number.

## DINOv3-L (timm `vit_large_patch16_dinov3.{lvd1689m,sat493m}`)

Patch 16, so the resolution keeps v2's token grid: DIOR 1280 px (80x80 tokens, like v2
at 1120) and COCO 1024 px (64x64). The satellite checkpoint uses its own mean/std from
timm. All of these ran on the 5070 Ti, so their controls equal the v2-B DIOR and v2-L
COCO controls exactly.

| Test (3 seeds), dev pick | DIOR mAP (change) | COCO mAP (change) |
|---|---:|---:|
| FLAME control | 0.3213 | 0.4889 |
| v2-B | 0.3400 (+0.019) | +0.003 (3060 run) |
| v2-L | 0.3463 (+0.024)* | 0.4959 (+0.007) |
| **v3-L web** | **0.3518 (+0.031)**, seeds +0.017/+0.040/+0.034 | **0.4968 (+0.008)**, seeds +0.012/+0.004/+0.008 |
| v3-L sat, 1280 px | 0.3296 (+0.008) | not run |
| v3-L sat, 800 px | 0.3286 (+0.007) | — |

\* The v2-L DIOR run was on the 3060, against its own control of 0.3225.

- On DIOR, v3-L web is the best backbone: medium +0.028, large +0.039, small +0.006,
  DINO alone −0.049. The dev pick is again 2x2 concat at weight 0.25.
- On COCO, v3-L web ties v2-L. The dev pick is mean-pool concat at weight 0.25. It is
  still below zero-shot (0.4968 vs 0.5015).
- The satellite weights are much worse on DIOR (DINO alone −0.11), and native 800 px
  does not help. The cause is unknown; a guess is that sat493m's imagery is too
  different from DIOR's Google Earth scenes.
- Memory: from these runs on, the script fits and evaluates one seed at a time.
  Holding every seed's ViT-L COCO SVMs on the GPU needed ~13 GB, and two parallel COCO
  runs exhausted 30 GB of host RAM.

## OWLv2-large + DINOv3-L web

`--owl-model large`, same protocol, splits and DINO resolutions (1280 px on DIOR, 1024
px on COCO), 5070 Ti. Large runs without blur on COCO too, because blur barely helps large
([[owlv2-large-blur-zoom-scoring]]). Logs: `logs/flame_dino/{dior,coco}_owlL_v3l_lvd_*`.

| Test (3 seeds), dev pick | DIOR mAP (change) | COCO mAP (change) |
|---|---:|---:|
| zero-shot, large | 0.1028 | 0.4923 |
| FLAME control, large | 0.3625 | 0.4878 |
| + v3-L web | **0.3854 (+0.023)** `cat2_w0.25`, seeds +0.015/+0.030/+0.023 | **0.4930 (+0.005)** `cat2_w0.1`, seeds +0.006/+0.004/+0.006 |
| base OWL + v3-L web, for reference | 0.3518 (+0.031) | 0.4968 (+0.008) |

- DIOR: on top of large, DINO still adds +0.023, against +0.031 on top of base. Most of
  the DINO gain survives the switch to large, and the two stack: 0.321 (base) → 0.363
  (large) → 0.385 (large + DINO). Small +0.006, medium +0.018, large +0.020. Every concat
  and late arm is positive on test. DINO alone is −0.07.
- COCO: large FLAME is again below zero-shot (0.4878 vs 0.4923). DINO lifts it just above
  zero-shot (0.4930, +0.0007), which is a tie. On COCO, base + DINO is higher in absolute
  terms (0.4968), mostly because base with blur has the higher zero-shot (0.5015).
- The frozen TTA baseline (0.384: large, rotated support, d4 TTA) was measured on the
  full DIOR test set, not mini500, so it is not comparable to these numbers. Stacking DINO
  with rotation TTA is still untested.
- Cost (5070 Ti, uncompiled torch): DIOR eval ~1.7 img/s with large OWL and DINO-L.

## Alpha sweep and hard-negative mining (OWLv2-large + DINOv3-L web, DIOR)

`--alphas 2 4 6 8 12 16 --mine class cat1_w0.25 cat2_w0.1 cat2_w0.25 --mine-per-image 20`.
Mining: after the first fit, every support image is scored again, and negatives
(IoU < 0.3 with the class's boxes) inside the margin (`m > -1`) are added, at most
20 per image and class (highest margin first). Then the SVM is refitted. This added
~25–34k negatives per variant to the ~200k already sampled. Logs:
`logs/flame_dino/dior_owlL_v3l_hnm.*`.

| Test mAP (3 seeds), alpha → | 4 | 6 | 8 | 12 | 16 |
|---|---:|---:|---:|---:|---:|
| `class` | 0.3557 | 0.3610 | **0.3625** | 0.3589 | 0.3556 |
| `class+hnm` | 0.3554 | 0.3618 | 0.3640 | 0.3620 | 0.3609 |
| `cat2_w0.25` | 0.3737 | 0.3821 | **0.3854** | 0.3822 | 0.3791 |
| `cat2_w0.25+hnm` | 0.3705 | 0.3810 | 0.3842 | 0.3844 | 0.3832 |
| `cat1_w0.25` | 0.3750 | 0.3852 | 0.3842 | 0.3824 | 0.3779 |

- The overall dev pick is unchanged: `cat2_w0.25` at α 8, test 0.3854.
- Alpha: 6–12 is flat, and α 8 is already right for the concat margin on DIOR. DINO alone
  prefers α 4–6, but it is not competitive.
- Mining: within ±0.002 of the unmined SVM for every variant. It shifts the best α up
  to 12 (pushed-down negatives give smaller margins) and trades a little large-object AP
  for small/medium (`cat2_w0.25`: S/M/L 0.150/0.341/0.521 → 0.155/0.351/0.519).
  Net effect is nil on DIOR.
- COCO: the run was stopped for low host memory during seed 0. Mining makes the COCO
  bank 1.16M rows (+0.2M), and the process RSS reached ~23 GiB of 30. No COCO result.

## Rotated support and rotation TTA (OWLv2-large + DINOv3-L web, DIOR mini sets)

`--rot-support --tta rot --alphas 6 8 12`. Support images also go in rotated by
90/180/270 degrees, with the boxes rotated too. Eval images are scored in the 4
rotations, and the views are fused by WBF `model_avg` (IoU 0.55, top 100) per (image,
class), the same as `dior_flame_tta.py`. Without these options the numbers match the
earlier runs exactly. Logs: `logs/flame_dino/dior_owlL_v3l_tta.*`.

| Test mAP (3 seeds), α picked on dev | control `class` | + DINO `cat2_w0.25` | DINO gain (per seed) |
|---|---:|---:|---|
| identity eval, plain support | 0.3625 | 0.3854 | +0.023 (+0.015/+0.030/+0.023) |
| identity eval, rotated support | 0.3750 | 0.3950 | +0.020 (+0.019/+0.028/+0.013) |
| rot TTA, plain support | 0.3892 | 0.4084 | +0.019 (+0.022/+0.024/+0.012) |
| **rot TTA, rotated support** | 0.4041 | **0.4215** | **+0.017** (+0.019/+0.023/+0.011) |

Zero-shot: 0.1028 identity, 0.1238 with rot TTA.

- **The gains stack.** Every lever adds on every seed: rotated support, rotation TTA and DINO.
  Full stack 0.3625 → 0.4215 (+0.059). DINO keeps ~75% of its gain (+0.023 → +0.017) on
  top of both rotation levers. The overall dev pick is `cat2_w0.25+rotsup` at α 8 with
  rot TTA.
- Small objects: the full stack lifts AP small 0.144 → 0.174. Most of that comes from
  rotated support (control 0.144 → 0.170), not DINO.
- α stays flat over 6–12 in every cell. `cat1` (mean-pool) and `cat2` (2x2) tie within
  0.003.
- Cost: 4 views at ~1.9 views/s on the 5070 Ti (OWL-large ~0.07 s plus DINOv3-L at 1280 px
  ~0.23 s per view, torch, uncompiled). DINO is ~75% of the eval time.
- This is on test mini500 with `support_5.json`, not the full-test numbers of
  [[dior-frozen-tta-large-flame]] (0.384 with d4). Full test is not run yet.

## DINO resolution vs speed (OWLv2-large, rotated support + rot TTA, DIOR mini sets)

`--svms class cat2_w0.25 --rot-support --rot-only --shared-eval --tta rot --alphas 8`.
`--shared-eval` fits all seeds first and scores them in one eval pass, so each image view
is extracted once instead of once per seed. Logs: `logs/flame_dino/res_{v2l,v3l}_<px>.*`.
The control (`class+rotsup`, α 8) is 0.3750 identity and 0.4030 with rot TTA in every run.

| DINO | Long side (tokens) | DINO ms/view | Rot-TTA test (gain) | Dev gain | Test gain per seed | Identity test gain |
|---|---|---:|---:|---:|---|---:|
| v2-L | 392 (28²) | 23 | 0.4142 (+0.011) | +0.014 | +0.009/+0.018/+0.006 | +0.010 |
| v2-L | 560 (40²) | 43 | 0.4179 (+0.015) | +0.016 | +0.013/+0.022/+0.009 | +0.013 |
| v2-L | 784 (56²) | 87 | 0.4176 (+0.015) | +0.018 | +0.013/+0.020/+0.010 | +0.014 |
| v2-L | 1120 (80²) | 208 | 0.4177 (+0.015) | +0.019 | +0.012/+0.021/+0.010 | +0.013 |
| v3-L web | 448 (28²) | 27 | 0.4180 (+0.015) | +0.022 | +0.018/+0.021/+0.006 | +0.017 |
| v3-L web | 640 (40²) | 47 | 0.4198 (+0.017) | +0.024 | +0.019/+0.023/+0.008 | +0.018 |
| v3-L web | 896 (56²) | 97 | 0.4205 (+0.018) | +0.024 | +0.018/+0.024/+0.010 | +0.019 |
| v3-L web | 1280 (80²) | 229 | 0.4215 (+0.019) | +0.023 | +0.020/+0.025/+0.010 | +0.020 |

OWL-large is 71 ms/view in the same runs (torch, uncompiled, 5070 Ti, B=1). DINO time
includes resize, the forward pass and `roi_align`.

- **Resolution is nearly free to cut.** v3-L at 640 px keeps 90% of the 1280 px gain for
  1/5 of the DINO time (47 vs 229 ms). At 448 px, 27 ms, it keeps 80%. v2-L is flat from
  560 to 1120 px (+0.015). At a 28² token grid v2-L falls to +0.011, while v3-L holds
  +0.015.
- **v2-L vs v3-L:** at equal token grids, v3-L leads by about +0.002–0.004 on test and
  about +0.006 on dev. The best v2-L setting, 560 px, is +0.015 with rot TTA (0.4179),
  the same as v3-L at 448 px. On dev, v2-L at 560 px is +0.016 against +0.022 for v3-L
  at 448 px.
- **Where the gain is:** medium and large objects. At 560/640 px, medium +0.026–0.030 and
  large +0.015–0.019. Small is flat: −0.004 to +0.002.
- **Cost:** v2-L at 560 px or v3-L at 448–640 px adds 27–47 ms to OWL-large's 71 ms per
  view (+40–65%), against +290% at 1280 px. Neither model is compiled or in TensorRT yet.
  The padding-free OWL engine returns no class embeddings, so FLAME's OWL side also
  stays on torch for now.
- **License:** DINOv2 is Apache-2.0. DINOv3 has Meta's DINOv3 license.

## End-to-end latency (OWLv2-large + DINOv2-L 560 px, DIOR)

2026-11-22. RTX 5070 Ti, batch 1, warm. Each time is a p50 from in-memory JPEG bytes to
CPU detections: NMS, top 100, and WBF across the four rotations for `rot`. Support seed 0,
`cat2_w0.25`, α 8, test mini500 images. Logs: `logs/flame_dino/{latency,svm_scoring,
preprocessing,regular_trt_owl,batch_four_trt,overlap_trt}_dior_5070ti*.json` and
`fashionpedia_5070ti_dinov2l_560.json`. The harness scripts lived in `/tmp` and are gone.
Only the JSONs and the library code they drove remain.

Each row adds one change to the row above it. OWL is compiled torch with `pad_drop` and
fp16 accumulation unless the row says otherwise.

| Step | 1 view | 4 rotations + WBF |
|---|---:|---:|
| DINOv2-L in TensorRT, Triton ROIAlign (starting point) | 130 ms | 512 ms |
| + folded RBF scoring (`RBFScorer` in `flame_svm.py`) | 107 | 423 |
| + DINO resize/normalize on the GPU (`pillow_resize_triton.py`) | 99 | 392 |
| + OWL vision tower and heads in regular (square) TensorRT | **89** | **355** |
| + OWL/DINO on two streams, or the 4 views batched | 88 | 349 |

For reference, from the same harness: v3-L 640 px torch 137 / 543 ms, v3-L 1280 px torch
248 / 982 ms, OWL-base + v2-B 812 px 64 ms (one view).

- **SVM scoring was the largest single cost.** The bank's per-class standardization
  and norms took 93 ms of the 4-view probe profile, against 55 ms for the dot products.
  `RBFScorer` folds each head's mean and std into its support vectors around one shared
  reference mean. One query norm per class and one `addmm` per class remain. Heads
  whose offset is large in kernel units are scored directly instead, to avoid
  cancellation. The scorer alone went from 38.2 to 15.4 ms per view (13.8 packed).
  Final detections match the unfolded scorer: 3200/3200 on one view and 3196/3200 on
  four views, at same-class IoU ≥ 0.99. `Flame.margins` uses it automatically and
  caches it per fitted bank.
- **GPU preprocessing for DINO:** 7.5 → 0.5 ms per view, bit-identical to Pillow's
  bicubic on 36M compared values (45 images).
- **Regular TensorRT OWL** (`owlv2_vis_large_sm120.engine` plus heads engine, full
  1008² grid) saves ~10 ms per view over compiled torch (53 vs 63 ms). It does return
  class embeddings, unlike the padding-free engine. Its class embeddings differ from
  torch, though: mean cosine 0.9995, but min 0.79, with logit MAE 0.21. Its mAP has
  not been measured, so this row is speed only.
- **Neither concurrency nor batching pays.** Running DINO first on a second stream
  overlaps 43 of its 45 ms with OWL but saves only ~3 ms per view, because both are
  GEMM-bound. Batching the four rotations is within 1%. Batch-4 DINO tokens differ
  from batch-1 by 0.7% relative L2.
- **Where the time goes now** (one view, ~89 ms): OWL ~53, DINO encoder ~12.5, the
  scorer ~14, ROIAlign 2.5, and decode/NMS/copies for the rest. OWL-large is now
  ~60% of the time.

**Fashionpedia (46 queries, 1008 px, 40 images):** with OWL in TensorRT, padding-free
large with the bundled 60% token-keep scorer and an engine that exposes class
embeddings, one view takes 58 ms and four rotations ~230 ms (OWL 25, DINO 9, ROIAlign
1, concat + SVM 19). That class-embedding engine was built under `/tmp` and is not in
the repo: `OwlV2TRT`'s padding-free engines still return no class embeddings. Latency
only, no mAP.

### mAP check of the fast DINO path

`logs/flame_dino/run_fastpath_check.sh`: the `res_v2l_560` command plus
`--dino-backend trt --dino-roi-backend triton`. Since the resolution sweep, GPU resize
and folded scoring are always on, so this run checks all four DINO-side changes
together. OWL stays on torch. Reference: `res_v2l_560`, rot-TTA test 0.4179
(control 0.4030).

| Test mini500, 3 seeds | `res_v2l_560` (torch DINO, Pillow, unfolded) | fast path |
|---|---:|---:|
| control `class+rotsup`, rot TTA | 0.4030 | 0.4030 |
| `cat2_w0.25+rotsup`, identity | 0.3882 | 0.3881 |
| `cat2_w0.25+rotsup`, rot TTA | 0.4179 | **0.4180** |
| dev, `cat2_w0.25+rotsup`, rot TTA | 0.4239 | 0.4239 |

Every per-seed value is within ±0.0002, so the fast DINO path is lossless. DINO time in
the eval loop dropped from 187 to 65 s for 4,400 views (42 → 15 ms/view including ROIAlign).
Total eval time went from 852 to 528 s. OWL in TensorRT is still unchecked.

## COCO at lower α (2026-11-23)

Every COCO run above was at α 8, where FLAME is below zero-shot. Rerun of DINOv2-L 896 px with
`--alphas 2 4 8` (same preset and split, TRT DINO + Triton ROI, late fusion dropped). Log:
`logs/flame_dino/coco_vitl14_896_alphas.{log,json}`.

| mini500 test, 3 seeds | α 2 | α 4 | α 8 |
|---|---:|---:|---:|
| zero-shot | 0.5015 | | |
| FLAME (class) | **0.5153** | 0.5073 | 0.4885 |
| + DINO `cat1_w0.5` (dev pick: best dev 0.5192) | **0.5221** | 0.5112 | 0.4901 |
| + DINO `cat1_w0.25` | 0.5213 | 0.5139 | 0.4959 |

- α 2 is best on dev and test. FLAME alone is then +0.014 over zero-shot. With DINO it is +0.021,
  and every seed beats zero-shot (0.522 / 0.524 / 0.520).
- DINO's own increment at the best α is +0.007 test (+0.011 dev), about what it was at α 8. What
  changed is FLAME, not DINO: at α 8 the SVM margin overrides good zero-shot logits.
- DINO-only SVMs (`d1`, `d2`) stay below zero-shot at every α.

## OWL in TensorRT (2026-11-24)

`fastpath_v2l_560` rerun with OWL-large through `OwlV2TRT` (square vision engine + heads engine, built on the
5070 Ti as `trt_engines/owlv2_{vis,heads}_large_sm120.engine`): `benchmark_flame_dino.py --owl-backend trt`.
The padding-free engine returns no class embeddings, so this path has no pad drop; DIOR images are 800×800, so
the tokens match the torch run. Log: `logs/flame_dino/fastpath_v2l_560_owltrt.{log,json}`.

| test mini500, 3 seeds | torch OWL | TRT OWL |
|---|---:|---:|
| control, rot TTA | 0.4030 | 0.4035 |
| `cat2_w0.25+rotsup`, identity | 0.3881 | 0.3888 |
| `cat2_w0.25+rotsup`, rot TTA | 0.4180 | 0.4174 |

Per-seed changes are within ±0.002 (dev rot rows −0.002 on every seed). Lossless within the TRT noise floor,
despite the 0.79 minimum class-embedding cosine. OWL time in the loop 313 → 228 s for 4,400 views.

## Sum of kernels in one SVM (2026-11-24)

Concat is one RBF over `[class | w·DINO]`, i.e. the product of a class kernel and a DINO kernel. Tested the
other single-SVM combination: `(1−β)·k_class + β·k_DINO`, each block standardized per channel
(`fit_rbf(kernel_blocks=...)`, `benchmark_flame_dino.py --sum-betas/--sum-betas-d1/--sumc-weights`).
`sum*_b` gives each kernel its own default bandwidth; `sumc2_w` keeps `cat2_w`'s per-block bandwidths, so it
differs from concat only in sum vs product. OWL-base, identity, DINOv2-L 560 TRT, 3 seeds, α 8 (α 4 is worse
for every arm, −0.01 to −0.02). Log: `logs/flame_dino/sum_kernel/base_v2l_560.{log,json}`.

| test mini500 (change vs control 0.3213) | dev | test | per seed |
|---|---:|---:|---|
| `cat1_w0.25` (concat, dev best) | 0.3454 | +0.0251 | +0.014/+0.032/+0.029 |
| `cat2_w0.25` (concat) | 0.3426 | **+0.0268** | +0.018/+0.032/+0.030 |
| `sum2_b0.25` (sum, own bandwidths; best sum on dev) | 0.3431 | **+0.0268** | +0.014/+0.033/+0.034 |
| `sum2_b0.1` | 0.3429 | +0.0258 | +0.018/+0.029/+0.030 |
| `sum1_b0.25` | 0.3411 | +0.0229 | |
| `sum2_b0.5` / `sum1_b0.5` | | +0.017 / +0.015 | |
| `sumc2_w0.25` (sum at concat's bandwidths) | 0.3399 | +0.0191 | +0.008/+0.025/+0.025 |
| `sumc2_w0.1` / `sumc2_w0.5` | | +0.013 / +0.010 | |

- Sum with tuned weight ties concat exactly on test (0.3481 vs 0.3482, per seed −0.004/+0.001/+0.004) and is
  −0.002 on dev. At matched bandwidths the product beats the sum by ~0.008, so concat is not leaving a sum-kernel
  gain on the table.
- With late fusion (−0.003 to −0.010 vs concat) that makes three fusion forms within ~0.01, the best two tied.
  The kernel combination is not where the DINO headroom is; not rerun on the large + rot stack.

## Full DIOR test, frozen stack (2026-11-24)

The full test split (3,463 images), OWL-large in TensorRT, rotated support, rot TTA, DINOv2-L 560 (TRT + Triton
ROIAlign) `cat2_w0.25`, α 8, 3 seeds, own paired control. Script `logs/flame_dino/run_full_test_stack.sh`, log/JSON
`logs/flame_dino/full_test_stack_v2l_560.{log,json}` (new `--evals` override). ~52 min on the 5070 Ti.

| full test | mAP | AP50 | AP75 | S / M / L | seeds |
|---|---:|---:|---:|---|---|
| zero-shot, rot TTA | 0.1179 | | | | |
| FLAME control, identity | 0.3449 | 0.558 | 0.355 | 0.086 / 0.272 / 0.466 | 0.3454 0.3381 0.3513 |
| FLAME control, rot TTA | 0.3801 | 0.593 | 0.399 | 0.097 / 0.307 / 0.509 | 0.3781 0.3748 0.3875 |
| + DINO, identity | 0.3615 (+0.0166) | 0.585 | 0.372 | 0.087 / 0.292 / 0.483 | 0.3594 0.3597 0.3655 |
| **+ DINO, rot TTA** | **0.3950 (+0.0149)** | 0.615 | 0.416 | 0.102 / 0.330 / 0.523 | 0.3920 0.3938 0.3992 |

- The DINO gain on the full split (+0.0149; per seed +0.014/+0.019/+0.012) is identical to mini500 (+0.0149). It
  scales. Absolute levels are ~0.023 lower than mini500 (control 0.380 vs 0.403); mini500 is the easier subset.
- 0.395 is the new frozen full-test best. It beats the old 0.384 (large, rot support, d4 = 8 views, `dior_flame_tta.py`)
  with half the views. The 4-view control (0.380) sits just under that 8-view number, as expected.
- Per class (rot TTA): toll station +0.088, dam/overpass/ground track field +0.03; wind mill −0.016, airport −0.008.
  Small objects +0.005.

## In the `Flame` API (2026-11-24)

DINO region features and dihedral TTA moved from the benchmark scripts into the library:
`Flame(model, queries, dino=DinoRegions(...), dino_weight=0.25, dino_pool="2x2")`,
`add_example(..., views="rot")` and `detect(..., tta="rot")` (`OWLv2torch/torch_version/flame_dino.py`,
`flame_tta.py`). `Flame` now reads features from `forward_object_detection_from_embeddings`, so pad drop,
`long_side`, token pruning and `OwlV2TRT` all serve it; the padding-free and pruned TRT engines gained
`class_embeds` and `image_feats` outputs (older engines are rebuilt on load when building is allowed).

Parity (`tools/flame_api_parity.py`, DIOR test mini500, OWL-large, seed 0, rot support + rot TTA, no box head;
logs `logs/flame_api/`):

| | benchmark | `Flame` API, torch OWL | `Flame` API, TRT OWL (benchmark TRT) |
|---|---:|---:|---:|
| control | 0.3999 | 0.4000 | 0.4004 (0.4005) |
| + DINOv2-L 560 | 0.4131 | 0.4134 | 0.4134 (0.4133) |

~0.4–0.5 s per image for 4 views with DINO (eval loop, 5070 Ti).

## DINOv2 from timm; registers (2026-11-25)

`DinoRegions` now loads the `dinov2_vit[sblg]14[_reg]` names from timm (`vit_*_patch14_[reg4_]dinov2.lvd142m`,
Hugging Face) instead of the local `facebookresearch_dinov2` hub repo, in both the torch and TensorRT paths
(`load_dinov2` in `flame_dino.py`). The register-free models get the hub's position-embedding resize (0.1 offset,
no antialias) patched in. Patch tokens and pooled features are bit-identical to the hub path for ViT-L
(torch and TRT), ViT-B and ViT-S reg4, the weights match the hub checkpoints exactly, and an engine built from the
timm modules gives the same output as the hub-built one, so the existing `trt_engines/dinov2_*` stay valid.

Registers: `fastpath_v2l_560_owltrt` with `--dino-model dinov2_vitl14_reg` (`run_v2l_reg_560.sh`, log
`fastpath_v2l_reg_560_owltrt.{log,json}`). Controls are identical, so the comparison is paired.

| `cat2_w0.25`, 3 seeds | v2-L | v2-L reg4 | Δ | Δ per seed |
|---|---:|---:|---:|---|
| dev300, identity | 0.3969 | 0.3959 | −0.0010 | −0.0004/−0.0016/−0.0012 |
| dev300, rot TTA | 0.4217 | 0.4219 | +0.0002 | −0.0041/−0.0010/+0.0057 |
| test500, identity | 0.3888 | 0.3887 | −0.0001 | +0.0011/+0.0004/−0.0017 |
| test500, rot TTA | 0.4174 | 0.4170 | −0.0004 | +0.0019/−0.0014/−0.0015 |

A tie within the TRT noise floor, at the same DINO cost (65.3 s for 4,400 views). Registers buy nothing for
2x2 box pooling; keep `dinov2_vitl14`.
