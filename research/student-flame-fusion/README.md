# Student–FLAME fusion & few-shot localization

Proposed research directions combining three threads already active in this repo:

1. **Vision-tower distillation** (`OWLv2torch/torch_version/distill.py`, `tools/distill/train_distill.py`): label-free distillation of OWLv2's ViT tower into a DINOv3-pretrained `ConvNeXt` student (`OwlV2Student`).
2. **DINO features in FLAME** (`docs/flame-dino-features-findings.md`): concatenating DINOv3 ROI features into FLAME's RBF-SVM adds **+0.031 mAP** on DIOR (+0.023 on top of OWLv2-Large), ~10× more than OWL's own pre-projection visual features, but currently requires running two ViTs + ROIAlign.
3. **Localization oracle ceiling** (`docs/mavrec-flame-oracle-findings.md`): across COCO (+0.192), DIOR (+0.215), and MAVREC (+0.284, with 60% missed at IoU 0.75), box tightness is a much larger remaining gap than class rescoring (+0.011 to +0.040).

## Documents

- [dual-readout-student.md](dual-readout-student.md) — Single-backbone OWLv2 + DINOv3 fusion via `StudentTower` (frozen trunk vs. DINO-anchored distillation, teacher-upgrade distillation, and the feature-collapse caveat).
- [roi-box-refiner.md](roi-box-refiner.md) — Few-shot ROI box refinement ideas **plus 2026-11-24 MAVREC negative results** showing that unconstrained ridge heads on *frozen* ROI features fail to beat OWL's single-token `BoxRefiner`, along with implementation caveats and why *learned* ROI edge features are needed instead.
- [flame-in-the-loop.md](flame-in-the-loop.md) — Differentiable closed-form solvers inside training: Cholesky-ridge-in-the-loop for a learned ROI box-refiner projector (Track A, directly motivated by the frozen-ROI negative result) and episodic RBF Kernel Ridge for a compact OWL+DINO classification fusion head (Track B).

## Recommended order (cheapest go/no-go checks first)

1. **Baseline raw DINOv3-ConvNeXt in FLAME (no training):** Measure the DIOR FLAME lift from unmodified `convnext_tiny.dinov3_lvd1689m` (and `convnext_small` if available) against the `dinov3_vitl` (+0.031) reference to establish the ConvNeXt ceiling.
2. **Feature-drift check on existing distilled checkpoints:** Tap intermediate `norm16(feats[0])` / `norm32(feats[1])` from existing `OwlV2Student` checkpoints across training steps and score them in FLAME. This directly tests whether pure OWL distillation preserves or washes out DINO's complementary signal.
3. **Shared-trunk dual-readout student:** Compare frozen-trunk + richer neck vs. DINO-anchored full-backbone distillation on both zero-shot COCO/DIOR mAP and single-pass FLAME mAP.
4. **Before any learned box refiner, run the SAM + style-correction go/no-go** in [roi-box-refiner.md](roi-box-refiner.md#what-the-existing-sam-evidence-says-about-learned-roi-refiners-no-new-runs). It runs on the existing MAVREC SAM dumps and needs no GPU. SAM 3, a strong visible-edge localizer, recovered only ~4% of DIOR's box-oracle gap and hurt MAVREC, so edge precision is not most of the gap. Caveats 1–2 of the frozen-ROI run are verified there; stage 2 was capped by the ridge grid and would go to no change, not a loss.
5. **Learned ROI box refiner (pretrained or Track A Cholesky-ridge-in-the-loop):** Frozen-feature ROI ridge heads failed on MAVREC dev (see [roi-box-refiner.md](roi-box-refiner.md)), confirming that generic frozen features do not linearly encode signed edge offsets in 5-shot. Pretrain a compact class-agnostic ROI box head (or Track A ridge-in-the-loop projector) on COCO/LVIS instead of tuning frozen-feature ROI ridge further.
6. **Episodic KRR-in-the-loop for OWL+DINO classification fusion (Track B):** Once the dual-readout student works, test episodic KRR-in-the-loop for a compact fusion head on high-vocabulary data (e.g., LVIS) with `zs_logit` dropout.

## Results of steps 1 and 4 (2026-11-24)

**Step 1: raw DINOv3 ConvNeXt-T as FLAME's DINO source (DIOR, base, 3 seeds, 5070 Ti).**
`tools/benchmark_flame_dino.py --dino-model timm:convnext_tiny.dinov3_lvd1689m --dino-long-side 1280
--convnext-stages ...` (stage maps layer-normed, the stride-32 one with the checkpoint's head norm, 2×2
ROIAlign per stage, concatenated). Same support rows and control as the ViT runs (control test 0.3213).
Logs: `logs/flame_dino/convnext/`.

| DINO source | dev pick | test change (per seed) |
|---|---|---:|
| ConvNeXt-T stride 16+32 | `cat2_w0.25` | +0.0096 (+0.008/+0.012/+0.009) |
| ConvNeXt-T stride 16 | `cat1_w0.25` | +0.0096 (+0.009/+0.011/+0.009) |
| ConvNeXt-T stride 32 | `cat2_w0.1` | +0.0075 (+0.007/+0.007/+0.009) |
| **ConvNeXt-B stride 16+32** | `cat1_w0.25` | **+0.0215** (+0.010/+0.033/+0.021) |
| ConvNeXt-B stride 16 | `cat2_w0.25` | +0.0126 (+0.008/+0.019/+0.011) |
| ConvNeXt-S stride 16+32 | `cat1_w0.25` | +0.0148 (+0.005/+0.022/+0.017) |
| ConvNeXt-S stride 16 | `cat2_w0.25` | +0.0067 (−0.000/+0.011/+0.009) |
| for reference: v3-L web / v2-L / v2-B / v3-L sat | `cat2_w0.25` | +0.031 / +0.024 / +0.019 / +0.008 |

ConvNeXt-T is positive on every seed, but only a third of ViT-L's gain and about the level of the
satellite ViT-L, so a T trunk caps single-pass dual-readout fusion at about +0.01 on DIOR (stride 16
carries it; stride 32 adds nothing). ConvNeXt-B doubles that to +0.022 (between v2-B and v2-L), and for B
the stride-32 map matters (+0.009 over stride 16 alone). Medium and large objects carry the gain (B: S/M/L
+0.004/+0.027/+0.034), as with the ViTs. The catch is cost: by the TRT latency screen (ConvNeXt-T 2.6 ms
at 960²), a B-sized trunk would land near OWLv2-base itself (9.1 ms), so a B student is no longer a
speed win; its case would be one pass for both readouts. Unmeasured but worth timing: ConvNeXt-B as the
DINO source of the two-model path, against v2-L at 560 px (+0.015, 43 ms). ConvNeXt-S is the untested
middle.

**Step 4: SAM + style-correction go/no-go (MAVREC).** `tools/mavrec_sam_box_correction.py`, results in
`logs/mavrec_flame/sam_correction/`, see [roi-box-refiner.md](roi-box-refiner.md#sam--style-correction-result-2026-11-24).
An oracle-fitted correction of SAM boxes beats the same correction of FLAME's own boxes by only
**+0.010–0.011** (every seed, both fold schemes), against a +0.168 box-oracle gap. **No-go for a
learned ROI box refiner on MAVREC.**

**Step 4 on DIOR (same day).** `tools/dior_sam_box_correction.py`, fitted on validation and applied to test
(honest, seed 0): corrected SAM +0.008 vs corrected FLAME boxes +0.003 and the free 50/50 SAM blend +0.007.
**No-go on DIOR too**; the box track is closed on both aerial sets. See
[roi-box-refiner.md](roi-box-refiner.md#dior-sam--style-correction-result-2026-11-24).

### DINO-source cost vs gain (2026-11-24)

`tools/bench_flame_dino_sources.py`: TensorRT fp16 at batch one on the 5070 Ti, one DIOR image, 3,600
boxes. ConvNeXt engines are static-shape ONNX builds of the exact stage maps and norms used above (map
cosine vs fp32 torch ≥ 0.99998). Both families pool with the Triton 2×2 ROIAlign; it matches torchvision
to 2e-5 and is 4–6× faster (torchvision 5–8 ms). Accuracy rows are all base OWL, identity, 3 seeds,
control 0.3213 (v2-L 1120 ran on the 3060 against its own 0.3225). Log:
`logs/flame_dino/convnext/latency_5070ti.json`.

| DINO source | DIOR test gain | preprocess + encoder + ROI (ms) |
|---|---:|---:|
| ConvNeXt-T 1280, s16+32 | +0.0096 | 0.55 + 4.68 + 0.99 = **6.2** |
| **ConvNeXt-B 800, s16+32** | **+0.0190** (+0.007/+0.028/+0.022) | 0.51 + 5.12 + 0.77 = **6.4** |
| ConvNeXt-S 1280, s16+32 | +0.0148 | 9.6 |
| ConvNeXt-B 1280, s16 / s16+32 | +0.0126 / +0.0215 | 11.5 / 12.8 |
| **DINOv2-L 560, TRT** | **+0.0251** (+0.014/+0.032/+0.029) | 0.55 + 12.54 + 0.47 = **13.6** |
| DINOv2-L 1120, TRT | +0.0238 | 83.4 |
| DINOv3-L web 1280 | +0.031 | no TRT path (ViT-L at 6,400 tokens, like v2-L 1120) |

- **DINOv2-L at 560 px is the best source per millisecond above ~10 ms.** It beats ConvNeXt-B at 1280
  (+0.025 vs +0.022, 13.6 vs 12.8 ms) and ties v2-L at 1120 for 1/6 of the time. Its earlier "+0.015"
  came from a different protocol (OWL-large, rot support/TTA, control 0.375). Under this protocol it is
  +0.025.
- **ConvNeXt-B at 800 px is the cheap point:** 76% of v2-L 560's gain at 47% of its cost. ConvNeXt-S
  and ConvNeXt-B at 1280 are dominated.
- **For the student:** a T trunk carries only +0.01. The trunk worth fusing (B) costs 5–11 ms by itself,
  next to OWL-base's 9.1 ms TRT tower. So a single-pass dual-readout student saves at most one
  ConvNeXt-B-sized pass. It is not worth the distillation risk; **shelve dual-readout**. If FLAME + DINO
  latency matters, swap the second model instead: v2-L 560 → ConvNeXt-B 800 saves ~7 ms per view
  for −0.006.

### Leads 1 and 2 from the follow-up review (2026-11-24)

**ConvNeXt-B 800 on the full stack** (OWL-large, rotated support, rot TTA, mini sets, 3 seeds; same control
as `fastpath_v2l_560`, test 0.4030). `logs/flame_dino/convnext/large_rot_cnxB_s16+32_800.{log,json}`,
script `run_large_rot_cnxB.sh`.

| DINO source, rot TTA | dev pick | test change (per seed) | DINO ms/view (TRT) |
|---|---|---:|---:|
| ConvNeXt-B 800 s16+32 | `cat2_w0.25` (dev +0.0117) | +0.0085 (+0.011/+0.016/−0.002) | 6.4 |
| ConvNeXt-B 800, best test arm `cat2_w0.1` | | +0.0113 (+0.011/+0.018/+0.005) | 6.4 |
| DINOv2-L 560 (`fastpath_v2l_560`) | `cat2_w0.25` | **+0.0149** (+0.013/+0.022/+0.009) | 13.6 |

The cheap point does not hold on the stack: ConvNeXt-B keeps 57% of v2-L 560's gain (76% on base, single view)
and one seed is ~0. Saving ~7 ms per view (~29 ms of the 355 ms rot-TTA pipeline, ~8%) costs −0.006 mAP.
**Keep DINOv2-L 560 for the full stack**; ConvNeXt-B 800 stays the base / single-view budget option.

**OWL-large in TensorRT** (same run as `fastpath_v2l_560`, OWL through `OwlV2TRT` square tower + heads,
new `benchmark_flame_dino.py --owl-backend trt`; DIOR is 800×800, so no padding and the same tokens as torch).
`logs/flame_dino/fastpath_v2l_560_owltrt.{log,json}`. Test: control rot 0.4035 vs 0.4030 (+0.0004), + DINO rot
0.4174 vs 0.4180 (−0.0006; seeds +0.000/−0.002/−0.000), single view +0.0007. Dev rot rows are −0.002 on every
seed, at the TRT noise floor. **Lossless within noise**: the 0.79 minimum class-embedding cosine does not cost
mAP, so the 89/355 ms end-to-end path is now measured end to end. Non-square inputs still need the
padding-free engine to return `class_embeds`.

### Sum-of-kernels fusion (2026-11-24): negative

One SVM on `(1−β)·k_class + β·k_DINO` ties concat (base, identity, DINOv2-L 560: test +0.0268 vs +0.0268,
dev −0.002) and loses to it at matched bandwidths (−0.008). Details in `docs/flame-dino-features-findings.md`
("Sum of kernels in one SVM"). Concat stays; the fusion form (product / sum / late) moves mAP ≤0.01, which also
lowers the prior for Track B's learned fusion head unless it learns a projection rather than a kernel mix.
