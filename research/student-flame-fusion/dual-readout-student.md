# Dual-readout DINOv3-ConvNeXt student for OWLv2 + FLAME

## Motivation

`docs/flame-dino-features-findings.md` established that concatenating DINOv3 ROI features with OWLv2's `class_embeds` gives **+0.031 mAP** on DIOR over OWLv2-base FLAME (and +0.023 on top of OWLv2-large). However, running a second ViT alongside OWLv2 doubles encoder infrastructure and latency.

At the same time, `OWLv2torch/torch_version/distill.py` already distills OWLv2's vision tower (label-free) into `convnext_tiny.dinov3_lvd1689m` (`StudentTower`), keeping OWLv2's text tower and detection heads unchanged. Because `ConvNeXt` is purely convolutional:
- Inference scales **linearly** with pixel count rather than quadratically in patch tokens, handling rectangular / padding-free inputs and higher aerial tile resolutions natively.
- It computes **stride-4 and stride-8** feature maps on the way to stride-16/32 for free (useful for small-object localization; see [roi-box-refiner.md](roi-box-refiner.md)).
- Distillation is label-free, so the teacher can also be upgraded to **OWLv2-Large** (or multi-view TTA targets) without changing the student architecture.

## The feature-collapse caveat

Simply unfreezing the entire DINOv3-ConvNeXt backbone and distilling it hard to reconstruct OWLv2's `image_feats` is **unlikely to maximize FLAME's OWL+DINO gain**:

- OWL's own pre-projection visual features only added **+0.001 mAP** to FLAME on DIOR (`docs/flame-visual-features-findings.md`), whereas DINOv3 added **+0.031**.
- That gap exists because OWLv2's text-aligned training collapses non-linguistic intra-class texture/geometry distinctions that DINOv3 preserves.
- The closer unconstrained backbone distillation drives ConvNeXt's internal states to OWLv2's subspace, the more it risks overwriting the exact complementary signal FLAME benefits from.

## Three ways to fuse OWLv2 and DINOv3 in one pass

`StudentTower` already separates `self.backbone.forward_intermediates(...)` from the neck (`proj16`, `proj32`, `neck_blocks`, `dw`, `global_context`, `out_norm`).

### Option A — Frozen DINOv3 trunk + expressive distilled neck
- Freeze `self.backbone` completely (or add toggleable LoRA adapters that can be bypassed when reading DINO features).
- Put all OWL-distillation capacity into the neck (`neck_blocks`, `global_context`, multi-scale fusion).
- **Single-pass readout:**
  - Trunk (`feats` before neck): untouched, authentic DINOv3 spatial features (stride-8, stride-16, stride-32).
  - Neck + OWL heads: OWLv2-aligned `image_feats`, `class_embeds`, objectness, and boxes.
- **Open question:** How much zero-shot COCO/DIOR mAP is lost by keeping the ConvNeXt trunk frozen versus unfreezing it?

### Option B — Full-backbone distillation with a DINO preservation anchor
- Unfreeze the backbone for OWL distillation, but add an explicit **anchor loss** (cosine + L1) on the backbone's stride-16 / stride-32 outputs (or on a dedicated parallel branch / subset of channels) against the frozen initial DINOv3 ConvNeXt on the same input batch.
- Lets the shared trunk adapt to OWLv2's detection geometry while penalizing drift away from DINOv3's visual metric space.
- Alternatively, split the final stage into a frozen/anchored DINO branch and an OWL-distilled branch sharing stages 1–3.

### Option C — Measure drift on normal distillation first (cheap baseline)
Before changing `train_distill.py`:
1. **Raw ConvNeXt-DINOv3 ceiling:** Benchmark unmodified `convnext_tiny.dinov3_lvd1689m` (and `convnext_small` / `convnext_base` if cached) as the DINO feature source in `tools/benchmark_flame_dino.py` on DIOR mini500. This separates "ConvNeXt vs. ViT-L capacity" from "distillation drift".
2. **Checkpoint-step sweep:** Take existing distilled `OwlV2Student` checkpoints at multiple step counts (e.g., 2k / 5k / 10k / 20k), extract `norm16(feats[0])` and `norm32(feats[1])`, and run FLAME with `[student_class_embeds | w * roi(trunk_feats)]` on DIOR dev/test. This directly reveals whether pure OWL distillation retains or erodes the DINO lift.

## Fast-path unification note

Even before ConvNeXt is finalized, unifying `Flame` with the repo's fast path would pay off immediately:
- Return `class_embeds` (or fused top-K by objectness inside the graph, since top-1000 of 3600 was lossless on MAVREC) from the padding-free TensorRT engine so `Flame` no longer forces the square full-grid path.
- For `OwlV2Student`, exporting a single TRT engine that emits `(image_feats, trunk_s8, trunk_s16)` makes both zero-shot inference and FLAME + ROI box refinement run through one graph.
