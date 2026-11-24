# Differentiable FLAME-in-the-loop training

## Idea

Standard OWL distillation optimizes per-token feature reconstruction (`feat_cos`, `feat_l1`), and DINO pretraining optimizes self-supervised invariance. Neither directly optimizes the representation for **few-shot closed-form adaptation** (`zs_logit + alpha * kernel_margin` for classification, or ridge box regression for localization).

Borrowing the **R2D2 / MetaOptNet** episodic paradigm, we can put a **differentiable closed-form solver** inside the training loop and backpropagate the query-set detection loss straight through the solver into a lightweight feature-fusion / projection head.

---

## Track A (highest confidence): Differentiable Cholesky-ridge for the ROI box refiner

This is the cleanest, lowest-risk place to put a closed-form solver in the loop because boundary localization is largely **domain-universal** (much less prone to class-taxonomy overfitting than classification)—and it is directly motivated by the 2026-11-24 MAVREC negative result in [roi-box-refiner.md](roi-box-refiner.md), which showed that *frozen* pretrained ROI features do not linearly encode signed edge offsets in 5-shot (whereas OWL's box-trained `vis[i]` token does).

### Baseline comparison to run alongside Track A
Before or alongside Cholesky-ridge-in-the-loop, compare against a simpler two-part baseline: a **pretrained class-agnostic ROI box refiner** (small Cascade-style head trained directly on COCO/LVIS over `StudentTower`'s stride-8/16 maps) followed by FLAME's lightweight few-shot bias/scale calibration (`agn_s1` or a tiny 4-param domain offset) to adapt to annotation style (e.g., MAVREC's loose boxes).

### Training loop
1. Start from frozen multi-scale features (e.g., ConvNeXt stride-8 + stride-16) feeding a small learnable **ROI edge-feature projector** $f_\theta$ (e.g., 1×1 conv / lightweight 2-layer residual conv → compact $d$-dim map, say $d = 128$ or $256$, optionally edge-factorized).
2. For each training batch / episode:
   - Split a few images (or objects) into **support** and **query** sets.
   - Generate synthetically jittered boxes around support GT boxes, ROI-align $f_\theta$ features, and solve the **closed-form ridge box refiner** exactly as in `OWLv2torch/torch_version/flame_boxes.py` using `torch.linalg.cholesky` + `torch.cholesky_solve` (fully differentiable in PyTorch!).
   - Apply the fitted weights $W^*$ to jittered (or real OWL proposal) boxes on the **query** set.
   - Compute **GIoU + smooth-L1 box loss** on the refined query boxes and backpropagate through `cholesky_solve` into $\theta$ (and optionally the learnable ridge penalty $\lambda$ and strength).
   - For a 2-step cascade, unroll 2 differentiable ridge steps.
3. **Why it should transfer well (COCO → DIOR / MAVREC / Fashionpedia):**
   - You can even inject random **synthetic annotation-style shifts** per episode during meta-training (e.g., for an episode, consistently expand all support and query GT boxes by +8% or shift bottom edges by +5% to mimic shadow/margin conventions!).
   - That directly teaches $f_\theta$ to extract edge features that let a few-shot ridge solver adapt rapidly to *arbitrary* box-tightness conventions on unseen domains.

---

## Track B (higher risk, higher novelty): Episodic RBF Kernel Ridge for OWL+DINO classification fusion

Instead of manually concatenating `[class_embeds | w * dino_roi]` with a hand-tuned block weight `w`, train a small **fusion head** $g_\theta(\text{owl\_feats}, \text{dino\_feats}) \to \mathbb{R}^{d}$ ($d \in \{256, 512\}$) so that few-shot kernel classification on novel classes is maximally sharp.

### Solver choice: closed-form RBF Kernel Ridge instead of SMO
Do **not** backpropagate through iterative SMO (`flame_svm.py`). Inside each training episode, fit **RBF Kernel Ridge Regression (KRR)** on the support proposals:
- Given support features $X_s \in \mathbb{R}^{N_s \times d}$, labels $y_s \in \{-1, +1\}^{N_s}$ (with class-balanced sample weights), and RBF kernel $K_{ss}$:
  $$\alpha^* = (K_{ss} + \lambda W^{-1})^{-1} y_s$$
- One `torch.linalg.solve` (fully differentiable, <1 ms for a few hundred support rows per episode), optimizing essentially the same RKHS decision geometry that FLAME's RBF C-SVC uses at test time.
- Score query proposals with `zs_logit + alpha * (K_{qs} @ alpha*)`, apply focal/BCE/ranking loss against query GT boxes, and backpropagate into $g_\theta$.

### Critical traps and how to avoid them

1. **The in-domain `zs_logit` shortcut (biggest trap):**
   - On COCO, OWLv2 zero-shot is already 0.503 mAP and DINO adds only +0.005, whereas on DIOR zero-shot is 0.070 and DINO adds +0.031.
   - If episodic training runs on COCO with clean `zs_logit`, the optimizer will learn to **ignore the visual features and rely on `zs_logit`**, hurting out-of-domain transfer.
   - **Guards:**
     - Train episodes on **high-vocabulary / long-tail datasets** (e.g., **LVIS**'s 1,203 classes, or a multi-domain mix) rather than just COCO's 80 classes.
     - Apply **`zs_logit` dropout / corruption** during episodes (e.g., zero out `zs_logit` in 50% of episodes, or add bias/noise/swap class prompts) so $g_\theta$ is forced to learn generalizable visual separation even when zero-shot text alignment fails.
     - Always evaluate out-of-domain transfer on **held-out DIOR, MAVREC, and Fashionpedia** (never select purely on in-domain validation).

2. **Backbone overfitting:**
   - Do **not** backpropagate episodic classification loss freely into the full ConvNeXt backbone on a fixed training taxonomy—it will memorize training classes and hurt open-vocabulary generalization.
   - Restrict gradients to a **compact fusion head / residual adapter** on top of the frozen (or DINO+OWL-anchored) dual-readout trunk.

3. **Label-free alternative (speculative):**
   - To preserve `train_distill.py`'s zero-label property, one could build self-supervised episodes from unlabeled images using high-objectness OWL proposals + augmented views / DINO k-means pseudo-classes. Likely noisier than LVIS episodes, so test supervised LVIS + `zs_logit` dropout first to establish whether episodic KRR beats simple `[owl | w * dino]` concatenation at all.
