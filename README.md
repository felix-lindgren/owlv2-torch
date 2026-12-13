# OWLv2-Torch

A standalone PyTorch implementation of [OWLv2](https://arxiv.org/abs/2306.09683) (Open-World Localization v2) for open-vocabulary object detection, with optional TensorRT acceleration.

## Overview

This package provides a clean, dependency-light reimplementation of Google's OWLv2 model. It loads the original weights from HuggingFace Hub and runs inference without requiring the full `transformers` library at runtime.

Key features:

- **Pure PyTorch inference** with weights loaded directly from safetensors
- **TensorRT support** for accelerated inference
- **Visual prototype detection** -- train lightweight prototype embeddings on custom classes while keeping the backbone frozen
- **Base and Large model variants** (`owlv2-base-patch16-ensemble`, `owlv2-large-patch14-ensemble`)

## Installation

Requires Python 3.10+.

```bash
pip install .
```

Or for development:

```bash
pip install -e ".[dev]"
```

Install TensorRT support when you want to build and run the accelerated vision
tower:

```bash
pip install -e ".[trt]"
```

## Quick Start

### Text-conditioned detection

```python
from OWLv2torch import OwlV2, tokenize
from PIL import Image
import torch

model = OwlV2("base")  # or "large"
model.eval()

image = Image.open("photo.jpg")
pixel_values = model.preprocess_image(image)

queries = ["a cat", "a dog", "a person"]
token_ids = tokenize(queries, context_length=16, truncate=True)
attention_mask = token_ids == 0

with torch.no_grad():
    pred_logits, objectness, pred_boxes, class_embeds, _ = model.forward_object_detection(
        pixel_values, token_ids, attention_mask
    )

# Post-process boxes to image coordinates
target_sizes = torch.tensor([image.size[::-1]])  # (height, width)
boxes = model.postprocess_boxes(pred_boxes, target_sizes)

probs = torch.max(pred_logits, dim=-1)
scores = torch.sigmoid(probs.values)
labels = probs.indices
```

For a fixed query set used across many image batches, encode the text once and
reuse the projected embeddings:

```python
with torch.inference_mode():
    query_embeds, query_mask = model.encode_detection_queries(
        token_ids, attention_mask
    )

    for pixel_batch in image_batches:
        outputs = model.forward_object_detection_from_embeddings(
            pixel_batch, query_embeds, query_mask
        )
```

Two-dimensional token tensors are treated as queries shared by every image.
Use `[batch_size, num_queries, sequence_length]` token tensors when each image
has a different query set.

### Faster and more accurate zero-shot inference

The default preprocessing is HuggingFace's. `set_preprocessing` changes
`preprocess_image` and `postprocess_boxes` (training transforms are
untouched), so the code above runs as is:

```python
model.set_preprocessing(blur=0.5)                 # +0.011 COCO val mAP, same speed
model.set_preprocessing(blur=0.5, pad_drop=True)  # also drop the padding: 1.4x on COCO's aspect mix
model.set_preprocessing(blur=0.5, long_side=768)  # 1.6x faster again, -0.0065 COCO, nothing on DIOR
model.set_constant_logit_scale()                  # pretrained only: constant class scale (large +0.0075 COCO @ default p=0.5, +0.0085 Fashionpedia)

pixel_values = model.preprocess_image([image_a, image_b])  # cropped to the batch's largest grid
...
boxes = model.postprocess_boxes(pred_boxes, target_sizes)
scores, labels, token = model.select_detections(pred_logits, objectness, top_k=300, multi_label=True)
boxes = boxes.gather(1, token[..., None].expand(-1, -1, 4))
```

- `blur` softens the resized image (sigma in pixels); OWLv2-base does better
  on slightly soft input. It helps natural images with base and is neutral on
  aerial. With large it is +0.002 on COCO and hurts Fashionpedia, so leave it
  off there.
- `long_side` shrinks the image inside the original canvas and drops the
  padding, keeping the pretrained position embeddings (unlike
  `set_image_size`, which resamples them and breaks zero-shot accuracy).
- `multi_label=True` lets a token report several classes: +0.004 COCO and
  +0.03 Fashionpedia mAP, −0.002 on DIOR, so leave it off for aerial images.
- `set_constant_logit_scale()` (opt-in, pretrained weights only) replaces the
  released class head's per-patch `logit_scale` with its COCO-train mean
  (`26.49` base, `23.79` large). It helps zero-shot large (+0.0075 COCO against
  the default `multi_label` `p=0.5` scorer, or +0.0032 against stock with its
  own tuned objectness power; +0.0085 Fashionpedia, +0.0122 M3FD vis) and base
  on transfer sets (+0.0074 Fashionpedia; base COCO +0.001 is within noise),
  with transfer gains appearing even without objectness (`p=0`). Works on
  `OwlV2TRT` without rebuilding engines. Pass `enabled=False` to restore stock
  behavior. It refuses fine-tuned checkpoints, which co-adapt `logit_scale` with
  objectness and lose accuracy if replaced.

Cropped (non-square) inputs run on the torch tower or, with `OwlV2TRT`, on a
padding-free engine it builds itself. Batch images of similar aspect ratio
together. Measurements are in `docs/arch-speedup-findings.md`.

#### Token pruning

A small scorer after an early block picks the patch tokens worth finishing;
the rest are dropped and produce no detections. The same three calls work on
`OwlV2` and `OwlV2TRT`, with the original weights or a fine-tuned checkpoint:

```python
# Original weights: the bundled scorer, distilled from the model's own objectness
# (base: block 4, large: block 8; both keep 60% of the grid by default).
model = OwlV2TRT(output_dir="trt_engines").cuda().eval()        # or OwlV2("base")
model.set_preprocessing(blur=0.5, pad_drop=True)
model.load_token_scorer()

# Fine-tuned with train_text.py --prune-after: scorer, input size, point slots and
# merged LoRA all come from the checkpoint; TensorRT engines go next to it.
model = OwlV2TRT.from_checkpoint("text_checkpoints/<run>/final.pth").cuda()   # or OwlV2.from_checkpoint

model.set_token_pruning(keep=0.6)        # every image keeps 60% of the full grid
model.set_token_pruning(threshold=-7)    # each image keeps the tokens scoring above -7
model.set_token_pruning(enabled=False)   # all tokens again
print(model.token_pruning)
```

Zero-shot base on COCO mini500, RTX 5070 Ti, batch 1 (ms per image, tower and heads):

| setting | mAP | tokens | TensorRT | compiled torch |
|---|---|---|---|---|
| original, square | 0.4966 | 100% | 10.8 | 12.6 |
| `pad_drop` | 0.5057 | 73% | 6.8 | 8.6 |
| + `threshold=-7` | 0.5054 | 56% | 6.2 | 7.9 |
| + `threshold=-6.5` | 0.5037 | 49% | 5.7 | 7.4 |
| + `keep=0.6` | 0.5029 | 60% | 5.7 | 7.4 |

Large, same setup: `pad_drop` 0.5000 mAP at 32.0 ms (TensorRT) / 40.2 ms
(torch); `+ keep=0.6` 0.5007 at 26.7 / 33.5 ms; the square original runs at
53.3 / 61.3 ms. Thresholds were not swept for large.

- The bundled scorers (`OWLv2torch/weights/`, 0.3 and 0.5 MB) are for the
  pretrained weights only; `load_token_scorer()` refuses on a model loaded
  with `from_checkpoint`. A fine-tune needs its own scorer, trained with it
  (`train_text.py --prune-after`) or distilled with
  `tools/arch_speedup/distill_scorer.py`, and shipped with its checkpoint.
- TensorRT mAP is within 0.0007 of torch on every base row (within 0.0009 on
  large). Engines are built when configured (`set_preprocessing`,
  `load_token_scorer`, `set_token_pruning`): one per fixed `keep`, and one
  front/back pair (split at the prune block, token choice in torch) that serves
  every threshold.
- The threshold is on the scorer's logit, so its scale belongs to the scorer:
  around -6 to -7 for the zero-shot scorers, around -4 for one trained with the
  model. Check `model.token_pruning` and the kept share on your own images.
- With a threshold, the images of a batch keep different numbers of tokens.
  Torch packs them (a batch costs the sum, not the largest); outputs are padded
  to the widest image with the lowest score, and `detection_token_index` is -1
  there.
- Zero-shot pruning suits natural images. On aerial tiles (DIOR) a 60% keep
  cost 0.008 mAP; shrink with `long_side` there instead.

### TensorRT vision tower

```python
from OWLv2torch import OwlV2TRT

model = OwlV2TRT(output_dir=".")
```

When no paths are supplied, the TensorRT variant writes
`owlv2_vis_base.onnx` / `owlv2_vis_base.engine` (vision tower) and
`owlv2_heads_base.onnx` / `owlv2_heads_base.engine` (class, box and objectness
heads) in the current directory if the engines are missing. Use
`output_dir="artifacts"` to place the files in a different folder, or pass
`onnx_path` / `engine_path` / `heads_engine_path` for exact filenames.

The heads engine serves shared `[num_queries, text_dim]` queries (up to
`max_queries=256`) under `torch.no_grad()` / `inference_mode()`; other calls use
the torch heads. It bakes in the head weights, so after loading fine-tuned heads
call `model.build_trt_heads()` (a few seconds); until then detection falls back
to the torch heads with a warning. Pass `trt_heads=False` to skip it.

TensorRT 11 takes layer precision from the ONNX graph, so fp16 is chosen at
export time (`fp16=True`, the default). Engines and fp32 ONNX files made with
TensorRT 10 must be deleted and rebuilt.

### Detector speed presets for OWLv2 large

Set `engine_preset` when constructing `OwlV2TRT` or calling
`OwlV2TRT.from_checkpoint`. The default preserves existing engine behavior.
For large on an RTX 5070 Ti, start with `balanced`.

```python
from OWLv2torch import OwlV2TRT

model = OwlV2TRT(
    model_type="large", output_dir="trt_engines", engine_preset="balanced"
).cuda().eval()
model.load_token_scorer()  # optional, loads or builds the 60% keep plan
model.set_preprocessing(pad_drop=True)
```

The preset controls precision independently of pruning. Load the scorer first
to avoid building an unused unpruned plan. Skip it for unpruned inference.
Each preset and fixed keep has its own cache filename. Mixed presets use the
combined detector for both square and cropped images. Use shared query embeddings
with `forward_object_detection_from_embeddings` under `torch.inference_mode()`.

Measured on the RTX 5070 Ti with the pretrained large model, padding drop,
60% keep, batch 1 and 80 queries. Times include tower and heads at 756×1008.
Accuracy uses COCO mini500 with multi-label scoring.

| `engine_preset` | Attention | NVFP4 MLP blocks | ms/image | mAP |
|---|---|---|---:|---:|
| `default` | FP16 | none | 26.90 | 0.5081 |
| `fp8` | FP8 | none | 23.61 | 0.5051 |
| `balanced` | FP8 | 17–24 | 21.61 | 0.5019 |
| `fast` | FP8 | all, with Hadamard rotations | 18.56 | 0.4887 |
| `max` | FP8 | all | 16.85 | 0.4840 |

Mixed presets keep attention block 23 in FP16. They require SM120, the native
1008-pixel canvas, and Python plugins loaded by `OwlV2TRT` (tested with
TensorRT 11.3, Triton 3.9 and CUDA PyTorch). Use one GPU per process. Larger
batches fall back to PyTorch. Use `default` for base, threshold pruning, point
slots, or standalone vision and heads engines.

To build from an existing large FP16 padding-free detector ONNX, run

```sh
uv run python -m OWLv2torch.torch_version.build_engine \
    --onnx trt_engines/owlv2_padfree_large_sm120_b8_k60_r16.onnx \
    --engine-preset balanced
```

The CLI adds the preset suffix automatically unless you pass an exact
`--engine` path. `tools/arch_speedup/export_pruned.py` also accepts
`--engine-preset` for a fresh export.

### Few-shot refinement (FLAME)

`Flame` implements [FLAME](https://arxiv.org/abs/2510.17670): zero-shot OWLv2
scores every patch, and a small RBF-SVM per query, trained on a few labelled
proposals, corrects that score. The model itself is not trained: fitting 20
DIOR classes from 100 example images took 21 s on an RTX 3060, most of it the
forward passes.

```python
from OWLv2torch import Flame, OwlV2

model = OwlV2("base").eval().to("cuda")
flame = Flame(model, ["a satellite photo of a chimney", "a satellite photo of a dam"])

# Give it a few images with every instance boxed (labels index the queries)...
flame.add_example("a.jpg", boxes=[[x1, y1, x2, y2], [x1, y1, x2, y2]], labels=[0, 1])
flame.add_example("b.jpg", boxes=[])  # an image containing none of them

# ...or let it pick proposals to ask about and answer yes/no (the paper's active step).
candidates = flame.suggest(unlabelled_images, k=30)  # k per query
flame.add_labels(candidates, answers)                 # one bool per candidate

flame.fit()
boxes, scores, labels = flame.detect("test.jpg")      # threshold=0.01 by default
flame.save("flame.pt")                                # Flame.load("flame.pt", model)
```

FLAME reads its features from the model's detection forward, so it runs on
whatever path the model is set up for: `set_preprocessing(pad_drop=True)` or
`long_side`, token pruning, and `OwlV2TRT` (square inputs on the tower and heads
engines; cropped or pruned ones on the padding-free engine, which returns the
class embeddings FLAME needs; engines exported before that are rebuilt on
`set_preprocessing`/`prepare_trt_detector`). Spatial sampling options
(`uncovered_positive`, `exclude_own_negatives`) still need the full square grid.

Two levers from the DIOR experiments are built in: DINO region features in the
SVM and dihedral test-time augmentation (rotated support plus rotation TTA for
nadir imagery):

```python
from OWLv2torch.torch_version.flame_dino import DinoRegions

dino = DinoRegions("dinov2_vitl14", 560, "cuda", backend="trt", roi_backend="triton")
flame = Flame(model, queries, dino=dino)                 # dino_weight=0.25, dino_pool="2x2"
flame.add_example("a.jpg", boxes, labels, views="rot")   # also adds the 90/180/270 rotations
flame.fit()
boxes, scores, labels = flame.detect("test.jpg", tta="rot")  # 4 views, WBF-fused
```

On the full DIOR test (OWLv2-large, 5 support images per class, 3 draws) this
stack goes from 0.380 (rotated support + rotation TTA) to 0.395 with DINO. Views
are any `flame_tta.VIEW_SETS` name (`identity`, `hflip`, `rot`, `d4`) or a list of
view names; use `hflip` at most on upright photos. A saved FLAME file does not
hold the DINO extractor: pass the same `dino=` to `Flame.load`.

The default `alpha=8.0` suits domains where zero-shot OWLv2 is weak (such as
DIOR), but over-weights the SVM on natural-image domains. Pass `alpha="auto"` to
pick a single global `alpha` during `fit()` by 5-fold image-grouped out-of-fold
mAP over the boxed support images (zero validation labels needed), pair it with
`objectness_power=0.5`, and enable `multi_label=True` on natural/overlapping-part
datasets so a patch can emit more than one query before per-class NMS:

```python
flame = Flame(model, queries, alpha="auto", objectness_power=0.5, multi_label=True)
# After fit(), flame.alpha holds the chosen float and flame.alpha_tuning the OOF curve.
```

Across DIOR, VOC2012, Fashionpedia and COCO (5 support images/class, 3 draws),
`alpha="auto"` matched the dev-selected global `alpha` within 0.001 mAP
(improving over `alpha=8` by +0.010 on Fashionpedia and +0.026 on COCO while
matching DIOR), `multi_label=True` added another +0.022 on Fashionpedia and
+0.003 to +0.007 on COCO (+0.003 with multi-label `alpha="auto"` at `p=1.0`,
+0.007 with dev-selected global `alpha`), and `objectness_power=0.5` added a
further +0.002 to +0.005 on natural images (while staying neutral to +0.003 on
DIOR / DIOR+DINO). Leave
`multi_label=False` on aerial imagery, and keep the constructor default
`objectness_power=1.0` when using a fixed high `alpha=8.0`. Per-class `alpha`
was tested and rejected (see [alpha findings](docs/flame-alpha-findings.md)).

For experimental support-only proposal correction selection,
call `fit_quality` in place of `add_example` and `fit`. Supply one fully annotated
`(image_or_path, boxes_xyxy, query_indices)` triple per source image in image ID
order. The method replaces the training bank and refits on all support after CV.

```python
flame = Flame(model, queries, svm_backend="torch", dino=dino, box_refinement=False)
flame.fit_quality(support, folds=2, seed=0, rule="mean_effect", views="rot", tta="rot")
print(flame.quality_tuning["selected"], flame.quality_tuning["effects"])
boxes, scores, labels = flame.detect("test.jpg", tta="rot")
```

Use `views="identity", tta="hflip"` for upright images. Match detection TTA,
NMS and top-k settings to the held-out predictions. The default `"mean_effect"`
rule enables visual, foreground (`fgo`) and neighbor corrections independently
when their average contribution is positive. Use `rule="best"` for the highest
pooled support mAP among all eight combinations. Each fold fits separate heads
and shares one detector pass per held-out view across all combinations.
`quality_tuning` includes fold scores, pooled scores and effects in mAP units.
A fold lacking both target classes for a quality head uses zero correction for
that head. Save/load preserves the selection. Calling ordinary `fit()` clears it.

Boxed examples train a shared, regularized box-correction head by default when
`fit()` runs. It uses `ridge=0.01`, `min_iou=0.3` and `strength=0.5`, retains at
most four visual rows per matched object, and refreshes after more boxed
examples are added. Use `Flame(model, queries, box_refinement=False)` for
original boxes. Yes/no-only support keeps the original boxes, and older
checkpoints retain their saved behavior.

FLAME uses the full-kernel Torch C-SVC fitter by default, on the model's device.
Its GPU fitting controls are:

```python
flame = Flame(model, queries, svm_backend="torch", svm_tol=1e-3,
              svm_cache_size_mb=256, svm_working_set_size=512)
```

This solves the ordinary balanced C-SVC dual with an unregularized intercept,
using all labelled examples and the same standardization and `gamma="scale"`
as sklearn. Working sets and a bounded kernel-row cache avoid requiring the
entire N-by-N kernel matrix. CUDA uses a fused Triton SMO loop when Triton is
available, with a slower Torch fallback; CPU fitting is also supported.
`svm_max_iter` limits outer working-set solves (default 300). Each head's
`flame.svms[c]["fit"]` records the global KKT gap and convergence status;
an unfinished fit emits a warning. Use `svm_backend="sklearn"` for the CPU
reference. Saved files preserve their backend; legacy files without a backend
field retain their original sklearn behavior.
See [full-kernel GPU SVM notes](docs/flame-gpu-svm.md) for implementation details
and the DIOR comparison command.

The earlier approximate RBF backends remain available:

```python
flame = Flame(model, queries, svm_backend="nystrom", n_components=512)
# Alternatively: svm_backend="rff" for random Fourier features.
```

Both use the same standardization, RBF gamma and balanced class penalties as the
reference sklearn SVC. They optimize a hinge loss smoothed over a width of 0.01;
`svm_max_iter` controls the Torch Newton iteration budget (default 300).
Nyström includes rare positive examples among its landmarks and folds the
fitted weights into the existing RBF scorer. `svm_seed` controls reproducibility.
Saved FLAME files retain the backend configuration; older files use sklearn.

`tools/benchmark_flame_features.py` compares these backends with sklearn on
identical cached COCO proposals, reporting detection AP, fit time and margin differences. Its
default protocol samples support outside COCO mini500 and evaluates on mini500:

```bash
uv run --extra train python tools/benchmark_flame_features.py \
    --device cuda --components 256 1024 --seeds 0 \
    --output data/flame_features/results.json
```

Experimental [APE feature selection](https://arxiv.org/abs/2304.01195) can reduce
the SVM input dimensions while retaining the original zero-shot logits:

```python
flame = Flame(model, queries, ape_channels=384, ape_source="text",
              ape_similarity_weight=0.9)
```

It requires at least two queries and is disabled by default. `ape_source="text_support"`
also uses positive support features for the inter-class similarity criterion;
`ape_normalize=True` normalizes selected features before SVM standardization.
This uses APE's channel criterion with FLAME's SVM, rather than APE's cache
classifier. On a held-out 500-image DIOR subset (three support draws), it reduced
mean mAP from 32.05 to 31.78 while cutting SVM fit time from 11.5 to 6.7 seconds.
See the [DIOR experiment](docs/flame-ape-findings.md) for the comparison and
benchmark commands.

GDA and Tip-Adapter proposal refiners can also be attached after fitting FLAME:

```python
flame.fit()
flame.fit_refiner("gda", weight=1.0)
# Alternatively: flame.fit_refiner("tip", weight=8.0, tip_beta=5.0)
```

The head uses the stored examples and is included in `detect()` and saved
checkpoints. To use a refiner alone, call `fit_refiner(..., svm_weight=0)`
directly, without first fitting SVMs. GDA uses regularized foreground/background
covariance; Tip-Adapter uses up to 128 positive and 128 negative keys per query
by default (`tip_negative=False` selects a positive-only cache).
On the same DIOR subset, mean mAP was 32.05 for FLAME, 32.14 with GDA and 32.01
with Tip-Adapter. These small differences varied across support draws; both
heads remain optional. See [refiner results and commands](docs/flame-refiners-findings.md).

The SVM can also use features before the class projection, or combine them with
the original embeddings:

```python
flame = Flame(model, queries, feature_source="combined", visual_weight=0.1)
# feature_source="visual" uses only pre-projection visual features.
```

Choose the source before adding support examples. The default is `"class"`.
Combined mode balances the two standardized feature blocks; `visual_weight`
controls their distance contributions rather than their raw dimension counts.
`visual_normalize=False` retains raw visual features. Both representations are
already computed in the same encoder pass, and the original detection heads
are preserved. Settings and the chosen support features are saved together.
APE channel selection currently requires the `"class"` source.

On a fresh matched 500-image DIOR cache (three support draws), the 10% visual
blend improved mean mAP from 32.20 to 32.33, with SVM fit time rising from 11.7
to 25.1 seconds. Visual-only features reached 31.15. The class source remains
the default.

The [feature comparison](docs/flame-visual-features-findings.md) records results
and commands. [Follow-up notes](docs/flame-next-steps.md) track the experiments
on mining negatives after fitting, balancing instances, and correcting boxes.

Support sampling and one extra hard-negative pass can be compared without
encoding images again:

```python
cached = [tuple(t.cpu() for t in p) for p in flame.proposals(support_images)]
support = list(zip(cached, support_boxes, support_labels))
flame.fit_support(support, mining_rounds=1)
# Optional: max_positives_per_object=8, mining_nms=0.7
```

Mining replaces the hard negatives and keeps the initial random anchors, so
the sample budget stays fixed. The caller retains the full proposal cache;
checkpoints save the selected bank and sampling settings. Positive capping is
also available directly through `add_example(..., max_positives_per_object=8)`.
On the same 500-image DIOR subset, Torch-fit baseline/capping/mining/both reached
32.20/32.31/32.29/32.28 mean mAP, with mixed changes across support draws. Sampling
remains optional. See the [sampling comparison](docs/flame-sampling-findings.md)
for GPU timings, convergence checks and commands.

Spatial support sampling is also available through `add_example()` and
`fit_support()`: `uncovered_positive="best"` or `"mean"` adds one positive for
each object without a tight proposal, and `exclude_own_negatives=True` removes
cells inside that query's boxes from its negative pool. These remain disabled
by default (`None` / `False`). Paired DIOR and VOC2012 comparisons improved
support coverage but reduced mean mAP. See the
[spatial sampling summary](docs/flame-spatial-sampling-summary.md) for results,
limitations and reproduction commands.

Cached support can train the default box head and classifiers together:

```python
cached = [tuple(t.cpu() for t in p)
          for p in flame.proposal_features(support_images)]
flame.fit_support(list(zip(cached, support_boxes, support_labels)))
boxes, scores, labels = flame.detect("test.jpg")
```

Full five-tensor `proposal_features()` records include the visual features
needed by the box head. Historical four-tensor `proposals()` records still
train classifiers alone. `fit_box_refiner([(visual, proposals, truth), ...])`
can explicitly fit a head from a separate boxed cache or override its settings.

The linear head uses frozen visual features to predict normalized
center shifts and log-size changes before NMS. Ridge regularization favors zero
correction, with explicit bounds on both kinds of offset. Each represented
support object has equal fitting weight, with at most four proposal rows per
object. The base model stays frozen, scores are preserved, and detection still
uses one encoder pass. Checkpoints save the fitted head and compact boxed
support bank for incremental fitting. Yes/no labels alone cannot fit it.

On the same 500 held-out DIOR images and three support draws, the development-
selected setting (`min_iou=0.3, ridge=0.01, strength=0.5`) improved mean mAP from
32.205 to 32.532, AP75 from 31.914 to 33.197, and small-object AP from 13.655 to
14.189. All three draws improved. It adds 12,304 bytes and about 3.1 ms per
cached image on CPU; GPU latency was not measured. See the
[box-head experiment](docs/flame-boxes-findings.md) for details and commands.

Boxes must cover every instance of every query in that image, because anything
left unboxed is used as a negative. A query that ends up with no positives stays
zero-shot. Refined scores are low in absolute terms: F1 peaked at thresholds of
0.005-0.02 on both datasets below.

`tools/test_dior_flame.py` and `tools/test_fashionpedia_flame.py` sample 5 train
images per class, pool them (100 images for DIOR's 20 classes, 230 for
Fashionpedia's 46), and evaluate on the whole DIOR test split (3463 images) or
Fashionpedia val (1158 images):

| | AP@[.5:.95] | AP50 |
|---|---|---|
| DIOR base, zero-shot | 0.069 | 0.122 |
| DIOR base, FLAME with boxes | 0.303 | 0.490 |
| DIOR base, FLAME active (30 yes/no answers per class) | 0.189 | 0.303 |
| DIOR large, zero-shot | 0.100 | 0.167 |
| DIOR large, FLAME with boxes | 0.333 | 0.535 |
| Fashionpedia base, zero-shot | 0.216 | 0.289 |
| Fashionpedia base, FLAME with boxes | 0.294 | 0.409 |

With one class at a time on 3000 DIOR test images (`base`, 3 seeds), a single
example image already doubles zero-shot AP (0.067 to 0.150), 3 images reach
0.215 and 10 reach 0.262. From 3 images on, the only class that ever scored
below zero-shot was bridge (0.007 zero-shot), and by less than 0.01.

Where this departs from the paper, it is because the paper's version measured
worse on DIOR (`base`, 5 images per class, 3 seeds):

- The SVM margin is added to the zero-shot logit (`alpha=8`) instead of
  replacing the score. With the same labels, the SVM score alone reached
  0.064 AP and the sum 0.218.
- `suggest` keeps the `4k` best zero-shot proposals and takes one per k-means
  cluster. The paper's PCA + KDE density band picked about 2 positives out of 30
  and did no better than k-means alone.
- No SMOTE: class-balanced SVM weights already handle the imbalance, and SMOTE
  did not help.

### Prototype-based detection

Train lightweight visual prototype embeddings for custom object classes while keeping the full model frozen:

```python
from OWLv2torch.torch_version.prototypes import VisualPrototypeBank
from OWLv2torch.torch_version.owlv2 import OwlV2, PrototypeDetector

model = OwlV2("large")
bank = VisualPrototypeBank(num_classes=1, prototypes_per_class=4, dim=model.text_dim)
detector = PrototypeDetector(model, bank).to("cuda")

# Only the prototype embeddings are trainable
optimizer = torch.optim.AdamW(detector.trainable_parameters(), lr=1e-4)

# In your training loop:
outputs = detector(pixel_values)
# Use compute_losses() from OWLv2torch.torch_version.loss
```

### Fashionpedia

The Fashionpedia scripts load
[`detection-datasets/fashionpedia`](https://huggingface.co/datasets/detection-datasets/fashionpedia)
directly through Hugging Face Datasets. Fashionpedia has no public test split,
so evaluation uses `val`. Its Pascal VOC boxes are converted to COCO boxes for
the repository's mAP evaluator.

Run the zero-shot baseline:

```bash
uv run --extra train python tools/test_fashionpedia.py \
  --model-size base
```

Fit FLAME on a few Fashionpedia `train` images per class and compare it with
the zero-shot baseline on `val` (add `--mode active --shots 30` for the yes/no
variant):

```bash
uv run --extra train python tools/test_fashionpedia_flame.py \
  --model-size base \
  --classes "shirt, blouse" "shoe" \
  --support-images 5
```

Omit `--classes` to run all 46 categories. Use `--limit` for a validation-set
smoke test and `--cache-dir` to control where the 3.48 GB dataset is cached.

#### Text-conditioned fine-tuning

To adapt OWLv2 to fashion while retaining arbitrary text queries, train through
the normal text-conditioned detection path rather than a prototype bank. The
trainer expects the COCO files produced by `tools/convert_fashionpedia_to_coco.py`:

```bash
uv run --extra train python prototype_train/train_text.py \
  --train-annotations /mnt/datasets/fashion/fashionpedia_coco/train/annotations.json \
  --train-images /mnt/datasets/fashion/fashionpedia_coco/train/images \
  --val-annotations /mnt/datasets/fashion/fashionpedia_coco/val/annotations.json \
  --val-images /mnt/datasets/fashion/fashionpedia_coco/val/images \
  --model-type base \
  --batch-size 8 \
  --epochs 20 \
  --run-zero-shot-baseline
```

By default, the text and vision towers remain frozen while the class, box and
objectness heads are trained. Add `--vision-blocks 2` if head-only adaptation
plateaus. `--text-blocks 1` is available for specialist vocabulary, but should
generally be used only after trying the frozen text tower. Comma-separated
Fashionpedia class names are automatically expanded into prompt aliases and a
different prompt variant is sampled for every class on each training step.

LV-MHP-v1's per-person parsing masks can be converted to boxes for the same
trainer. The converter preserves all 18 foreground categories and each person's
instances, and creates a seeded 90/10 split from `train_list.txt` by default:

```bash
uv run python tools/convert_lv_mhp_coco.py \
  --dataset-root /mnt/datasets/fashion/LV-MHP-v1 \
  --output-dir /mnt/datasets/fashion/lv_mhp_coco
```

The output has the same `train/images`, `train/annotations.json`, `val/images`,
and `val/annotations.json` layout shown above. Images are symlinked by default;
use `--image-mode copy` for a self-contained output or `--image-mode none` to
keep using `/mnt/datasets/fashion/LV-MHP-v1/images` directly. Add
`--include-test` to convert the official test list separately, or
`--val-source test` to train on all of `train_list.txt` and validate on that
test list.

LV-MHP labels six of its classes as lateral pairs (`left arm`/`right arm`,
`left shoe`/`right shoe`, `left leg`/`right leg`), which a text query cannot
distinguish. `--merge-class-names` collapses them into one query each:

```bash
uv run --extra train python prototype_train/train_text.py \
  ...dataset arguments... \
  --merge-class-names left_arm+right_arm=arm left_shoe+right_shoe=shoe \
                      left_leg+right_leg=leg
```

Sources are matched against category names after the same cleaning applied to
prompts, and `+` separates them because a comma already separates aliases inside
one category name. Every box stays supervised under the merged label, which is
why this is not the same as `--exclude-class-names left_arm`: dropping one side
of a pair would leave visually identical objects labelled on one side and
unlabelled on the other. Merging changes the class set, so the resulting mAP is
not comparable to a run with a different one -- re-score the old weights with
`--eval-only --init-from` on the new set before reading a difference as
learning.

For short configuration experiments, stop and evaluate by optimizer step rather
than waiting for a complete epoch:

```bash
uv run --extra train python prototype_train/train_text.py \
  ...dataset arguments... \
  --max-steps 200 \
  --eval-every-steps 50 \
  --eval-max-batches 20
```

When `--max-steps` is set, the cosine schedule also advances per optimizer step.
`--eval-every-steps` replaces epoch-based evaluation, while
`--eval-max-batches` makes the reported validation mAP an approximate metric
over the first N validation batches. A final evaluation is always run unless
the last requested step was already evaluated.

For few-shot FLAME teacher trials with short epochs, `--persistent-workers`
keeps the training workers alive and reseeds their augmentations each epoch.
It uses extra host memory between epochs and has no effect with `--num-workers 0`.
To keep full validation coverage late in a 1,000-step run, use
`--eval-start-step 700 --eval-every-steps 100`. This evaluates at steps
700, 800, 900 and 1,000. Earlier steps cannot win checkpoint selection,
and the first resumable `last.pth` is written at step 700.

For DIOR base 10-shot screening, `tools/dior_run_teacher_trial.sh RUN_NAME`
runs the [800-step cached recipe and full FLAME validation](docs/flame-teacher-replay.md).

For experimental few-shot training, `--cache-aug-epochs 4` stores the first
four epochs of augmented vision features in GPU memory. Those epochs count
toward the training schedule. Later steps shuffle the stored views with their
transformed boxes and labels, draw fresh prompts, and train the final vision
blocks and detection heads. The bank uses FP16 and limits image augmentation
diversity. Its size in bytes is
`2 × cached epochs × images per epoch after drop_last × (patches + 1) × vision width`.
Use a fresh supervised run with `--batched-loss --mosaic-prob 0` and a frozen
prefix of plain vision blocks. Only the resulting model weights can be reused.
The bank is process-local, so these runs cannot resume from `last.pth`.

The trainer writes compact delta checkpoints to `text_checkpoints/best.pth` and
`text_checkpoints/final.pth`. Load one on top of the same pretrained model:

```python
from OWLv2torch import OwlV2
from prototype_train.train_text import load_text_checkpoint

model = OwlV2("base")
metadata = load_text_checkpoint(model, "text_checkpoints/best.pth")
```

Pass `--save-full-model` if a standalone full state dictionary is preferable.

## Project Structure

```
OWLv2torch/
  torch_version/      # Main PyTorch implementation
    owlv2.py          #   Model architecture and inference
    flame.py           #   FLAME few-shot refinement (SVM on OWLv2 proposals)
    prototypes.py      #   Visual prototype bank for few-shot detection
    loss.py            #   Training losses (focal, NWD, Hungarian matching)
    owlv2_tensorrt.py  #   TensorRT wrapper
    build_engine.py    #   TensorRT engine builder
    export.py          #   ONNX/TensorRT export
  torch_func/         # Alternative functional implementation
  hf_version/         # HuggingFace-compatible reference implementation
  utils/
    tokenizer.py       # CLIP BPE tokenizer
    hf_hub_utils.py    # Weight cache lookup
train.py              # Training script with COCO dataset and MLflow logging
utils.py              # Image loading and visualization helpers
```

## Model Variants

| Variant | `model_type` | Image Size | Vision Dim | Text Dim | Params |
|---------|-------------|------------|------------|----------|--------|
| Base    | `"base"`    | 960        | 768        | 512      | ViT-B/16 |
| Large   | `"large"`   | 1008       | 1024       | 768      | ViT-L/14 |

Weights are automatically downloaded from HuggingFace Hub on first use and cached locally.
