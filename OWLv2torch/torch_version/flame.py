"""FLAME few-shot refinement for OWLv2 ("On-the-Fly OVD Adaptation with FLAME", arXiv 2510.17670).

A cascade: zero-shot OWLv2 scores every patch, and a small RBF-SVM per query,
trained on a handful of labelled proposals, corrects that score. The SVM margin
is added to the zero-shot logit rather than replacing it, so the text prior still
ranks whatever the few examples say nothing about.

    flame = Flame(model, ["a photo of a chimney", "a photo of a dam"])

    # Either give it boxes: every instance of every query in a few images.
    flame.add_example(image, boxes=[[x1, y1, x2, y2], ...], labels=[0, ...])

    # Or let FLAME pick what to ask about (the paper's active step) and answer yes/no.
    candidates = flame.suggest(unlabelled_images, k=30)
    flame.add_labels(candidates, [True, False, ...])

    flame.fit()
    boxes, scores, labels = flame.detect(image)

Features come from the model's detection forward
(``forward_object_detection_from_embeddings``), so FLAME follows the model's
preprocessing and engines: ``set_preprocessing(pad_drop=True)`` / ``long_side``,
token pruning, and ``OwlV2TRT`` (square inputs on the tower + heads engines, cropped or
pruned ones on the padding-free engine) all work. Detections cover the tokens that
reach the heads.

Two optional levers from the DIOR experiments (``docs/flame-dino-features-findings.md``):

    from OWLv2torch.torch_version.flame_dino import DinoRegions
    dino = DinoRegions("dinov2_vitl14", 560, "cuda", backend="trt", roi_backend="triton")
    flame = Flame(model, queries, dino=dino)           # DINO region features in the SVM
    flame.add_example(image, boxes, labels, views="rot")  # rotated support (nadir imagery)
    flame.fit()
    boxes, scores, labels = flame.detect(image, tta="rot")  # rotation TTA, WBF-fused
"""

from __future__ import annotations

import math
import warnings
from dataclasses import dataclass, field
from pathlib import Path
from typing import Sequence

import numpy as np
import torch
from PIL import Image
from torchvision.ops import batched_nms

from OWLv2torch.utils.tokenizer import tokenize

from .flame_svm import RBFScorer, fit_rbf, rbf_margin


@dataclass
class Candidate:
    """A proposal FLAME wants labelled: is ``box`` in ``images[image]`` a ``queries[label]``?"""

    image: int
    box: list[float]
    label: int
    score: float
    embedding: torch.Tensor = field(repr=False)


class Flame:
    def __init__(
        self,
        model,
        queries: str | Sequence[str],
        *,
        alpha: float | str = 8.0,
        multi_label: bool = False,
        objectness_power: float = 1.0,
        svm_c: float = 1.0,
        batch_size: int = 8,
        svm_backend: str = "torch",
        n_components: int = 512,
        svm_max_iter: int = 300,
        svm_seed: int = 0,
        svm_tol: float = 1e-3,
        svm_cache_size_mb: float = 256,
        svm_working_set_size: int = 512,
        ape_channels: int | None = None,
        ape_similarity_weight: float = 0.9,
        ape_source: str = "text_support",
        ape_normalize: bool = False,
        feature_source: str = "class",
        visual_weight: float = 0.5,
        visual_normalize: bool = True,
        box_refinement: bool = True,
        dino=None,
        dino_weight: float = 0.25,
        dino_pool: str = "2x2",
    ):
        """``alpha`` weighs the SVM margin against the zero-shot logit; ``svm_c`` is C.

        Pass ``alpha="auto"`` to choose a single global ``alpha`` automatically
        during :meth:`fit` by 5-fold image-grouped out-of-fold mAP over the boxed
        support examples (falling back to ``8.0`` when fewer than two boxed
        support images are available).

        ``multi_label=True`` lets a patch report more than one query before
        per-class NMS in :meth:`detect` (like :meth:`OwlV2.select_detections`);
        helpful on natural/overlapping-part datasets such as Fashionpedia and
        COCO, leave ``False`` on aerial imagery.

        ``objectness_power`` raises OWLv2's objectness probability before it
        multiplies the class probability: scores are ``sigmoid(logit + alpha *
        margin) * sigmoid(objectness) ** objectness_power``. ``1`` is the
        original product (and the right default for fixed ``alpha=8``), ``0``
        drops objectness, and ``0.5`` is recommended alongside ``alpha="auto"``
        (adding +0.002 to +0.005 mAP on natural images while staying neutral to
        slightly positive on aerial imagery).

        ``svm_backend`` is ``sklearn`` (CPU RBF SVC), ``torch`` (full-kernel
        C-SVC on the model's device), ``nystrom`` or ``rff``. The Torch C-SVC
        uses ``svm_tol`` for its global KKT gap, ``svm_cache_size_mb`` MiB for
        kernel rows, and up to ``svm_working_set_size`` variables per solve.
        ``svm_max_iter`` bounds working-set solves for the exact Torch backend.
        The approximations fit ``n_components`` features in Torch on the model's
        device, using balanced, Huber-smoothed hinge loss (width 0.01).

        ``ape_channels`` enables experimental APE channel selection before the
        SVM's standardization. It requires at least two queries and preserves
        the original zero-shot logits. ``ape_source`` is ``text_support`` (text
        plus positive support features) or ``text``. The criterion weighs
        inter-class similarity by ``ape_similarity_weight`` and text variance
        by its complement. ``ape_normalize`` L2-normalizes the selected features
        before standardization, as in APE's cosine cache. ``None`` keeps the
        original FLAME features.

        ``feature_source`` is ``class`` (the default text-aligned embeddings),
        ``visual`` (features before the class projection), or ``combined``.
        ``visual_normalize`` L2-normalizes visual features. In combined mode,
        ``visual_weight`` sets their contribution to the standardized RBF
        distance; each branch is balanced for its dimension count. Zero-shot
        logits, objectness and boxes always use the original model heads.

        ``box_refinement`` fits the development-selected shared box-correction
        head by default when boxed visual support is available. ``add_example``
        retains at most four visual rows per matched object, and ``fit`` trains
        the head alongside the classifiers. Set it to ``False`` for original
        boxes. Yes/no-only support cannot train a box head.

        ``dino`` (a :class:`~OWLv2torch.torch_version.flame_dino.DinoRegions`)
        appends DINO features ROI-pooled under every OWL box to the class
        embeddings; ``dino_weight`` is their share of the standardized RBF distance
        (0.25 was best on DIOR) and ``dino_pool`` ``"2x2"`` (the flattened grid) or
        ``"mean"`` (its cell mean). It needs ``feature_source="class"`` and no APE.
        """
        if isinstance(alpha, str):
            if alpha != "auto":
                raise ValueError(f"alpha must be a finite non-negative number or 'auto', got {alpha!r}")
            self._auto_alpha = True
            alpha_value = 8.0
        else:
            alpha_value = float(alpha)
            if not math.isfinite(alpha_value) or alpha_value < 0:
                raise ValueError("alpha must be a finite non-negative number or 'auto'")
            self._auto_alpha = False
        if not isinstance(multi_label, bool):
            raise ValueError("multi_label must be a boolean")
        if not math.isfinite(objectness_power) or objectness_power < 0:
            raise ValueError("objectness_power must be finite and non-negative")
        if svm_backend not in {"sklearn", "torch", "nystrom", "rff"}:
            raise ValueError(f"Unknown SVM backend: {svm_backend}")
        if n_components < 1 or svm_max_iter < 1 or not math.isfinite(svm_c) or svm_c <= 0:
            raise ValueError("n_components, svm_max_iter and svm_c must be positive")
        if not all(math.isfinite(v) and v > 0 for v in (svm_tol, svm_cache_size_mb)):
            raise ValueError("svm_tol and svm_cache_size_mb must be finite and positive")
        if svm_working_set_size < 2:
            raise ValueError("svm_working_set_size must be at least 2")
        if feature_source not in {"class", "visual", "combined"}:
            raise ValueError("feature_source must be 'class', 'visual' or 'combined'")
        if not math.isfinite(visual_weight) or not 0 < visual_weight < 1:
            raise ValueError("visual_weight must be between 0 and 1, exclusive")
        if ape_channels is not None and feature_source != "class":
            raise ValueError("APE channel selection requires feature_source='class'")
        if not isinstance(box_refinement, bool):
            raise ValueError("box_refinement must be a boolean")
        if dino is not None:
            if feature_source != "class" or ape_channels is not None:
                raise ValueError("DINO features combine with feature_source='class' and no APE channel selection")
            if not math.isfinite(dino_weight) or not 0 < dino_weight < 1:
                raise ValueError("dino_weight must be between 0 and 1, exclusive")
            if dino_pool not in ("2x2", "mean"):
                raise ValueError("dino_pool must be '2x2' or 'mean'")
        if getattr(model, "point_slot_head", None) is not None:
            raise ValueError("FLAME needs one prediction per token; point-slot models are not supported")
        self.model = model.eval()
        self.queries = [queries] if isinstance(queries, str) else list(queries)
        self.alpha = alpha_value
        self.multi_label = multi_label
        self.objectness_power = float(objectness_power)
        self.svm_c = svm_c
        self.batch_size = batch_size
        self.svm_backend = svm_backend
        self.n_components = n_components
        self.svm_max_iter = svm_max_iter
        self.svm_seed = svm_seed
        self.svm_tol = svm_tol
        self.svm_cache_size_mb = svm_cache_size_mb
        self.svm_working_set_size = svm_working_set_size
        self.ape_channels = ape_channels
        self.ape_similarity_weight = ape_similarity_weight
        self.ape_source = ape_source
        self.ape_normalize = ape_normalize
        self.ape_indices = None
        self.feature_source = feature_source
        self.visual_weight = visual_weight
        self.visual_normalize = visual_normalize
        self.dino = dino
        self.dino_weight = float(dino_weight)
        self.dino_pool = dino_pool
        self.device = next(model.parameters()).device
        tokens = tokenize(self.queries, context_length=16, truncate=True).to(self.device)
        with torch.inference_mode():
            self.text = model.get_text_features(tokens, tokens == 0).float()
        self.box_refinement = box_refinement
        from .flame_boxes import BoxRefiner

        self.box_refiner_config = BoxRefiner().config
        self.refiner_config = None
        self._reset_support()

    def _reset_support(self):
        self._clear_quality()
        self.alpha_tuning = None
        if self._auto_alpha:
            self.alpha = 8.0
        # Per query: (embeddings, targets) of every labelled proposal, and its source-image group id.
        self.examples: list[list[tuple[torch.Tensor, ...]]] = [[] for _ in self.queries]
        self._example_groups: list[list[int]] = [[] for _ in self.queries]
        self._next_group_id = 0
        self._oof_records: list[dict] = []
        self._oof_dirty = False
        self._loaded_without_oof = False
        self.svms: list[dict | None] = [None] * len(self.queries)
        self._rbf_scorer_cache = None
        self.refiner = None
        self.box_refiner = None
        self.box_examples = []
        self._box_examples_dirty = False
        self.sampling_config = None
        self.sampling_stats = None
        self._rng = torch.Generator().manual_seed(0)
        self._patch_centers_cache = {}

    def patch_centers(self, height, width):
        """Return cached [G², 2] cell centres in original-image (x, y) pixels.

        OWLv2 pads the image to a top-left-anchored square. Spatial sampling
        checks these rows against the proposal count to reject cropped/pruned
        grids, including smaller grids with a square number of proposals.
        """
        if any(not math.isfinite(n) or n <= 0 or int(n) != n for n in (height, width)):
            raise ValueError("Image height and width must be positive integers")
        grid = self.model.sqrt_num_patches
        key = (int(height), int(width), grid)
        if key not in self._patch_centers_cache:
            axis = (torch.arange(grid, dtype=torch.float32, device=self.device) + 0.5) * (max(height, width) / grid)
            yy, xx = torch.meshgrid(axis, axis, indexing="ij")
            self._patch_centers_cache[key] = torch.stack((xx.flatten(), yy.flatten()), dim=-1)
        return self._patch_centers_cache[key]

    @torch.inference_mode()
    def proposal_features(self, images: list):
        """Yield ``(class_embeds, visual_feats, logits, objectness, boxes)`` per image.

        One detection forward of the model gives all five, so its preprocessing,
        pruning and TensorRT engines apply; rows are the tokens that reach the heads
        (padding of an adaptively pruned batch dropped). ``visual_feats`` are the
        heads' input features. With ``dino``, the class embeddings carry the DINO
        block appended. Boxes are xyxy pixels; logits, objectness and boxes are the
        original heads'.
        """
        model = self.model
        for start in range(0, len(images), self.batch_size):
            batch = [_load(im) for im in images[start:start + self.batch_size]]
            sizes = [(im.height, im.width) for im in batch]
            with torch.autocast(self.device.type, dtype=torch.float16, enabled=self.device.type == "cuda"):
                pixels = model.preprocess_image(batch, device=self.device)
                logits, objectness, boxes, embeds, (feats, _) = model.forward_object_detection_from_embeddings(
                    pixels, self.text)
            if embeds is None or feats is None:
                raise RuntimeError("The detector returned no class embeddings: its TensorRT engine predates "
                                   "them. Rebuild it with model.build_trt_detector()")
            index = model.detection_token_index
            feats = feats.reshape(len(batch), -1, feats.shape[-1])
            boxes = model.postprocess_boxes(boxes.float(), sizes)
            for b in range(len(batch)):
                keep = slice(None) if index is None else index[b] >= 0
                row_boxes = boxes[b][keep]
                class_rows = embeds[b][keep].float()
                if self.dino is not None:
                    from .flame_dino import dino_block

                    pooled = self.dino(batch[b], row_boxes)
                    class_rows = torch.cat((class_rows, dino_block("d1" if self.dino_pool == "mean" else "d2",
                                                                    pooled).to(class_rows.device)), dim=-1)
                yield (class_rows, feats[b][keep].float(), logits[b][keep].float(), objectness[b][keep].float(),
                       row_boxes)

    def select_features(self, class_embeds, visual_feats=None):
        """Choose SVM inputs from the two feature branches, including cached ones."""
        if self.feature_source == "class":
            return class_embeds.float()
        if visual_feats is None:
            raise ValueError("Visual features are required for this feature_source")
        visual = visual_feats.float()
        if self.visual_normalize:
            visual = torch.nn.functional.normalize(visual, dim=-1)
        if self.feature_source == "visual":
            return visual
        return torch.cat((class_embeds.float(), visual), dim=-1)

    @property
    def dino_dim(self):
        """Width of the appended DINO block (0 without DINO)."""
        if self.dino is None:
            return 0
        return self.dino.dim * (1 if self.dino_pool == "mean" else 4)

    @property
    def feature_dim(self):
        if self.feature_source == "class":
            return self.text.shape[-1] + self.dino_dim
        return self.model.vision_dim + (self.text.shape[-1] if self.feature_source == "combined" else 0)

    @torch.inference_mode()
    def proposals(self, images: list):
        """Yield selected features [P,D], original logits [P,C], objectness [P], boxes [P,4]."""
        for embeds, visual, logits, objectness, boxes in self.proposal_features(images):
            yield self.select_features(embeds, visual), logits, objectness, boxes

    def add_example(self, image, boxes, labels=None, *, hard_negatives: int = 50, random_negatives: int = 50,
                    max_positives_per_object: int | None = None,
                    uncovered_positive=None, exclude_own_negatives=False, ignore_boxes=None, ignore_ioa=0.5,
                    views="identity", _group_id: int | None = None, _record_oof: bool = True):
        """Learn from one image whose ``boxes`` cover every instance of every query in it.

        ``labels`` gives each box's query index (default: all 0). An image with no
        boxes is a pure negative. Proposals that fit a box tightly (IoU >= 0.7)
        become positives for its query; for every query, the highest-scoring
        proposals that miss all of its boxes (IoU < 0.3), plus a random sample of the
        rest, become negatives. Proposals in between are left out.
        ``max_positives_per_object`` optionally caps each matched object's rows,
        retaining its tightest proposal and then diverse feature directions.
        ``uncovered_positive='best'`` adds one inside-cell proposal for each
        object without a tight proposal; ``'mean'`` adds its normalized mean
        feature instead. ``exclude_own_negatives`` excludes cells inside this
        query's boxes from its negative pool. Both require a full square grid.
        Fallback positive/prototype source cells cannot also be negatives.
        Spatial options preserve the baseline random order and replace only
        random anchors made ineligible by filtering or hard-negative selection.
        ``ignore_boxes`` (xyxy pixels) mark unlabelled or ambiguous objects: a
        proposal whose predicted box lies at least ``ignore_ioa`` inside one is
        no negative for any query.
        Box refinement retains its own matched visual rows by default.
        ``views`` (a :data:`~OWLv2torch.torch_version.flame_tta.VIEW_SETS` name such
        as ``"rot"``, or a sequence of view names) also adds the image's flipped or
        rotated views with their boxes moved along; on nadir aerial imagery rotated
        support was worth about +0.01 mAP.
        """
        from .flame_tta import map_boxes, resolve_views, view_image

        views = resolve_views(views)
        if _group_id is None:
            _group_id = self._next_group_id
            self._next_group_id += 1
        if views != ("identity",):
            image = _load(image)
            source = torch.as_tensor(boxes, dtype=torch.float32).reshape(-1, 4)
            ignore = None if ignore_boxes is None else torch.as_tensor(ignore_boxes, dtype=torch.float32).reshape(-1, 4)
            for idx, view in enumerate(views):
                self.add_example(
                    view_image(view, image), map_boxes(view, source, image.width, image.height, inverse=False),
                    labels, hard_negatives=hard_negatives, random_negatives=random_negatives,
                    max_positives_per_object=max_positives_per_object, uncovered_positive=uncovered_positive,
                    exclude_own_negatives=exclude_own_negatives, ignore_ioa=ignore_ioa,
                    ignore_boxes=None if ignore is None else map_boxes(view, ignore, image.width, image.height,
                                                                       inverse=False),
                    _group_id=_group_id, _record_oof=(view == "identity" or (idx == 0 and "identity" not in views)))
            return
        centers = None
        if uncovered_positive is not None or exclude_own_negatives:
            image = _load(image)
            centers = self.patch_centers(image.height, image.width)
        embeds, visual, logits, objectness, proposals = next(self.proposal_features([image]))
        self._add_proposals((self.select_features(embeds, visual), logits, objectness, proposals), boxes, labels,
                            hard_negatives=hard_negatives, random_negatives=random_negatives,
                            max_positives_per_object=max_positives_per_object, visual_feats=visual,
                            patch_centers=centers, uncovered_positive=uncovered_positive,
                            exclude_own_negatives=exclude_own_negatives, ignore_boxes=ignore_boxes,
                            ignore_ioa=ignore_ioa, group_id=_group_id, record_oof=_record_oof)

    def _add_proposals(self, proposals, boxes, labels=None, *, hard_negatives=50, random_negatives=50,
                       max_positives_per_object=None, visual_feats=None, patch_centers=None,
                       uncovered_positive=None, exclude_own_negatives=False, ignore_boxes=None, ignore_ioa=0.5,
                       group_id: int | None = None, record_oof: bool = True):
        """Add an example from cached proposals, using the same sampling as add_example."""
        from .flame_sampling import sample_proposals

        if group_id is None:
            group_id = self._next_group_id
            self._next_group_id += 1
        states = sample_proposals(proposals, boxes, labels, len(self.queries), self._rng,
                                  hard_negatives=hard_negatives, random_negatives=random_negatives,
                                  max_positives_per_object=max_positives_per_object,
                                  patch_centers=patch_centers, uncovered_positive=uncovered_positive,
                                  exclude_own_negatives=exclude_own_negatives, ignore_boxes=ignore_boxes,
                                  ignore_ioa=ignore_ioa)
        for c, state in enumerate(states):
            self._append(c, proposals[0][state["positive"]], 1, group_id=group_id)
            self._append(c, state["prototypes"], 1, group_id=group_id)
            self._append(c, proposals[0][torch.cat((state["hard"], state["easy"]))], 0, group_id=group_id)
        self.sampling_config = dict(hard_negatives=hard_negatives, random_negatives=random_negatives,
                                    max_positives_per_object=max_positives_per_object,
                                    uncovered_positive=uncovered_positive,
                                    exclude_own_negatives=exclude_own_negatives, ignore_ioa=ignore_ioa)
        if self._auto_alpha and record_oof:
            from .flame_alpha import prepare_oof_record

            self._oof_records.append(prepare_oof_record(
                group_id, proposals[0], proposals[1], proposals[2], proposals[3],
                boxes, labels, ignore_boxes=ignore_boxes,
            ))
            self._oof_dirty = True
        if self.box_refinement and visual_feats is not None:
            from .flame_boxes import BoxRefiner

            head = BoxRefiner(**self.box_refiner_config)
            self.box_examples.extend(head.prepare_support([(visual_feats, proposals[3], boxes)], device=self.device))
            self._box_examples_dirty = True

    def _clear_quality(self):
        self.quality_tuning = None
        self._quality_heads = {}
        self._quality_scorer = None

    def fit_quality(self, support, *, rule="mean_effect", folds=2, seed=0, views="identity",
                    tta="identity", top_k=100, nms=0.5):
        """Replace support and select experimental proposal corrections by image-grouped CV.

        Supply one (image or path, xyxy boxes, query indices) triple per fully annotated
        image, sorted by image ID to reproduce the experiment's split. Pass None for
        single-query labels. Set views for support augmentation and tta for held-out
        prediction, then use the same tta, top_k and nms in detect.

        With the torch SVM backend, fit all heads within each fold, pool held-out
        detections and evaluate all eight combinations of visual, fgo and neighbors.
        "mean_effect" enables each positive average contribution. "best" selects the
        highest pooled mAP. Refit on all images and expose diagnostics in quality_tuning.
        A subsequent ordinary fit clears these corrections.
        """
        from .flame_quality import fit_quality

        return fit_quality(self, support, rule, folds, seed, views, tta, top_k, nms)

    def fit_support(self, support, *, max_positives_per_object=None, mining_rounds=0,
                    mining_nms=None, hard_negatives=50, random_negatives=50, seed=0,
                    uncovered_positive=None, exclude_own_negatives=False, ignore_ioa=0.5):
        """Fit from cached ``(proposals, GT boxes xyxy, labels)`` records, optionally mining once.

        This rebuilds the training bank from the supplied full support pool.
        Support images must be fully annotated. Mining keeps the random negative
        anchors and replaces hard negatives at a fixed budget. The caller owns
        the full proposal cache; checkpoints retain selected examples and the
        sampling configuration. Timings and solver diagnostics are available in
        ``sampling_stats``.
        Spatial sampling options match :meth:`add_example` and require each
        record to include a fourth element, the original ``(height, width)``.
        An optional fifth element holds the record's ``ignore_boxes`` (see
        :meth:`add_example`); its fourth element may then be None.

        Full five-tensor :meth:`proposal_features` records also train the default
        box head. Four-tensor :meth:`proposals` records retain classifier-only
        behavior because they may omit the required visual features.
        """
        from .flame_sampling import fit_support

        classification_support, boxed_support = [], []
        for record in support:
            if len(record) not in (3, 4, 5):
                raise ValueError("Support records must contain proposals, boxes, labels and optional "
                                 "(height, width) and ignore boxes")
            proposals, boxes, labels = record[:3]
            if (uncovered_positive is not None or exclude_own_negatives) and (len(record) < 4 or record[3] is None):
                raise ValueError("Spatial sampling requires (height, width) in every support record")
            if len(proposals) == 5:
                embeds, visual, logits, objectness, original_boxes = proposals
                proposals = (self.select_features(embeds, visual), logits, objectness, original_boxes)
                boxed_support.append((visual, original_boxes, boxes))
            elif len(proposals) != 4:
                raise ValueError("Expected four selected tensors or five full proposal-feature tensors")
            classification_support.append((proposals, boxes, labels, *record[3:]))
        if not classification_support:
            raise ValueError("At least one fully annotated support record is required")
        if self.box_refinement:
            from .flame_boxes import BoxRefiner

            self.box_examples = BoxRefiner(**self.box_refiner_config).prepare_support(boxed_support, device=self.device)
            self._box_examples_dirty = True
        return fit_support(self, classification_support, max_positives_per_object=max_positives_per_object,
                           mining_rounds=mining_rounds, mining_nms=mining_nms,
                           hard_negatives=hard_negatives, random_negatives=random_negatives, seed=seed,
                           uncovered_positive=uncovered_positive, exclude_own_negatives=exclude_own_negatives,
                           ignore_ioa=ignore_ioa)

    def suggest(self, images, k: int = 30, *, per_image: int = 100) -> list[Candidate]:
        """Pick ``k`` proposals per query worth asking about, from unlabelled ``images``.

        This is the paper's one-step active selection (Algorithm 1): keep the
        uncertain proposals near the zero-shot decision boundary, then take the one
        closest to each of ``k`` k-means centres so the questions are diverse. The
        boundary band is the ``4 * k`` best zero-shot scores in the pool rather than
        the paper's PCA + KDE density band, which on DIOR picked ~2 positives out of
        30 and did no better than k-means alone. The pool should contain the object:
        if none of the ``k`` answers is yes, that query stays zero-shot.
        """
        pool = [[] for _ in self.queries]  # per query: (image, zero-shot score, embed, box)
        for i, (embeds, logits, objectness, boxes) in enumerate(self.proposals(list(images))):
            scores = torch.sigmoid(logits) * torch.sigmoid(objectness)[:, None]
            for c in range(len(self.queries)):
                top = scores[:, c].topk(min(per_image, len(scores))).indices
                pool[c] += zip([i] * len(top), scores[top, c].tolist(), embeds[top].cpu(), boxes[top].tolist())
        candidates = []
        for c, items in enumerate(pool):
            scores = np.array([s for _, s, _, _ in items])
            embeds = torch.stack([e for _, _, e, _ in items]).numpy()
            for j in _marginal_samples(embeds, scores, k):
                i, s, e, b = items[j]
                candidates.append(Candidate(i, b, c, s, e))
        return candidates

    def add_labels(self, candidates: Sequence[Candidate], answers: Sequence[bool]):
        """Record yes/no answers for candidates returned by :meth:`suggest`."""
        if len(candidates) != len(answers):
            raise ValueError(f"got {len(candidates)} candidates but {len(answers)} answers")
        for cand, yes in zip(candidates, answers):
            self._append(cand.label, cand.embedding[None], int(bool(yes)))

    def _append(self, c, embeds, target, *, group_id: int | None = None):
        if len(embeds):
            self.examples[c].append((embeds.detach().half().cpu(),
                                     torch.full((len(embeds),), target, dtype=torch.int8)))
            self._example_groups[c].append(-1 if group_id is None else int(group_id))

    def _fit_class_svm(self, x: torch.Tensor, y: torch.Tensor, c: int):
        x = x.float()
        if x.shape[-1] != self.feature_dim:
            raise ValueError("Stored examples do not match feature_source; extract support features again")
        if y.min() == y.max():
            return None
        x = self._ape_features(x)
        mean, std = x.mean(0), x.std(0) + 1e-6
        if self.feature_source == "combined" or self.dino is not None:
            # Apply branch weights after standardization, which would
            # otherwise cancel any constant scaling of the input features.
            weight = self.visual_weight if self.dino is None else self.dino_weight
            split, total = self.text.shape[-1], x.shape[-1]
            std[:split] *= math.sqrt(split / ((1 - weight) * total))
            std[split:] *= math.sqrt((total - split) / (weight * total))
        z = (x - mean) / std
        if self.svm_backend != "sklearn":
            variance = float(z.double().var(correction=0))
            gamma = 1.0 / (z.shape[1] * variance) if variance else 1.0
            if self.svm_backend == "torch":
                fitted = fit_rbf(z, y, gamma=gamma, c=self.svm_c, device=self.device,
                                 max_iter=self.svm_max_iter, tol=self.svm_tol,
                                 cache_size_mb=self.svm_cache_size_mb,
                                 working_set_size=self.svm_working_set_size)
            else:
                from .flame_features import fit_approximate

                fitted = fit_approximate(
                    z, y, backend=self.svm_backend, gamma=gamma, c=self.svm_c,
                    n_components=self.n_components, device=self.device,
                    seed=self.svm_seed + c, max_iter=self.svm_max_iter,
                )
            return {"mean": mean, "std": std, **fitted}
        from sklearn.svm import SVC

        svc = SVC(C=self.svm_c, kernel="rbf", gamma="scale", class_weight="balanced")
        svc.fit(z.numpy(), y.numpy())
        return {
            "mean": mean, "std": std, "gamma": float(svc._gamma),
            "vectors": torch.as_tensor(svc.support_vectors_, dtype=torch.float32),
            "coef": torch.as_tensor(svc.dual_coef_[0], dtype=torch.float32),
            "bias": float(svc.intercept_[0]),
        }

    def tune_alpha(self, alphas: Sequence[float] | None = None, *, folds: int = 5):
        """Select a single global ``alpha`` by K-fold image-grouped OOF mAP on boxed support.

        Requires ``Flame(..., alpha="auto")`` so boxed support images record compact
        out-of-fold evaluation views as they are added.
        """
        from .flame_alpha import DEFAULT_ALPHA_GRID, select_global_alpha

        if self._loaded_without_oof:
            raise RuntimeError(
                "tune_alpha cannot run on a loaded checkpoint whose prior support images have no saved OOF records; "
                "refit from full support or keep the loaded alpha"
            )
        if not self._auto_alpha and not self._oof_records:
            raise RuntimeError("tune_alpha requires Flame(..., alpha='auto') before adding boxed support")
        grid = DEFAULT_ALPHA_GRID if alphas is None else tuple(float(a) for a in alphas)
        if not grid or any(not math.isfinite(a) or a < 0 for a in grid):
            raise ValueError("alphas must be non-empty finite non-negative numbers")
        if folds < 2:
            raise ValueError("folds must be at least 2")
        info = select_global_alpha(self, grid, folds=folds)
        self.alpha = info["alpha"]
        self.alpha_tuning = info
        self._oof_dirty = False
        return self.alpha

    def fit(self):
        """Train classifiers and refresh the box head from newly added boxed support.

        Queries without positive and negative labels retain zero-shot scores.
        When initialized with ``alpha="auto"``, also tunes the global ``alpha``
        by 5-fold image-grouped out-of-fold mAP over the boxed support images.
        """
        self._clear_quality()
        self._rbf_scorer_cache = None
        self.ape_indices = None
        if self.ape_channels is not None:
            if self.feature_source != "class":
                raise ValueError("APE channel selection requires feature_source='class'")
            from .flame_ape import select_channels

            self.ape_indices = select_channels(
                self.text, self.examples, self.ape_channels,
                similarity_weight=self.ape_similarity_weight, source=self.ape_source,
            )
        for c, examples in enumerate(self.examples):
            self.svms[c] = None
            if not examples:
                continue
            x, y = (torch.cat(t) for t in zip(*examples))
            self.svms[c] = self._fit_class_svm(x, y, c)
        missing = [q for q, s in zip(self.queries, self.svms) if s is None]
        if missing:
            print(f"[FLAME] no positive+negative examples for {missing}; those stay zero-shot")
        if self._auto_alpha and self._oof_dirty:
            if self._loaded_without_oof:
                warnings.warn(
                    f"Skipping alpha='auto' re-tuning after Flame.load() because prior support images "
                    f"have no saved OOF records; keeping alpha={self.alpha:g}.",
                    stacklevel=2,
                )
                self._oof_dirty = False
            else:
                self.tune_alpha()
        if self.refiner_config is not None:
            self.fit_refiner(**self.refiner_config)
        self._fit_box_examples()
        return self

    def _fit_box_examples(self):
        if not self.box_refinement or not self._box_examples_dirty:
            return
        from .flame_boxes import BoxRefiner

        self.box_refiner = (BoxRefiner(**self.box_refiner_config).fit(self.box_examples, device=self.device)
                            if any(len(record[0]) for record in self.box_examples) else None)
        self._box_examples_dirty = False

    def fit_refiner(self, method, *, weight=1.0, svm_weight=1.0, gda_shrinkage="auto",
                    tip_beta=5.0, tip_cache_size=128, tip_negative=True, seed=0):
        """Fit an optional GDA or Tip-Adapter proposal head from stored labels.

        After ``fit()``, use ``svm_weight=1`` to add this head to FLAME. For a
        standalone refiner, call this directly with ``svm_weight=0`` to avoid
        fitting SVMs. Detection logits are ``original + alpha * svm_weight *
        svm_margin + weight * refiner_margin``. Both heads use the same stored
        examples; the auxiliary head normalizes the selected proposal features.
        ``fit()`` also refreshes an attached refiner after new labels are added.
        """
        from .flame_refiners import ProposalRefiner

        if not math.isfinite(weight) or weight < 0:
            raise ValueError("Refiner weight must be finite and nonnegative")
        if not math.isfinite(svm_weight) or not 0 <= svm_weight <= 1:
            raise ValueError("svm_weight must be between 0 and 1")
        refiner = ProposalRefiner(method, gda_shrinkage=gda_shrinkage, tip_beta=tip_beta,
                                  tip_cache_size=tip_cache_size, tip_negative=tip_negative, seed=seed)
        refiner.fit(self.examples, self.feature_dim, device=self.device)
        self.refiner = refiner
        self.refiner_config = dict(method=method, weight=weight, svm_weight=svm_weight,
                                   gda_shrinkage=gda_shrinkage, tip_beta=tip_beta,
                                   tip_cache_size=tip_cache_size, tip_negative=tip_negative, seed=seed)
        return self

    def fit_box_refiner(self, support, *, ridge=0.01, min_iou=0.3, max_proposals_per_object=4,
                        max_center_shift=0.25, max_log_scale=0.4, strength=0.5):
        """Explicitly fit or replace the shared residual head from cached boxed support.

        ``support`` contains ``(visual_feats, original_proposal_boxes, GT_boxes)``
        per image, all boxes xyxy in pixels. Use the pre-projection features
        from :meth:`proposal_features`, independently of the SVM feature source.
        Yes/no labels alone cannot fit this head. It changes boxes before NMS
        in :meth:`detect` and is saved with the checkpoint. New boxed examples
        refresh it on :meth:`fit` when automatic box refinement is enabled.
        """
        from .flame_boxes import BoxRefiner

        head = BoxRefiner(ridge=ridge, min_iou=min_iou,
                          max_proposals_per_object=max_proposals_per_object,
                          max_center_shift=max_center_shift, max_log_scale=max_log_scale,
                          strength=strength)
        support = list(support)
        head.fit(support, device=self.device)
        if head.weight.shape[0] != self.model.vision_dim + 1:
            raise ValueError("Box refiner requires the model's pre-projection visual features")
        self.box_refiner = head
        self.box_refiner_config = head.config.copy()
        self.box_examples = head.prepare_support(support, device=self.device)
        self._box_examples_dirty = False
        return self

    def refine_boxes(self, visual_feats, boxes):
        """Apply the optional box head to cached proposals, or return original boxes."""
        return boxes if self.box_refiner is None else self.box_refiner(visual_feats, boxes)

    def _rbf_scorer(self, embeds):
        if (self.svm_backend != "torch" or embeds.device.type != "cuda" or embeds.dtype != torch.float32
                or torch.is_autocast_enabled() or len(self.svms) != len(self.queries)):
            return None
        grad = torch.is_grad_enabled()
        if grad and embeds.requires_grad:
            return None

        # Some callers replace heads directly. Track the tensors and their versions
        # so a fitted or edited bank cannot reuse stale device-side weights.
        state, sources = [], []
        for svm in self.svms:
            if svm is None:
                state.append(None)
                continue
            if svm.get("backend") not in (None, "torch"):
                return None
            params = [svm[name] for name in ("mean", "std", "vectors", "coef")]
            if any(t.dtype != torch.float32 or t.is_inference() or (grad and t.requires_grad) for t in params):
                return None
            sources.extend(params)
            state.append((svm["gamma"], svm["bias"], tuple((id(t), t._version) for t in params)))
        key = (embeds.device, tuple(state))
        cache = self._rbf_scorer_cache
        if cache is None or cache[0] != key:
            # Keep the keyed tensors alive so their object IDs cannot be reused.
            cache = (key, RBFScorer(self.svms, embeds.device), sources)
            self._rbf_scorer_cache = cache
        return cache[1]

    def _ape_features(self, embeds):
        if self.ape_indices is not None:
            embeds = embeds[:, self.ape_indices.to(embeds.device)]
            if self.ape_normalize:
                embeds = torch.nn.functional.normalize(embeds, dim=-1)
        return embeds

    def _margins_from_svms(self, embeds, svms):
        embeds = self._ape_features(embeds)
        out = embeds.new_zeros((len(embeds), len(self.queries)))
        for c, svm in enumerate(svms):
            if svm is None:
                continue
            if svm.get("backend") == "rff":
                x = (embeds - svm["mean"].to(embeds.device)) / svm["std"].to(embeds.device)
                features = torch.cos(x @ svm["frequencies"].to(embeds.device)
                                     + svm["phases"].to(embeds.device))
                margin = features @ svm["coef"].to(embeds.device) + svm["bias"]
            else:
                margin = rbf_margin(svm, embeds)
            out[:, c] = margin
        return out

    def margins(self, embeds):
        """SVM decision margins ``[P, C]``; zero for queries without a classifier."""
        embeds = self._ape_features(embeds)
        scorer = self._rbf_scorer(embeds)
        if scorer is not None:
            return scorer(embeds)
        out = embeds.new_zeros((len(embeds), len(self.queries)))
        for c, svm in enumerate(self.svms):
            if svm is None:
                continue
            if svm.get("backend") == "rff":
                x = (embeds - svm["mean"].to(embeds.device)) / svm["std"].to(embeds.device)
                features = torch.cos(x @ svm["frequencies"].to(embeds.device)
                                     + svm["phases"].to(embeds.device))
                margin = features @ svm["coef"].to(embeds.device) + svm["bias"]
            else:
                margin = rbf_margin(svm, embeds)
            out[:, c] = margin
        return out

    def scores(self, embeds, logits, objectness, *, visual_feats=None):
        """Score proposals before NMS. A selected visual head requires visual_feats."""
        if self._quality_heads:
            from .flame_quality import deltas

            if "visual" in self._quality_heads and visual_feats is None:
                raise ValueError("Selected visual correction requires visual_feats from proposal_features")
            near, fg = deltas(self, embeds, visual_feats)
            objectness = objectness + near + fg
        return self._class_probability(embeds, logits) * self._objectness_weight(objectness)

    def _class_probability(self, embeds, logits):
        if self.refiner is not None:
            config = self.refiner_config
            correction = (self.alpha * config["svm_weight"] * self.margins(embeds)
                          if config["svm_weight"] else 0)
            if config["weight"]:
                correction = correction + config["weight"] * self.refiner.margins(embeds)
            return torch.sigmoid(logits + correction)
        return torch.sigmoid(logits + self.alpha * self.margins(embeds))

    def _objectness_weight(self, objectness):
        """``sigmoid(objectness) ** objectness_power`` as a column to broadcast over classes."""
        if self.objectness_power == 1:
            return torch.sigmoid(objectness)[:, None]
        return torch.sigmoid(objectness).pow(self.objectness_power)[:, None]

    def detect(self, images, threshold: float = 0.01, top_k: int = 100, nms: float | None = 0.5,
               tta="identity", multi_label: bool | None = None):
        """Return ``(boxes xyxy, scores, labels)`` for one image, or a list of them for a list.

        Refined scores are low in absolute terms: F1 peaked at thresholds of
        0.005-0.02 on both DIOR and Fashionpedia (zero-shot: 0.02-0.05).

        ``tta`` (a :data:`~OWLv2torch.torch_version.flame_tta.VIEW_SETS` name or a
        sequence of views) runs every view, keeps each view's ``top_k`` after NMS,
        maps the boxes back and fuses the views per class by WBF (``model_avg``,
        IoU 0.55), then applies ``threshold`` and ``top_k`` to the fused boxes.
        ``"rot"`` (4 views) on nadir aerial imagery; rotations are off-distribution
        for upright photos (use ``"hflip"`` there, if anything).
        ``multi_label`` overrides the instance's :attr:`multi_label` setting when given.
        """
        from .flame_tta import fuse_views, map_boxes, resolve_views, view_image

        ml = self.multi_label if multi_label is None else bool(multi_label)
        views = resolve_views(tta)
        single = not isinstance(images, (list, tuple))
        images = [images] if single else list(images)
        results = []
        neighbors = self.quality_tuning and "neighbors" in self.quality_tuning["selected"]

        def finish(detections):
            if neighbors:
                from .flame_quality import rerank

                detections = rerank(detections)
            keep = detections[1] >= threshold
            return tuple(t[keep] for t in detections)

        if views == ("identity",):
            for embeds, visual, logits, objectness, boxes in self.proposal_features(images):
                scores = self.scores(self.select_features(embeds, visual), logits, objectness, visual_feats=visual)
                boxes = self.refine_boxes(visual, boxes)
                kept = select_detections(boxes, scores, 0.0 if neighbors else threshold, top_k, nms, multi_label=ml)
                detections = tuple(t.cpu() for t in kept)
                results.append(finish(detections) if neighbors else detections)
            return results[0] if single else results
        for image in images:
            image = _load(image)
            per_view = []
            outputs = self.proposal_features([view_image(view, image) for view in views])
            for view, (embeds, visual, logits, objectness, boxes) in zip(views, outputs):
                scores = self.scores(self.select_features(embeds, visual), logits, objectness, visual_feats=visual)
                boxes = self.refine_boxes(visual, boxes)
                kept_boxes, kept_scores, kept_labels = select_detections(boxes, scores, 0.0, top_k, nms,
                                                                         multi_label=ml)
                per_view.append((map_boxes(view, kept_boxes, image.width, image.height, inverse=True).cpu(),
                                 kept_scores.cpu(), kept_labels.cpu()))
            results.append(finish(fuse_views(per_view, top_k)))
        return results[0] if single else results

    def save(self, path):
        """Save training banks, settings and the box head; :meth:`load` refits classifiers.

        A DINO extractor is not saved: pass the same ``dino=`` to :meth:`load`."""
        torch.save({"queries": self.queries, "alpha": self.alpha,
                    "quality_tuning": self.quality_tuning, "quality_heads": self._quality_heads,
                    "auto_alpha": self._auto_alpha, "alpha_tuning": self.alpha_tuning,
                    "multi_label": self.multi_label, "objectness_power": self.objectness_power,
                    "svm_c": self.svm_c,
                    "svm_backend": self.svm_backend, "n_components": self.n_components,
                    "svm_max_iter": self.svm_max_iter, "svm_seed": self.svm_seed,
                    "svm_tol": self.svm_tol, "svm_cache_size_mb": self.svm_cache_size_mb,
                    "svm_working_set_size": self.svm_working_set_size,
                    "ape_channels": self.ape_channels,
                    "ape_similarity_weight": self.ape_similarity_weight,
                    "ape_source": self.ape_source,
                    "ape_normalize": self.ape_normalize,
                    "refiner_config": self.refiner_config,
                    "box_refiner": self.box_refiner.state_dict() if self.box_refiner is not None else None,
                    "box_refinement": self.box_refinement,
                    "box_refiner_config": self.box_refiner_config,
                    "box_examples": self.box_examples, "box_examples_dirty": self._box_examples_dirty,
                    "feature_source": self.feature_source, "visual_weight": self.visual_weight,
                    "visual_normalize": self.visual_normalize,
                    "dino_weight": self.dino_weight, "dino_pool": self.dino_pool, "dino_dim": self.dino_dim,
                    "sampling_config": self.sampling_config,
                    "examples": self.examples}, path)

    @classmethod
    def load(cls, path, model, **kwargs):
        state = torch.load(path, weights_only=True)
        options = {key: state[key] for key in ("svm_backend", "n_components", "svm_max_iter", "svm_seed",
                                              "svm_tol", "svm_cache_size_mb", "svm_working_set_size",
                                              "ape_channels", "ape_similarity_weight", "ape_source",
                                              "ape_normalize", "feature_source", "visual_weight",
                                              "visual_normalize", "box_refinement", "objectness_power",
                                              "multi_label", "dino_weight", "dino_pool")
                   if key in state}
        # Files predating backend selection were fitted with sklearn.
        options.setdefault("svm_backend", "sklearn")
        options.setdefault("box_refinement", False)
        options.update(kwargs)
        saved_source = state.get("feature_source", "class")
        if options.get("feature_source", "class") != saved_source:
            raise ValueError("Changing checkpoint feature_source requires re-extracting support features")
        if saved_source != "class" and options.get("visual_normalize", True) != state.get("visual_normalize", True):
            raise ValueError("Changing checkpoint visual_normalize requires re-extracting support features")
        alpha_arg = options.pop("alpha", state["alpha"])
        preserve_auto = (
            ("alpha" not in kwargs and state.get("auto_alpha"))
            or (alpha_arg == "auto" and state.get("auto_alpha"))
        )
        if alpha_arg == "auto":
            if not state.get("auto_alpha"):
                raise ValueError(
                    "Checkpoint was not saved with alpha='auto'; pass a numeric alpha or refit from support"
                )
            alpha_arg = state["alpha"]
        flame = cls(model, state["queries"], alpha=alpha_arg, svm_c=state["svm_c"], **options)
        if preserve_auto:
            flame._auto_alpha = True
            flame.alpha_tuning = state.get("alpha_tuning")
        if flame.dino_dim != state.get("dino_dim", 0):
            raise ValueError(f"Saved with a {state.get('dino_dim', 0)}-wide DINO block; pass the same dino= to load "
                             f"(got {flame.dino_dim})")
        flame.examples = state["examples"]
        flame._example_groups = [[-1] * len(chunks) for chunks in flame.examples]
        flame._loaded_without_oof = any(bool(chunks) for chunks in flame.examples)
        flame.sampling_config = state.get("sampling_config")
        flame.box_examples = state.get("box_examples", [])
        flame._box_examples_dirty = state.get("box_examples_dirty", False)
        if state.get("box_refiner") is not None:
            from .flame_boxes import BoxRefiner

            flame.box_refiner = BoxRefiner.from_state_dict(state["box_refiner"])
            if flame.box_refiner.weight.shape[0] != model.vision_dim + 1:
                raise ValueError("Saved box refiner does not match the model's visual feature dimension")
            flame.box_refiner_config = flame.box_refiner.config.copy()
        flame.box_refiner_config = state.get("box_refiner_config", flame.box_refiner_config)
        if kwargs.get("box_refinement") is False:
            flame.box_refiner = None
        config = state.get("refiner_config")
        if config is not None:
            if config["svm_weight"]:
                flame.fit()
            else:
                flame._fit_box_examples()
            flame.fit_refiner(**config)
        else:
            flame.fit()
        flame.quality_tuning = state.get("quality_tuning")
        flame._quality_heads = state.get("quality_heads", {})
        return flame


def select_detections(boxes, scores, threshold: float = 0.01, top_k: int = 100, nms: float | None = 0.5, *,
                      multi_label: bool = False):
    """Select detections from ``scores [P, C]`` via per-class NMS and a global ``top_k`` cap.

    By default (``multi_label=False``), each patch keeps only its highest-scoring
    query before thresholding and NMS. With ``multi_label=True``, a patch may
    emit multiple queries (bounded to ``max(top_k * 10, 1000)`` pre-NMS candidates).
    """
    if multi_label:
        flat = scores.reshape(-1)
        pre_k = min(max(top_k * 10, 1000), flat.numel())
        if pre_k == 0:
            return boxes[:0], scores.new_empty(0), torch.empty(0, dtype=torch.long, device=scores.device)
        vals, idx = torch.topk(flat, pre_k)
        if threshold > 0:
            above = vals >= threshold
            vals, idx = vals[above], idx[above]
        num_classes = scores.shape[1]
        cand_boxes = boxes[idx // num_classes]
        labels = idx % num_classes
        if nms and len(vals):
            keep = batched_nms(cand_boxes, vals, labels, nms)[:top_k]
            return cand_boxes[keep], vals[keep], labels[keep]
        return cand_boxes[:top_k], vals[:top_k], labels[:top_k]
    scores, labels = scores.max(1)
    keep = (scores >= threshold).nonzero()[:, 0]
    if nms:
        keep = keep[batched_nms(boxes[keep], scores[keep], labels[keep], nms)]
    keep = keep[scores[keep].argsort(descending=True)[:top_k]]
    return boxes[keep], scores[keep], labels[keep]


def _marginal_samples(embeds: np.ndarray, scores: np.ndarray, k: int, band: int = 4) -> np.ndarray:
    """Indices of ``k`` diverse proposals among the ``band * k`` best zero-shot scores."""
    from sklearn.cluster import KMeans

    if len(embeds) <= k:
        return np.arange(len(embeds))
    marginal = np.argsort(-scores)[:band * k]
    km = KMeans(n_clusters=k, n_init=4, random_state=0).fit(embeds[marginal])
    picks = []
    for j in range(k):
        members = marginal[km.labels_ == j]
        if len(members):
            picks.append(members[np.linalg.norm(embeds[members] - km.cluster_centers_[j], axis=1).argmin()])
    return np.array(picks)


def _load(image):
    if isinstance(image, (str, Path)):
        image = Image.open(image)
    return image.convert("RGB")
