"""Fine-tune OWLv2 as a text-conditioned detector on a COCO-style dataset.

Unlike ``prototype_train/train.py``, this trainer passes natural-language
queries through the text tower on every step. The resulting checkpoint remains
usable with arbitrary text queries at inference time.
"""

from __future__ import annotations

import argparse
import math
import random
import re
import sys
from collections import Counter, defaultdict
from contextlib import nullcontext
from datetime import datetime
from functools import partial
from pathlib import Path

import mlflow
import torch
from mlflow.exceptions import MlflowException
from peft import LoraConfig, inject_adapter_in_model
from peft.tuners.lora import LoraLayer
from torch import nn
from torch.utils.data import DataLoader, Subset
from torchvision.datasets import CocoDetection
from tqdm import tqdm

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from OWLv2torch.torch_version.owlv2 import OwlV2
from OWLv2torch.torch_version.point_metrics import DEFAULT_POINT_SIGMA
from OWLv2torch.torch_version.text_loss import (
    CLASS_LOSS_CHOICES,
    DEFAULT_MAX_TARGETS,
    batched_text_query_losses,
    compute_text_query_losses,
    pad_text_targets,
    split_ignore_targets,
)
from OWLv2torch.utils.tokenizer import tokenize
from prototype_train.gpu_augment import BatchAugmentor
from prototype_train.train import (
    PSEUDO_IGNORE_KEY,
    AugmentedDetectionDataset,
    aug_collate_fn,
    coco_collate_fn,
    coco_eval,
    configure_mlflow_tracking,
    mlflow_metric_value,
    select_shot_indices,
)


DEFAULT_PROMPT_TEMPLATES = (
    "{name}",
    "a photo of {name}",
)
AERIAL_PROMPT_TEMPLATES = (
    "{name}",
    "a satellite photo of {name}",
    "an aerial photo of {name}",
)

VISION_LORA_TARGETS = (
    "q_proj",
    "k_proj",
    "v_proj",
    "out_proj",
    "mlp.0",
    "mlp.2",
)
PEFT_ADAPTER_NAME = "default"


def _clean_query_text(text: str) -> str:
    return " ".join(text.strip().lower().replace("-", " ").replace("_", " ").split())


def build_prompt_pools(
    class_names: list[str],
    templates: list[str] | tuple[str, ...] = DEFAULT_PROMPT_TEMPLATES,
) -> list[list[str]]:
    """Build prompt variants, treating comma-separated category names as aliases."""
    if not templates:
        raise ValueError("At least one prompt template is required")
    pools = []
    invalid_templates = [template for template in templates if "{name}" not in template]
    if invalid_templates:
        raise ValueError(
            f"Prompt templates must contain a '{{name}}' placeholder: {invalid_templates}"
        )
    for class_name in class_names:
        full_name = _clean_query_text(class_name)
        aliases = [_clean_query_text(alias) for alias in class_name.split(",")]
        names = list(dict.fromkeys([full_name, *filter(None, aliases)]))
        prompts = []
        for template in templates:
            try:
                variants = [_clean_query_text(template.format(name=name)) for name in names]
            except (KeyError, IndexError) as exc:
                raise ValueError(
                    f"Prompt template {template!r} must use a '{{name}}' placeholder"
                ) from exc
            prompts.extend(variant for variant in variants if variant)
        prompts = list(dict.fromkeys(prompts))
        if not prompts:
            raise ValueError(f"No prompts could be built for class {class_name!r}")
        pools.append(prompts)
    return pools


def drop_categories_by_name(
    coco, category_ids: list[int], excluded: list[str]
) -> tuple[list[int], list[str]]:
    """Remove categories whose name matches ``excluded``, order otherwise preserved.

    Matching is on the cleaned full category name, so a multi-alias category such
    as ``"shirt, blouse"`` must be named in full. An unmatched entry raises rather
    than silently keeping the class it was meant to drop.
    """
    wanted = {_clean_query_text(name) for name in excluded}
    cleaned_by_id = {
        category_id: _clean_query_text(coco.cats[category_id]["name"])
        for category_id in category_ids
    }
    unmatched = sorted(wanted - set(cleaned_by_id.values()))
    if unmatched:
        available = ", ".join(sorted(cleaned_by_id.values()))
        raise ValueError(
            f"--exclude-class-names did not match any category: {unmatched}. "
            f"Available: {available}"
        )
    kept = [
        category_id
        for category_id in category_ids
        if cleaned_by_id[category_id] not in wanted
    ]
    if not kept:
        raise ValueError("--exclude-class-names removed every category")
    dropped = [
        cleaned_by_id[category_id]
        for category_id in category_ids
        if cleaned_by_id[category_id] in wanted
    ]
    return kept, dropped


def apply_pseudo_label_thresholds(
    coco, label_threshold: float, ignore_threshold: float | None
) -> Counter:
    """Split scored pseudo-label annotations into targets, ignore boxes and background.

    Works in place on the loaded COCO index so the dataset, shot selection and
    stream statistics all see the same annotations. Unscored annotations are human
    labels and pass through untouched, which lets one file mix both.
    """
    counts: Counter[str] = Counter()
    kept = []
    for annotation in coco.dataset["annotations"]:
        score = annotation.get("score")
        if score is None:
            counts["human"] += 1
        elif score >= label_threshold:
            counts["target"] += 1
        elif ignore_threshold is not None and score >= ignore_threshold:
            annotation[PSEUDO_IGNORE_KEY] = True
            counts["ignore"] += 1
        else:
            counts["dropped"] += 1
            continue
        kept.append(annotation)
    if not counts["target"] + counts["ignore"] + counts["dropped"]:
        raise ValueError(
            "--pseudo-label-threshold was given, but no training annotation carries a 'score'"
        )
    coco.dataset["annotations"] = kept
    coco.createIndex()
    return counts


def estimate_pseudo_label_recall(
    coco, category_id_to_label: dict[int, int], num_labels: int
) -> tuple[list[float | None], set[int]]:
    """Per-label recall of the pseudo-label targets, estimated without held-out labels.

    Compares each label's target density on pseudo-labelled images with its density
    on the human-labelled ones (images holding any unscored annotation). Shots are
    drawn per class, so the human density is biased and the estimate is rough for
    common classes, but it reliably finds the classes the teacher barely labels: on
    DIOR it matched the true recall within 0.03 for every class below 0.25. Run after
    :func:`apply_pseudo_label_thresholds`. Returns the recall per label (``None``
    without human labels to compare against) and the pseudo-labelled image ids.
    """
    human_images = {a["image_id"] for a in coco.dataset["annotations"] if "score" not in a}
    pseudo_images = set(coco.getImgIds()) - human_images
    if not human_images or not pseudo_images:
        raise ValueError(
            "Estimating pseudo-label recall needs both human-labelled images "
            "(unscored annotations) and pseudo-labelled ones"
        )
    human_counts = [0] * num_labels
    target_counts = [0] * num_labels
    for annotation in coco.dataset["annotations"]:
        label = category_id_to_label.get(annotation["category_id"])
        if label is None or annotation.get(PSEUDO_IGNORE_KEY):
            continue
        if "score" in annotation:
            target_counts[label] += 1
        else:
            human_counts[label] += 1
    recall = [
        (targets / len(pseudo_images)) / (human / len(human_images)) if human else None
        for targets, human in zip(target_counts, human_counts)
    ]
    return recall, pseudo_images


def build_label_space(
    coco, category_ids: list[int], merge_specs: list[str]
) -> tuple[list[str], dict[int, int], list[tuple[list[str], str]]]:
    """Map category ids onto query indices, optionally merging groups of categories.

    Without ``merge_specs`` this is the identity: one query per category, in the
    order of ``category_ids``. Each spec is ``source+source[+...]=target``, whose
    sources are matched against cleaned category names exactly as
    ``--exclude-class-names`` does. ``+`` separates sources rather than ``,``
    because a comma is already the alias separator inside a single category name
    (Fashionpedia's ``"shirt, blouse"``).

    Merging maps several category ids onto one query index. Unlike dropping a
    category, every box stays supervised -- which is the whole point for a lateral
    pair, where dropping one side would leave visually identical objects labelled
    on one side and unlabelled on the other.

    The merged class takes the position of its first source, and a target naming
    a category that is being kept merges into that category rather than creating
    a second query with the same text.
    """
    cleaned_by_id = {
        category_id: _clean_query_text(coco.cats[category_id]["name"])
        for category_id in category_ids
    }
    available = set(cleaned_by_id.values())

    target_by_source: dict[str, str] = {}
    merges: list[tuple[list[str], str]] = []
    for spec in merge_specs:
        sources_text, separator, target = spec.partition("=")
        target = target.strip()
        if not separator or not target:
            raise ValueError(
                f"--merge-class-names entry {spec!r} is not of the form "
                "'source+source=target'"
            )
        sources = [
            cleaned
            for cleaned in (_clean_query_text(part) for part in sources_text.split("+"))
            if cleaned
        ]
        if len(sources) < 2:
            raise ValueError(
                f"--merge-class-names entry {spec!r} needs at least two source "
                "classes separated by '+'"
            )
        for source in sources:
            if source not in available:
                raise ValueError(
                    f"--merge-class-names source {source!r} did not match any "
                    f"category. Available: {', '.join(sorted(available))}"
                )
            if source in target_by_source:
                raise ValueError(
                    f"--merge-class-names maps {source!r} into both "
                    f"{target_by_source[source]!r} and {target!r}"
                )
            target_by_source[source] = target
        merges.append((sources, target))

    class_names: list[str] = []
    label_by_name: dict[str, int] = {}
    category_id_to_label: dict[int, int] = {}
    for category_id in category_ids:
        name = target_by_source.get(
            cleaned_by_id[category_id], coco.cats[category_id]["name"]
        )
        key = _clean_query_text(name)
        if key not in label_by_name:
            label_by_name[key] = len(class_names)
            class_names.append(name)
        category_id_to_label[category_id] = label_by_name[key]
    return class_names, category_id_to_label, merges


def sample_prompt_set(
    prompt_pools: list[list[str]], generator: random.Random
) -> list[str]:
    """Choose one independently sampled phrase for each class/query index."""
    return [generator.choice(pool) for pool in prompt_pools]


def build_classification_weights(
    class_names: list[str], specs: list[str]
) -> torch.Tensor:
    """Resolve repeatable ``NAME=WEIGHT`` entries against the training queries."""
    weights = torch.ones(len(class_names), dtype=torch.float32)
    label_by_name = {_clean_query_text(name): index for index, name in enumerate(class_names)}
    for spec in specs:
        name, separator, raw_weight = spec.rpartition("=")
        cleaned = _clean_query_text(name)
        if not separator or not cleaned:
            raise ValueError(
                f"--classification-class-weight {spec!r} must be NAME=WEIGHT"
            )
        if cleaned not in label_by_name:
            raise ValueError(
                f"Classification weight name {name!r} did not match a training "
                f"class. Available: {', '.join(class_names)}"
            )
        try:
            weight = float(raw_weight)
        except ValueError as exc:
            raise ValueError(f"Invalid class weight in {spec!r}") from exc
        if weight < 0:
            raise ValueError(f"Class weight must be non-negative, got {weight}")
        weights[label_by_name[cleaned]] = weight
    return weights


class EpochSeededDataset(torch.utils.data.Dataset):
    """Reset each persistent worker's augmentation RNG on its first sample per epoch."""

    def __init__(self, dataset):
        self.dataset = dataset
        self.base_seed = None

    def __len__(self):
        return len(self.dataset)

    def __getitem__(self, key):
        base_seed, index = key
        if self.base_seed != base_seed:
            seed = base_seed + torch.utils.data.get_worker_info().id
            torch.default_generator.manual_seed(seed)
            random.seed(seed)
            self.base_seed = base_seed
        return self.dataset[index]


class TextQueryDetector(nn.Module):
    """OWLv2 wrapper with fixed evaluation prompts and variable training prompts."""

    def __init__(self, owl: OwlV2, evaluation_prompts: list[str]):
        super().__init__()
        if not evaluation_prompts:
            raise ValueError("At least one evaluation prompt is required")
        self.owl = owl
        self.num_queries = len(evaluation_prompts)
        token_ids = tokenize(evaluation_prompts, context_length=16, truncate=True)
        self.register_buffer("evaluation_token_ids", token_ids, persistent=False)

    def tokenize_prompts(self, prompts: list[str], device: torch.device) -> torch.Tensor:
        if len(prompts) != self.num_queries:
            raise ValueError(
                f"Expected {self.num_queries} prompts, got {len(prompts)}"
            )
        token_ids = tokenize(prompts, context_length=16, truncate=True)
        if device.type == "cuda":
            # A pageable host-to-device copy waits for the stream to drain.
            token_ids = token_ids.pin_memory()
        return token_ids.to(device, non_blocking=True)

    def forward(self, pixel_values: torch.Tensor, prompts: list[str] | None = None, targets=None):
        if prompts is None:
            token_ids = self.evaluation_token_ids
        else:
            token_ids = self.tokenize_prompts(prompts, pixel_values.device)
        attention_mask = token_ids == 0
        keep_idx = prune_force = None
        self.aux_loss = None
        pruning = self.owl.vision_model.encoder.active_prune() is not None
        key_bias = None
        if self.training and targets is not None and getattr(self, "token_keep", 1.0) < 1.0:
            keep_idx = self.choose_tokens(targets, pixel_values.device)
            if getattr(self, "token_density_bias", False):
                keep_idx, key_bias = keep_idx
        if self.training and targets is not None and pruning:
            prune_force = self.gt_token_mask(targets, pixel_values.device, self.prune_target_dilate)
        outputs = self.owl.forward_object_detection(
            pixel_values, token_ids, attention_mask, keep_idx=keep_idx, prune_force=prune_force,
            key_bias=key_bias,
        )
        if prune_force is not None:
            scores = self.owl.vision_model.prune_aux[0]
            self.aux_loss = torch.nn.functional.binary_cross_entropy_with_logits(scores, prune_force)
        return outputs

    def gt_token_mask(self, targets, device, dilate):
        """[B, P*P] float mask of patches within ``dilate`` patches of a GT centre."""
        P = self.owl.sqrt_num_patches
        grid = torch.zeros(len(targets), 1, P, P, device=device)
        for i, target in enumerate(targets):
            boxes = target["boxes"]
            if len(boxes):
                centre = (boxes[:, :2].to(device) * P).long().clamp_(0, P - 1)
                grid[i, 0, centre[:, 1], centre[:, 0]] = 1.0
        if dilate > 0:
            grid = torch.nn.functional.max_pool2d(grid, 2 * dilate + 1, 1, dilate)
        return grid.flatten(1)

    def choose_tokens(self, targets, device):
        """Keep every patch within ``token_keep_dilate`` patches of a GT centre, then
        random others up to ``token_keep`` of the grid (fixed count per image).

        ``token_mode == "crop"`` keeps a random contiguous square sub-grid instead
        and removes (in place) the targets whose centres fall outside it."""
        P = self.owl.sqrt_num_patches
        if getattr(self, "token_mode", "scatter") == "crop":
            side = max(1, round(self.token_keep ** 0.5 * P))
            offsets = torch.randint(0, P - side + 1, (len(targets), 2))
            local = torch.arange(side, device=device)
            for i, target in enumerate(targets):
                r0, c0 = offsets[i].tolist()
                boxes = target["boxes"]
                if len(boxes):
                    centre = boxes[:, :2] * P
                    inside = (
                        (centre[:, 0] >= c0) & (centre[:, 0] < c0 + side)
                        & (centre[:, 1] >= r0) & (centre[:, 1] < r0 + side)
                    )
                    for key in ("boxes", "labels"):
                        target[key] = target[key][inside.to(target[key].device)]
            rows = offsets[:, 0].to(device)[:, None, None] + local[None, :, None]
            cols = offsets[:, 1].to(device)[:, None, None] + local[None, None, :]
            return (rows * P + cols).flatten(1)
        M = max(1, round(self.token_keep * P * P))
        grid = torch.zeros(len(targets), 1, P, P, device=device)
        for i, target in enumerate(targets):
            boxes = target["boxes"]
            if len(boxes):
                centre = (boxes[:, :2].to(device) * P).long().clamp_(0, P - 1)
                grid[i, 0, centre[:, 1], centre[:, 0]] = 1.0
        r = self.token_keep_dilate
        if r > 0:
            grid = torch.nn.functional.max_pool2d(grid, 2 * r + 1, 1, r)
        priority = grid.flatten(1) * 2 + torch.rand(len(targets), P * P, device=device)
        keep_idx = priority.topk(M, dim=1).indices.sort(dim=1).values
        if not getattr(self, "token_density_bias", False):
            return keep_idx
        # Each kept background token stands in for the dropped ones: weight its key by
        # (background tokens) / (kept background tokens), as proportional attention does.
        forced = grid.flatten(1).gather(1, keep_idx) > 0
        num_forced = forced.sum(1, keepdim=True).float()
        ratio = (P * P - num_forced) / (M - num_forced).clamp_min(1)
        bias = torch.where(forced, torch.zeros_like(ratio), ratio.clamp_min(1).log())
        return keep_idx, torch.cat([torch.zeros_like(bias[:, :1]), bias], 1)


def _vision_lora_target_name(layer_index: int, target: str) -> str:
    path = f"self_attn.{target}" if target in VISION_LORA_TARGETS[:4] else target
    return f"vision_model.encoder.layers.{layer_index}.{path}"


def _vision_lora_target_names(config: dict) -> list[str]:
    """Expand the checkpoint topology to exact PEFT target-module names."""
    return [
        _vision_lora_target_name(layer_index, target)
        for layer_index in config["layer_indices"]
        for target in config["targets"]
    ]


def _get_vision_lora_layer(model: OwlV2, target_name: str) -> LoraLayer:
    layer = model.get_submodule(target_name)
    if not isinstance(layer, LoraLayer) or PEFT_ADAPTER_NAME not in layer.lora_A:
        raise RuntimeError(f"Vision target {target_name!r} has no PEFT LoRA adapter")
    return layer


def _vision_lora_parameters(model: OwlV2, config: dict) -> list[nn.Parameter]:
    parameters = []
    for target_name in _vision_lora_target_names(config):
        layer = _get_vision_lora_layer(model, target_name)
        parameters.extend(layer.lora_A[PEFT_ADAPTER_NAME].parameters())
        parameters.extend(layer.lora_B[PEFT_ADAPTER_NAME].parameters())
    return parameters


def _lora_signature(config: dict) -> tuple:
    """Fields that determine the adapter modules and checkpoint key order."""
    return (
        tuple(config["layer_indices"]),
        tuple(config["targets"]),
        int(config["rank"]),
        float(config["alpha"]),
        float(config["dropout"]),
    )


def vision_lora_config_from_args(model: OwlV2, args) -> dict | None:
    """Resolve CLI placement/count settings to exact vision layer indices."""
    block_count = getattr(args, "vision_lora_blocks", 0)
    if block_count < 0:
        raise ValueError("vision_lora_blocks must be non-negative")
    if block_count == 0:
        return None

    layers = model.vision_model.encoder.layers
    if block_count > len(layers):
        raise ValueError(
            f"vision_lora_blocks must be in [0, {len(layers)}], got {block_count}"
        )
    placement = getattr(args, "vision_lora_placement", "last")
    if placement not in {"first", "last"}:
        raise ValueError(f"Unsupported vision LoRA placement {placement!r}")
    targets = list(getattr(args, "vision_lora_targets", ("q_proj", "v_proj")))
    if not targets:
        raise ValueError("vision_lora_targets must not be empty when LoRA is enabled")
    invalid_targets = sorted(set(targets) - set(VISION_LORA_TARGETS))
    if invalid_targets:
        raise ValueError(
            f"Unsupported vision LoRA targets {invalid_targets}; "
            f"choose from {list(VISION_LORA_TARGETS)}"
        )
    if len(set(targets)) != len(targets):
        raise ValueError(f"vision_lora_targets contains duplicates: {targets}")

    rank = getattr(args, "vision_lora_rank", 8)
    alpha = getattr(args, "vision_lora_alpha", 8.0)
    dropout = getattr(args, "vision_lora_dropout", 0.0)
    learning_rate = getattr(args, "vision_lora_learning_rate", 1e-4)
    if rank <= 0:
        raise ValueError("vision_lora_rank must be positive when LoRA is enabled")
    if not math.isfinite(alpha) or alpha <= 0:
        raise ValueError("vision_lora_alpha must be positive when LoRA is enabled")
    if not math.isfinite(dropout) or not 0.0 <= dropout < 1.0:
        raise ValueError("vision_lora_dropout must be in [0, 1) when LoRA is enabled")
    if not math.isfinite(learning_rate) or learning_rate <= 0:
        raise ValueError(
            "vision_lora_learning_rate must be positive when LoRA is enabled"
        )

    if placement == "first":
        layer_indices = list(range(block_count))
    else:
        layer_indices = list(range(len(layers) - block_count, len(layers)))
    return {
        "placement": placement,
        "block_count": block_count,
        "layer_indices": layer_indices,
        "targets": targets,
        "rank": rank,
        "alpha": float(alpha),
        "dropout": float(dropout),
        "learning_rate": float(learning_rate),
        "full_vision_blocks": getattr(args, "vision_blocks", 0),
    }


def get_vision_lora_config(model: OwlV2) -> dict | None:
    """Return the active adapter topology, if this model has one."""
    config = getattr(model, "_vision_lora_config", None)
    return dict(config) if config is not None else None


def inject_vision_lora(model: OwlV2, config: dict) -> dict:
    """Inject the exact adapter topology stored in ``config`` with PEFT."""
    layers = model.vision_model.encoder.layers
    layer_indices = list(config.get("layer_indices") or [])
    targets = list(config.get("targets") or [])
    rank = int(config.get("rank", 0))
    alpha = float(config.get("alpha", 0.0))
    dropout = float(config.get("dropout", 0.0))
    invalid_indices = [index for index in layer_indices if not 0 <= index < len(layers)]
    invalid_targets = sorted(set(targets) - set(VISION_LORA_TARGETS))
    if (
        not layer_indices
        or invalid_indices
        or len(set(layer_indices)) != len(layer_indices)
    ):
        raise ValueError(f"Invalid vision LoRA layer indices: {layer_indices}")
    if not targets or invalid_targets or len(set(targets)) != len(targets):
        raise ValueError(f"Invalid vision LoRA targets: {targets}")
    if (
        rank <= 0
        or not math.isfinite(alpha)
        or alpha <= 0
        or not math.isfinite(dropout)
        or not 0.0 <= dropout < 1.0
    ):
        raise ValueError(
            f"Invalid vision LoRA rank/alpha/dropout: {rank}/{alpha}/{dropout}"
        )

    active = get_vision_lora_config(model)
    if active is not None:
        if _lora_signature(active) != _lora_signature(config):
            raise ValueError(
                "Model already has a different vision LoRA topology: "
                f"active={active}, requested={config}"
            )
        return active

    target_names = _vision_lora_target_names(
        {"layer_indices": layer_indices, "targets": targets}
    )
    for target_name in target_names:
        target_module = model.get_submodule(target_name)
        if not isinstance(target_module, nn.Linear):
            raise TypeError(
                f"Vision target {target_name!r} is {type(target_module).__name__}, "
                "expected nn.Linear"
            )
    injected = inject_adapter_in_model(
        LoraConfig(
            r=rank,
            lora_alpha=alpha,
            lora_dropout=dropout,
            bias="none",
            target_modules=target_names,
        ),
        model,
        adapter_name=PEFT_ADAPTER_NAME,
    )
    if injected is not model:
        raise RuntimeError("PEFT adapter injection unexpectedly replaced the OwlV2 model")

    resolved = {
        "placement": config.get("placement", "custom"),
        "block_count": int(config.get("block_count", len(layer_indices))),
        "layer_indices": layer_indices,
        "targets": targets,
        "rank": rank,
        "alpha": alpha,
        "dropout": dropout,
        "learning_rate": config.get("learning_rate"),
        "full_vision_blocks": int(config.get("full_vision_blocks", 0)),
    }
    model._vision_lora_config = resolved
    return dict(resolved)


def merge_vision_lora(model: OwlV2) -> dict:
    """Safely merge every PEFT adapter and restore plain linear layers."""
    config = get_vision_lora_config(model)
    if config is None:
        raise ValueError("Model has no vision LoRA adapters to merge")
    for target_name in _vision_lora_target_names(config):
        adapted = _get_vision_lora_layer(model, target_name)
        adapted.merge(safe_merge=True, adapter_names=[PEFT_ADAPTER_NAME])
        parent_name, child_name = target_name.rsplit(".", 1)
        setattr(model.get_submodule(parent_name), child_name, adapted.get_base_layer())
    delattr(model, "_vision_lora_config")
    delattr(model, "peft_config")
    return config


def vision_lora_delta_ratios(model: OwlV2) -> dict[str, float]:
    """Compute ``||delta W|| / ||W||`` for each active adapter target."""
    config = get_vision_lora_config(model)
    if config is None:
        return {}
    ratios = {}
    with torch.no_grad():
        for layer_index in config["layer_indices"]:
            for target in config["targets"]:
                adapted = _get_vision_lora_layer(
                    model, _vision_lora_target_name(layer_index, target)
                )
                delta_norm = adapted.get_delta_weight(PEFT_ADAPTER_NAME).float().norm()
                base_norm = adapted.get_base_layer().weight.float().norm().clamp_min(
                    torch.finfo(torch.float32).tiny
                )
                ratios[f"layer_{layer_index}/{target}"] = float(
                    delta_norm / base_norm
                )
    return ratios


def configure_trainable_parameter_groups(model: OwlV2, args) -> list[dict]:
    """Freeze the base model, then enable the requested domain-adaptation modules."""
    vision_layers = model.vision_model.encoder.layers
    requested_lora = vision_lora_config_from_args(model, args)
    active_lora = get_vision_lora_config(model)
    if requested_lora is not None:
        if active_lora is None:
            active_lora = inject_vision_lora(model, requested_lora)
        elif _lora_signature(active_lora) != _lora_signature(requested_lora):
            raise ValueError(
                "The checkpoint and requested vision LoRA topologies differ: "
                f"checkpoint={active_lora}, requested={requested_lora}"
            )
        active_lora.update(
            learning_rate=requested_lora["learning_rate"],
            full_vision_blocks=requested_lora["full_vision_blocks"],
        )
        model._vision_lora_config = active_lora

    if not 0 <= args.vision_blocks <= len(vision_layers):
        raise ValueError(
            f"vision_blocks must be in [0, {len(vision_layers)}], got {args.vision_blocks}"
        )
    full_layer_indices = set(
        range(len(vision_layers) - args.vision_blocks, len(vision_layers))
    )
    lora_layer_indices = set((active_lora or {}).get("layer_indices", []))
    overlap = sorted(full_layer_indices & lora_layer_indices)
    if overlap:
        raise ValueError(
            "Full vision tuning and LoRA cannot target the same blocks in this phase; "
            f"overlapping layer indices: {overlap}"
        )

    for parameter in model.parameters():
        parameter.requires_grad_(False)

    groups = []

    def add_group(name: str, module: nn.Module, learning_rate: float):
        parameters = list(module.parameters())
        for parameter in parameters:
            parameter.requires_grad_(True)
        if parameters:
            groups.append({"params": parameters, "lr": learning_rate, "name": name})

    def add_parameters(name: str, parameters, learning_rate: float):
        parameters = list(parameters)
        for parameter in parameters:
            parameter.requires_grad_(True)
        if parameters:
            groups.append({"params": parameters, "lr": learning_rate, "name": name})

    add_group("class_head", model.class_head, args.head_learning_rate)
    if model.point_slot_head is not None:
        add_group(
            "point_slot_head",
            model.point_slot_head,
            args.point_slot_learning_rate or args.head_learning_rate,
        )
    if args.train_box_head:
        add_group("box_head", model.box_head, args.head_learning_rate)
    if args.train_objectness_head:
        add_group("objectness_head", model.objectness_head, args.head_learning_rate)

    if args.vision_blocks:
        add_group(
            "vision_blocks",
            nn.ModuleList(vision_layers[-args.vision_blocks :]),
            args.vision_learning_rate,
        )
    if args.vision_blocks or requested_lora is not None:
        add_group(
            "vision_post_norm",
            model.vision_model.post_layernorm,
            args.vision_learning_rate,
        )
        add_group("detection_layer_norm", model.layer_norm, args.vision_learning_rate)

    if requested_lora is not None:
        add_parameters(
            "vision_lora",
            _vision_lora_parameters(model, requested_lora),
            requested_lora["learning_rate"],
        )

    text_layers = model.text_model.encoder.layers
    if not 0 <= args.text_blocks <= len(text_layers):
        raise ValueError(
            f"text_blocks must be in [0, {len(text_layers)}], got {args.text_blocks}"
        )
    if args.text_blocks:
        add_group(
            "text_blocks",
            nn.ModuleList(text_layers[-args.text_blocks :]),
            args.text_learning_rate,
        )
        add_group("text_final_norm", model.text_model.final_layer_norm, args.text_learning_rate)
        add_group("text_projection", model.text_projection, args.text_learning_rate)

    return groups


def log_metrics(metrics: dict[str, float], step: int | None = None) -> None:
    """Log metrics, treating a failing tracking store as non-fatal.

    The SQLite store raises ``database is locked`` when a concurrent run holds the
    write lock. The per-step call site runs thousands of times, so letting that
    propagate takes down a multi-hour run to save a single metric point.
    """
    try:
        mlflow.log_metrics(metrics, step=step)
    except MlflowException as error:
        print(f"Skipped MLflow metrics at step {step}: {error}", file=sys.stderr)


def log_eval_metrics(metrics, prefix: str, step: int | None = None) -> None:
    """Log the scalar entries of a torchmetrics result, skipping per-class tensors."""
    scalars = {
        f"{prefix}{key}": mlflow_metric_value(value)
        for key, value in metrics.items()
        if not (hasattr(value, "numel") and value.numel() != 1)
    }
    log_metrics(scalars, step=step)


def log_per_class_ap(
    metrics, class_names: list[str], prefix: str, step: int | None = None
) -> None:
    """Log per-class AP and AR@100 under ``<prefix>ap/<class>``.

    A no-op unless the evaluation was run with class metrics enabled, in which
    case ``map_per_class`` is a scalar -1 rather than a per-class tensor. Point
    AP reports recall at its per-image cap as ``mar_per_class``; it is logged
    under the same ``ar_100`` key.
    """
    per_class = metrics.get("map_per_class")
    if per_class is None or per_class.numel() <= 1:
        return
    recalls = metrics.get("mar_100_per_class", metrics.get("mar_per_class"))
    scalars = {}
    for label, ap, recall in zip(metrics["classes"].tolist(), per_class, recalls):
        label = int(label)
        name = class_names[label] if label < len(class_names) else f"label {label}"
        key = re.sub(r"[^0-9A-Za-z_.-]+", "_", name)
        scalars[f"{prefix}ap/{key}"] = float(ap)
        scalars[f"{prefix}ar_100/{key}"] = float(recall)
    log_metrics(scalars, step=step)


def evaluation_prompts(class_names: list[str], template: str) -> list[str]:
    if "{name}" not in template:
        raise ValueError("The evaluation prompt template must contain a '{name}' placeholder")
    return [_clean_query_text(template.format(name=_clean_query_text(name))) for name in class_names]


def save_checkpoint(
    path: Path,
    model: OwlV2,
    class_names: list[str],
    eval_prompts: list[str],
    args,
    *,
    epoch: int,
    map_value: float | None,
    training_state: dict | None = None,
    ontology_metadata: dict | None = None,
) -> None:
    """Save a small trainable-parameter delta unless ``--save-full-model`` is set.

    ``training_state`` holds everything ``--resume`` needs beyond the weights.
    Only ``last.pth`` carries it: the AdamW moments alone are twice the size of
    the trainable delta, and nothing but ``--resume`` ever reads them.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    vision_lora = get_vision_lora_config(model)
    if args.save_full_model:
        model_state = {name: value.detach().cpu() for name, value in model.state_dict().items()}
        checkpoint_format = (
            "owlv2-text-finetune-lora-full-v1"
            if vision_lora is not None
            else "owlv2-text-finetune-full-v1"
        )
    else:
        trainable_names = {
            name for name, parameter in model.named_parameters() if parameter.requires_grad
        }
        if vision_lora is not None:
            lora_parameter_ids = {
                id(parameter)
                for parameter in _vision_lora_parameters(model, vision_lora)
            }
            trainable_names.update(
                name
                for name, parameter in model.named_parameters()
                if id(parameter) in lora_parameter_ids
            )
        model_state = {
            name: value.detach().cpu()
            for name, value in model.state_dict().items()
            if name in trainable_names
        }
        checkpoint_format = (
            "owlv2-text-finetune-lora-delta-v1"
            if vision_lora is not None
            else "owlv2-text-finetune-delta-v1"
        )
    torch.save(
        {
            "format": checkpoint_format,
            "model_type": args.model_type,
            "model_state_dict": model_state,
            "class_names": class_names,
            "evaluation_prompts": eval_prompts,
            "epoch": epoch,
            "map": map_value,
            "config": vars(args),
            "vision_lora": vision_lora,
            "point_slot_grid": model.point_slot_grid,
            "training_ontology": ontology_metadata,
            "training_state": training_state,
        },
        path,
    )


def apply_text_checkpoint(model: OwlV2, checkpoint: dict) -> dict:
    """Load an already-read checkpoint's weights into ``model``."""
    checkpoint_format = checkpoint.get("format")
    full_formats = {
        "owlv2-text-finetune-full-v1",
        "owlv2-text-finetune-lora-full-v1",
    }
    delta_formats = {
        "owlv2-text-finetune-delta-v1",
        "owlv2-text-finetune-lora-delta-v1",
    }
    if checkpoint_format not in full_formats | delta_formats:
        raise ValueError(
            f"Unsupported checkpoint format {checkpoint_format!r}; expected one of "
            f"{sorted(full_formats | delta_formats)}"
        )
    vision_lora = checkpoint.get("vision_lora")
    if checkpoint_format.startswith("owlv2-text-finetune-lora-"):
        if not isinstance(vision_lora, dict):
            raise ValueError(
                f"Adapter checkpoint {checkpoint_format!r} has no vision_lora config"
            )
        inject_vision_lora(model, vision_lora)
    elif vision_lora is not None:
        # Accept transitional checkpoints that stored adapter metadata before
        # adopting the explicit LoRA format names.
        inject_vision_lora(model, vision_lora)
    point_slot_grid = checkpoint.get("point_slot_grid", 1)
    if point_slot_grid > 1:
        model.enable_point_slots(point_slot_grid)

    incompatible = model.load_state_dict(
        checkpoint["model_state_dict"],
        strict=checkpoint_format in full_formats,
    )
    # Token-scorer weights are loaded after enable_token_pruning() recreates the scorer.
    unexpected = [key for key in incompatible.unexpected_keys if "token_scorer." not in key]
    if checkpoint_format in delta_formats and unexpected:
        raise RuntimeError(f"Unexpected checkpoint keys: {unexpected}")
    model.fine_tuned = True
    model.class_head.constant_logit_scale = None
    return checkpoint


def load_text_checkpoint(model: OwlV2, checkpoint_path: str | Path) -> dict:
    """Load either a full or delta checkpoint produced by this trainer."""
    return apply_text_checkpoint(
        model, torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    )


def export_merged_lora_checkpoint(
    checkpoint_path: str | Path, output_path: str | Path
) -> dict:
    """Export an adapter checkpoint as a full checkpoint with plain linear layers."""
    checkpoint_path = Path(checkpoint_path)
    output_path = Path(output_path)
    if checkpoint_path.resolve() == output_path.resolve():
        raise ValueError("The merged output must not overwrite its source checkpoint")
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    model_type = checkpoint.get("model_type")
    if model_type not in {"base", "large"}:
        raise ValueError(f"Checkpoint has invalid model_type={model_type!r}")

    model = OwlV2(model_type)
    apply_text_checkpoint(model, checkpoint)
    merged_lora = merge_vision_lora(model)
    merged_checkpoint = dict(checkpoint)
    merged_checkpoint.update(
        {
            "format": "owlv2-text-finetune-full-v1",
            "model_state_dict": {
                name: value.detach().cpu()
                for name, value in model.state_dict().items()
            },
            "vision_lora": None,
            "merged_vision_lora": merged_lora,
            "training_state": None,
        }
    )
    merged_config = dict(checkpoint.get("config") or {})
    merged_config["vision_lora_blocks"] = 0
    merged_config["save_full_model"] = True
    merged_checkpoint["config"] = merged_config
    output_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(merged_checkpoint, output_path)
    return merged_checkpoint


# Changing any of these makes a resumed run neither a continuation of the old one
# nor a clean new one, and the failure is silent: the optimizer state is keyed by
# parameter position, the scheduler by step count, and the learning rates live in
# the restored optimizer state, so a changed --vision-learning-rate is ignored
# rather than applied.
RESUME_CRITICAL_ARGS = (
    "cache_aug_epochs",
    "model_type",
    "vision_blocks",
    "vision_lora_blocks",
    "vision_lora_placement",
    "vision_lora_targets",
    "vision_lora_rank",
    "vision_lora_alpha",
    "vision_lora_dropout",
    "vision_lora_learning_rate",
    "text_blocks",
    "train_box_head",
    "train_objectness_head",
    "point_slot_grid",
    "point_max_size",
    "head_learning_rate",
    "vision_learning_rate",
    "text_learning_rate",
    "weight_decay",
    "batch_size",
    "grad_accum_steps",
    "max_steps",
    "epochs",
    "warmup_steps",
    "seed",
    "shots_per_class",
    "amp",
    "fp16_accumulation",
    "attention_bwd_fp16_accumulation",
    "mosaic_no_aug_steps",
    "mosaic_mode",
    "scale_augment",
    "right_angle_rotations",
    "horizontal_flip_prob",
    "vertical_flip_prob",
    "category_stream_fraction",
    "prompt_profile",
    "prompt_templates",
    "eval_prompt_template",
    "classification_class_weights",
    "pseudo_label_threshold",
    "pseudo_ignore_threshold",
    "pseudo_ignore_iou",
    "pseudo_negative_min_recall",
)


def check_resume_compatibility(
    checkpoint: dict, args, class_names: list[str] | None = None
) -> None:
    """Reject a resume whose configuration differs from the run being continued.

    The class set is only compared when ``class_names`` is supplied, so the
    argument comparison can run before the tracking run is opened: a rejected
    resume should not mark the run it was going to continue as failed.
    """
    saved = checkpoint.get("config") or {}
    mismatches = [
        f"{name}: checkpoint {saved.get(name)!r}, requested {getattr(args, name)!r}"
        for name in RESUME_CRITICAL_ARGS
        if name in saved and saved[name] != getattr(args, name)
    ]
    saved_classes = checkpoint.get("class_names")
    if (
        class_names is not None
        and saved_classes is not None
        and list(saved_classes) != list(class_names)
    ):
        mismatches.append(
            f"class set: checkpoint has {len(saved_classes)} classes, "
            f"this run has {len(class_names)}"
        )
    if mismatches:
        raise ValueError(
            "--resume checkpoint does not match this run's configuration:\n  "
            + "\n  ".join(mismatches)
            + "\nUse --init-from to start a new run from these weights instead."
        )


def build_argument_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train-annotations")
    parser.add_argument("--train-images")
    parser.add_argument("--val-annotations")
    parser.add_argument("--val-images")
    parser.add_argument(
        "--general-val-annotations",
        help=(
            "COCO-format set scored alongside every validation with its own full "
            "class list, logged as general/*, to track how much the fine-tune "
            "erodes out-of-domain detection. Build one with tools/make_coco_mini.py. "
            "Never used for best-checkpoint selection, and not truncated by "
            "--eval-max-batches."
        ),
    )
    parser.add_argument("--general-val-images")
    parser.add_argument(
        "--general-eval-prompt-template",
        default="a photo of {name}",
        help="Prompt template for the general set, independent of --prompt-profile.",
    )
    parser.add_argument("--model-type", choices=("base", "large"), default="base")
    parser.add_argument("--device", default="cuda")
    parser.add_argument(
        "--merge-lora-checkpoint",
        type=Path,
        help=(
            "Standalone export mode: load this adapter checkpoint, fold every "
            "LoRA delta into its base weight, and write --merge-lora-output."
        ),
    )
    parser.add_argument(
        "--merge-lora-output",
        type=Path,
        help="Full plain-model checkpoint written by --merge-lora-checkpoint.",
    )
    parser.add_argument("--category-ids", nargs="+", type=int)
    parser.add_argument(
        "--exclude-class-names",
        nargs="+",
        help=(
            "Drop these COCO categories, matched against category names after the "
            "same cleaning applied to prompts (an unmatched name is an error). "
            "Their boxes leave both the training targets and the validation "
            "ground truth, and their queries leave the prompt set, so the metric "
            "is computed over the remaining classes only and is NOT comparable to "
            "a run with a different class set."
        ),
    )
    parser.add_argument(
        "--merge-class-names",
        nargs="+",
        metavar="SOURCE+SOURCE=TARGET",
        help=(
            "Collapse groups of COCO categories into one query, e.g. "
            "'left_arm+right_arm=arm'. Sources are matched like "
            "--exclude-class-names; '+' separates them because a comma already "
            "separates aliases within one category name. Every box stays "
            "supervised under the merged label, unlike --exclude-class-names, "
            "which would leave one side of a lateral pair unlabelled. This changes "
            "the trainer's source-side validation metric, but an independently "
            "specified external evaluation vocabulary remains unchanged."
        ),
    )
    parser.add_argument("--shots-per-class", type=int)
    parser.add_argument("--seed", type=int, default=0)

    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument(
        "--val-batch-size",
        type=int,
        help="Validation batch size. Defaults to --batch-size when omitted.",
    )
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument(
        "--cache-aug-epochs", type=int, default=0,
        help="Experimental. Cache the first N augmented epochs on GPU after the frozen "
             "vision blocks and replay them for remaining steps. Cannot resume.",
    )
    parser.add_argument(
        "--persistent-workers", action="store_true",
        help="Reuse training workers across short epochs, retaining their RAM between epochs.",
    )
    parser.add_argument("--eval-every", type=int, default=1)
    parser.add_argument(
        "--max-steps",
        type=int,
        help="Stop after this many optimizer steps, regardless of epoch boundaries.",
    )
    parser.add_argument(
        "--eval-every-steps",
        type=int,
        help="Evaluate every N optimizer steps instead of using --eval-every.",
    )
    parser.add_argument(
        "--eval-start-step",
        type=int,
        default=0,
        help=(
            "Skip scheduled validations and their best/last checkpoints before this "
            "optimizer step. The schedule stays aligned to step zero. Always validate at the end."
        ),
    )
    parser.add_argument(
        "--eval-max-batches",
        type=int,
        help="Use at most this many validation batches per evaluation.",
    )
    parser.add_argument("--augment", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument(
        "--right-angle-rotations",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Randomly rotate by 0/90/180/270 degrees (enable for aerial imagery).",
    )
    parser.add_argument("--horizontal-flip-prob", type=float, default=0.5)
    parser.add_argument(
        "--vertical-flip-prob", type=float, default=0.0,
        help="Set to 0.5 for orientation-invariant aerial imagery.",
    )
    parser.add_argument(
        "--scale-augment",
        action=argparse.BooleanOptionalAction,
        default=True,
        help=(
            "Enable RandomZoomOut and RandomIoUCrop independently of other "
            "augmentation. Disable for controlled tile-scale comparisons."
        ),
    )
    parser.add_argument(
        "--gpu-augment",
        action=argparse.BooleanOptionalAction,
        default=True,
        help=(
            "Run mosaic, colour jitter and normalisation on the device with "
            "kornia instead of jittering per sample in the dataloader workers. "
            "Required by --mosaic-prob. Needs --augment."
        ),
    )
    parser.add_argument(
        "--mosaic-prob",
        type=float,
        default=0.5,
        help=(
            "Per-image probability of replacing the image with a mosaic of "
            "--mosaic-grid images drawn from the same batch. 0 disables it."
        ),
    )
    parser.add_argument(
        "--mosaic-mode",
        choices=("crop", "downscale"),
        default="crop",
        help=(
            "'crop' concatenates sources at original scale and cuts an "
            "input-sized window out, so it removes context and never shrinks an "
            "object. 'downscale' resizes a whole source into each grid cell, "
            "the conventional DEIM/YOLO mosaic, which keeps every box and "
            "manufactures small objects."
        ),
    )
    parser.add_argument(
        "--mosaic-no-aug-steps",
        type=int,
        default=0,
        help=(
            "Disable mosaic for the final N optimizer steps of --max-steps, "
            "while keeping the other augmentations enabled. This is the "
            "step-based equivalent of DEIM's no_aug_epoch. 0 disables the schedule."
        ),
    )
    parser.add_argument(
        "--mosaic-grid",
        type=int,
        nargs=2,
        default=(2, 2),
        metavar=("ROWS", "COLS"),
        help="Mosaic tiling. The output keeps the model's input resolution.",
    )
    parser.add_argument(
        "--mosaic-start-ratio",
        type=float,
        nargs=2,
        default=(0.3, 0.7),
        metavar=("LOW", "HIGH"),
        help=(
            "Range the mosaic crop's top-left corner is sampled from, as a "
            "fraction of the input size. Values near 0.5 keep all tiles visible."
        ),
    )
    parser.add_argument(
        "--mosaic-min-visibility",
        type=float,
        default=0.2,
        help=(
            "Drop a mosaic box when the mosaic crop leaves less than this "
            "fraction of its original area."
        ),
    )
    parser.add_argument("--amp", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument(
        "--fp16-accumulation",
        action="store_true",
        help=(
            "Let fp16 matmuls accumulate in fp16 (torch.backends.cuda.matmul."
            "allow_fp16_accumulation). About 1.6x faster GEMMs on GeForce Blackwell, "
            "which runs fp32-accumulate MMA at half rate. Attention is unaffected."
        ),
    )
    parser.add_argument(
        "--attention-bwd-fp16-accumulation",
        action="store_true",
        help=(
            "Use a Triton flash-attention backward that accumulates dQ/dK/dV in fp16 "
            "per tile (fp32 across tiles) behind PyTorch's unchanged FA2 forward. "
            "About 1.27x faster attention backward on GeForce Blackwell at 1.1-1.4x "
            "FA2's gradient error; outputs and eval are bit-identical."
        ),
    )
    parser.add_argument(
        "--compile",
        action="store_true",
        help="Compile the vision encoder for faster training (about 1.10x end-to-end).",
    )
    parser.add_argument(
        "--batched-loss",
        action="store_true",
        help=(
            "Use the sync-free batched loss (GPU Hungarian matching, fixed "
            "--max-targets slots). Same values as the per-image loss; only "
            "--class-loss mal/vfl. About 5%% faster per step on base."
        ),
    )
    parser.add_argument(
        "--compile-step",
        action="store_true",
        help=(
            "Compile the detection forward and the batched loss as one graph. "
            "Implies --batched-loss; combine with --compile so evaluation keeps "
            "the compiled encoder. About 8%% faster per step than --compile alone."
        ),
    )
    parser.add_argument(
        "--max-targets",
        type=int,
        default=DEFAULT_MAX_TARGETS,
        help=(
            "Target slots per image for --batched-loss. Must cover the most boxes "
            "any training image has after augmentation (LV-MHP 119, Fashionpedia 74; "
            "mosaic merges several images)."
        ),
    )
    parser.add_argument("--grad-clip-norm", type=float, default=1.0)
    parser.add_argument(
        "--grad-accum-steps",
        type=int,
        default=1,
        help=(
            "Micro-batches accumulated per optimizer step, for an effective batch "
            "of --batch-size x --grad-accum-steps. --max-steps, --eval-every-steps "
            "and the scheduler all count optimizer steps, so keep samples seen "
            "constant by dividing --max-steps by this value. Note this is not "
            "numerically identical to the same effective batch in one go: each "
            "micro-batch's loss is normalised by its own box/image counts and the "
            "micro-batch losses are then averaged, so a sparse image carries the "
            "same weight as a crowded one."
        ),
    )
    parser.add_argument(
        "--grad-checkpointing",
        action=argparse.BooleanOptionalAction,
        default=False,
        help=(
            "Recompute encoder-block activations during backward instead of "
            "storing them. Roughly halves activation memory (allowing larger "
            "--batch-size) at about a 20%% step-time cost. Blocks that are frozen and fed a "
            "detached input are skipped, so this is a no-op with --vision-blocks 0 "
            "--vision-lora-blocks 0 --text-blocks 0."
        ),
    )
    parser.add_argument(
        "--val-transform",
        choices=("fast", "accurate"),
        default="fast",
        help=(
            "Validation preprocessing. 'fast' matches the transform used for training "
            "and is far cheaper on CPU; 'accurate' uses the scipy resize."
        ),
    )
    parser.add_argument(
        "--warmup-steps",
        type=int,
        default=0,
        help=(
            "Linearly warm up the learning rates over this many scheduler steps. "
            "Scheduler steps are optimizer steps with --max-steps, epochs otherwise."
        ),
    )

    parser.add_argument("--head-learning-rate", type=float, default=1e-5)
    parser.add_argument("--vision-learning-rate", type=float, default=1e-6)
    parser.add_argument("--text-learning-rate", type=float, default=1e-7)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--vision-blocks", type=int, default=0)
    parser.add_argument(
        "--vision-lora-blocks",
        type=int,
        default=0,
        help="Number of vision encoder blocks receiving LoRA; 0 disables LoRA.",
    )
    parser.add_argument(
        "--vision-lora-placement",
        choices=("first", "last"),
        default="last",
    )
    parser.add_argument(
        "--vision-lora-targets",
        nargs="+",
        choices=VISION_LORA_TARGETS,
        default=["q_proj", "v_proj"],
        metavar="TARGET",
        help=(
            "Linear projections adapted in each selected block. Attention targets "
            "use their module names; the MLP targets are mlp.0 and mlp.2."
        ),
    )
    parser.add_argument("--vision-lora-rank", type=int, default=8)
    parser.add_argument("--vision-lora-alpha", type=float, default=8.0)
    parser.add_argument("--vision-lora-dropout", type=float, default=0.0)
    parser.add_argument("--vision-lora-learning-rate", type=float, default=1e-4)
    parser.add_argument("--text-blocks", type=int, default=0)
    parser.add_argument(
        "--train-box-head", action=argparse.BooleanOptionalAction, default=True
    )
    parser.add_argument(
        "--train-objectness-head", action=argparse.BooleanOptionalAction, default=True
    )

    parser.add_argument(
        "--prompt-template",
        action="append",
        dest="prompt_templates",
        help="Repeat for prompt augmentation; must contain {name}",
    )
    parser.add_argument(
        "--prompt-profile", choices=("generic", "aerial"), default="generic",
        help="Default training/evaluation prompts when explicit templates are omitted.",
    )
    parser.add_argument(
        "--eval-prompt-template",
        default=None,
        help="Fixed checkpoint-evaluation prompt; defaults from --prompt-profile.",
    )
    parser.add_argument(
        "--classification-class-weight",
        action="append",
        dest="classification_class_weights",
        default=[],
        metavar="NAME=WEIGHT",
        help=(
            "Repeat to down-weight classification for a query while retaining "
            "that class's box and objectness supervision, e.g. 'Building=0'."
        ),
    )
    parser.add_argument(
        "--category-stream-fraction",
        type=float,
        help=(
            "Exact expected fraction of each epoch drawn from converter images "
            "marked stream=category_centered. Both streams are sampled "
            "reproducibly; omit to use ordinary uniform shuffling."
        ),
    )
    parser.add_argument(
        "--class-loss",
        choices=CLASS_LOSS_CHOICES,
        default="focal",
        help=(
            "Classification term. 'focal' is the matched + hard-negative-mined "
            "split; 'mal' (DEIM) and 'vfl' are dense IoU-aware losses that ignore "
            "the negative-mining flags. Box and objectness terms are identical "
            "across all three, so runs are directly comparable."
        ),
    )
    parser.add_argument(
        "--class-loss-gamma",
        type=float,
        default=1.5,
        help="Focusing exponent for --class-loss mal/vfl (DEIM uses 1.5).",
    )
    parser.add_argument(
        "--class-loss-alpha",
        type=float,
        help=(
            "Background weight for --class-loss mal/vfl. Default: unscaled for "
            "mal, 0.2 for vfl, matching DEIM."
        ),
    )
    parser.add_argument(
        "--negative-ratio",
        type=int,
        default=5,
        help="Negatives mined per positive. Used by --class-loss focal and by the objectness term.",
    )
    parser.add_argument("--max-negatives-per-image", type=int, default=512)
    parser.add_argument("--negative-loss-weight", type=float, default=1.0)
    parser.add_argument("--lambda-class", type=float, default=1.0)
    parser.add_argument("--lambda-l1", type=float, default=5.0)
    parser.add_argument("--lambda-giou", type=float, default=2.0)
    parser.add_argument("--lambda-objectness", type=float, default=0.5)
    parser.add_argument(
        "--point-loss",
        action="store_true",
        help=(
            "Train a point (box-centre) detector: matching, the MAL/VFL quality "
            "target and the box terms use the centre's OKS against the GT box "
            "instead of IoU; --lambda-l1 weighs the centre L1 and --lambda-giou "
            "weighs 1 - OKS. Implies --point-eval."
        ),
    )
    parser.add_argument(
        "--point-eval",
        action="store_true",
        help=(
            "Score validation with OKS point AP on predicted box centres instead "
            "of box mAP. --eval-top-k is the per-image detection cap; dense "
            "scenes such as AI-TOD need ~1500."
        ),
    )
    parser.add_argument(
        "--point-sigma",
        type=float,
        default=DEFAULT_POINT_SIGMA,
        help="OKS sigma for --point-loss/--point-eval; the default scores 0.5 at a miss of ~half the box side.",
    )
    parser.add_argument(
        "--point-size-weight",
        type=float,
        default=0.0,
        help=(
            "Weight of an auxiliary L1 on matched width/height under --point-loss. "
            "At 0 the size outputs are unsupervised and drift; 2.5 matches the "
            "per-coordinate L1 weight of the default box loss."
        ),
    )
    parser.add_argument(
        "--point-max-size",
        type=float,
        default=None,
        help=(
            "Hybrid --point-loss: only targets with sqrt(w*h) below this many "
            "model-input pixels are matched and trained as points; larger ones get "
            "the box loss (L1, GIoU, IoU quality target). Default: all are points."
        ),
    )
    parser.add_argument(
        "--point-slot-grid",
        type=int,
        default=1,
        help=(
            "Give every patch token GRID x GRID point slots (a stride 16/GRID "
            "output) from an identity-initialised linear layer on its detection "
            "embedding, for objects that share a patch. 1 keeps one prediction "
            "per token. Checkpoints record it and recreate the slots on load."
        ),
    )
    parser.add_argument(
        "--point-slot-learning-rate",
        type=float,
        help="Learning rate of the --point-slot-grid layer; defaults to --head-learning-rate.",
    )
    parser.add_argument(
        "--pseudo-label-threshold",
        type=float,
        help=(
            "Treat training annotations that carry a 'score' (tools/pseudo_label.py) "
            "as pseudo-labels: those scoring at least this are targets. Annotations "
            "without a score (human labels) are always targets."
        ),
    )
    parser.add_argument(
        "--pseudo-ignore-threshold",
        type=float,
        help=(
            "Scored annotations in [this, --pseudo-label-threshold) become ignore "
            "boxes: patches predicting them get no negative loss instead of being "
            "trained as background. Below it they are dropped. Default: no ignore band."
        ),
    )
    parser.add_argument(
        "--pseudo-ignore-iou",
        type=float,
        default=0.5,
        help="IoU between a patch's predicted box and an ignore box that exempts the patch.",
    )
    parser.add_argument(
        "--pseudo-negative-min-recall",
        type=float,
        help=(
            "Classes whose estimated pseudo-label recall is below this get no background "
            "classification loss on pseudo-labelled images, so the instances the teacher "
            "missed are not trained as background; they learn from the human-labelled "
            "images and their own targets. Recall is estimated against the human "
            "labels in the same file. Requires --pseudo-label-threshold and no mosaic."
        ),
    )

    parser.add_argument("--confidence-threshold", type=float, default=0.001)
    parser.add_argument(
        "--eval-top-k",
        type=int,
        default=100,
        help=(
            "Detections kept per image for evaluation. torchmetrics caps AP at 100 "
            "detections, so larger values only cost CPU time in the metric update."
        ),
    )
    parser.add_argument("--score-with-objectness", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--run-zero-shot-baseline", action="store_true")
    parser.add_argument(
        "--init-from",
        help=(
            "Load model weights from a checkpoint written by this trainer, then "
            "train from scratch optimizer-wise. The checkpoint's class set need "
            "not match this run's. Use --resume to continue an interrupted run."
        ),
    )
    parser.add_argument(
        "--resume",
        help=(
            "Continue an interrupted run from its last.pth (or a directory "
            "containing one). Restores weights, optimizer, scheduler, AMP "
            "scaler, step counters, best mAP and RNG state, and fast-forwards "
            "the epoch's sample order to where it stopped. The configuration "
            "must match the run being continued."
        ),
    )
    parser.add_argument(
        "--eval-only",
        action="store_true",
        help=(
            "Run one validation pass and exit without training or writing "
            "checkpoints. With --init-from and --exclude-class-names this scores "
            "existing weights against a different query set."
        ),
    )
    parser.add_argument(
        "--per-class-ap",
        action="store_true",
        help=(
            "Report AP and AR@100 for every class, printed and logged as "
            "val/ap/<class>. Costs an extra COCOeval pass per class, so it "
            "applies to every evaluation in the run -- intended for --eval-only."
        ),
    )
    parser.add_argument(
        "--train-token-keep",
        type=float,
        default=1.0,
        help="Training-only token drop: fraction of patch tokens kept per image "
        "(GT-adjacent first, the rest random). Evaluation always uses every token.",
    )
    parser.add_argument("--train-token-keep-dilate", type=int, default=1)
    parser.add_argument("--train-token-mode", choices=("scatter", "crop"), default="scatter")
    parser.add_argument("--train-token-density-bias", action="store_true",
                        help="Bias kept background keys by log(background / kept background).")
    parser.add_argument("--train-token-keep-steps", type=int, default=None,
                        help="Use --train-token-keep only before this optimizer step; full tokens after.")
    parser.add_argument("--image-size", type=int, default=None,
                        help="Input size; the position grid is resampled from the pretrained one.")
    parser.add_argument("--prune-after", type=int, default=None,
                        help="Token pruning: blocks from this index on update only the kept tokens.")
    parser.add_argument("--window-layers", type=int, nargs="+", default=None)
    parser.add_argument("--window-size", type=int, default=15)
    parser.add_argument("--window-registers", type=int, default=16)
    parser.add_argument("--merge-after", type=int, default=None)
    parser.add_argument("--merge-frac", type=float, default=0.5)
    parser.add_argument("--merge-noprop", action="store_true")
    parser.add_argument("--prune-keep", type=float, default=0.25,
                        help="Fraction of the patch grid kept in training (and in evaluation "
                        "without --prune-threshold).")
    parser.add_argument("--prune-threshold", type=float, default=None,
                        help="Evaluate with an adaptive keep: each image keeps the tokens whose "
                        "scorer logit clears this (e.g. -3), at least --prune-min-keep of the grid. "
                        "Training still keeps --prune-keep. Saved with the checkpoint, so "
                        "OwlV2.from_checkpoint starts from it.")
    parser.add_argument("--prune-min-keep", type=float, default=0.02)
    parser.add_argument("--prune-registers", type=int, default=0)
    parser.add_argument("--drop-vision-layers", type=int, nargs="+", default=None,
                        help="Remove these vision blocks (pretrained indices) before training.")
    parser.add_argument("--prune-mode", choices=("drop", "kv"), default="drop")
    parser.add_argument("--prune-loss-weight", type=float, default=1.0)
    parser.add_argument("--prune-target-dilate", type=int, default=1)
    parser.add_argument("--output-dir", default="text_checkpoints")
    parser.add_argument("--save-full-model", action="store_true")
    parser.add_argument("--mlflow", action=argparse.BooleanOptionalAction, default=False)
    parser.add_argument("--mlflow-experiment", default="OwlV2-Text-Training")
    parser.add_argument(
        "--mlflow-run-name",
        help="Run name in MLflow. Defaults to a timestamp.",
    )
    return parser


def main(argv: list[str] | None = None) -> None:
    parser = build_argument_parser()
    args = parser.parse_args(argv)
    if args.fp16_accumulation:
        torch.backends.cuda.matmul.allow_fp16_accumulation = True
    if args.attention_bwd_fp16_accumulation:
        from OWLv2torch.torch_version.flash_attention_fp16acc import install

        install()
    if args.merge_lora_checkpoint is not None or args.merge_lora_output is not None:
        if args.merge_lora_checkpoint is None or args.merge_lora_output is None:
            parser.error(
                "--merge-lora-checkpoint and --merge-lora-output must be used together"
            )
        export_merged_lora_checkpoint(
            args.merge_lora_checkpoint,
            args.merge_lora_output,
        )
        print(f"Saved merged full checkpoint to {args.merge_lora_output}")
        return

    required_dataset_args = (
        "train_annotations",
        "train_images",
        "val_annotations",
        "val_images",
    )
    missing_dataset_args = [
        f"--{name.replace('_', '-')}"
        for name in required_dataset_args
        if getattr(args, name) is None
    ]
    if missing_dataset_args:
        parser.error(
            "the following arguments are required for training/evaluation: "
            + ", ".join(missing_dataset_args)
        )
    if args.epochs <= 0:
        raise ValueError("epochs must be positive")
    if args.val_batch_size is not None and args.val_batch_size <= 0:
        raise ValueError("val_batch_size must be positive")
    if args.eval_every < 0:
        raise ValueError("eval_every must be non-negative")
    if args.max_steps is not None and args.max_steps <= 0:
        raise ValueError("max_steps must be positive")
    if args.eval_every_steps is not None and args.eval_every_steps <= 0:
        raise ValueError("eval_every_steps must be positive")
    if args.eval_start_step < 0:
        raise ValueError("eval_start_step must be non-negative")
    if args.cache_aug_epochs < 0:
        raise ValueError("cache_aug_epochs must be non-negative")
    if args.eval_max_batches is not None and args.eval_max_batches <= 0:
        raise ValueError("eval_max_batches must be positive")
    if (args.general_val_annotations is None) != (args.general_val_images is None):
        parser.error("--general-val-annotations and --general-val-images must be used together")
    if args.warmup_steps < 0:
        raise ValueError("warmup_steps must be non-negative")
    if args.grad_accum_steps < 1:
        raise ValueError("grad_accum_steps must be at least 1")
    if args.compile_step:
        args.batched_loss = True
    if args.batched_loss and args.class_loss not in ("mal", "vfl"):
        raise ValueError("--batched-loss/--compile-step require --class-loss mal or vfl")
    if args.max_targets < 1:
        raise ValueError("max_targets must be at least 1")
    if args.point_loss:
        args.point_eval = True
        if args.batched_loss:
            raise ValueError("--point-loss is not implemented for --batched-loss/--compile-step")
    if args.point_sigma <= 0:
        raise ValueError("point_sigma must be positive")
    if args.point_size_weight < 0:
        raise ValueError("point_size_weight must be non-negative")
    if args.point_max_size is not None and (not args.point_loss or args.point_max_size <= 0):
        raise ValueError("--point-max-size needs --point-loss and a positive size")
    if args.point_slot_grid < 1:
        raise ValueError("point_slot_grid must be at least 1")
    if args.vision_lora_blocks < 0:
        raise ValueError("vision_lora_blocks must be non-negative")
    for name in ("horizontal_flip_prob", "vertical_flip_prob"):
        if not 0.0 <= getattr(args, name) <= 1.0:
            raise ValueError(f"{name} must be in [0, 1]")
    if args.category_stream_fraction is not None and not 0.0 <= args.category_stream_fraction <= 1.0:
        raise ValueError("category_stream_fraction must be in [0, 1]")
    if not 0.0 <= args.mosaic_prob <= 1.0:
        raise ValueError("mosaic_prob must be in [0, 1]")
    if args.mosaic_no_aug_steps < 0:
        raise ValueError("mosaic_no_aug_steps must be non-negative")
    if args.mosaic_no_aug_steps > 0 and args.max_steps is None:
        raise ValueError("--mosaic-no-aug-steps requires --max-steps")
    if (
        args.max_steps is not None
        and args.mosaic_no_aug_steps > args.max_steps
    ):
        raise ValueError("mosaic_no_aug_steps cannot exceed max_steps")
    gpu_augment = args.augment and args.gpu_augment
    if args.mosaic_prob > 0 and not gpu_augment:
        raise ValueError("--mosaic-prob requires --augment and --gpu-augment")
    if not args.scale_augment and args.mosaic_prob > 0 and args.mosaic_mode == "downscale":
        raise ValueError("--no-scale-augment is incompatible with downscale mosaic")
    if args.resume and args.init_from:
        raise ValueError("--resume and --init-from are mutually exclusive")
    if args.pseudo_ignore_threshold is not None:
        if args.pseudo_label_threshold is None:
            raise ValueError("--pseudo-ignore-threshold requires --pseudo-label-threshold")
        if args.pseudo_ignore_threshold >= args.pseudo_label_threshold:
            raise ValueError("--pseudo-ignore-threshold must be below --pseudo-label-threshold")
    if not 0.0 < args.pseudo_ignore_iou <= 1.0:
        raise ValueError("pseudo_ignore_iou must be in (0, 1]")
    if args.pseudo_negative_min_recall is not None:
        if args.pseudo_label_threshold is None:
            raise ValueError("--pseudo-negative-min-recall requires --pseudo-label-threshold")
        if args.mosaic_prob > 0:
            # Mosaic merges images and rebuilds their targets, losing which ones
            # were pseudo-labelled.
            raise ValueError("--pseudo-negative-min-recall is incompatible with mosaic")

    torch.manual_seed(args.seed)
    random.seed(args.seed)
    prompt_generator = random.Random(args.seed)
    device = torch.device(args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but is not available")
    if args.batched_loss and device.type != "cuda":
        raise ValueError("--batched-loss/--compile-step need a CUDA device (Triton matching)")

    # Read before the tracking run is opened so a resume can rejoin the run it
    # was interrupted in rather than starting a second one.
    resume_checkpoint = None
    if args.resume:
        resume_path = Path(args.resume)
        if resume_path.is_dir():
            resume_path = resume_path / "last.pth"
        resume_checkpoint = torch.load(resume_path, map_location="cpu", weights_only=False)
        if not resume_checkpoint.get("training_state"):
            raise ValueError(
                f"{resume_path} carries no training state, so it cannot be "
                "resumed: it either predates --resume support or is a "
                "best.pth/final.pth. Only last.pth stores optimizer state."
            )
        check_resume_compatibility(resume_checkpoint, args)

    if args.mlflow:
        configure_mlflow_tracking()
        mlflow.set_experiment(args.mlflow_experiment)
        resumed_run_id = (
            resume_checkpoint["training_state"].get("mlflow_run_id")
            if resume_checkpoint is not None
            else None
        )
        if resumed_run_id:
            # Same run, so val/map stays a single series across the interruption.
            # Train metrics between the last checkpoint and the crash are logged
            # twice at those steps, once per attempt.
            run_context = mlflow.start_run(run_id=resumed_run_id)
        else:
            run_context = mlflow.start_run(
                run_name=(
                    args.mlflow_run_name
                    or f"owlv2_text_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
                )
            )
    else:
        run_context = nullcontext()

    with run_context:
        model = OwlV2(args.model_type)
        initial_checkpoint = None
        if resume_checkpoint is not None:
            apply_text_checkpoint(model, resume_checkpoint)
            print(f"Loaded resume weights from {resume_path}")
        elif args.init_from:
            initial_checkpoint = load_text_checkpoint(model, args.init_from)
            print(f"Initialised weights from {args.init_from}")
            initial_lora = get_vision_lora_config(model)
            if initial_lora is not None and not args.eval_only:
                requested_lora = vision_lora_config_from_args(model, args)
                if requested_lora is None:
                    raise ValueError(
                        "Training from a LoRA --init-from checkpoint requires "
                        "restating its --vision-lora-* topology, or merging the "
                        "checkpoint first. Adapter reconstruction without LoRA "
                        "flags is supported for --eval-only."
                    )
                if initial_lora.get("full_vision_blocks", 0) != args.vision_blocks:
                    raise ValueError(
                        "Training from a LoRA --init-from checkpoint must keep its "
                        "full vision-block topology so the next delta remains "
                        "self-contained: checkpoint has "
                        f"{initial_lora.get('full_vision_blocks', 0)}, requested "
                        f"{args.vision_blocks}"
                    )
        if args.drop_vision_layers:
            dropped = set(args.drop_vision_layers)
            model.vision_model.encoder.layers = nn.ModuleList(
                layer for index, layer in enumerate(model.vision_model.encoder.layers) if index not in dropped
            )
            print(f"Dropped vision blocks {sorted(dropped)}; {len(model.vision_model.encoder.layers)} remain")
        if args.image_size is not None and args.image_size != model.image_size:
            model.set_image_size(args.image_size)
            print(f"Image size set to {args.image_size} ({model.sqrt_num_patches}x{model.sqrt_num_patches} patches)")
        if model.point_slot_grid == 1:
            model.enable_point_slots(args.point_slot_grid)
        elif args.point_slot_grid == 1:
            # The checkpoint's slots are part of its weights.
            args.point_slot_grid = model.point_slot_grid
        elif args.point_slot_grid != model.point_slot_grid:
            raise ValueError(
                f"--point-slot-grid {args.point_slot_grid} does not match the "
                f"checkpoint's {model.point_slot_grid}"
            )
        if args.window_layers:
            model.enable_window_attention(args.window_layers, args.window_size, args.window_registers)
        if args.merge_after is not None:
            model.enable_token_merging(args.merge_after, args.merge_frac, not args.merge_noprop)
        if args.prune_after is not None:
            model.enable_token_pruning(
                args.prune_after, args.prune_keep, args.prune_mode, args.prune_registers,
                threshold=args.prune_threshold, min_keep=args.prune_min_keep,
            )
            if initial_checkpoint is not None:
                scorer_state = {
                    key.split("token_scorer.", 1)[1]: value
                    for key, value in initial_checkpoint["model_state_dict"].items()
                    if "token_scorer." in key
                }
                if scorer_state:
                    model.vision_model.encoder.token_scorer.load_state_dict(scorer_state)
        parameter_groups = configure_trainable_parameter_groups(model, args)
        if args.prune_after is not None:
            scorer = list(model.vision_model.encoder.token_scorer.parameters())
            for parameter in scorer:
                parameter.requires_grad_(True)
            parameter_groups.append({"params": scorer, "lr": args.head_learning_rate * 10, "name": "token_scorer"})
        if not parameter_groups:
            raise RuntimeError("No trainable parameter groups were configured")
        if args.grad_checkpointing:
            model.set_gradient_checkpointing(True)

        train_dataset = CocoDetection(
            annFile=args.train_annotations,
            root=args.train_images,
        )
        if args.pseudo_label_threshold is not None:
            pseudo_counts = apply_pseudo_label_thresholds(
                train_dataset.coco, args.pseudo_label_threshold, args.pseudo_ignore_threshold
            )
            print(
                f"Pseudo-labels: {pseudo_counts['target']} targets "
                f"(score >= {args.pseudo_label_threshold:g}), "
                f"{pseudo_counts['ignore']} ignore boxes, {pseudo_counts['dropped']} dropped; "
                f"{pseudo_counts['human']} human labels"
            )
        elif any("score" in annotation for annotation in train_dataset.coco.dataset["annotations"]):
            print(
                "[WARN] Training annotations carry pseudo-label scores but "
                "--pseudo-label-threshold is not set; every box is a hard target."
            )
        val_dataset = CocoDetection(
            annFile=args.val_annotations,
            root=args.val_images,
            transform=(
                model.image_transform_fast
                if args.val_transform == "fast"
                else model.image_transform_accurate
            ),
        )
        category_ids = args.category_ids or sorted(train_dataset.coco.getCatIds())
        if args.exclude_class_names:
            category_ids, excluded_names = drop_categories_by_name(
                train_dataset.coco, category_ids, args.exclude_class_names
            )
            print(f"Excluded {len(excluded_names)} classes: {', '.join(excluded_names)}")
        missing_val_ids = set(category_ids) - set(val_dataset.coco.getCatIds())
        if missing_val_ids:
            raise ValueError(f"Validation annotations are missing category ids {sorted(missing_val_ids)}")
        class_names, category_id_to_label, merges = build_label_space(
            train_dataset.coco, category_ids, args.merge_class_names or []
        )
        for sources, target in merges:
            print(f"Merged {' + '.join(sources)} -> {target}")
        pseudo_image_ids = no_negative_class_mask = None
        if args.pseudo_negative_min_recall is not None:
            pseudo_recall, pseudo_image_ids = estimate_pseudo_label_recall(
                train_dataset.coco, category_id_to_label, len(class_names)
            )
            no_negative = [
                recall is not None and recall < args.pseudo_negative_min_recall
                for recall in pseudo_recall
            ]
            no_negative_class_mask = torch.tensor(no_negative, device=device)
            print("Estimated pseudo-label recall (* = no negatives on pseudo images):")
            for name, recall, flagged in sorted(
                zip(class_names, pseudo_recall, no_negative),
                key=lambda item: -1.0 if item[1] is None else item[1],
            ):
                shown = "n/a" if recall is None else f"{recall:.2f}"
                print(f"  {'*' if flagged else ' '} {name:28s} {shown}")

        if resume_checkpoint is not None:
            check_resume_compatibility(resume_checkpoint, args, class_names)
            print(f"Resuming from {resume_path}")
        elif initial_checkpoint is not None:
            initial_classes = initial_checkpoint.get("class_names") or []
            if list(initial_classes) != list(class_names):
                print(
                    f"  checkpoint was trained on {len(initial_classes)} classes; "
                    f"this run uses {len(class_names)}"
                )

        default_prompt_templates = (
            AERIAL_PROMPT_TEMPLATES
            if args.prompt_profile == "aerial"
            else DEFAULT_PROMPT_TEMPLATES
        )
        prompt_templates = args.prompt_templates or list(default_prompt_templates)
        eval_prompt_template = args.eval_prompt_template or (
            "a satellite photo of {name}"
            if args.prompt_profile == "aerial"
            else "a photo of {name}"
        )
        prompt_pools = build_prompt_pools(class_names, prompt_templates)
        eval_prompts = evaluation_prompts(class_names, eval_prompt_template)
        classification_weights = build_classification_weights(
            class_names, args.classification_class_weights
        ).to(device)
        weighted_classes = [
            f"{name}={float(weight):g}"
            for name, weight in zip(class_names, classification_weights.cpu())
            if float(weight) != 1.0
        ]
        if weighted_classes:
            print("Classification-only weights: " + ", ".join(weighted_classes))
        ontology_metadata = {
            "class_names": list(class_names),
            "source_categories": {
                str(category_id): train_dataset.coco.cats[category_id]["name"]
                for category_id in category_ids
            },
            "category_id_to_query_index": {
                str(category_id): label
                for category_id, label in sorted(category_id_to_label.items())
            },
            "resolved_merges": [
                {"sources": sources, "target": target}
                for sources, target in merges
            ],
            "excluded_class_names": list(args.exclude_class_names or []),
            "classification_weights": {
                name: float(weight)
                for name, weight in zip(class_names, classification_weights.cpu())
            },
            "training_prompt_templates": list(prompt_templates),
            "evaluation_prompt_template": eval_prompt_template,
        }
        detector = TextQueryDetector(model, eval_prompts).to(device)
        detector.token_keep = args.train_token_keep
        detector.token_keep_dilate = args.train_token_keep_dilate
        detector.token_mode = args.train_token_mode
        detector.token_density_bias = args.train_token_density_bias
        detector.prune_target_dilate = args.prune_target_dilate
        general_detector = None
        if args.general_val_annotations:
            general_dataset = CocoDetection(
                annFile=args.general_val_annotations,
                root=args.general_val_images,
                transform=val_dataset.transform,
            )
            general_category_ids = sorted(general_dataset.coco.getCatIds())
            general_class_names = [
                general_dataset.coco.cats[category_id]["name"]
                for category_id in general_category_ids
            ]
            # Shares ``model`` with ``detector``; only the query bank differs.
            general_detector = TextQueryDetector(
                model,
                evaluation_prompts(general_class_names, args.general_eval_prompt_template),
            ).to(device)
            general_loader = DataLoader(
                general_dataset,
                batch_size=args.val_batch_size or args.batch_size,
                collate_fn=partial(
                    coco_collate_fn,
                    id2size=general_dataset.coco.imgs,
                    square_pad=True,
                    category_id_to_label={
                        category_id: label
                        for label, category_id in enumerate(general_category_ids)
                    },
                ),
                shuffle=False,
                num_workers=max(0, args.num_workers // 2),
                pin_memory=device.type == "cuda",
            )
            print(
                f"General-domain eval: {len(general_dataset)} images, "
                f"{len(general_class_names)} classes from {args.general_val_annotations}"
            )

        def run_general_eval(step: int, title: str) -> float | None:
            if general_detector is None:
                return None
            metrics = coco_eval(
                general_detector,
                general_loader,
                device,
                confidence_threshold=args.confidence_threshold,
                score_with_objectness=args.score_with_objectness,
                top_k=args.eval_top_k,
                output_format="standard",
                title=f"General-domain {title}",
                log_to_mlflow=args.mlflow,
                class_names=general_class_names if args.per_class_ap else None,
            )
            general_map = float(metrics["map"])
            if args.mlflow:
                log_eval_metrics(metrics, "general/", step=step)
                log_per_class_ap(metrics, general_class_names, "general/", step=step)
            return general_map

        if args.compile:
            model.vision_model.encoder.compile()

        train_indices = select_shot_indices(
            train_dataset,
            category_ids,
            args.shots_per_class,
            args.seed,
        )
        # With GPU augmentation the workers stop at the unnormalised square
        # image; mosaic and the colour jitter want [0, 1] inputs, so the
        # normalisation moves to the end of the device-side pipeline.
        train_augmented = AugmentedDetectionDataset(
            train_dataset,
            model.image_transform_unnormed if gpu_augment else model.image_transform_fast,
            category_id_to_label,
            augment=args.augment,
            random_right_angle_rotation=args.right_angle_rotations,
            horizontal_flip_prob=args.horizontal_flip_prob,
            vertical_flip_prob=args.vertical_flip_prob,
            photometric=not gpu_augment,
            scale_augment=args.scale_augment,
            pseudo_image_ids=pseudo_image_ids,
        )
        batch_augmentor = (
            BatchAugmentor(
                model.image_size,
                mosaic_prob=args.mosaic_prob,
                mosaic_mode=args.mosaic_mode,
                mosaic_grid=tuple(args.mosaic_grid),
                mosaic_start_ratio_range=tuple(args.mosaic_start_ratio),
                min_box_visibility=args.mosaic_min_visibility,
            ).to(device)
            if gpu_augment
            else None
        )
        mosaic_stop_step = (
            args.max_steps - args.mosaic_no_aug_steps
            if args.mosaic_no_aug_steps > 0
            else None
        )
        if mosaic_stop_step is not None and args.mosaic_prob > 0:
            print(
                f"Mosaic will be disabled after optimizer step {mosaic_stop_step} "
                f"for the final {args.mosaic_no_aug_steps} steps"
            )

        stream_indices: dict[str, list[int]] = defaultdict(list)
        for dataset_index in train_indices:
            image_id = train_dataset.ids[dataset_index]
            stream = train_dataset.coco.imgs[image_id].get("stream", "uniform")
            stream_indices[stream].append(dataset_index)
        if args.category_stream_fraction is not None:
            missing_streams = {
                stream for stream in ("uniform", "category_centered")
                if not stream_indices.get(stream)
            }
            if missing_streams:
                raise ValueError(
                    "--category-stream-fraction requires both converter streams; "
                    f"missing {sorted(missing_streams)}"
                )
            print(
                "Training stream mixture: "
                f"uniform={1.0 - args.category_stream_fraction:.3f}, "
                f"category_centered={args.category_stream_fraction:.3f}; "
                f"available crops={dict((key, len(value)) for key, value in stream_indices.items())}"
            )
            stream_by_image_id = {
                image_id: train_dataset.coco.imgs[image_id].get("stream", "uniform")
                for image_id in train_dataset.ids
            }
            positives_by_stream: dict[str, Counter[str]] = defaultdict(Counter)
            selected_image_ids = {train_dataset.ids[index] for index in train_indices}
            for annotation in train_dataset.coco.dataset.get("annotations", []):
                if int(annotation["image_id"]) not in selected_image_ids:
                    continue
                superclass = annotation.get("mapped_superclass")
                if superclass:
                    positives_by_stream[
                        stream_by_image_id[int(annotation["image_id"])]
                    ][superclass] += 1
            if positives_by_stream:
                epoch_crops = len(train_indices)
                stream_draws = {
                    "category_centered": round(
                        epoch_crops * args.category_stream_fraction
                    ),
                }
                stream_draws["uniform"] = epoch_crops - stream_draws["category_centered"]
                expected_positives: Counter[str] = Counter()
                for stream, draws in stream_draws.items():
                    available = len(stream_indices[stream])
                    for superclass, positives in positives_by_stream[stream].items():
                        expected_positives[superclass] += draws * positives / available
                print(
                    "Expected mapped positive boxes per sampled epoch: "
                    + ", ".join(
                        f"{name}={count:.1f}"
                        for name, count in sorted(expected_positives.items())
                    )
                )

        def _sample_stream(pool: list[int], count: int, generator: torch.Generator) -> list[int]:
            if count <= len(pool):
                positions = torch.randperm(len(pool), generator=generator)[:count]
            else:
                positions = torch.randint(len(pool), (count,), generator=generator)
            return [pool[int(position)] for position in positions]

        persistent_loader = None
        epoch_keys = []

        def make_train_loader(epoch: int, skip_batches: int = 0) -> DataLoader:
            """Build one epoch's loader over an explicit, resumable sample order.

            ``shuffle=True`` draws from the DataLoader's own RNG, which cannot be
            positioned partway through an epoch. Materialising the permutation
            here makes ``skip_batches`` an exact fast-forward — the resumed epoch
            sees precisely the samples the interrupted one had left, and in the
            same order — at the cost of the order differing from a pre-resume
            run of the same seed.

            The generator is passed to the loader as well, so worker
            augmentation seeds depend only on the epoch rather than on where the
            global RNG happens to be. Worker RNG is still not restored exactly on
            resume: a worker re-seeded at the start of a truncated epoch reaches
            a given sample at a different point in its stream.
            """
            nonlocal persistent_loader
            generator = torch.Generator().manual_seed(args.seed * 1_000_003 + epoch)
            if args.category_stream_fraction is None:
                order = torch.randperm(len(train_indices), generator=generator).tolist()
                full_epoch_indices = [train_indices[position] for position in order]
            else:
                category_count = round(len(train_indices) * args.category_stream_fraction)
                uniform_count = len(train_indices) - category_count
                full_epoch_indices = _sample_stream(
                    stream_indices["uniform"], uniform_count, generator
                ) + _sample_stream(
                    stream_indices["category_centered"], category_count, generator
                )
                order = torch.randperm(len(full_epoch_indices), generator=generator).tolist()
                full_epoch_indices = [full_epoch_indices[position] for position in order]
            epoch_indices = full_epoch_indices[skip_batches * args.batch_size :]
            persist = args.persistent_workers and args.num_workers > 0
            if persist:
                # Match the base seed drawn by a fresh DataLoader iterator. Only
                # the main process sees sampler changes, so send it with each index.
                base_seed = torch.empty((), dtype=torch.int64).random_(generator=generator).item()
                epoch_keys[:] = [(base_seed, index) for index in epoch_indices]
                if persistent_loader is not None:
                    return persistent_loader
            loader = DataLoader(
                EpochSeededDataset(train_augmented) if persist else Subset(train_augmented, epoch_indices),
                sampler=epoch_keys if persist else None,
                persistent_workers=persist,
                batch_size=args.batch_size,
                collate_fn=aug_collate_fn,
                shuffle=False,
                num_workers=args.num_workers,
                pin_memory=device.type == "cuda",
                prefetch_factor=4 if args.num_workers > 0 else None,
                drop_last=True,
                generator=generator,
            )
            if persist:
                persistent_loader = loader
            return loader

        val_loader = DataLoader(
            val_dataset,
            batch_size=args.val_batch_size or args.batch_size,
            collate_fn=partial(
                coco_collate_fn,
                id2size=val_dataset.coco.imgs,
                square_pad=True,
                category_id_to_label=category_id_to_label,
            ),
            shuffle=False,
            num_workers=max(0, args.num_workers // 2),
            pin_memory=device.type == "cuda",
        )

        optimizer = torch.optim.AdamW(
            parameter_groups,
            weight_decay=args.weight_decay,
        )
        scheduler_steps = args.max_steps or args.epochs
        if args.warmup_steps:
            if args.warmup_steps >= scheduler_steps:
                raise ValueError(
                    f"warmup_steps must be smaller than the {scheduler_steps} scheduler "
                    "steps in the run"
                )
            scheduler = torch.optim.lr_scheduler.SequentialLR(
                optimizer,
                schedulers=[
                    torch.optim.lr_scheduler.LinearLR(
                        optimizer, start_factor=0.1, total_iters=args.warmup_steps
                    ),
                    torch.optim.lr_scheduler.CosineAnnealingLR(
                        optimizer, T_max=scheduler_steps - args.warmup_steps
                    ),
                ],
                milestones=[args.warmup_steps],
            )
        else:
            scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
                optimizer, T_max=scheduler_steps
            )
        amp_enabled = args.amp and device.type == "cuda"
        scaler = torch.amp.GradScaler(device.type, enabled=amp_enabled)

        loss_options = {
            "lambda_cls": args.lambda_class,
            "lambda_l1": args.lambda_l1,
            "lambda_giou": args.lambda_giou,
            "lambda_objectness": args.lambda_objectness,
            "negative_ratio": args.negative_ratio,
            "max_negatives_per_image": args.max_negatives_per_image,
            "class_loss": args.class_loss,
            "class_loss_gamma": args.class_loss_gamma,
            "class_loss_alpha": args.class_loss_alpha,
            "class_weights": classification_weights,
            "ignore_iou_threshold": args.pseudo_ignore_iou,
        }
        use_ignore_boxes = args.pseudo_ignore_threshold is not None

        def batched_step_losses(
            images,
            token_ids,
            target_boxes,
            target_labels,
            target_valid,
            ignore_boxes=None,
            ignore_valid=None,
            no_negative_classes=None,
        ):
            # Prompts are tokenised outside so a compiled step sees only tensors.
            if replay is None:
                outputs = model.forward_object_detection(images, token_ids, token_ids == 0)
            else:
                outputs = replay.detect(images, token_ids)
            return batched_text_query_losses(
                outputs,
                target_boxes,
                target_labels,
                target_valid,
                ignore_boxes=ignore_boxes,
                ignore_valid=ignore_valid,
                no_negative_classes=no_negative_classes,
                **loss_options,
            )

        if args.compile_step:
            batched_step_losses = torch.compile(batched_step_losses)

        trainable_count = sum(
            parameter.numel() for parameter in model.parameters() if parameter.requires_grad
        )
        active_lora = get_vision_lora_config(model)
        lora_count = (
            sum(
                parameter.numel()
                for parameter in _vision_lora_parameters(model, active_lora)
                if parameter.requires_grad
            )
            if active_lora is not None
            else 0
        )
        print(f"Classes: {len(class_names)}")
        print(f"Training images: {len(train_indices)}")
        print(
            f"Effective batch: {args.batch_size * args.grad_accum_steps} "
            f"({args.batch_size} x {args.grad_accum_steps} accumulated)"
        )
        print(f"Trainable parameters: {trainable_count:,}")
        print(f"LoRA trainable parameters: {lora_count:,}")
        for group in parameter_groups:
            count = sum(parameter.numel() for parameter in group["params"])
            print(f"  {group['name']}: {count:,} parameters at lr={group['lr']:.2g}")

        if args.mlflow and resume_checkpoint is None:
            mlflow.log_params(
                {
                    **{key: str(value) for key, value in vars(args).items()},
                    "num_classes": len(class_names),
                    "class_names": str(class_names),
                    "train_images_selected": len(train_indices),
                    "trainable_parameters": trainable_count,
                    "vision_lora_parameters": lora_count,
                    "effective_batch_size": args.batch_size * args.grad_accum_steps,
                }
            )
        elif args.mlflow:
            # The run already carries its parameters, and MLflow rejects
            # re-logging one with a different value -- which --resume itself is.
            mlflow.set_tag("resumed_from", str(resume_path))

        if args.run_zero_shot_baseline:
            baseline_metrics = coco_eval(
                detector,
                val_loader,
                device,
                confidence_threshold=args.confidence_threshold,
                score_with_objectness=args.score_with_objectness,
                top_k=args.eval_top_k,
                output_format="standard",
                title="Text-conditioned baseline",
                log_to_mlflow=args.mlflow,
                max_batches=args.eval_max_batches,
                class_names=class_names if args.per_class_ap else None,
                point_sigma=args.point_sigma if args.point_eval else None,
            )
            if args.mlflow:
                log_eval_metrics(baseline_metrics, "baseline/")
                log_per_class_ap(baseline_metrics, class_names, "baseline/")

        if args.eval_only:
            metrics = coco_eval(
                detector,
                val_loader,
                device,
                confidence_threshold=args.confidence_threshold,
                score_with_objectness=args.score_with_objectness,
                top_k=args.eval_top_k,
                output_format="standard",
                title=f"Text-conditioned evaluation ({len(class_names)} classes)",
                log_to_mlflow=args.mlflow,
                max_batches=args.eval_max_batches,
                class_names=class_names if args.per_class_ap else None,
                point_sigma=args.point_sigma if args.point_eval else None,
            )
            if args.mlflow:
                log_eval_metrics(metrics, "val/", step=0)
                log_per_class_ap(metrics, class_names, "val/", step=0)
            print(f"Evaluation mAP over {len(class_names)} classes: {float(metrics['map']):.4f}")
            general_map = run_general_eval(0, "evaluation")
            if general_map is not None:
                print(f"General-domain mAP: {general_map:.4f}")
            return

        output_dir = Path(args.output_dir)
        best_map = float("-inf")
        latest_map = None
        global_step = 0
        last_eval_step = None
        general_reference_map = None
        completed_epoch = 0
        start_epoch = 0
        resume_batches_done = 0
        accum_steps = args.grad_accum_steps
        full_epoch_batches = len(train_indices) // args.batch_size
        if full_epoch_batches == 0:
            raise RuntimeError("The training loader is empty")
        replay = None
        if args.cache_aug_epochs:
            from prototype_train.feature_replay import FeatureReplay

            replay = FeatureReplay(model, args, full_epoch_batches)
        steps_per_epoch = (full_epoch_batches + accum_steps - 1) // accum_steps

        if resume_checkpoint is not None:
            state = resume_checkpoint["training_state"]
            optimizer.load_state_dict(state["optimizer"])
            scheduler.load_state_dict(state["scheduler"])
            if state["scaler"]:
                scaler.load_state_dict(state["scaler"])
            global_step = state["global_step"]
            start_epoch = state["epoch_index"]
            resume_batches_done = state["epoch_batches_done"]
            completed_epoch = start_epoch
            best_map = state["best_map"]
            latest_map = state["latest_map"]
            last_eval_step = state["last_eval_step"]
            general_reference_map = state.get("general_reference_map")
            torch.set_rng_state(state["torch_rng_state"])
            if state["cuda_rng_state"] is not None and device.type == "cuda":
                torch.cuda.set_rng_state_all(state["cuda_rng_state"])
            random.setstate(state["python_rng_state"])
            prompt_generator.setstate(state["prompt_rng_state"])
            print(
                f"Resumed at optimizer step {global_step}, epoch {start_epoch + 1}, "
                f"{resume_batches_done}/{full_epoch_batches} batches into that epoch "
                f"(best mAP so far {best_map:.4f})"
            )
            if args.max_steps is not None and global_step >= args.max_steps:
                raise ValueError(
                    f"Checkpoint is already at step {global_step} of "
                    f"--max-steps {args.max_steps}; nothing left to run"
                )

        if args.max_steps is None:
            epochs_to_run = args.epochs
        else:
            # The resumed epoch is short, so it gets counted separately from the
            # full epochs that follow it.
            first_epoch_batches = full_epoch_batches - resume_batches_done
            first_epoch_steps = (first_epoch_batches + accum_steps - 1) // accum_steps
            remaining_steps = args.max_steps - global_step
            if remaining_steps <= first_epoch_steps:
                epochs_to_run = start_epoch + 1
            else:
                epochs_to_run = start_epoch + 1 + (
                    remaining_steps - first_epoch_steps + steps_per_epoch - 1
                ) // steps_per_epoch

        # Position within the current epoch's permutation, so an interrupted run
        # can pick the sample order back up where it stopped.
        current_epoch_index = start_epoch
        current_epoch_batches_done = resume_batches_done

        def build_training_state() -> dict:
            return {
                "global_step": global_step,
                "epoch_index": current_epoch_index,
                "epoch_batches_done": current_epoch_batches_done,
                "best_map": best_map,
                "latest_map": latest_map,
                "last_eval_step": last_eval_step,
                "general_reference_map": general_reference_map,
                "optimizer": optimizer.state_dict(),
                "scheduler": scheduler.state_dict(),
                "scaler": scaler.state_dict(),
                "torch_rng_state": torch.get_rng_state(),
                "cuda_rng_state": (
                    torch.cuda.get_rng_state_all() if device.type == "cuda" else None
                ),
                "python_rng_state": random.getstate(),
                "prompt_rng_state": prompt_generator.getstate(),
                "mlflow_run_id": (
                    mlflow.active_run().info.run_id if args.mlflow else None
                ),
            }

        def run_validation(epoch_number: int, step: int) -> None:
            nonlocal best_map, latest_map, last_eval_step
            metrics = coco_eval(
                detector,
                val_loader,
                device,
                confidence_threshold=args.confidence_threshold,
                score_with_objectness=args.score_with_objectness,
                top_k=args.eval_top_k,
                output_format="standard",
                title=(
                    f"Text-conditioned validation epoch {epoch_number}, step {step}"
                ),
                log_to_mlflow=args.mlflow,
                max_batches=args.eval_max_batches,
                class_names=class_names if args.per_class_ap else None,
                point_sigma=args.point_sigma if args.point_eval else None,
            )
            latest_map = float(metrics["map"])
            last_eval_step = step
            if args.mlflow:
                log_eval_metrics(metrics, "val/", step=step)
                log_per_class_ap(metrics, class_names, "val/", step=step)
            general_map = run_general_eval(
                step, f"validation epoch {epoch_number}, step {step}"
            )
            if general_map is not None and general_reference_map is not None:
                general_delta = general_map - general_reference_map
                print(
                    f"General-domain mAP {general_map:.4f} "
                    f"({general_delta:+.4f} vs initial weights)"
                )
                if args.mlflow:
                    log_metrics({"general/map_delta": general_delta}, step=step)
            if latest_map > best_map:
                best_map = latest_map
                save_checkpoint(
                    output_dir / "best.pth",
                    model,
                    class_names,
                    eval_prompts,
                    args,
                    epoch=epoch_number,
                    map_value=latest_map,
                    ontology_metadata=ontology_metadata,
                )
                print(f"Saved new best checkpoint with mAP {best_map:.4f}")
            # Written after best.pth so the resume state carries the updated
            # best_map, and a resumed run does not re-save an inferior best.
            save_checkpoint(
                output_dir / "last.pth",
                model,
                class_names,
                eval_prompts,
                args,
                epoch=epoch_number,
                map_value=latest_map,
                training_state=build_training_state(),
                ontology_metadata=ontology_metadata,
            )

        if resume_checkpoint is None:
            # The step-0 point of the general/* curves, and the reference that
            # general/map_delta is measured against: whatever weights the run
            # starts from, so --init-from measures this fine-tune alone.
            general_reference_map = run_general_eval(0, "reference (initial weights)")

        for epoch in range(start_epoch, epochs_to_run):
            batch_offset = resume_batches_done if epoch == start_epoch else 0
            replaying = replay is not None and epoch >= args.cache_aug_epochs
            train_loader = replay if replaying else make_train_loader(epoch, batch_offset)
            num_batches = len(train_loader)
            current_epoch_index = epoch
            current_epoch_batches_done = batch_offset
            detector.train()
            running_loss = 0.0
            epoch_steps = 0
            progress_total = num_batches
            if args.max_steps is not None:
                progress_total = min(
                    progress_total, (args.max_steps - global_step) * accum_steps
                )
            progress = tqdm(
                train_loader,
                desc=f"Text training epoch {epoch + 1}",
                total=progress_total,
            )
            optimizer.zero_grad(set_to_none=True)
            accumulated = 0
            window_size = 0
            window_losses: dict[str, float] = {}
            for batch_index, batch in enumerate(progress):
                current_epoch_batches_done = batch_offset + batch_index + 1
                if accumulated == 0:
                    # The last window of an epoch can be short, so normalise by the
                    # number of micro-batches it actually holds rather than by
                    # accum_steps: a truncated window keeps the same effective lr.
                    window_size = min(accum_steps, num_batches - batch_index)
                    window_losses = {}
                images = batch["images"].to(device, non_blocking=True)
                targets = batch["targets"]
                if batch_augmentor is not None and not replaying:
                    mosaic_enabled = (
                        mosaic_stop_step is None or global_step < mosaic_stop_step
                    )
                    images, targets = batch_augmentor(
                        images, targets, apply_mosaic=mosaic_enabled
                    )
                prompts = sample_prompt_set(prompt_pools, prompt_generator)
                no_negative_classes = None
                if no_negative_class_mask is not None:
                    is_pseudo = torch.tensor(
                        [target["pseudo"] for target in targets], device=device
                    )
                    no_negative_classes = is_pseudo[:, None] & no_negative_class_mask
                ignore_targets = None
                if use_ignore_boxes:
                    # Boolean indexing syncs, so this is skipped unless asked for.
                    targets, ignore_targets = split_ignore_targets(targets)
                with torch.autocast(device_type=device.type, enabled=amp_enabled):
                    if replay is not None and not replaying:
                        images = replay.capture(images, targets)
                    if args.batched_loss:
                        ignore_boxes = ignore_valid = None
                        if ignore_targets is not None:
                            ignore_boxes, _, ignore_valid = pad_text_targets(
                                ignore_targets, args.max_targets, device
                            )
                        losses = batched_step_losses(
                            images,
                            detector.tokenize_prompts(prompts, device),
                            *pad_text_targets(targets, args.max_targets, device),
                            ignore_boxes,
                            ignore_valid,
                            no_negative_classes,
                        )
                    else:
                        outputs = detector(images, prompts=prompts, targets=targets)
                        losses = compute_text_query_losses(
                            outputs,
                            targets,
                            negative_loss_weight=args.negative_loss_weight,
                            ignore_targets=ignore_targets,
                            no_negative_classes=no_negative_classes,
                            point_sigma=args.point_sigma if args.point_loss else None,
                            point_size_weight=args.point_size_weight,
                            point_max_size=(
                                args.point_max_size / model.image_size
                                if args.point_max_size is not None
                                else None
                            ),
                            **loss_options,
                        )
                        if detector.aux_loss is not None:
                            losses["L_prune"] = detector.aux_loss
                            losses["loss"] = losses["loss"] + args.prune_loss_weight * detector.aux_loss
                scaler.scale(losses["loss"] / window_size).backward()
                for name, value in losses.items():
                    window_losses[name] = (
                        window_losses.get(name, 0.0) + float(value.detach()) / window_size
                    )
                accumulated += 1
                if accumulated < window_size:
                    continue
                accumulated = 0

                if args.grad_clip_norm > 0:
                    scaler.unscale_(optimizer)
                    torch.nn.utils.clip_grad_norm_(
                        (parameter for parameter in model.parameters() if parameter.requires_grad),
                        args.grad_clip_norm,
                    )
                scaler.step(optimizer)
                scaler.update()
                optimizer.zero_grad(set_to_none=True)

                current_loss = window_losses["loss"]
                running_loss += current_loss
                global_step += 1
                if args.train_token_keep_steps is not None and global_step >= args.train_token_keep_steps:
                    detector.token_keep = 1.0  # FLIP-style full-token tail
                epoch_steps += 1
                if args.max_steps is not None:
                    scheduler.step()
                progress.set_postfix(
                    loss=f"{current_loss:.4f}",
                    step=(f"{global_step}/{args.max_steps}" if args.max_steps else global_step),
                )
                if args.mlflow:
                    log_metrics(
                        {
                            "train/loss_step": current_loss,
                            **{
                                f"train/{name}": value
                                for name, value in window_losses.items()
                                if name != "loss"
                            },
                        },
                        step=global_step,
                    )

                if (
                    args.eval_every_steps is not None
                    and global_step >= args.eval_start_step
                    and global_step % args.eval_every_steps == 0
                ):
                    run_validation(epoch + 1, global_step)
                    detector.train()

                if args.max_steps is not None and global_step >= args.max_steps:
                    break

            if not (args.max_steps is not None and global_step >= args.max_steps):
                # The epoch was consumed rather than cut short, so a checkpoint
                # written below should resume at the start of the next one.
                current_epoch_index = epoch + 1
                current_epoch_batches_done = 0
            completed_epoch = epoch + 1
            if args.max_steps is None:
                scheduler.step()
            average_loss = running_loss / max(1, epoch_steps)
            print(f"Epoch {epoch + 1}: average loss {average_loss:.4f}")
            if args.mlflow:
                log_metrics(
                    {
                        "train/loss_epoch": average_loss,
                        **{
                            f"train/lr/{group['name']}": group["lr"]
                            for group in optimizer.param_groups
                        },
                    },
                    step=epoch + 1,
                )

            should_evaluate_by_epoch = (
                args.eval_every_steps is None
                and global_step >= args.eval_start_step
                and (
                    (args.eval_every > 0 and (epoch + 1) % args.eval_every == 0)
                    or epoch + 1 == epochs_to_run
                )
            )
            if should_evaluate_by_epoch and last_eval_step != global_step:
                run_validation(epoch + 1, global_step)

            if args.max_steps is not None and global_step >= args.max_steps:
                break

        if last_eval_step != global_step:
            run_validation(completed_epoch, global_step)

        lora_delta_ratios = vision_lora_delta_ratios(model)
        if lora_delta_ratios:
            print("Final LoRA relative weight deltas:")
            for name, ratio in lora_delta_ratios.items():
                print(f"  {name}: {ratio:.6g}")
            if args.mlflow:
                log_metrics(
                    {
                        f"lora/delta_ratio/{name}": ratio
                        for name, ratio in lora_delta_ratios.items()
                    },
                    step=global_step,
                )

        final_path = output_dir / "final.pth"
        save_checkpoint(
            final_path,
            model,
            class_names,
            eval_prompts,
            args,
            epoch=completed_epoch,
            map_value=latest_map,
            ontology_metadata=ontology_metadata,
        )
        print(f"Saved final checkpoint to {final_path}")
        checkpoint_sizes = {"final": final_path.stat().st_size / (1024 ** 2)}
        last_path = output_dir / "last.pth"
        if last_path.exists():
            checkpoint_sizes["last"] = last_path.stat().st_size / (1024 ** 2)
        print(
            "Checkpoint sizes: "
            + ", ".join(
                f"{name}.pth={size:.1f} MiB"
                for name, size in checkpoint_sizes.items()
            )
        )
        if args.mlflow:
            log_metrics(
                {
                    f"checkpoint/{name}_mib": size
                    for name, size in checkpoint_sizes.items()
                },
                step=global_step,
            )
        if best_map != float("-inf"):
            print(f"Best validation mAP: {best_map:.4f}")


if __name__ == "__main__":
    main()
