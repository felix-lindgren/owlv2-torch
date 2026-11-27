from __future__ import annotations

import argparse
import os
import json
from pathlib import Path
from typing import Callable, Optional

import numpy as np
import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from tqdm import tqdm

from OWLv2torch import OwlV2, tokenize


INF = float("inf")
AREA_RANGES: list[tuple[str, tuple[float, float]]] = [
    ("all", (0, INF)),
    ("very_tiny", (0, 8 * 8)),
    ("tiny", (8 * 8, 16 * 16)),
    ("small", (0, 32 * 32)),
    ("medium", (32 * 32, 96 * 96)),
    ("large", (96 * 96, INF)),
]

DOTA_V1_5_CLASSES: list[str] = [
    "plane",
    "ship",
    "storage-tank",
    "baseball-diamond",
    "tennis-court",
    "basketball-court",
    "ground-track-field",
    "harbor",
    "bridge",
    "large-vehicle",
    "small-vehicle",
    "helicopter",
    "roundabout",
    "soccer-ball-field",
    "swimming-pool",
    "container-crane",
]

FASHIONPEDIA_DATASET_ID = "detection-datasets/fashionpedia"
SATELLITE_QUERY_TEMPLATE = "a satellite photo of a {name}"
PHOTO_QUERY_TEMPLATE = "a photo of {name}"
AERIAL_QUERY_TEMPLATE = "an aerial photo of a {name}"
DEFAULT_XVIEW_EVAL_SPEC = Path(__file__).resolve().parents[1] / "docs" / "xview-eval-spec.json"


def class_name_to_query(name: str, template: str = SATELLITE_QUERY_TEMPLATE) -> str:
    cleaned = name.strip().lower().replace("-", " ").replace("_", " ")
    return template.format(name=cleaned)


def normalize_class_name(name: str) -> str:
    return name.strip().lower().replace("-", " ").replace("_", " ")


def class_name_key(name: str) -> str:
    return "".join(ch for ch in normalize_class_name(name) if ch.isalnum())


def filter_coco_gt_to_class_names(coco_gt_dict: dict, class_names: list[str]) -> dict:
    target_name_to_id = {
        class_name_key(name): idx
        for idx, name in enumerate(class_names)
    }
    old_to_new = {}
    for category in coco_gt_dict["categories"]:
        key = class_name_key(category["name"])
        if key in target_name_to_id:
            old_to_new[int(category["id"])] = target_name_to_id[key]

    annotations = []
    for ann in coco_gt_dict["annotations"]:
        old_category_id = int(ann["category_id"])
        if old_category_id not in old_to_new:
            continue
        remapped = dict(ann)
        remapped["category_id"] = old_to_new[old_category_id]
        annotations.append(remapped)

    return {
        "info": coco_gt_dict.get("info", {}),
        "licenses": coco_gt_dict.get("licenses", []),
        "images": coco_gt_dict["images"],
        "annotations": annotations,
        "categories": [{"id": idx, "name": name} for idx, name in enumerate(class_names)],
    }


def detect(
    model: OwlV2,
    pixel_values: torch.Tensor,
    token_ids: torch.Tensor,
    attention_mask: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Run OWLv2 open-vocabulary detection."""
    batch_size = pixel_values.shape[0]
    pruning = model.vision_model.encoder.active_prune() is not None
    if pruning or pixel_values.shape[-2:] != (model.image_size, model.image_size):
        # Token pruning and padding-free (cropped) inputs go through the model's own
        # detection path; its outputs cover only the tokens the tower kept.
        query_embeds = model.get_text_features(token_ids, attention_mask)
        query_mask = token_ids[..., 0] > 0
        pred_logits, objectness_logits, pred_boxes, _, _ = model.forward_object_detection_from_embeddings(
            pixel_values, query_embeds, query_mask
        )
        return pred_logits, objectness_logits, pred_boxes

    # This evaluator accepts one unbatched query bank and expands it for every
    # image. Do this unconditionally: query count can coincidentally equal batch
    # size, which made the old shape heuristic collapse evaluation to one query.
    token_ids = token_ids.repeat(batch_size, 1)
    if attention_mask is not None:
        attention_mask = attention_mask.repeat(batch_size, 1)
    num_queries = token_ids.shape[0] // batch_size

    image_feats, _ = model._image_grid_features(pixel_values)
    image_feats = model.point_slot_features(image_feats)
    text_features = model.get_text_features(token_ids, attention_mask)
    text_features = text_features.reshape(batch_size, num_queries, -1)
    query_token_ids = token_ids.reshape(batch_size, num_queries, -1)
    query_mask = query_token_ids[..., 0] > 0

    pred_logits, _ = model.class_head(image_feats, text_features, query_mask)
    objectness_logits = model.objectness_head(image_feats)[..., 0]
    pred_boxes = torch.sigmoid(model.box_head(image_feats) + model.detection_box_bias)
    return pred_logits, objectness_logits, pred_boxes


def load_eval_spec(path: str | Path | None) -> dict | None:
    if path is None:
        return None
    with Path(path).open(encoding="utf-8") as handle:
        spec = json.load(handle)
    buckets = spec.get("buckets")
    if not isinstance(buckets, dict) or not buckets:
        raise ValueError(f"Evaluation spec {path} has no buckets")
    assigned = [class_name_key(name) for names in buckets.values() for name in names]
    duplicates = sorted(name for name in set(assigned) if assigned.count(name) > 1)
    if duplicates:
        raise ValueError(f"Evaluation spec assigns classes to multiple buckets: {duplicates}")
    return spec


def apply_text_checkpoint(
    model: OwlV2, checkpoint_path: str | Path | dict, *, wise_alpha: float = 1.0
) -> dict:
    """Load a full, delta or vision-LoRA checkpoint written by train_text.py.

    LoRA adapters are merged into plain linear layers, so the model stays an
    ordinary ``OwlV2``. ``wise_alpha`` < 1 then interpolates every weight toward
    the pretrained one (WiSE-FT): ``w = w0 + wise_alpha * (w - w0)``.
    """
    checkpoint = (
        checkpoint_path
        if isinstance(checkpoint_path, dict)
        else torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    )
    if not 0.0 <= wise_alpha <= 1.0:
        raise ValueError(f"wise_alpha must be in [0, 1], got {wise_alpha}")
    pretrained = (
        {name: value.detach().to("cpu", copy=True) for name, value in model.state_dict().items()}
        if wise_alpha != 1.0
        else None
    )
    checkpoint_format = checkpoint.get("format")
    lora_formats = {"owlv2-text-finetune-lora-full-v1", "owlv2-text-finetune-lora-delta-v1"}
    valid_formats = {"owlv2-text-finetune-full-v1", "owlv2-text-finetune-delta-v1"} | lora_formats
    if checkpoint_format not in valid_formats:
        raise ValueError(
            f"Unsupported checkpoint format {checkpoint_format!r}; expected one of {sorted(valid_formats)}"
        )
    if checkpoint_format in lora_formats:
        # The adapter topology lives in the trainer (PEFT), which also imports this
        # module, so import it lazily and only when an adapter needs it.
        import sys

        repo_root = str(Path(__file__).resolve().parents[1])
        if repo_root not in sys.path:
            sys.path.insert(0, repo_root)
        from prototype_train.train_text import apply_text_checkpoint as apply_adapter_checkpoint
        from prototype_train.train_text import merge_vision_lora

        apply_adapter_checkpoint(model, checkpoint)
        merge_vision_lora(model)
    else:
        incompatible = model.load_state_dict(
            checkpoint["model_state_dict"],
            strict=checkpoint_format == "owlv2-text-finetune-full-v1",
        )
        if checkpoint_format.endswith("delta-v1") and incompatible.unexpected_keys:
            raise RuntimeError(f"Unexpected checkpoint keys: {incompatible.unexpected_keys}")
    if pretrained is not None:
        with torch.no_grad():
            for name, value in model.state_dict().items():
                if value.is_floating_point():
                    value.lerp_(pretrained[name].to(value.device), 1.0 - wise_alpha)
    model.fine_tuned = True
    model.class_head.constant_logit_scale = None
    return checkpoint


def checkpoint_touches_vision(checkpoint: dict) -> bool:
    """Does this checkpoint change the weights a TensorRT engine has baked in?"""
    return any(
        key.startswith("vision_model.")
        for key in checkpoint.get("model_state_dict", {})
    )


def build_owlv2_model(
    model_size: str,
    device: str,
    *,
    tensorrt: bool = False,
    engine_path: str | Path | None = None,
    engine_dir: str | Path = "trt_engines",
    batch_size: int = 8,
    allow_torch_fallback: bool = False,
) -> OwlV2:
    """Load OWLv2, optionally running the vision tower through TensorRT.

    ``OwlV2TRT`` only overrides ``_get_vision_outputs``, so the text tower, the
    heads and the pre/postprocessing are the same objects either way and the
    evaluator does not need to know which one it got. The engine is exported and
    built on first use and cached under ``engine_dir``; because the export runs
    off the *pretrained* vision weights, a fine-tuned vision tower needs a fresh
    engine (see ``checkpoint_touches_vision``).
    """
    if not tensorrt:
        return OwlV2(model_size).eval().to(device)

    from OWLv2torch.torch_version.owlv2_tensorrt import OwlV2TRT

    model = (
        OwlV2TRT(
            engine_path=engine_path,
            output_dir=engine_dir,
            model_type=model_size,
            min_batch=1,
            opt_batch=batch_size,
            max_batch=batch_size,
        )
        .eval()
        .to(device)
    )
    if model.trt is None:
        message = (
            f"TensorRT engine unavailable at {model.engine_path} (needs the "
            "'tensorrt' package and a CUDA device)."
        )
        if not allow_torch_fallback:
            raise RuntimeError(message + " Pass --trt-allow-fallback to run in torch instead.")
        print(f"[WARN] {message} Falling back to the torch vision tower.")
        return model

    # A cached engine carries the batch profile it was built with, so a rerun at
    # a larger --batch-size would otherwise die inside execute_async_v3.
    profile = model.trt.engine.get_tensor_profile_shape("image", 0)
    min_batch, max_batch = int(profile[0][0]), int(profile[2][0])
    if not min_batch <= batch_size <= max_batch:
        raise ValueError(
            f"Cached engine {model.engine_path} was built for batch "
            f"{min_batch}..{max_batch}, but this run uses --batch-size {batch_size}. "
            "Delete the engine to rebuild it, or pick a batch size in range."
        )
    print(f"TensorRT vision tower: {model.engine_path} (batch {min_batch}..{max_batch})")
    return model


def build_query_plan(
    class_names: list[str], query_template: str, aliases: dict[str, list[str]] | None,
) -> tuple[list[str], list[list[int]]]:
    if "{name}" not in query_template:
        raise ValueError("query_template must contain a '{name}' placeholder")
    aliases_by_key = {
        class_name_key(name): values for name, values in (aliases or {}).items()
    }
    queries: list[str] = []
    indices_by_class: list[list[int]] = []
    for class_name in class_names:
        names = aliases_by_key.get(class_name_key(class_name), [class_name])
        if not names:
            raise ValueError(f"Alias list for {class_name!r} is empty")
        indices = []
        for name in names:
            indices.append(len(queries))
            queries.append(class_name_to_query(name, query_template))
        indices_by_class.append(indices)
    return queries, indices_by_class


def pool_query_logits(
    logits: torch.Tensor, indices_by_class: list[list[int]]
) -> torch.Tensor:
    """Max-pool alias logits into the fixed evaluation class space."""
    if len(indices_by_class) == logits.shape[-1] and all(
        indices == [index] for index, indices in enumerate(indices_by_class)
    ):
        return logits
    return torch.stack(
        [logits[..., indices].amax(dim=-1) for indices in indices_by_class], dim=-1
    )


class CocoFileDetectionDataset(Dataset):
    """Any COCO-detection JSON paired with the image root its file_names resolve in.

    With ``tile_size > 0`` each image is split into overlapping crops and every
    crop becomes one inference item; the crop origin travels as ``offset`` so the
    inference loop shifts detections back into full-image coordinates. Ground
    truth is always the untiled image, so the metric stays comparable across
    tiling settings. Overlapping tiles do re-detect the same object, which is
    what ``merge_tiled_detections`` is for.
    """

    def __init__(
        self,
        ann_file: str | Path,
        image_root: str | Path,
        limit: Optional[int] = None,
        class_names: Optional[list[str]] = None,
        tile_size: int = 0,
        tile_overlap: int = 200,
    ):
        self.ann_file = Path(ann_file)
        self.image_root = Path(image_root)
        with open(self.ann_file, "r") as f:
            coco = json.load(f)

        categories = sorted(coco.get("categories", []), key=lambda c: int(c["id"]))
        file_class_names = [str(c["name"]) for c in categories]
        if class_names is None:
            self.class_names = file_class_names
        else:
            available = {class_name_key(name) for name in file_class_names}
            unknown = [n for n in class_names if class_name_key(n) not in available]
            if unknown:
                raise ValueError(
                    f"{self.ann_file} has no categories named {unknown}; "
                    f"available: {file_class_names}"
                )
            self.class_names = list(class_names)
        raw_coco_gt = {
            "info": coco.get("info", {}),
            "licenses": coco.get("licenses", []),
            "images": list(coco.get("images", [])),
            "annotations": list(coco.get("annotations", [])),
            "categories": list(coco.get("categories", [])),
        }
        # Inference labels are contiguous query positions. COCO files such as
        # xView retain sparse source category IDs, so remap their ground truth
        # once rather than silently comparing query 0 against category 11.
        self.coco_gt = filter_coco_gt_to_class_names(raw_coco_gt, self.class_names)

        images = list(self.coco_gt["images"])
        if limit is not None:
            images = images[:limit]
            image_ids = {int(img["id"]) for img in images}
            self.coco_gt["images"] = images
            self.coco_gt["annotations"] = [
                ann for ann in self.coco_gt["annotations"]
                if int(ann["image_id"]) in image_ids
            ]
        self.images = images

        self.items: list[tuple[dict, tuple[int, int, int, int]]] = []
        for image_info in self.images:
            width, height = self._image_size(image_info)
            for tile in generate_tiles(width, height, tile_size, tile_overlap):
                self.items.append((image_info, tile))

    def _image_size(self, image_info: dict) -> tuple[int, int]:
        width = image_info.get("width")
        height = image_info.get("height")
        if not width or not height:
            with Image.open(self.image_root / image_info["file_name"]) as image:
                width, height = image.size
        return int(width), int(height)

    def __len__(self) -> int:
        return len(self.items)

    def __getitem__(self, idx: int) -> dict:
        image_info, (x0, y0, x1, y1) = self.items[idx]
        path = self.image_root / image_info["file_name"]
        with Image.open(path) as image:
            image = image.convert("RGB")
            width, height = image.size
            if (x0, y0, x1, y1) == (0, 0, width, height):
                crop = image.copy()
            else:
                crop = image.crop((x0, y0, x1, y1)).copy()
        return {
            "image": crop,
            "image_id": int(image_info["id"]),
            "target_size": (crop.height, crop.width),
            "offset": (float(x0), float(y0)),
        }

    def build_coco_gt(self) -> dict:
        return self.coco_gt


class DiorDetectionDataset(Dataset):
    def __init__(self, split: str = "test", limit: Optional[int] = None):
        from datasets import load_dataset

        ds = load_dataset("HichTala/dior", split=split)
        if limit is not None:
            ds = ds.select(range(min(limit, len(ds))))
        self.ds = ds
        self.class_names: list[str] = ds.features["objects"]["category"].feature.names

    def __len__(self) -> int:
        return len(self.ds)

    def __getitem__(self, idx: int) -> dict:
        sample = self.ds[idx]
        image = sample["image"].convert("RGB")
        return {
            "image": image,
            "image_id": int(sample["image_id"]),
            "target_size": (image.height, image.width),
            "offset": (0.0, 0.0),
        }

    def build_coco_gt(self) -> dict:
        images = []
        annotations = []
        ann_id = 1
        for sample in self.ds:
            img_id = int(sample["image_id"])
            images.append({
                "id": img_id,
                "width": int(sample["width"]),
                "height": int(sample["height"]),
                "file_name": f"{img_id}.jpg",
            })
            bboxes = sample["objects"]["bbox"]
            cats = sample["objects"]["category"]
            areas = sample["objects"].get("area")
            for i, (bbox, cat) in enumerate(zip(bboxes, cats)):
                x, y, w, h = [float(v) for v in bbox]
                area = float(areas[i]) if areas is not None else w * h
                annotations.append({
                    "id": ann_id,
                    "image_id": img_id,
                    "category_id": int(cat),
                    "bbox": [x, y, w, h],
                    "area": area,
                    "iscrowd": 0,
                })
                ann_id += 1

        return {
            "info": {"description": "DIOR test set (HichTala/dior)"},
            "licenses": [],
            "images": images,
            "annotations": annotations,
            "categories": [{"id": i, "name": n} for i, n in enumerate(self.class_names)],
        }


class FashionpediaDetectionDataset(Dataset):
    """Fashionpedia split adapted to the inference and COCO-eval interfaces.

    Hugging Face stores Fashionpedia boxes as Pascal VOC ``xyxy`` coordinates.
    ``build_coco_gt`` converts them to the COCO ``xywh`` representation used by
    the evaluation helpers in this repository.
    """

    def __init__(
        self,
        split: str = "val",
        limit: Optional[int] = None,
        cache_dir: Optional[str | Path] = None,
        dataset=None,
    ):
        if dataset is None:
            from datasets import load_dataset

            dataset = load_dataset(
                FASHIONPEDIA_DATASET_ID,
                split=split,
                cache_dir=str(cache_dir) if cache_dir is not None else None,
            )
        if limit is not None:
            dataset = dataset.select(range(min(limit, len(dataset))))
        self.ds = dataset
        self.split = split
        self.class_names: list[str] = (
            dataset.features["objects"]["category"].feature.names
        )

    def __len__(self) -> int:
        return len(self.ds)

    def __getitem__(self, idx: int) -> dict:
        sample = self.ds[idx]
        image = sample["image"].convert("RGB")
        return {
            "image": image,
            "image_id": int(sample["image_id"]),
            "target_size": (image.height, image.width),
            "offset": (0.0, 0.0),
        }

    def build_coco_gt(self) -> dict:
        images = []
        annotations = []
        ann_id = 1
        metadata = (
            self.ds.remove_columns("image")
            if "image" in self.ds.column_names
            else self.ds
        )
        for sample in metadata:
            img_id = int(sample["image_id"])
            images.append({
                "id": img_id,
                "width": int(sample["width"]),
                "height": int(sample["height"]),
                "file_name": f"{img_id}.jpg",
            })
            bboxes = sample["objects"]["bbox"]
            cats = sample["objects"]["category"]
            areas = sample["objects"].get("area")
            for i, (bbox, cat) in enumerate(zip(bboxes, cats)):
                x_min, y_min, x_max, y_max = [float(v) for v in bbox]
                width = max(0.0, x_max - x_min)
                height = max(0.0, y_max - y_min)
                if width <= 0.0 or height <= 0.0:
                    continue
                area = float(areas[i]) if areas is not None else width * height
                annotations.append({
                    "id": ann_id,
                    "image_id": img_id,
                    "category_id": int(cat),
                    "bbox": [x_min, y_min, width, height],
                    "area": area,
                    "iscrowd": 0,
                })
                ann_id += 1

        return {
            "info": {
                "description": (
                    f"Fashionpedia {self.split} set ({FASHIONPEDIA_DATASET_ID})"
                )
            },
            "licenses": [],
            "images": images,
            "annotations": annotations,
            "categories": [
                {"id": i, "name": name}
                for i, name in enumerate(self.class_names)
            ],
        }


def parse_dota_label(label_path: Path) -> list[dict]:
    annotations: list[dict] = []
    with open(label_path, "r") as f:
        for raw_line in f:
            line = raw_line.strip()
            if not line or line.startswith("imagesource:") or line.startswith("gsd:"):
                continue
            parts = line.split()
            if len(parts) < 10:
                continue
            try:
                coords = [float(v) for v in parts[:8]]
            except ValueError:
                continue
            class_name = parts[8]
            try:
                difficult = int(parts[9])
            except ValueError:
                difficult = 0
            xs = coords[0::2]
            ys = coords[1::2]
            x_min, x_max = min(xs), max(xs)
            y_min, y_max = min(ys), max(ys)
            w = max(0.0, x_max - x_min)
            h = max(0.0, y_max - y_min)
            annotations.append({
                "class_name": class_name,
                "difficult": difficult,
                "bbox_xywh": (x_min, y_min, w, h),
            })
    return annotations


def discover_dota_samples(data_root: Path) -> list[dict]:
    img_dir = data_root / "images"
    lbl_dir = data_root / "labels"
    if not img_dir.is_dir() or not lbl_dir.is_dir():
        raise FileNotFoundError(
            f"Expected '{img_dir}' and '{lbl_dir}' to exist. Use --data-root to override."
        )

    samples: list[dict] = []
    img_paths = sorted(
        p for p in img_dir.iterdir()
        if p.suffix.lower() in (".png", ".jpg", ".jpeg", ".tif", ".tiff", ".bmp")
    )
    for idx, img_path in enumerate(img_paths, start=1):
        lbl_path = lbl_dir / (img_path.stem + ".txt")
        if not lbl_path.exists():
            continue
        samples.append({
            "image_id": idx,
            "stem": img_path.stem,
            "image_path": img_path,
            "label_path": lbl_path,
        })
    return samples


def generate_tiles(
    width: int,
    height: int,
    tile_size: int,
    overlap: int,
) -> list[tuple[int, int, int, int]]:
    if tile_size <= 0:
        return [(0, 0, width, height)]
    stride = max(1, tile_size - overlap)

    def _starts(extent: int) -> list[int]:
        if extent <= tile_size:
            return [0]
        starts = list(range(0, max(0, extent - tile_size) + 1, stride))
        last = extent - tile_size
        if starts[-1] != last:
            starts.append(last)
        return starts

    tiles = []
    for y0 in _starts(height):
        for x0 in _starts(width):
            x1 = min(width, x0 + tile_size) if tile_size < width else width
            y1 = min(height, y0 + tile_size) if tile_size < height else height
            tiles.append((x0, y0, x1, y1))
    return tiles


class DotaDetectionDataset(Dataset):
    def __init__(
        self,
        data_root: Path,
        limit: Optional[int] = None,
        tile_size: int = 0,
        tile_overlap: int = 200,
        include_difficult: bool = False,
    ):
        self.class_names = list(DOTA_V1_5_CLASSES)
        self.class_to_id = {name: i for i, name in enumerate(self.class_names)}
        self.include_difficult = include_difficult

        samples = discover_dota_samples(data_root)
        if limit is not None:
            samples = samples[:limit]
        self.samples = samples

        self.items: list[tuple[dict, tuple[int, int, int, int], tuple[int, int]]] = []
        for sample in self.samples:
            with Image.open(sample["image_path"]) as im:
                width, height = im.size
            for tile in generate_tiles(width, height, tile_size, tile_overlap):
                self.items.append((sample, tile, (width, height)))

    def __len__(self) -> int:
        return len(self.items)

    def __getitem__(self, idx: int) -> dict:
        sample, (x0, y0, x1, y1), (width, height) = self.items[idx]
        with Image.open(sample["image_path"]) as image:
            image = image.convert("RGB")
            if (x0, y0, x1, y1) == (0, 0, width, height):
                crop = image.copy()
            else:
                crop = image.crop((x0, y0, x1, y1)).copy()
        return {
            "image": crop,
            "image_id": int(sample["image_id"]),
            "target_size": (crop.height, crop.width),
            "offset": (float(x0), float(y0)),
        }

    def build_coco_gt(self) -> dict:
        images: list[dict] = []
        annotations: list[dict] = []
        ann_id = 1
        for sample in self.samples:
            with Image.open(sample["image_path"]) as im:
                width, height = im.size
            images.append({
                "id": sample["image_id"],
                "width": width,
                "height": height,
                "file_name": sample["image_path"].name,
            })
            for ann in parse_dota_label(sample["label_path"]):
                if not self.include_difficult and ann["difficult"] == 1:
                    continue
                cls_name = ann["class_name"]
                if cls_name not in self.class_to_id:
                    continue
                x, y, w, h = ann["bbox_xywh"]
                if w <= 0 or h <= 0:
                    continue
                annotations.append({
                    "id": ann_id,
                    "image_id": sample["image_id"],
                    "category_id": self.class_to_id[cls_name],
                    "bbox": [x, y, w, h],
                    "area": w * h,
                    "iscrowd": 0,
                })
                ann_id += 1

        return {
            "info": {"description": "DOTAv1.5 (local)"},
            "licenses": [],
            "images": images,
            "annotations": annotations,
            "categories": [{"id": i, "name": n} for i, n in enumerate(self.class_names)],
        }


def collate_detection_items(samples: list[dict]) -> dict:
    return {
        "images": [sample["image"] for sample in samples],
        "image_ids": [int(sample["image_id"]) for sample in samples],
        "target_sizes": [sample["target_size"] for sample in samples],
        "offsets": [sample["offset"] for sample in samples],
    }


def run_owlv2_inference(
    model: OwlV2,
    dataset: Dataset,
    class_names: list[str],
    device: str,
    score_threshold: float,
    top_k: Optional[int],
    batch_size: int,
    fast_preprocess: bool,
    use_autocast: bool,
    num_workers: int,
    desc: str,
    query_template: str = SATELLITE_QUERY_TEMPLATE,
    query_aliases: dict[str, list[str]] | None = None,
    pad_drop: bool = False,
    detector_engine=None,
    multi_label: bool = False,
) -> list[dict]:
    queries, indices_by_class = build_query_plan(
        class_names, query_template, query_aliases
    )
    if query_aliases:
        print(
            f"Alias pooling: {len(queries)} text queries -> "
            f"{len(class_names)} fixed evaluation classes"
        )
    text_inputs = tokenize(queries, context_length=16, truncate=True).to(device)
    attention_mask = (text_inputs == 0).to(device)
    if detector_engine is not None:
        # The engine runs tower and heads; the torch model only encodes the queries once.
        with torch.inference_mode():
            query_embeds = model.get_text_features(text_inputs, attention_mask)

    def _predict(m, pixels):
        if detector_engine is not None:
            logits, objectness, boxes, _ = detector_engine(pixels, query_embeds)[:4]
        else:
            logits, objectness, boxes = detect(m, pixels, text_inputs, attention_mask)
        return pool_query_logits(logits, indices_by_class), objectness, boxes

    return run_detection_inference(
        model=model,
        dataset=dataset,
        device=device,
        score_threshold=score_threshold,
        top_k=top_k,
        batch_size=batch_size,
        fast_preprocess=fast_preprocess,
        use_autocast=use_autocast,
        num_workers=num_workers,
        desc=desc,
        predict_fn=_predict,
        postprocess_model=model,
        pad_drop=pad_drop,
        multi_label=multi_label,
    )


def run_prototype_inference(
    model,
    dataset: Dataset,
    device: str,
    score_threshold: float,
    top_k: Optional[int],
    batch_size: int,
    fast_preprocess: bool,
    use_autocast: bool,
    num_workers: int,
    desc: str,
) -> list[dict]:
    def _predict(m, pixels):
        outputs = m(pixels)
        return outputs[1], outputs[2], outputs[3]

    return run_detection_inference(
        model=model,
        dataset=dataset,
        device=device,
        score_threshold=score_threshold,
        top_k=top_k,
        batch_size=batch_size,
        fast_preprocess=fast_preprocess,
        use_autocast=use_autocast,
        num_workers=num_workers,
        desc=desc,
        predict_fn=_predict,
        postprocess_model=model.owl,
        preprocess_model=model.owl,
    )


def run_detection_inference(
    model,
    dataset: Dataset,
    device: str,
    score_threshold: float,
    top_k: Optional[int],
    batch_size: int,
    fast_preprocess: bool,
    use_autocast: bool,
    num_workers: int,
    desc: str,
    predict_fn: Callable,
    postprocess_model,
    preprocess_model=None,
    pad_drop: bool = False,
    multi_label: bool = False,
) -> list[dict]:
    preprocess_model = preprocess_model or model
    # set_preprocessing(pad_drop=/long_side=) crops inside preprocess_image.
    pad_drop = pad_drop or getattr(preprocess_model, "preprocess_pad_drop", False)

    loader_kwargs = {
        "batch_size": batch_size,
        "shuffle": False,
        "num_workers": max(0, num_workers),
        "collate_fn": collate_detection_items,
        "pin_memory": False,
    }
    if num_workers > 0:
        loader_kwargs["persistent_workers"] = True
        loader_kwargs["prefetch_factor"] = 2
    if pad_drop and isinstance(dataset, CocoFileDetectionDataset):
        # A padding-free batch shares its largest grid, so batch similar aspect ratios.
        def aspect(index):
            x0, y0, x1, y1 = dataset.items[index][1]
            return (y1 - y0) / max(1, x1 - x0)

        loader_kwargs["sampler"] = sorted(range(len(dataset)), key=aspect)

    detections: list[dict] = []
    device_type = torch.device(device).type
    autocast_enabled = use_autocast and device_type == "cuda"
    loader = DataLoader(dataset, **loader_kwargs)

    for batch in tqdm(loader, total=len(loader), desc=f"{desc} (bs={batch_size})"):
        images = batch["images"]
        image_ids = batch["image_ids"]
        offsets = batch["offsets"]
        target_sizes = torch.tensor(batch["target_sizes"], dtype=torch.float32, device=device)
        # Resizing on the device: the CPU resize runs serially in this process and
        # left the 5070 Ti idle ~2/3 of the time on DIOR (24 img/s).
        pixel_values = preprocess_model.preprocess_image(
            images, fast=fast_preprocess, device=device if fast_preprocess else None
        ).to(device)
        if pad_drop:
            # Drop the patches that are all square padding (bottom and right).
            rows, cols = preprocess_model.padding_free_grid(batch["target_sizes"])
            patch = preprocess_model.patch_size
            pixel_values = pixel_values[..., : rows * patch, : cols * patch]

        with torch.inference_mode():
            with torch.autocast(
                device_type=device_type,
                dtype=torch.float16,
                enabled=autocast_enabled,
            ):
                pred_logits, objectness_logits, pred_boxes = predict_fn(model, pixel_values)
                boxes_xyxy_batch = postprocess_model.postprocess_boxes(pred_boxes.float(), target_sizes)

        if multi_label:
            max_scores, max_labels, token_index = OwlV2.select_detections(
                pred_logits, objectness_logits, top_k=top_k or 300, multi_label=True
            )
            boxes_xyxy_batch = boxes_xyxy_batch.gather(1, token_index[..., None].expand(-1, -1, 4))
        else:
            pred_logits = pred_logits.float()
            objectness_logits = objectness_logits.float()
            class_probs = torch.sigmoid(pred_logits)
            obj_probs = torch.sigmoid(objectness_logits)
            scores_per_class = class_probs * obj_probs.unsqueeze(-1)
            max_scores, max_labels = scores_per_class.max(dim=-1)

        for b, img_id in enumerate(image_ids):
            scores_b = max_scores[b]
            labels_b = max_labels[b]
            boxes_b = boxes_xyxy_batch[b]

            keep = scores_b >= score_threshold
            scores_b = scores_b[keep]
            labels_b = labels_b[keep]
            boxes_b = boxes_b[keep]

            if top_k is not None and scores_b.numel() > top_k:
                top_idx = torch.topk(scores_b, top_k).indices
                scores_b = scores_b[top_idx]
                labels_b = labels_b[top_idx]
                boxes_b = boxes_b[top_idx]

            boxes_np = boxes_b.detach().cpu().numpy()
            scores_np = scores_b.detach().cpu().numpy()
            labels_np = labels_b.detach().cpu().numpy()
            ox, oy = offsets[b]

            for box, score, label in zip(boxes_np, scores_np, labels_np):
                x1, y1, x2, y2 = [float(v) for v in box]
                detections.append({
                    "image_id": int(img_id),
                    "category_id": int(label),
                    "bbox": [x1 + ox, y1 + oy, x2 - x1, y2 - y1],
                    "score": float(score),
                })

    return detections


def merge_tiled_detections(
    detections: list[dict], iou_threshold: float
) -> list[dict]:
    """Suppress the duplicates that sliding-window inference creates at seams.

    Every tile overlapping an object detects it, so without this an object in an
    overlap region contributes several near-identical boxes and all but one are
    scored as false positives. NMS is run per (image, class) group; input order
    is preserved for the survivors.
    """
    if iou_threshold <= 0.0 or not detections:
        return detections
    from torchvision.ops import batched_nms

    boxes = torch.tensor(
        [
            [d["bbox"][0], d["bbox"][1], d["bbox"][0] + d["bbox"][2], d["bbox"][1] + d["bbox"][3]]
            for d in detections
        ],
        dtype=torch.float32,
    )
    scores = torch.tensor([float(d["score"]) for d in detections], dtype=torch.float32)
    group_ids: dict[tuple[int, int], int] = {}
    groups = []
    for detection in detections:
        key = (int(detection["image_id"]), int(detection["category_id"]))
        groups.append(group_ids.setdefault(key, len(group_ids)))
    keep = batched_nms(boxes, scores, torch.tensor(groups), iou_threshold)
    return [detections[i] for i in sorted(keep.tolist())]


def coco_eval_with_custom_sizes(
    coco_gt_dict: dict,
    detections: list[dict],
    class_names: list[str],
    title: str,
    max_detections: int = 100,
) -> dict[str, float]:
    from faster_coco_eval import COCO, COCOeval_faster

    if not coco_gt_dict["annotations"]:
        print(f"\n=== {title}: COCO mAP ===")
        print("No matching GT annotations — skipping COCO eval.")
        return {}
    coco_gt = COCO(coco_gt_dict)
    if not detections:
        print("No detections produced — skipping COCO eval.")
        return {}
    coco_dt = coco_gt.loadRes(detections)

    cocoeval = COCOeval_faster(coco_gt, coco_dt, iouType="bbox")
    cocoeval.params.areaRng = [list(r) for _, r in AREA_RANGES]
    cocoeval.params.areaRngLbl = [lbl for lbl, _ in AREA_RANGES]
    if max_detections <= 10:
        raise ValueError("max_detections must be greater than 10")
    cocoeval.params.maxDets = [1, 10, max_detections]
    cocoeval.evaluate()
    cocoeval.accumulate()

    precision = cocoeval.eval["precision"]
    recall = cocoeval.eval["recall"]
    iou_thrs = cocoeval.params.iouThrs
    max_dets = cocoeval.params.maxDets
    iou50_idx = int(np.where(np.isclose(iou_thrs, 0.50))[0][0])
    iou75_idx = int(np.where(np.isclose(iou_thrs, 0.75))[0][0])
    last_md_idx = len(max_dets) - 1

    def _mean(arr: np.ndarray) -> float:
        valid = arr[arr > -1]
        return float(valid.mean()) if valid.size else float("nan")

    print(f"\n=== {title}: COCO mAP ===")
    print(f"{'metric':<28s} {'IoU':<14s} {'value':>8s}")
    metrics = {}
    for area_idx, (lbl, _) in enumerate(AREA_RANGES):
        ap_all = _mean(precision[:, :, :, area_idx, last_md_idx])
        if lbl == "all":
            metrics["map"] = ap_all
        elif lbl in {"small", "medium", "large"}:
            metrics[f"map_{lbl}"] = ap_all
        print(f"  AP   area={lbl:<10s}    @[0.50:0.95]   {ap_all:>8.4f}")
        if lbl == "all":
            ap_50 = _mean(precision[iou50_idx, :, :, area_idx, last_md_idx])
            ap_75 = _mean(precision[iou75_idx, :, :, area_idx, last_md_idx])
            metrics["map_50"] = ap_50
            metrics["map_75"] = ap_75
            print(f"  AP   area={lbl:<10s}    @0.50          {ap_50:>8.4f}")
            print(f"  AP   area={lbl:<10s}    @0.75          {ap_75:>8.4f}")

    print()
    for area_idx, (lbl, _) in enumerate(AREA_RANGES):
        ar = _mean(recall[:, :, area_idx, last_md_idx])
        print(f"  AR   area={lbl:<10s}  maxDets={max_dets[-1]:<4d}  {ar:>8.4f}")

    print("\n=== Per-class AP @[0.50:0.95] (area=all) ===")
    all_idx = next(i for i, (lbl, _) in enumerate(AREA_RANGES) if lbl == "all")
    for k, name in enumerate(class_names):
        per_cls = _mean(precision[:, :, k, all_idx, last_md_idx])
        print(f"  {name:30s} {per_cls:.4f}")
    return metrics


def evaluate_fixed_buckets(
    coco_gt: dict,
    detections: list[dict],
    class_names: list[str],
    buckets: dict[str, list[str]],
    title: str,
    max_detections: int,
) -> dict[str, dict[str, float]]:
    """Re-average the same detections in frozen, disjoint class buckets."""
    dataset_keys = {class_name_key(name) for name in class_names}
    assigned_keys = {
        class_name_key(name) for names in buckets.values() for name in names
    }
    missing = sorted(assigned_keys - dataset_keys)
    unassigned = sorted(dataset_keys - assigned_keys)
    if missing or unassigned:
        raise ValueError(
            "Frozen buckets must partition the evaluation vocabulary exactly; "
            f"missing_from_dataset={missing}, unassigned_dataset_classes={unassigned}"
        )
    old_label_by_key = {
        class_name_key(name): label for label, name in enumerate(class_names)
    }
    results = {}
    for bucket_name, bucket_classes in buckets.items():
        gt = filter_coco_gt_to_class_names(coco_gt, bucket_classes)
        new_label_by_key = {
            class_name_key(name): label for label, name in enumerate(bucket_classes)
        }
        old_to_new = {
            old_label_by_key[key]: new_label_by_key[key]
            for key in new_label_by_key
        }
        bucket_detections = []
        for detection in detections:
            old_label = int(detection["category_id"])
            if old_label in old_to_new:
                remapped = dict(detection)
                remapped["category_id"] = old_to_new[old_label]
                bucket_detections.append(remapped)
        results[bucket_name] = coco_eval_with_custom_sizes(
            gt,
            bucket_detections,
            bucket_classes,
            title=f"{title} / {bucket_name} ({len(bucket_classes)} classes)",
            max_detections=max_detections,
        )
    return results


def save_detections(path: str, detections: list[dict]) -> None:
    import json

    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    with open(path, "w") as f:
        json.dump(detections, f)


def build_eval_dataset(args):
    if args.dataset == "coco":
        if args.ann_file is None or args.image_root is None:
            raise ValueError("--ann-file and --image-root are required for --dataset coco")
        dataset = CocoFileDetectionDataset(
            ann_file=args.ann_file,
            image_root=args.image_root,
            limit=args.limit,
            class_names=args.classes,
            tile_size=args.tile_size,
            tile_overlap=args.tile_overlap,
        )
        title = args.title or Path(args.ann_file).stem
    elif args.dataset == "dior":
        split = args.split or "test"
        dataset = DiorDetectionDataset(split=split, limit=args.limit)
        title = args.title or f"DIOR {split}"
    elif args.dataset == "fashionpedia":
        split = args.split or "val"
        dataset = FashionpediaDetectionDataset(
            split=split,
            limit=args.limit,
            cache_dir=args.hf_cache_dir,
        )
        title = args.title or f"Fashionpedia {split}"
    elif args.dataset == "dota":
        dataset = DotaDetectionDataset(
            data_root=args.data_root,
            limit=args.limit,
            tile_size=args.tile_size,
            tile_overlap=args.tile_overlap,
            include_difficult=args.include_difficult,
        )
        title = args.title or "DOTAv1.5"
    else:
        raise ValueError(f"Unknown dataset: {args.dataset}")
    return dataset, title


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Evaluate OWLv2 on COCO, DIOR, DOTA, or Fashionpedia."
    )
    parser.add_argument(
        "--dataset",
        choices=["coco", "dior", "dota", "fashionpedia"],
        required=True,
    )
    parser.add_argument("--model-size", default=None, choices=["base", "large"])
    parser.add_argument(
        "--checkpoint", type=Path,
        help="Full, delta or LoRA checkpoint written by prototype_train/train_text.py.",
    )
    parser.add_argument(
        "--wise-alpha", type=float, default=1.0,
        help="WiSE-FT: interpolate --checkpoint toward the pretrained weights (1 = as trained, 0 = pretrained).",
    )
    parser.add_argument("--ann-file", type=Path, default=None, help="COCO annotation JSON.")
    parser.add_argument("--image-root", type=Path, default=None, help="COCO image root.")
    parser.add_argument(
        "--split",
        default=None,
        help="Hugging Face split (default: test for DIOR, val for Fashionpedia).",
    )
    parser.add_argument("--hf-cache-dir", type=Path, default=None)
    parser.add_argument("--data-root", type=Path, default=Path("data/dotav1_5"))
    parser.add_argument("--tile-size", type=int, default=0)
    parser.add_argument("--tile-overlap", type=int, default=200)
    parser.add_argument(
        "--tile-nms-iou", type=float, default=0.0,
        help="If >0, NMS detections across tile seams per image and class.",
    )
    parser.add_argument(
        "--classes", nargs="+", default=None,
        help=(
            "Restrict --dataset coco to these category names. mAP is an average "
            "over whatever class set you pass, so numbers from different sets "
            "are not comparable."
        ),
    )
    parser.add_argument("--include-difficult", action="store_true")
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--score-threshold", type=float, default=0.0)
    parser.add_argument("--top-k", type=int, default=300)
    parser.add_argument(
        "--eval-max-detections", type=int, default=100,
        help=(
            "COCO maxDets ceiling. 100 is standard COCO AP; values above 100 "
            "produce an explicitly non-standard dense-source metric."
        ),
    )
    parser.add_argument("--batch-size", type=int, default=None)
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument(
        "--tensorrt", action="store_true",
        help="Run the vision tower through TensorRT (engine cached per model size).",
    )
    parser.add_argument("--trt-engine", type=Path, default=None)
    parser.add_argument("--trt-engine-dir", type=Path, default=Path("trt_engines"))
    parser.add_argument("--trt-allow-fallback", action="store_true")
    parser.add_argument("--fast-preprocess", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--no-autocast", dest="autocast", action="store_false")
    parser.set_defaults(autocast=True)
    parser.add_argument("--save-detections", default=None)
    parser.add_argument("--save-metrics", default=None)
    parser.add_argument("--title", default=None)
    parser.add_argument(
        "--query-template",
        default=None,
        help="Text prompt template containing {name}; defaults by dataset type.",
    )
    parser.add_argument(
        "--eval-spec", type=Path,
        help=(
            "Frozen bucket/alias JSON. DIOR defaults to docs/xview-eval-spec.json; "
            "pass --no-buckets to disable bucket reporting."
        ),
    )
    parser.add_argument("--no-buckets", action="store_true")
    parser.add_argument(
        "--alias-pooling", action="store_true",
        help="Pool the eval spec's fine-grained aliases into each fixed target class.",
    )
    parser.add_argument(
        "--pad-drop", action="store_true",
        help="Drop the patches that are all square padding (non-square images; batches are "
        "sorted by aspect ratio for COCO-format datasets).",
    )
    parser.add_argument(
        "--blur", type=float, default=0.0,
        help="Gaussian blur sigma (pixels of the resized image); 0.5 helps natural images zero-shot.",
    )
    parser.add_argument(
        "--long-side", type=int, default=None,
        help="Resize the long side to this inside the original canvas (keeps the position "
        "embeddings; implies --pad-drop). 768 is the speed knob for natural and aerial images.",
    )
    parser.add_argument(
        "--multi-label", action="store_true",
        help="Rank every (token, class) pair by class x sqrt(objectness) instead of one class per "
        "token. Helps natural images, slightly hurts DIOR.",
    )
    parser.add_argument(
        "--constant-logit-scale", action="store_true",
        help="Replace the pretrained class head's per-patch logit_scale with its COCO-train mean "
        "(pretrained weights only; refused on fine-tuned checkpoints).",
    )
    parser.add_argument(
        "--prune-scorer", type=Path, default=None,
        help="Token pruning with a scorer from tools/arch_speedup/distill_scorer.py.",
    )
    parser.add_argument("--prune-keep", type=float, default=None,
                        help="Fraction of the full patch grid kept after the scorer's block.")
    parser.add_argument("--prune-threshold", type=float, default=None,
                        help="Adaptive keep: each image keeps the tokens scoring above this logit, "
                        "at least --prune-keep of the grid (give a small one, e.g. 0.02).")
    parser.add_argument(
        "--trt-detector-engine", type=Path, default=None,
        help="Engine from tools/arch_speedup/export_pruned.py (tower + heads, pruning baked in); "
        "combine with --pad-drop for padding-free inputs.",
    )
    parser.add_argument(
        "--student-checkpoint", type=Path, default=None,
        help="Distilled student tower from tools/distill/train_distill.py (OwlV2Student: the student "
        "replaces the vision tower; text tower, heads and preprocessing are OWLv2's).",
    )
    parser.add_argument("--student-no-ema", action="store_true",
                        help="Use the raw student weights even when the checkpoint holds an EMA.")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()
    if args.student_checkpoint is not None and (
        args.tensorrt or args.checkpoint or args.prune_scorer or args.trt_detector_engine
    ):
        raise SystemExit("--student-checkpoint replaces the vision tower; drop --tensorrt/--checkpoint/"
                         "--prune-scorer/--trt-detector-engine.")
    if args.student_checkpoint is not None:
        args.model_size = args.model_size or "base"
    if args.trt_detector_engine is not None and (
        args.tensorrt or args.prune_scorer or args.checkpoint or args.constant_logit_scale
    ):
        raise SystemExit("--trt-detector-engine already holds the tower, heads and pruning of the "
                         "original weights; drop --tensorrt/--prune-scorer/--checkpoint/--constant-logit-scale.")

    checkpoint = None
    if args.checkpoint:
        checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
        checkpoint_model_size = checkpoint.get("model_type")
        if checkpoint_model_size not in {"base", "large"}:
            raise ValueError(
                f"Checkpoint has invalid model_type={checkpoint_model_size!r}"
            )
        if args.model_size is not None and checkpoint_model_size != args.model_size:
            raise ValueError(
                f"Checkpoint model_type={checkpoint_model_size!r}, "
                f"but --model-size={args.model_size!r}"
            )
        args.model_size = args.model_size or checkpoint_model_size
    args.model_size = args.model_size or "large"
    if args.batch_size is None:
        args.batch_size = 32 if args.model_size == "base" else 8
    if args.top_k is not None and args.top_k < args.eval_max_detections:
        raise ValueError("--top-k cannot be smaller than --eval-max-detections")

    eval_spec_path = args.eval_spec
    if eval_spec_path is None and args.dataset == "dior":
        eval_spec_path = DEFAULT_XVIEW_EVAL_SPEC
    eval_spec = load_eval_spec(eval_spec_path)
    if args.alias_pooling and eval_spec is None:
        raise ValueError("--alias-pooling requires --eval-spec")

    dataset, title = build_eval_dataset(args)
    print(f"Loaded {args.dataset}: {len(dataset)} samples/crops")
    print(f"Classes ({len(dataset.class_names)}): {dataset.class_names}")

    print(f"Loading OwlV2 ({args.model_size}) on {args.device}...")
    if args.tensorrt and checkpoint is not None and checkpoint_touches_vision(checkpoint):
        raise SystemExit(
            f"{args.checkpoint} fine-tunes the vision tower, but the TensorRT engine "
            "is exported from the pretrained weights before any checkpoint is "
            "applied - the run would silently measure the pretrained tower. "
            "Drop --tensorrt for this checkpoint."
        )
    if args.student_checkpoint is not None:
        from OWLv2torch.torch_version.distill import OwlV2Student

        model = OwlV2Student.from_checkpoint(args.student_checkpoint, use_ema=not args.student_no_ema)
        if model.model_type != args.model_size:
            raise ValueError(f"Student checkpoint is for OWLv2-{model.model_type}, not --model-size {args.model_size}")
        model = model.eval().to(args.device)
        print(f"Student tower from {args.student_checkpoint} (step {model.checkpoint_step}, "
              f"{model.distill_config['student']['backbone']} / {model.distill_config['student']['neck']}, "
              f"EMA weights: {model.loaded_ema})")
    else:
        model = build_owlv2_model(
            args.model_size,
            args.device,
            tensorrt=args.tensorrt,
            engine_path=args.trt_engine,
            engine_dir=args.trt_engine_dir,
            batch_size=args.batch_size,
            allow_torch_fallback=args.trt_allow_fallback,
        )
    if checkpoint is not None:
        apply_text_checkpoint(model, checkpoint, wise_alpha=args.wise_alpha)
        print(f"Loaded fine-tuned weights from {args.checkpoint} (wise_alpha={args.wise_alpha})")
    if args.constant_logit_scale:
        model.set_constant_logit_scale()
        print(f"Constant logit scale: {model.constant_logit_scale:.4f}")
    if args.prune_scorer is not None:
        model.load_token_scorer(args.prune_scorer, keep=args.prune_keep, threshold=args.prune_threshold)
        print(f"Token pruning: {model.token_pruning}")
    model.set_preprocessing(blur=args.blur, long_side=args.long_side, pad_drop=args.pad_drop)
    detector_engine = None
    if args.trt_detector_engine is not None:
        from OWLv2torch.torch_version.owlv2_tensorrt import PaddingFreeDetectorTRT

        detector_engine = PaddingFreeDetectorTRT(args.trt_detector_engine, device=args.device)
        print(f"TensorRT detector engine: {args.trt_detector_engine}")
    query_template = args.query_template
    if query_template is None:
        query_template = (
            eval_spec.get("evaluation_prompt_template")
            if eval_spec is not None
            else SATELLITE_QUERY_TEMPLATE if args.dataset in {"dior", "dota"}
            else PHOTO_QUERY_TEMPLATE
        )
    print(f"Evaluation prompt: {query_template!r}")
    print(
        f"Detection policy: inference top_k={args.top_k}; "
        f"COCO maxDets={args.eval_max_detections}"
        + (" (standard)" if args.eval_max_detections == 100 else " (non-standard dense metric)")
    )
    detections = run_owlv2_inference(
        model,
        dataset,
        dataset.class_names,
        device=args.device,
        score_threshold=args.score_threshold,
        top_k=args.top_k,
        batch_size=args.batch_size,
        fast_preprocess=args.fast_preprocess,
        use_autocast=args.autocast,
        num_workers=args.num_workers,
        desc=f"{title} inference",
        query_template=query_template,
        query_aliases=(eval_spec.get("query_aliases") if args.alias_pooling else None),
        detector_engine=detector_engine,
        multi_label=args.multi_label,
    )

    if args.tile_size and args.tile_nms_iou > 0:
        before = len(detections)
        detections = merge_tiled_detections(detections, args.tile_nms_iou)
        print(
            f"Cross-tile NMS @IoU {args.tile_nms_iou}: "
            f"{before} -> {len(detections)} detections"
        )

    if args.save_detections:
        save_detections(args.save_detections, detections)
        print(f"Wrote {len(detections)} detections to {args.save_detections}")

    coco_gt = dataset.build_coco_gt()
    full_metrics = coco_eval_with_custom_sizes(
        coco_gt,
        detections,
        dataset.class_names,
        title=title,
        max_detections=args.eval_max_detections,
    )
    bucket_metrics = {}
    if eval_spec is not None and not args.no_buckets:
        bucket_metrics = evaluate_fixed_buckets(
            coco_gt,
            detections,
            dataset.class_names,
            eval_spec["buckets"],
            title,
            args.eval_max_detections,
        )
    if args.save_metrics:
        payload = {
            "dataset": args.dataset,
            "model_size": args.model_size,
            "tensorrt": args.tensorrt and getattr(model, "trt", None) is not None,
            "checkpoint": str(args.checkpoint) if args.checkpoint else None,
            "student_checkpoint": str(args.student_checkpoint) if args.student_checkpoint else None,
            "wise_alpha": args.wise_alpha if args.checkpoint else None,
            "query_template": query_template,
            "alias_pooling": args.alias_pooling,
            "eval_spec": str(eval_spec_path) if eval_spec_path else None,
            "eval_spec_version": eval_spec.get("version") if eval_spec else None,
            "buckets_definition": eval_spec.get("buckets") if eval_spec else None,
            "inference_top_k": args.top_k,
            "blur": args.blur,
            "long_side": args.long_side,
            "pad_drop": args.pad_drop or args.long_side is not None,
            "multi_label": args.multi_label,
            "constant_logit_scale": args.constant_logit_scale,
            "eval_max_detections": args.eval_max_detections,
            "full": full_metrics,
            "buckets": bucket_metrics,
        }
        path = Path(args.save_metrics)
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("w", encoding="utf-8") as handle:
            json.dump(payload, handle, indent=2)
            handle.write("\n")
        print(f"Wrote metrics to {path}")


if __name__ == "__main__":
    main()
