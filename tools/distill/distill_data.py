"""Unlabelled-image batches for distilling the OWLv2 tower, preprocessed as OWLv2 does.

The DataLoader workers only decode JPEGs and build the (tiny, sparse) resize
operators of ``OwlV2.preprocess_image``'s fast path for each image's size and
augmentation; :func:`assemble_batch` applies them on the GPU. The result is the
pixels ``preprocess_image`` gives (SquarePad + HF/scipy resize + CLIP
normalisation, the content in the top-left of the 960 canvas), with:

- ``long_side``: the image resized to this many pixels inside the canvas, as
  ``set_preprocessing(long_side=...)`` does (box priors and position
  embeddings unchanged);
- horizontal flip of the source image;
- square batches (the full 960 x 960 canvas) or padding-free ones (cropped to
  the batch's largest padding-free grid, ``OwlV2.padding_free_grid``).

Every image also gets a token mask of its own padding-free grid: tokens
outside it are pure padding for that image.

Batches are a deterministic function of (seed, global sample counter), so a
resumed run continues the same image and augmentation stream.
"""

from __future__ import annotations

import json
import math
import multiprocessing
import os
import random
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from scipy import sparse as sps
from torch.utils.data import Dataset, Sampler

from OWLv2torch.torch_version.owlv2 import OPENAI_CLIP_MEAN, OPENAI_CLIP_STD, _mirror_index, _scipy_resize_taps

IMAGE_EXTS = {".jpg", ".jpeg", ".png"}
PATCH = 16
CANVAS = 960


def list_source(source: str, seed: int) -> list[str]:
    """``folder[:count]``: every image in ``folder``, or a seeded sample of ``count``."""
    folder, count = source, None
    head, _, tail = source.rpartition(":")
    if head and tail.isdigit():
        folder, count = head, int(tail)
    with os.scandir(folder) as entries:
        files = sorted(e.path for e in entries if os.path.splitext(e.name)[1].lower() in IMAGE_EXTS)
    if not files:
        raise FileNotFoundError(f"no images in {folder}")
    if count is not None and count < len(files):
        files = sorted(random.Random(f"{seed}:{folder}").sample(files, count))
    return files


def split_sources(sources: list[str], val_images: int, seed: int):
    """All source images, minus a fixed held-out set of ``val_images`` (spread over the sources)."""
    for source in sources:
        if "val2017" in Path(source.rpartition(":")[0] if source.rpartition(":")[2].isdigit() else source).parts:
            raise ValueError(f"{source} holds the COCO evaluation images; do not train on it")
    paths = []
    for source in sources:
        paths += list_source(source, seed)
    rng = random.Random(seed)
    order = list(range(len(paths)))
    rng.shuffle(order)
    held = set(order[:val_images])
    val = [paths[i] for i in sorted(held)]
    train = [p for i, p in enumerate(paths) if i not in held]
    return train, val


def _decode(path: str) -> torch.Tensor:
    with Image.open(path) as image:
        rgb = image.convert("RGB")
        return torch.from_numpy(np.array(rgb))  # HWC uint8


def _header_size(path: str) -> tuple[int, int]:
    with Image.open(path) as image:
        return image.height, image.width


def image_sizes(paths: list[str], cache: Path | None = None, workers: int = 8) -> list[tuple[int, int]]:
    """``(height, width)`` of every image from its header, cached in a JSON file shared by runs."""
    known = {}
    cache = Path(cache) if cache else None
    if cache is not None and cache.exists():
        known = json.loads(cache.read_text())
    missing = [p for p in paths if p not in known]
    if missing:
        with multiprocessing.get_context("fork").Pool(workers) as pool:
            for path, size in zip(missing, pool.map(_header_size, missing, chunksize=256)):
                known[path] = list(size)
        if cache is not None:
            cache.parent.mkdir(parents=True, exist_ok=True)
            tmp = cache.with_name(cache.name + ".tmp")
            tmp.write_text(json.dumps(known))
            tmp.replace(cache)
    return [tuple(known[p]) for p in paths]


class ImageStream(Dataset):
    """Global sample counter ``k`` -> (k, decoded image), batch-aligned and aspect-grouped.

    Each epoch is a seeded permutation, cut into groups of ``group`` batches
    whose images are sorted by aspect ratio and split into batches, and the
    batches are shuffled. A padding-free batch then shares a tight grid (mixed
    orientations would make nearly every batch the full square). The last
    ``len % batch_size`` images of each permutation sit that epoch out, so batch
    ``b`` is always samples ``b * batch_size ...``. ``shuffle=False`` gives the
    images in aspect order, once (for held-out evaluation).
    """

    def __init__(self, paths: list[str], sizes: list[tuple[int, int]], seed: int, batch_size: int,
                 shuffle: bool = True, group: int = 64):
        self.paths = paths
        self.aspect = np.array([h / w for h, w in sizes], dtype=np.float64)
        self.seed, self.batch_size, self.shuffle, self.group = seed, batch_size, shuffle, group
        self.epoch_len = len(paths) - len(paths) % batch_size if shuffle else len(paths)
        if self.epoch_len == 0:
            raise ValueError(f"fewer images ({len(paths)}) than one batch ({batch_size})")
        self.sorted_order = np.argsort(self.aspect, kind="stable")
        self._order = (None, None)

    def __len__(self):
        return self.epoch_len

    def epoch_order(self, epoch: int) -> np.ndarray:
        rng = np.random.default_rng([self.seed, epoch])
        perm = rng.permutation(len(self.paths))[: self.epoch_len]
        size = self.group * self.batch_size
        batches = []
        for start in range(0, len(perm), size):
            chunk = perm[start:start + size]
            chunk = chunk[np.argsort(self.aspect[chunk], kind="stable")]
            batches += [chunk[i:i + self.batch_size] for i in range(0, len(chunk), self.batch_size)]
        order = rng.permutation(len(batches))
        return np.concatenate([batches[i] for i in order])

    def _index(self, k: int) -> int:
        if not self.shuffle:
            return int(self.sorted_order[k % len(self.paths)])
        epoch, pos = divmod(k, self.epoch_len)
        if self._order[0] != epoch:
            self._order = (epoch, self.epoch_order(epoch))
        return int(self._order[1][pos])

    def __getitem__(self, k: int):
        path = self.paths[self._index(k)]
        try:
            return k, _decode(path)
        except Exception as error:  # a corrupt file: take the next one, deterministically
            print(f"[distill_data] skipping {path}: {error}")
            return self[k + 1]


class BatchCounter(Sampler):
    """Yields batches of consecutive global sample counters from ``start`` on (forever, or ``limit`` samples)."""

    def __init__(self, batch_size: int, start: int = 0, limit: int | None = None):
        self.batch_size, self.start, self.limit = batch_size, start, limit

    def __iter__(self):
        k = self.start
        while self.limit is None or k < self.limit:
            end = k + self.batch_size if self.limit is None else min(k + self.batch_size, self.limit)
            yield list(range(k, end))
            k = end

    def __len__(self):
        if self.limit is None:
            raise TypeError("infinite sampler")
        return math.ceil((self.limit - self.start) / self.batch_size)


def preprocess_parts(h: int, w: int, side: int, rows: int, cols: int, blur: float = 0.0) -> dict:
    """``owlv2._preprocess_operators`` as plain CSR arrays: resize ``h`` x ``w`` into a
    ``side`` square (padded bottom/right), optional blur, keep the top-left ``rows`` x ``cols``.

    The padding's 0.5 fill is returned as two vectors (``fill = 0.5 * (1 - outer(wx, wy))``).
    """
    n = max(h, w)
    mix = sps.identity(side, format="csr")
    if blur > 0:
        radius = max(1, int(3 * blur + 0.5))
        offsets = np.arange(-radius, radius + 1)
        kernel = np.exp(-0.5 * (offsets / blur) ** 2)
        taps = _mirror_index(np.arange(side)[:, None] + offsets, side)
        mix = sps.csr_matrix(
            (np.broadcast_to(kernel / kernel.sum(), taps.shape).ravel(),
             (np.repeat(np.arange(side), len(offsets)), taps.ravel())),
            shape=(side, side),
        )

    def axis(content, out, scale):
        r, c, weights, image_weight = _scipy_resize_taps(content, n, side)
        resize = sps.csr_matrix((weights * scale, (r, c)), shape=(side, content))
        op = (mix[:out] @ resize).tocsr()
        op.sum_duplicates()
        op.sort_indices()
        return (torch.from_numpy(op.indptr.astype(np.int64)), torch.from_numpy(op.indices.astype(np.int64)),
                torch.from_numpy(op.data.astype(np.float32))), torch.from_numpy(
                    np.asarray(mix[:out] @ image_weight, dtype=np.float32))

    ay, wy = axis(h, rows, 1.0 / 255)
    ax, wx = axis(w, cols, 1.0)
    return {"ay": ay, "ax": ax, "wy": wy, "wx": wx, "shape": (h, w, rows, cols)}


@dataclass
class AugmentConfig:
    square_prob: float = 0.5        # full 960 canvas; else padding-free
    flip_prob: float = 0.5
    shrink_prob: float = 0.3        # resize the long side below 960
    min_long_side: int = 512        # multiple of 16
    blur: float = 0.0
    grid_multiple: int = 1          # padding-free batch grids rounded up to this many tokens (fewer distinct shapes)


class BatchBuilder:
    """``collate_fn`` (runs in the workers): decide augmentation, grids and resize operators."""

    def __init__(self, seed: int, augment: AugmentConfig | None, padding_free: bool = True):
        self.seed = seed
        self.augment = augment
        self.padding_free = padding_free  # used when augment is None (validation)

    def __call__(self, samples):
        ks = [k for k, _ in samples]
        images = [image for _, image in samples]
        aug = self.augment
        rng = np.random.default_rng([self.seed, 7919, ks[0]])
        if aug is None:
            square = not self.padding_free
            sides = [CANVAS] * len(images)
            flips = [False] * len(images)
        else:
            square = bool(rng.random() < aug.square_prob)
            choices = np.arange(aug.min_long_side, CANVAS, PATCH)
            sides = [int(rng.choice(choices)) if len(choices) and rng.random() < aug.shrink_prob else CANVAS
                     for _ in images]
            flips = [bool(rng.random() < aug.flip_prob) for _ in images]
        grids = []
        for image, side in zip(images, sides):
            h, w = image.shape[:2]
            P = side // PATCH
            grids.append((math.ceil(h * P / max(h, w) - 1e-6), math.ceil(w * P / max(h, w) - 1e-6)))
        if square:
            batch_grid = (CANVAS // PATCH, CANVAS // PATCH)
        else:
            batch_grid = (max(r for r, _ in grids), max(c for _, c in grids))
            if aug is not None and aug.grid_multiple > 1:
                m = aug.grid_multiple
                batch_grid = tuple(min(CANVAS // PATCH, -(-v // m) * m) for v in batch_grid)
        parts = []
        blur = 0.0 if aug is None else aug.blur
        for i, (image, side, (r, c)) in enumerate(zip(images, sides, grids)):
            if flips[i]:
                images[i] = image.flip(1).contiguous()
            h, w = image.shape[:2]
            parts.append(preprocess_parts(h, w, side, r * PATCH, c * PATCH, blur))
        return {"ks": ks, "images": images, "parts": parts, "grids": grids, "batch_grid": batch_grid,
                "square": square, "long_sides": sides, "flips": flips}


_NORM_CACHE = {}


def _norm(device):
    if device not in _NORM_CACHE:
        mean, std = torch.tensor(OPENAI_CLIP_MEAN), torch.tensor(OPENAI_CLIP_STD)
        _NORM_CACHE[device] = ((1 / std).to(device), (-mean / std).to(device), ((0.5 - mean) / std).to(device))
    return _NORM_CACHE[device]


def _apply_parts(hwc: torch.Tensor, parts: dict) -> torch.Tensor:
    """``OwlV2._preprocess_fast`` with worker-built operators: uint8 HWC -> normalised (3, rows, cols)."""
    device = hwc.device
    h, w, rows, cols = parts["shape"]
    c = hwc.shape[-1]
    ay = torch.sparse_csr_tensor(*(t.to(device, non_blocking=True) for t in parts["ay"]), size=(rows, h))
    ax = torch.sparse_csr_tensor(*(t.to(device, non_blocking=True) for t in parts["ax"]), size=(cols, w))
    wy, wx = parts["wy"].to(device, non_blocking=True), parts["wx"].to(device, non_blocking=True)
    inv_std, shift, _ = _norm(device)
    y = torch.sparse.mm(ay, hwc.reshape(h, w * c).float())
    y = y.view(rows, w, c).transpose(0, 1).reshape(w, rows * c)
    out = torch.sparse.mm(ax, y).view(cols, rows, c)
    out = out + (0.5 * (1 - torch.outer(wx, wy))).unsqueeze(-1)
    return torch.addcmul(shift, out, inv_std).permute(2, 1, 0)


def assemble_batch(batch: dict, device="cuda"):
    """GPU pixels ``[B, 3, R*16, C*16]`` (fp32, CLIP-normalised) and the valid-token mask ``[B, R*C]``."""
    R, C = batch["batch_grid"]
    B = len(batch["images"])
    _, _, pad = _norm(device)
    pixels = pad.view(1, 3, 1, 1).expand(B, 3, R * PATCH, C * PATCH).contiguous()
    valid = torch.zeros(B, R, C, dtype=torch.bool, device=device)
    for i, (image, parts, (r, c)) in enumerate(zip(batch["images"], batch["parts"], batch["grids"])):
        hwc = image.to(device, non_blocking=True)
        pixels[i, :, : r * PATCH, : c * PATCH] = _apply_parts(hwc, parts)
        valid[i, :r, :c] = True
    return pixels, valid.flatten(1)
