"""Distil OWLv2-base's vision tower into a small CNN student (ConvNeXt-T by default).

No labels: on unlabelled images the frozen teacher and the student see the
same preprocessed pixels (OWLv2 preprocessing, square or padding-free batches,
random flip and long side), and the student learns the teacher's per-token
``image_feats`` plus the query-free outputs of the (frozen) detection heads run
on the student's features: class embedding direction, logit shift/scale,
objectness and boxes. The grids correspond one to one, so no matching is
needed; tokens that are pure padding for an image are left out of the loss.

The student is an ``OwlV2Student`` (``OWLv2torch/torch_version/distill.py``):
the text tower, heads and box bias are the teacher's, so held-out teacher
agreement and zero-shot COCO mAP are measured with the repo's own detection
path (``tools/ovd_eval.py --student-checkpoint`` scores a saved checkpoint).

python tools/distill/train_distill.py --steps 20000 --out-dir text_checkpoints/distill/pilot
python tools/distill/train_distill.py --resume text_checkpoints/distill/pilot/last.pt
"""

from __future__ import annotations

import argparse
import contextlib
import copy
import io
import json
import math
import sys
import time
import warnings
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader

REPO = Path(__file__).resolve().parents[2]
for path in (REPO, REPO / "tools", Path(__file__).resolve().parent):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

from OWLv2torch.torch_version.distill import (  # noqa: E402
    DEFAULT_BACKBONE, DenseTeacher, OwlV2Student, query_free_outputs, save_student_checkpoint,
)
from distill_data import (  # noqa: E402
    AugmentConfig, BatchBuilder, BatchCounter, ImageStream, assemble_batch, image_sizes, split_sources,
)

warnings.filterwarnings("ignore", message="Sparse")

DEFAULT_SOURCES = ["/mnt/datasets/coco/train2017", "/mnt/datasets/coco/test2017"]
COCO_ANN = "/mnt/datasets/coco/annotations/instances_val2017_mini500.json"
COCO_IMAGES = "/mnt/datasets/coco/val2017"
LOSS_NAMES = ("feat_cos", "feat_l1", "cls_cos", "shift_scale", "bank", "bank_bce", "obj", "obj_logit", "box", "giou")


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    data = p.add_argument_group("data")
    data.add_argument("--sources", nargs="+", default=DEFAULT_SOURCES, help="folder[:count] (count: seeded sample)")
    data.add_argument("--val-images", type=int, default=256, help="held out from the sources for teacher agreement")
    data.add_argument("--workers", type=int, default=8)
    data.add_argument("--size-cache", type=Path, default=REPO / "text_checkpoints" / "distill" / "image_sizes.json",
                      help="image header sizes (for aspect-grouped batches), shared by runs")
    data.add_argument("--square-prob", type=float, default=0.5, help="batches fed as the full 960 canvas")
    data.add_argument("--flip-prob", type=float, default=0.5)
    data.add_argument("--shrink-prob", type=float, default=0.3, help="images resized to a random long side < 960")
    data.add_argument("--min-long-side", type=int, default=512)
    data.add_argument("--grid-multiple", type=int, default=1,
                      help="round padding-free batch grids up to this many tokens: cuDNN autotunes every new "
                      "input shape (seconds each), and without autotuning landscape batches run ~1.7x slower")
    data.add_argument("--pad-weight", type=float, default=0.0,
                      help="loss weight of tokens that are pure padding for their image (0: left out)")
    model = p.add_argument_group("model")
    model.add_argument("--backbone", default=DEFAULT_BACKBONE)
    model.add_argument("--neck", default="fuse", choices=["fuse", "s16"])
    model.add_argument("--no-neck-dw", dest="neck_dw", action="store_false", help="drop the residual depthwise 3x3")
    model.add_argument("--no-pretrained", dest="pretrained", action="store_false")
    model.add_argument("--drop-path", type=float, default=0.0)
    model.add_argument("--global-context", action="store_true",
                       help="neck branch: per-image, per-channel modulation from content-masked pooled stride-32 "
                       "features (the teacher's patch * CLS form); zero-initialised, fuse neck only")
    model.add_argument("--global-hidden", type=int, default=768, help="hidden width of the --global-context MLP")
    model.add_argument("--neck-blocks", type=int, default=0,
                       help="ConvNeXt blocks at the full 768 width on the stride-16 grid, after the fusion")
    model.add_argument("--neck-mlp-ratio", type=float, default=2.0)
    model.add_argument("--neck-pos", action="store_true", help="learned absolute position embedding in the neck")
    model.add_argument("--train-heads", action="store_true", help="also train copies of the class/objectness/box heads")
    model.add_argument("--head-start-step", type=int, default=0,
                       help="heads stay at the teacher's weights until this step (feature warm-up)")
    model.add_argument("--head-warmup-steps", type=int, default=500, help="linear LR ramp of the heads from then on")
    model.add_argument("--grad-checkpointing", action="store_true")
    model.add_argument("--compile", action="store_true",
                       help="torch.compile the student per input shape (static; ~1.25x on the tower, ~40 s per "
                       "shape, so use --grid-multiple and long runs)")
    model.add_argument("--compile-after", type=int, default=20,
                       help="a batch shape runs uncompiled until it has been seen this often")
    teacher = p.add_argument_group("teacher")
    teacher.add_argument("--teacher-checkpoint", default=None, help="train_text.py checkpoint (default: pretrained)")
    teacher.add_argument("--teacher-backend", default="trt", choices=["trt", "torch"])
    teacher.add_argument("--engine-dir", default=str(REPO / "trt_engines"))
    teacher.add_argument("--teacher-max-batch", type=int, default=16)
    optim = p.add_argument_group("optimisation")
    optim.add_argument("--steps", type=int, default=20000)
    optim.add_argument("--batch-size", type=int, default=8)
    optim.add_argument("--lr-backbone", type=float, default=2e-4)
    optim.add_argument("--lr-neck", type=float, default=1e-3)
    optim.add_argument("--lr-heads", type=float, default=1e-5)
    optim.add_argument("--weight-decay", type=float, default=0.05)
    optim.add_argument("--wd-heads", type=float, default=0.0, help="weight decay of the (pretrained) heads")
    optim.add_argument("--warmup-steps", type=int, default=1000)
    optim.add_argument("--min-lr-ratio", type=float, default=0.01)
    optim.add_argument("--clip-grad", type=float, default=1.0)
    optim.add_argument("--ema-decay", type=float, default=0.0, help="EMA of the student (0: off); evals use it")
    optim.add_argument("--fp16-accumulation", action="store_true", help="fp16 GEMM accumulation for the student")
    optim.add_argument("--max-minutes", type=float, default=None, help="stop training after this much wall time")
    loss = p.add_argument_group("losses (weight 0 disables)")
    loss.add_argument("--w-feat-cos", type=float, default=1.0)
    loss.add_argument("--w-feat-l1", type=float, default=1.0)
    loss.add_argument("--w-cls-cos", type=float, default=1.0)
    loss.add_argument("--w-shift-scale", type=float, default=0.05)
    loss.add_argument("--w-bank", type=float, default=0.1,
                      help="smooth-L1 on class logits against a bank of random vocabulary words (see --bank-size)")
    loss.add_argument("--bank-size", type=int, default=1024,
                      help="'a photo of a <word>' for this many random whole words of the CLIP BPE vocabulary "
                      "(COCO class-name words excluded)")
    loss.add_argument("--w-bank-bce", type=float, default=0.0,
                      help="binary KL(teacher || student) on the sigmoid of the bank logits, summed over the words: "
                      "unlike the smooth-L1, it is carried by the few words a token scores highly")
    loss.add_argument("--bank-l1-words", type=int, default=0,
                      help="smooth-L1 bank term on this many random bank words per step (0: all)")
    loss.add_argument("--bank-bce-tokens", type=int, default=512, help="tokens per image for --w-bank-bce")
    loss.add_argument("--w-obj", type=float, default=1.0)
    loss.add_argument("--w-obj-logit", type=float, default=0.0,
                      help="smooth-L1 on the objectness logit: the KL on probabilities barely sees the ranking of "
                      "the many low-objectness tokens, which the top-k selection depends on")
    loss.add_argument("--logit-ramp-steps", type=int, default=3000,
                      help="ramp the logit-unit losses (shift_scale, bank) in linearly over this many steps: their "
                      "gradients (x logit scale ~20-40) swamp the feature losses while the features are far off")
    loss.add_argument("--w-box", type=float, default=5.0)
    loss.add_argument("--w-giou", type=float, default=0.0, help="GIoU loss on the boxes (same token weights as --w-box)")
    loss.add_argument("--box-floor", type=float, default=0.0,
                      help="box token weight is this + sigmoid(teacher objectness): detections are ranked by class "
                      "score, so low-objectness tokens need boxes too")
    loss.add_argument("--no-standardise-features", dest="standardise_features", action="store_false",
                      help="feature losses on raw image_feats (dominated by a few huge constant channels)")
    loss.add_argument("--stats-batches", type=int, default=50, help="batches for the teacher feature statistics")
    loss.add_argument("--obj-lambda", type=float, default=4.0,
                      help="token weight 1 + lambda * sigmoid(teacher objectness) for the feature and class losses")
    log = p.add_argument_group("logging and evaluation")
    log.add_argument("--out-dir", type=Path, default=None)
    log.add_argument("--resume", type=Path, default=None, help="last.pt of a run; its arguments are reused")
    log.add_argument("--log-every", type=int, default=50)
    log.add_argument("--val-every", type=int, default=1000)
    log.add_argument("--coco-every", type=int, default=4000)
    log.add_argument("--save-every", type=int, default=2000)
    log.add_argument("--no-checkpoints", action="store_true",
                     help="write no last.pt/final.pt (periodic or final); the run cannot be resumed")
    log.add_argument("--eval-checkpoint", type=Path, default=None,
                     help="at the end, write the EMA weights only (tower and trained heads) here, for "
                     "tools/ovd_eval.py --student-checkpoint; meant to be deleted after evaluation")
    log.add_argument("--coco-ann", default=COCO_ANN)
    log.add_argument("--coco-images", default=COCO_IMAGES)
    log.add_argument("--coco-batch", type=int, default=32)
    log.add_argument("--seed", type=int, default=0)
    return p.parse_args(argv)


# --------------------------------------------------------------------------- losses


def _binary_entropy(p):
    p = p.clamp(1e-6, 1 - 1e-6)
    return -(p * p.log() + (1 - p) * (1 - p).log())


def _giou_loss(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    """1 - GIoU of matching ``cxcywh`` boxes (any leading shape)."""
    ax0, ay0, ax1, ay1 = a[..., 0] - a[..., 2] / 2, a[..., 1] - a[..., 3] / 2, a[..., 0] + a[..., 2] / 2, a[..., 1] + a[..., 3] / 2
    bx0, by0, bx1, by1 = b[..., 0] - b[..., 2] / 2, b[..., 1] - b[..., 3] / 2, b[..., 0] + b[..., 2] / 2, b[..., 1] + b[..., 3] / 2
    inter = (torch.min(ax1, bx1) - torch.max(ax0, bx0)).clamp_min(0) * (torch.min(ay1, by1) - torch.max(ay0, by0)).clamp_min(0)
    union = a[..., 2] * a[..., 3] + b[..., 2] * b[..., 3] - inter
    hull = (torch.max(ax1, bx1) - torch.min(ax0, bx0)) * (torch.max(ay1, by1) - torch.min(ay0, by0))
    return 1 - inter / union.clamp_min(1e-7) + (hull - union) / hull.clamp_min(1e-7)


def build_text_bank(model, size: int, seed: int, exclude_ann: str | None = None, device="cuda"):
    """``[size, text_dim]`` normalised query embeddings of 'a photo of a <word>' for random whole
    words of the CLIP BPE vocabulary: a vocabulary-agnostic probe of the class-embedding directions
    the text side can see (no evaluation class names; COCO's are excluded)."""
    import random as _random

    from OWLv2torch import tokenize
    from OWLv2torch.utils.tokenizer import SimpleTokenizer

    exclude = set()
    if exclude_ann and Path(exclude_ann).exists():
        for category in json.loads(Path(exclude_ann).read_text())["categories"]:
            exclude.update(category["name"].lower().split())
    words = sorted({w[:-4] for w in SimpleTokenizer().encoder if w.endswith("</w>") and w[:-4].isalpha()
                    and len(w) >= 8 and w[:-4] not in exclude})
    words = _random.Random(seed).sample(words, min(size, len(words)))
    tokens = tokenize([f"a photo of a {w}" for w in words], context_length=16, truncate=True).to(device)
    with torch.no_grad():
        embeds, _ = model.encode_detection_queries(tokens)
    return F.normalize(embeds.float(), dim=-1), words


def bank_logits(o: dict, bank: torch.Tensor) -> torch.Tensor:
    """OWLv2's class logits of every token against the bank: (cos + shift) * scale."""
    ce = F.normalize(o["class_embeds"].float(), dim=-1)
    return (ce @ bank.T + o["shift"].float()[..., None]) * o["scale"].float()[..., None]


@torch.no_grad()
def teacher_feature_stats(teacher: DenseTeacher, loader, batches: int, device="cuda"):
    """Per-channel mean and std of the teacher's ``image_feats`` over valid tokens.

    OWLv2's ``image_feats`` carry a few huge, nearly constant channels (on a COCO image
    the top 5 |mean| channels hold ~86% of the squared norm), so a plain cosine or L1
    on them is ~0.96 for a student that outputs the mean token. The feature losses
    therefore compare standardised features ``(f - mean) / std``.
    """
    n, s1, s2 = 0, None, None
    for i, batch in enumerate(loader):
        if i >= batches:
            break
        pixels, valid = assemble_batch(batch, device)
        f = teacher.image_feats(pixels).float()[valid].double()
        s1 = f.sum(0) if s1 is None else s1 + f.sum(0)
        s2 = (f * f).sum(0) if s2 is None else s2 + (f * f).sum(0)
        n += f.shape[0]
    mean = s1 / n
    std = (s2 / n - mean * mean).clamp_min(1e-8).sqrt()
    return mean.float(), std.float()


def standardise(f: torch.Tensor, stats) -> torch.Tensor:
    mean, std = stats
    return (f.float() - mean) / std


def distill_losses(s: dict, t: dict, valid: torch.Tensor, args, bank: torch.Tensor | None = None,
                   logit_factor: float = 1.0, stats=None, head_factor: float = 1.0) -> dict:
    """Per-term losses (unweighted), each a weighted mean over tokens."""
    tokens = valid.float() + args.pad_weight * (~valid).float()
    p_t = torch.sigmoid(t["obj"].float())
    w = tokens * (1 + args.obj_lambda * p_t)
    w_sum = w.sum().clamp_min(1e-6)
    out = {}
    sf, tf = s["feats"].float(), t["feats"].float()
    if stats is not None:
        sf, tf = standardise(sf, stats), standardise(tf, stats)
    if args.w_feat_cos:
        out["feat_cos"] = ((1 - F.cosine_similarity(sf, tf, dim=-1)) * w).sum() / w_sum
    if args.w_feat_l1:
        out["feat_l1"] = (F.smooth_l1_loss(sf, tf, reduction="none", beta=1.0).mean(-1) * w).sum() / w_sum
    if args.w_cls_cos:
        cos = F.cosine_similarity(s["class_embeds"].float(), t["class_embeds"].float(), dim=-1)
        out["cls_cos"] = ((1 - cos) * w).sum() / w_sum
    if args.w_shift_scale:
        # In logit units: logit = (cos + shift) * scale = cos * scale + shift * scale, and |cos| is
        # rarely above ~0.3, so match the intercept shift * scale and 0.3 * scale.
        s_shift, t_shift = s["shift"].float(), t["shift"].float()
        s_scale, t_scale = s["scale"].float(), t["scale"].float()
        err = F.smooth_l1_loss(s_shift * s_scale, t_shift * t_scale, reduction="none") + \
            F.smooth_l1_loss(0.3 * s_scale, 0.3 * t_scale, reduction="none")
        out["shift_scale"] = (err * w).sum() / w_sum
    if (args.w_bank or args.w_bank_bce) and bank is not None:
        s_logits, t_logits = bank_logits(s, bank), bank_logits(t, bank)
        if args.w_bank:
            sl, tl = s_logits, t_logits
            if 0 < args.bank_l1_words < bank.shape[0]:  # a fresh random subset of the words each step (memory)
                words = torch.randperm(bank.shape[0], device=bank.device)[: args.bank_l1_words]
                sl, tl = s_logits[..., words], t_logits[..., words]
            err = F.smooth_l1_loss(sl, tl, reduction="none").mean(-1)
            out["bank"] = (err * w).sum() / w_sum
        if args.w_bank_bce:
            # On each image's highest-weight tokens only: they carry the detections, and the
            # [tokens, words] intermediates of every token would not fit next to the student.
            k = min(args.bank_bce_tokens, w.shape[1])
            wk, idx = w.topk(k, dim=1)
            idx = idx[..., None].expand(-1, -1, s_logits.shape[-1])
            sk, p_bank = s_logits.gather(1, idx), torch.sigmoid(t_logits.gather(1, idx))
            kl = F.binary_cross_entropy_with_logits(sk, p_bank, reduction="none") - _binary_entropy(p_bank)
            out["bank_bce"] = (kl.sum(-1) * wk).sum() / wk.sum().clamp_min(1e-6)
    if args.w_obj:
        # Binary KL(teacher || student) on the objectness probability, with the feature weights.
        kl = F.binary_cross_entropy_with_logits(s["obj"].float(), p_t, reduction="none") - _binary_entropy(p_t)
        out["obj"] = (kl * w).sum() / w_sum
    if args.w_obj_logit:
        err = F.smooth_l1_loss(s["obj"].float(), t["obj"].float(), reduction="none")
        out["obj_logit"] = (err * w).sum() / w_sum
    if args.w_box or args.w_giou:
        wb = tokens * (p_t + args.box_floor)
        wb_sum = wb.sum().clamp_min(1e-6)
        sb, tb = s["boxes"].float(), t["boxes"].float()
        if args.w_box:
            out["box"] = ((sb - tb).abs().sum(-1) * wb).sum() / wb_sum
        if args.w_giou:
            out["giou"] = (_giou_loss(sb, tb) * wb).sum() / wb_sum
    weights = {"feat_cos": args.w_feat_cos, "feat_l1": args.w_feat_l1, "cls_cos": args.w_cls_cos,
               "shift_scale": args.w_shift_scale * logit_factor, "bank": args.w_bank * logit_factor,
               "bank_bce": args.w_bank_bce * logit_factor * head_factor, "obj": args.w_obj, "obj_logit": args.w_obj_logit, "box": args.w_box,
               "giou": args.w_giou}
    out["total"] = sum(weights[k] * v for k, v in out.items())
    return out


# --------------------------------------------------------------------------- evaluation


@contextlib.contextmanager
def evaluation_weights(detector: OwlV2Student, ema: nn.ModuleDict | None):
    """Swap the EMA weights in (when there is an EMA) and switch to eval mode."""
    saved = {}
    if ema is not None:
        for name, module in ema.items():
            saved[name] = getattr(detector, name)
            setattr(detector, name, module)
    was_training = detector.training
    detector.eval()
    try:
        yield detector
    finally:
        for name, module in saved.items():
            setattr(detector, name, module)
        detector.train(was_training)


@torch.no_grad()
def teacher_agreement(detector: OwlV2Student, teacher: DenseTeacher, loader, bank=None, stats=None,
                      device="cuda") -> dict:
    """Agreement with the teacher on held-out images (padding-free batches, no augmentation)."""
    sums = {k: 0.0 for k in ("feat_cos_raw", "feat_cos", "feat_cos_obj", "cls_cos", "cls_cos_obj", "box_l1_obj",
                             "top300", "bank_l1_obj")}
    counts = {k: 0 for k in sums}
    moments = torch.zeros(6, dtype=torch.float64, device=device)  # n, Σs, Σt, Σs², Σt², Σst
    pad_max = []
    for batch in loader:
        pixels, valid = assemble_batch(batch, device)
        t = teacher.outputs(pixels)
        rows, cols = batch["batch_grid"]
        with torch.autocast("cuda", dtype=torch.float16):
            feats = detector.student(pixels.contiguous(memory_format=torch.channels_last))
            s = query_free_outputs(detector, feats, detector.grid_box_bias(rows, cols))
        p_t = torch.sigmoid(t["obj"].float())
        obj = valid & (p_t > 0.1)
        fr = F.cosine_similarity(s["feats"].float(), t["feats"].float(), dim=-1)
        sums["feat_cos_raw"] += fr[valid].sum().item(); counts["feat_cos_raw"] += int(valid.sum())
        if stats is not None:
            fc = F.cosine_similarity(standardise(s["feats"], stats), standardise(t["feats"], stats), dim=-1)
        else:
            fc = fr
        sums["feat_cos_obj"] += fc[obj].sum().item(); counts["feat_cos_obj"] += int(obj.sum())
        cc = F.cosine_similarity(s["class_embeds"].float(), t["class_embeds"].float(), dim=-1)
        sums["feat_cos"] += fc[valid].sum().item(); counts["feat_cos"] += int(valid.sum())
        sums["cls_cos"] += cc[valid].sum().item(); counts["cls_cos"] += int(valid.sum())
        sums["cls_cos_obj"] += cc[obj].sum().item(); counts["cls_cos_obj"] += int(obj.sum())
        sums["box_l1_obj"] += (s["boxes"].float() - t["boxes"].float()).abs().mean(-1)[obj].sum().item()
        counts["box_l1_obj"] += int(obj.sum())
        if bank is not None:
            sums["bank_l1_obj"] += (bank_logits(s, bank) - bank_logits(t, bank)).abs().mean(-1)[obj].sum().item()
            counts["bank_l1_obj"] += int(obj.sum())
        so, to = s["obj"].double()[valid], t["obj"].double()[valid]
        moments += torch.stack([torch.tensor(float(so.numel()), dtype=torch.float64, device=device),
                                so.sum(), to.sum(), (so * so).sum(), (to * to).sum(), (so * to).sum()])
        low = torch.finfo(torch.float32).min
        s_obj = s["obj"].float().masked_fill(~valid, low)
        t_obj = t["obj"].float().masked_fill(~valid, low)
        for i in range(pixels.shape[0]):
            k = min(300, int(valid[i].sum()))
            top_s = set(s_obj[i].topk(k).indices.tolist())
            top_t = set(t_obj[i].topk(k).indices.tolist())
            sums["top300"] += len(top_s & top_t) / k
            counts["top300"] += 1
            if (~valid[i]).any():
                pad_max.append((torch.sigmoid(s["obj"][i].float()[~valid[i]]).max().item(),
                                torch.sigmoid(t["obj"][i].float()[~valid[i]]).max().item()))
    n, ss, st, sss, stt, sst = moments.tolist()
    cov = sst / n - (ss / n) * (st / n)
    corr = cov / math.sqrt(max(sss / n - (ss / n) ** 2, 1e-12) * max(stt / n - (st / n) ** 2, 1e-12))
    out = {k: sums[k] / max(1, counts[k]) for k in sums}
    out["obj_pearson"] = corr
    out["obj_tokens"] = counts["cls_cos_obj"]
    if pad_max:
        out["pad_obj_max_student"] = sum(a for a, _ in pad_max) / len(pad_max)
        out["pad_obj_max_teacher"] = sum(b for _, b in pad_max) / len(pad_max)
    return out


def coco_map(detector: OwlV2Student, dataset, batch_size: int, device="cuda") -> dict:
    """Zero-shot box mAP with ovd_eval's inference and metric (padding drop, no blur, no multi-label)."""
    import ovd_eval as E

    detector.set_preprocessing(pad_drop=True)
    benchmark = torch.backends.cudnn.benchmark
    torch.backends.cudnn.benchmark = False  # eval batches come in many grid shapes; autotuning each costs more
    sink = io.StringIO()
    with contextlib.redirect_stdout(sink), contextlib.redirect_stderr(sink):
        detections = E.run_owlv2_inference(
            detector, dataset, dataset.class_names, device=device, score_threshold=0.0, top_k=300,
            batch_size=batch_size, fast_preprocess=True, use_autocast=True, num_workers=4, desc="coco",
            query_template=E.PHOTO_QUERY_TEMPLATE,
        )
        metrics = E.coco_eval_with_custom_sizes(dataset.build_coco_gt(), detections, dataset.class_names, title="coco")
    detector.set_preprocessing()
    torch.backends.cudnn.benchmark = benchmark
    return {k: metrics.get(k) for k in ("map", "map_50", "map_75", "map_small", "map_medium", "map_large")}


# --------------------------------------------------------------------------- training


class Ema:
    def __init__(self, modules: nn.ModuleDict, decay: float):
        self.decay = decay
        self.modules = copy.deepcopy(modules).eval()
        for p in self.modules.parameters():
            p.requires_grad_(False)

    @torch.no_grad()
    def update(self, modules: nn.ModuleDict, step: int):
        decay = min(self.decay, (1 + step) / (10 + step))
        ema = [p for p in self.modules.state_dict().values() if p.dtype.is_floating_point]
        cur = [p for p in modules.state_dict().values() if p.dtype.is_floating_point]
        torch._foreach_lerp_(ema, cur, 1 - decay)


def param_groups(detector: OwlV2Student, args):
    def split(params):
        decay, no_decay = [], []
        for p in params:
            if p.requires_grad:
                (no_decay if p.ndim <= 1 else decay).append(p)
        return decay, no_decay

    groups = []
    named = [("backbone", list(detector.student.backbone_parameters()), args.lr_backbone),
             ("neck", detector.student.neck_parameters(), args.lr_neck)]
    if args.train_heads:
        named.append(("heads", [p for m in detector.head_modules().values() for p in m.parameters()], args.lr_heads))
    for name, params, lr in named:
        decay, no_decay = split(params)
        groups.append({"name": name, "params": decay, "lr": lr,
                       "weight_decay": args.wd_heads if name == "heads" else args.weight_decay})
        groups.append({"name": name + "_no_decay", "params": no_decay, "lr": lr, "weight_decay": 0.0})
    return [g for g in groups if g["params"]]


def lr_factor(step: int, args) -> float:
    if step < args.warmup_steps:
        return (step + 1) / args.warmup_steps
    progress = min(1.0, (step - args.warmup_steps) / max(1, args.steps - args.warmup_steps))
    return args.min_lr_ratio + (1 - args.min_lr_ratio) * 0.5 * (1 + math.cos(math.pi * progress))


def main():
    args = parse_args()
    resume_state = None
    if args.resume is not None:
        resume_state = torch.load(args.resume, map_location="cpu", weights_only=False)
        saved = resume_state["args"]
        defaults = vars(args)
        # The run's own settings; only these may change on resume.
        keep = {
            "resume", "steps", "max_minutes", "workers", "log_every", "val_every",
            "coco_every", "save_every", "compile", "compile_after",
            "fp16_accumulation", "no_checkpoints", "eval_checkpoint",
        }
        overrides = {k: defaults[k] for k in keep}
        args = argparse.Namespace(**{**defaults, **saved, **overrides})
        args.out_dir = Path(saved["out_dir"])
    if args.out_dir is None:
        raise SystemExit("--out-dir is required")
    args.out_dir = Path(args.out_dir)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(args.seed)
    device = "cuda"
    torch.backends.cudnn.benchmark = True
    log_path = args.out_dir / "metrics.jsonl"

    def log(record: dict):
        record = {"time": time.time(), **record}
        with log_path.open("a") as f:
            f.write(json.dumps(record) + "\n")

    train_paths, val_paths = split_sources(args.sources, args.val_images, args.seed)
    t = time.perf_counter()
    sizes = dict(zip(train_paths + val_paths, image_sizes(train_paths + val_paths, args.size_cache)))
    print(f"{len(train_paths)} training images, {len(val_paths)} held out for teacher agreement "
          f"(sizes in {time.perf_counter() - t:.0f} s)")
    augment = AugmentConfig(args.square_prob, args.flip_prob, args.shrink_prob, args.min_long_side,
                            grid_multiple=args.grid_multiple)

    t0 = time.perf_counter()
    teacher = DenseTeacher(checkpoint=args.teacher_checkpoint, backend=args.teacher_backend,
                           engine_dir=args.engine_dir, max_batch=max(args.teacher_max_batch, args.batch_size),
                           opt_batch=args.batch_size)
    print(f"teacher: {args.teacher_backend}" + (f" ({teacher.engine_path})" if teacher.engine_path else "")
          + f", ready in {time.perf_counter() - t0:.0f} s")

    detector = OwlV2Student.build(backbone=args.backbone, neck=args.neck, teacher_checkpoint=args.teacher_checkpoint,
                                  pretrained=args.pretrained and resume_state is None, neck_dw=args.neck_dw,
                                  drop_path=args.drop_path, global_context=getattr(args, "global_context", False),
                                  global_hidden=getattr(args, "global_hidden", 768), neck_blocks=args.neck_blocks,
                                  neck_mlp_ratio=args.neck_mlp_ratio, neck_pos=args.neck_pos).to(device)
    for p in detector.parameters():
        p.requires_grad_(False)
    for p in detector.student.parameters():
        p.requires_grad_(True)
    if args.train_heads:
        for module in detector.head_modules().values():
            for p in module.parameters():
                p.requires_grad_(True)
    if args.grad_checkpointing:
        detector.student.backbone.set_grad_checkpointing(True)
    detector.student.to(memory_format=torch.channels_last)
    trainable = nn.ModuleDict({"student": detector.student,
                               **(detector.head_modules() if args.train_heads else {})})
    print(f"student: {args.backbone} / {args.neck}, {sum(p.numel() for p in detector.student.parameters()) / 1e6:.1f}M "
          f"params (input norm folded into the stem: {detector.student.input_folded})"
          + (f", global context {sum(p.numel() for p in detector.student.global_context.parameters()) / 1e6:.2f}M"
             if detector.student.global_context is not None else ""))

    optimizer = torch.optim.AdamW(param_groups(detector, args), betas=(0.9, 0.999), fused=True)
    base_lrs = [g["lr"] for g in optimizer.param_groups]
    scaler = torch.amp.GradScaler("cuda")
    ema = Ema(trainable, args.ema_decay) if args.ema_decay > 0 else None
    step = 0
    if resume_state is not None:
        detector.student.load_state_dict(resume_state["student_state_dict"])
        if args.train_heads and resume_state.get("head_state_dict"):
            for name, module in detector.head_modules().items():
                module.load_state_dict({k[len(name) + 1:]: v for k, v in resume_state["head_state_dict"].items()
                                        if k.startswith(name + ".")})
        optimizer.load_state_dict(resume_state["optimizer"])
        scaler.load_state_dict(resume_state["scaler"])
        if ema is not None and resume_state.get("ema_modules"):
            ema.modules.load_state_dict(resume_state["ema_modules"])
        step = resume_state["step"]
        print(f"resumed {args.resume} at step {step}")
    compiled_student, shape_counts = None, {}
    if args.compile:
        from torch._dynamo import config as dynamo_config
        for name in ("recompile_limit", "cache_size_limit"):
            if hasattr(dynamo_config, name):
                setattr(dynamo_config, name, 128)
        compiled_student = torch.compile(detector.student, dynamic=False)

    no_checkpoints = getattr(args, "no_checkpoints", False)

    def save(path: Path, full: bool, ema_only: bool = False):
        config = {"args": {k: (str(v) if isinstance(v, Path) else v) for k, v in vars(args).items()},
                  "sources": args.sources, "train_images": len(train_paths), "val_images": len(val_paths),
                  "preprocessing": {"augment": vars(augment), "pad_drop_eval": True, "blur": 0.0},
                  "teacher_backend": args.teacher_backend, "images_seen": step * args.batch_size}
        extra = None
        if full:
            extra = {"optimizer": optimizer.state_dict(), "scaler": scaler.state_dict(),
                     "args": {k: (str(v) if isinstance(v, Path) else v) for k, v in vars(args).items()},
                     "ema_modules": None if ema is None else ema.modules.state_dict(),
                     "feature_stats": None if feat_stats is None else tuple(t.cpu() for t in feat_stats)}
        ema_heads = None
        if ema is not None and args.train_heads:
            ema_heads = {f"{name}.{k}": v.detach().cpu() for name in detector.head_modules()
                         for k, v in ema.modules[name].state_dict().items()}
        save_student_checkpoint(path, detector, config, step, ema_tower=None if ema is None else ema.modules["student"],
                                ema_heads=ema_heads, heads_trained=args.train_heads, extra=extra, ema_only=ema_only)
        print(f"saved {path}")

    loader = DataLoader(ImageStream(train_paths, [sizes[p] for p in train_paths], args.seed, args.batch_size),
                        batch_sampler=BatchCounter(args.batch_size, step * args.batch_size),
                        num_workers=args.workers, collate_fn=BatchBuilder(args.seed, augment), pin_memory=True,
                        prefetch_factor=4, persistent_workers=True)
    val_loader = DataLoader(ImageStream(val_paths, [sizes[p] for p in val_paths], args.seed, args.batch_size,
                                        shuffle=False),
                            batch_sampler=BatchCounter(args.batch_size, 0, len(val_paths)), num_workers=4,
                            collate_fn=BatchBuilder(args.seed, None, padding_free=True), pin_memory=True)
    coco = None
    if args.coco_every:
        import ovd_eval as E
        coco = E.CocoFileDetectionDataset(args.coco_ann, args.coco_images)

    def run_evals(kind: str):
        with evaluation_weights(detector, None if ema is None else ema.modules):
            t = time.perf_counter()
            agreement = teacher_agreement(detector, teacher, val_loader, bank, feat_stats)
            record = {"step": step, "type": "val", "images_seen": step * args.batch_size, **agreement,
                      "seconds": time.perf_counter() - t}
            print(f"[val {step}] " + " ".join(f"{k} {v:.4f}" if isinstance(v, float) else f"{k} {v}"
                                              for k, v in agreement.items()))
            log(record)
            if kind == "coco" and coco is not None:
                t = time.perf_counter()
                metrics = coco_map(detector, coco, args.coco_batch)
                print(f"[coco {step}] mini500 mAP {metrics['map']:.4f} (AP50 {metrics['map_50']:.4f}, "
                      f"S/M/L {metrics['map_small']:.4f}/{metrics['map_medium']:.4f}/{metrics['map_large']:.4f}) "
                      f"in {time.perf_counter() - t:.0f} s")
                log({"step": step, "type": "coco", "images_seen": step * args.batch_size, **metrics,
                     "ema": ema is not None})

    feat_stats = None
    if args.standardise_features:
        if resume_state is not None and resume_state.get("feature_stats") is not None:
            feat_stats = tuple(t.to(device) for t in resume_state["feature_stats"])
        else:
            t = time.perf_counter()
            stat_loader = DataLoader(ImageStream(train_paths, [sizes[p] for p in train_paths], args.seed + 1,
                                                 args.batch_size), batch_sampler=BatchCounter(args.batch_size, 0),
                                     num_workers=args.workers, collate_fn=BatchBuilder(args.seed + 1, augment))
            feat_stats = teacher_feature_stats(teacher, stat_loader, args.stats_batches)
            del stat_loader
            mean, std = feat_stats
            print(f"teacher feature stats from {args.stats_batches} batches in {time.perf_counter() - t:.0f} s: "
                  f"|mean| max {mean.abs().max():.2f}, std min/median/max {std.min():.3f}/{std.median():.3f}/{std.max():.3f}")
    bank = None
    if args.w_bank or args.w_bank_bce:
        bank, bank_words = build_text_bank(detector, args.bank_size, args.seed, args.coco_ann)
        print(f"text bank: {len(bank_words)} words, e.g. {', '.join(bank_words[:8])}")
    head_params = [p for m in detector.head_modules().values() for p in m.parameters()] if args.train_heads else []
    heads_active = (not args.train_heads) or (step >= args.head_start_step)
    if head_params and not heads_active:
        for p in head_params:
            p.requires_grad_(False)
    detector.train()
    if args.fp16_accumulation:
        torch.backends.cuda.matmul.allow_fp16_accumulation = True
    sums = {k: torch.zeros((), device=device) for k in (*LOSS_NAMES, "total")}
    window = {"steps": 0, "data_wait": 0.0, "events": []}
    started = time.perf_counter()
    window_start = started
    torch.cuda.reset_peak_memory_stats()
    data_iter = iter(loader)
    print(f"training from step {step} to {args.steps}, batch {args.batch_size}")
    while step < args.steps:
        if args.max_minutes is not None and time.perf_counter() - started > 60 * args.max_minutes:
            print(f"--max-minutes {args.max_minutes} reached at step {step}")
            break
        t = time.perf_counter()
        batch = next(data_iter)
        window["data_wait"] += time.perf_counter() - t
        events = [torch.cuda.Event(enable_timing=True) for _ in range(4)]
        events[0].record()
        pixels, valid = assemble_batch(batch, device)
        rows, cols = batch["batch_grid"]
        events[1].record()
        with torch.no_grad():
            target = teacher.outputs(pixels)
        events[2].record()
        factor = lr_factor(step, args)
        if head_params and not heads_active and step >= args.head_start_step:
            for p in head_params:
                p.requires_grad_(True)
            heads_active = True
        head_factor = factor * min(1.0, max(0.0, (step - args.head_start_step + 1) / max(1, args.head_warmup_steps))) \
            if args.head_start_step > 0 else factor
        for group, lr in zip(optimizer.param_groups, base_lrs):
            group["lr"] = lr * (head_factor if group["name"].startswith("heads") else factor)
        tower = detector.student
        if compiled_student is not None:
            shape_counts[(rows, cols)] = shape_counts.get((rows, cols), 0) + 1
            if shape_counts[(rows, cols)] > args.compile_after:
                tower = compiled_student
        with torch.autocast("cuda", dtype=torch.float16):
            feats = tower(pixels.contiguous(memory_format=torch.channels_last))
            out = query_free_outputs(detector, feats, detector.grid_box_bias(rows, cols))
        ramp = min(1.0, step / args.logit_ramp_steps) if args.logit_ramp_steps > 0 else 1.0
        # The sigmoid class term only once the heads train: before, the logits are too far off for it.
        head_ramp = min(1.0, max(0.0, (step - args.head_start_step + 1) / max(1, args.head_warmup_steps))) \
            if args.head_start_step > 0 else 1.0
        losses = distill_losses(out, target, valid, args, bank, ramp, feat_stats, head_ramp)
        scaler.scale(losses["total"]).backward()
        scaler.unscale_(optimizer)
        grad_norm = torch.nn.utils.clip_grad_norm_(
            [p for g in optimizer.param_groups for p in g["params"]], args.clip_grad if args.clip_grad > 0 else 1e9)
        scaler.step(optimizer)
        scaler.update()
        optimizer.zero_grad(set_to_none=True)
        if ema is not None:
            ema.update(trainable, step)
        events[3].record()
        window["events"].append(events)
        for k, v in losses.items():
            sums[k] += v.detach()
        sums.setdefault("grad_norm", torch.zeros((), device=device))
        sums["grad_norm"] += grad_norm.detach().float()
        window["steps"] += 1
        step += 1

        if step % args.log_every == 0 or step == args.steps:
            torch.cuda.synchronize()
            n = window["steps"]
            elapsed = time.perf_counter() - window_start
            split = [sum(e[i].elapsed_time(e[i + 1]) for e in window["events"]) / n for i in range(3)]
            record = {"step": step, "type": "train", "images_seen": step * args.batch_size,
                      **{k: (v / n).item() for k, v in sums.items()}, "lr_backbone": optimizer.param_groups[0]["lr"],
                      "ms_per_step": 1000 * elapsed / n, "images_per_s": n * args.batch_size / elapsed,
                      "ms_data_wait": 1000 * window["data_wait"] / n, "ms_assemble": split[0],
                      "ms_teacher": split[1], "ms_student": split[2], "loss_scale": scaler.get_scale(),
                      "peak_mem_gb": torch.cuda.max_memory_allocated() / 2**30,
                      "device_mem_used_gb": (lambda f: (f[1] - f[0]) / 2**30)(torch.cuda.mem_get_info())}
            print(f"[{step}] loss {record['total']:.4f} | " + " ".join(f"{k} {record[k]:.4f}" for k in LOSS_NAMES if k in record)
                  + f" | {record['images_per_s']:.1f} img/s, {record['ms_per_step']:.0f} ms/step (data wait "
                  f"{record['ms_data_wait']:.0f}, prep {split[0]:.0f}, teacher {split[1]:.0f}, student {split[2]:.0f}) "
                  f"mem {record['peak_mem_gb']:.1f}/{record['device_mem_used_gb']:.1f} GB")
            log(record)
            sums = {k: torch.zeros((), device=device) for k in sums}
            window = {"steps": 0, "data_wait": 0.0, "events": []}
            window_start = time.perf_counter()
        if args.save_every and step % args.save_every == 0 and not no_checkpoints:
            save(args.out_dir / "last.pt", full=True)
        coco_due = args.coco_every and step % args.coco_every == 0
        if coco_due or (args.val_every and step % args.val_every == 0):
            run_evals("coco" if coco_due else "val")
            torch.cuda.empty_cache()  # the evaluation's shapes and cuDNN workspaces, or training fragments into an OOM
            window_start = time.perf_counter()  # evaluation time is not training throughput

    if not (args.coco_every and step and step % args.coco_every == 0):
        run_evals("coco")
    if not no_checkpoints:
        save(args.out_dir / "last.pt", full=True)
        save(args.out_dir / "final.pt", full=False)
    if getattr(args, "eval_checkpoint", None) is not None:
        if ema is None:
            raise SystemExit("--eval-checkpoint writes the EMA weights; train with --ema-decay > 0")
        save(Path(args.eval_checkpoint), full=False, ema_only=True)
    print(f"done at step {step} ({step * args.batch_size} images) in {(time.perf_counter() - started) / 60:.1f} min")


if __name__ == "__main__":
    main()
