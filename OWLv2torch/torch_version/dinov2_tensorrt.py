"""TensorRT 11 backend for the stock DINOv2 ViTs used by FLAME (timm modules, see ``flame_dino.load_dinov2``)."""

import re
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np
import torch
from torch import nn

from OWLv2torch.torch_version.owlv2_tensorrt import TRTRunner, trt


def is_dinov2_hub_vit(name):
    return re.fullmatch(r"dinov2_vit[sblg]14(?:_reg)?", name) is not None


def _build(model, max_patches, fp32_attention_accumulation):
    logger = trt.Logger(trt.Logger.WARNING)
    builder = trt.Builder(logger)
    network = builder.create_network(1 << int(trt.NetworkDefinitionCreationFlag.STRONGLY_TYPED))
    config = builder.create_builder_config()
    dim = model.embed_dim
    prefix = model.num_prefix_tokens
    tokens = network.add_input("tokens", trt.float32, (1, -1, dim))
    profile = builder.create_optimization_profile()
    profile.set_shape("tokens", (1, prefix + 1, dim), (1, prefix + max(1, max_patches * 3 // 4), dim),
                      (1, prefix + max_patches, dim))
    config.add_optimization_profile(profile)

    weights = []  # TensorRT uses these arrays until the build finishes.

    def constant(value):
        weights.append(value)
        return network.add_constant(value.shape, value).get_output(0)

    def cast(x, dtype):
        return network.add_cast(x, dtype).get_output(0)

    def elementwise(x, y, op):
        return network.add_elementwise(x, y, op).get_output(0)

    def linear(x, layer):
        w = constant(layer.weight.detach().to(device="cpu", dtype=torch.float16).numpy()[None])
        op = trt.MatrixOperation
        y = network.add_matrix_multiply(x, op.NONE, w, op.TRANSPOSE).get_output(0)
        bias = constant(layer.bias.detach().to(device="cpu", dtype=torch.float16).numpy()[None, None])
        return elementwise(y, bias, trt.ElementWiseOperation.SUM)

    def norm(x, layer):
        scale = constant(layer.weight.detach().cpu().numpy()[None, None])
        bias = constant(layer.bias.detach().cpu().numpy()[None, None])
        op = network.add_normalization(x, scale, bias, 1 << 2)
        op.epsilon = layer.eps
        return op.get_output(0)

    def residual(x, y, layer_scale):
        scale = constant(layer_scale.gamma.detach().cpu().numpy()[None, None])
        y = elementwise(cast(y, trt.float32), scale, trt.ElementWiseOperation.PROD)
        return elementwise(x, y, trt.ElementWiseOperation.SUM)

    def shuffle(x, shape, before=None, after=None):
        op = network.add_shuffle(x)
        if before is not None:
            op.first_transpose = before
        op.reshape_dims = shape
        if after is not None:
            op.second_transpose = after
        return op.get_output(0)

    def gather(x, index, axis):
        return network.add_gather(x, constant(np.asarray(index, dtype=np.int32)), axis).get_output(0)

    def attention(x, layer):
        heads = layer.num_heads
        qkv = shuffle(linear(x, layer.qkv), (1, -1, 3, heads, dim // heads), after=(2, 0, 3, 1, 4))
        q, k, v = (gather(qkv, i, 0) for i in range(3))
        scale = constant(np.full((1, 1, 1, 1), layer.scale, dtype=np.float16))
        q = elementwise(q, scale, trt.ElementWiseOperation.PROD)
        if fp32_attention_accumulation:
            # TensorRT fuses these casts with attention to widen the accumulation.
            q, k, v = (cast(t, trt.float32) for t in (q, k, v))
        op = network.add_attention_v2(q, k, v, trt.AttentionNormalizationOp.SOFTMAX, trt.CausalMaskKind.NONE)
        # Fused attention avoids allocating quadratic score matrices for FLAME's large patch grids.
        op.decomposable = False
        y = shuffle(cast(op.get_output(0), trt.float16), (1, -1, dim), before=(0, 2, 1, 3))
        return linear(y, layer.proj)

    def mlp(x, layer):
        if hasattr(layer, "gate_last"):  # ViT-g uses SwiGLU (timm SwiGLUPacked: gate first, then value).
            if layer.gate_last:
                raise ValueError("Expected a gate-first SwiGLU MLP")
            hidden = layer.fc2.in_features
            gates = shuffle(linear(x, layer.fc1), (1, -1, 2, hidden))
            gate, value = (gather(gates, i, 2) for i in range(2))
            sigmoid = network.add_activation(gate, trt.ActivationType.SIGMOID).get_output(0)
            gate = elementwise(gate, sigmoid, trt.ElementWiseOperation.PROD)
            return linear(elementwise(gate, value, trt.ElementWiseOperation.PROD), layer.fc2)
        x = network.add_activation(linear(x, layer.fc1), trt.ActivationType.GELU_ERF).get_output(0)
        return linear(x, layer.fc2)

    # These are the eval-mode DINOv2 blocks. Match torch autocast by preserving
    # the FP32 residual stream, LayerScale and layer norms around FP16 math.
    x = tokens
    for block in model.blocks:
        x = residual(x, attention(cast(norm(x, block.norm1), trt.float16), block.attn), block.ls1)
        x = residual(x, mlp(cast(norm(x, block.norm2), trt.float16), block.mlp), block.ls2)
    x = norm(x, model.norm)
    x.name = "normalized_tokens"
    network.mark_output(x)
    plan = builder.build_serialized_network(network, config)
    if plan is None:
        raise RuntimeError("Failed to build the DINOv2 TensorRT engine")
    return plan


class DinoV2TRT:
    """Batch-one patch features from a stock DINOv2 ViT (a timm model with ``dynamic_img_size``).

    Aspect ratio and positional interpolation follow the supplied torch model, which keeps the
    patch embedding and position embeddings; the engine runs the blocks and the final norm.
    The engine covers any patch grid up to the square at ``long_side``.
    """

    def __init__(self, name, model, long_side, device, output_dir="trt_engines"):
        if not is_dinov2_hub_vit(name):
            raise ValueError(f"Unsupported DINOv2 model: {name}")
        if not model.dynamic_img_size:
            raise ValueError("DINOv2 TensorRT needs a timm model created with dynamic_img_size=True")
        device = torch.device(device)
        if device.type != "cuda" or not torch.cuda.is_available():
            raise RuntimeError("DINOv2 TensorRT requires CUDA")
        if trt is None or not hasattr(trt.INetworkDefinition, "add_attention_v2"):
            raise RuntimeError("DINOv2 TensorRT requires TensorRT 11 with native attention support")
        self.prepare_tokens = lambda pixels: model.norm_pre(model._pos_embed(model.patch_embed(pixels)))
        self.prefix = model.num_prefix_tokens
        self.max_patches = max(1, round(long_side / model.patch_embed.patch_size[0])) ** 2
        with torch.cuda.device(device):
            gpu = torch.cuda.get_device_properties(device)
            gpu_name = re.sub(r"[^a-zA-Z0-9]+", "_", gpu.name).lower()
            engine = Path(output_dir) / f"{name}_fp16_v2_p{self.max_patches}_{gpu_name}_trt{trt.__version__}.engine"
            if not engine.exists():
                print(f"Building {engine}", flush=True)
                trt_version = tuple(map(int, trt.__version__.split(".")[:2]))
                fp32_attention_accumulation = gpu.major >= 9 and trt_version >= (11, 3)
                plan = _build(model, self.max_patches, fp32_attention_accumulation)
                engine.parent.mkdir(parents=True, exist_ok=True)
                with NamedTemporaryFile(dir=engine.parent, delete=False) as tmp:
                    pending = Path(tmp.name)
                    try:
                        tmp.write(plan)
                        tmp.close()
                        pending.replace(engine)
                    finally:
                        pending.unlink(missing_ok=True)
                del plan
            self.runner = TRTRunner(engine, ["tokens"], ["normalized_tokens"], device=device, reuse_outputs=False)

    @torch.inference_mode()
    def __call__(self, pixels):
        with torch.autocast("cuda", dtype=torch.float16):
            tokens = self.prepare_tokens(pixels)
        if tokens.shape[0] != 1 or not 1 <= tokens.shape[1] - self.prefix <= self.max_patches:
            raise ValueError(f"Expected one image with 1 to {self.max_patches} patches")
        return self.runner(tokens)[0][:, self.prefix:]
