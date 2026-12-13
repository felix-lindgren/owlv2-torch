"""Build a TensorRT engine from an exported OWLv2 ONNX graph.

Targets TensorRT 11, where networks are always strongly typed: layer
precision comes from the ONNX graph (see ``export.py --no-fp16``), not from a
builder flag. Works for both the vision tower and the detection heads:

  * every input's dim 0 is the batch axis and gets a min/opt/max batch range;
  * ``query_embeds`` (heads only) instead gets a min/opt/max query-count range.

The ONNX must have been exported with those axes dynamic — see ``export.py``.
"""

import argparse
import tensorrt as trt


# Sensible defaults — override via CLI if needed.
DEFAULT_MIN_BATCH = 1
DEFAULT_OPT_BATCH = 1
DEFAULT_MAX_BATCH = 8
DEFAULT_MIN_QUERIES = 1
DEFAULT_OPT_QUERIES = 16
DEFAULT_MAX_QUERIES = 256
DEFAULT_WORKSPACE_GB = 8

QUERY_INPUT = "query_embeds"


def build_engine(
    onnx_file_path: str,
    engine_file_path: str,
    min_batch: int = DEFAULT_MIN_BATCH,
    opt_batch: int = DEFAULT_OPT_BATCH,
    max_batch: int = DEFAULT_MAX_BATCH,
    min_queries: int = DEFAULT_MIN_QUERIES,
    opt_queries: int = DEFAULT_OPT_QUERIES,
    max_queries: int = DEFAULT_MAX_QUERIES,
    workspace_gb: int = DEFAULT_WORKSPACE_GB,
):
    logger = trt.Logger(trt.Logger.WARNING)
    builder = trt.Builder(logger)
    config = builder.create_builder_config()

    # Workspace is a ceiling, not a reservation; larger -> more tactics considered.
    config.set_memory_pool_limit(
        trt.MemoryPoolType.WORKSPACE, workspace_gb * (1 << 30)
    )

    flag = 1 << int(trt.NetworkDefinitionCreationFlag.STRONGLY_TYPED)
    network = builder.create_network(flag)
    parser = trt.OnnxParser(network, logger)

    # parse_from_file resolves external weight files next to the ONNX.
    if not parser.parse_from_file(str(onnx_file_path)):
        print("ERROR: Failed to parse the ONNX file.")
        for error in range(parser.num_errors):
            print(parser.get_error(error))
        return None

    profile = builder.create_optimization_profile()
    for i in range(network.num_inputs):
        tensor = network.get_input(i)
        rest = tuple(tensor.shape)[1:]
        if tensor.name == QUERY_INPUT:
            lo, opt, hi = min_queries, opt_queries, max_queries
        else:
            lo, opt, hi = min_batch, opt_batch, max_batch
        profile.set_shape(tensor.name, (lo, *rest), (opt, *rest), (hi, *rest))
    config.add_optimization_profile(profile)

    engine_bytes = builder.build_serialized_network(network, config)
    if engine_bytes is None:
        print("Failed to create engine")
        return None

    with open(engine_file_path, "wb") as f:
        f.write(engine_bytes)

    runtime = trt.Runtime(logger)
    return runtime.deserialize_cuda_engine(engine_bytes)


def build_detector_engine(
    onnx_file_path: str,
    engine_file_path: str,
    image_size: int = 960,
    patch_size: int = 16,
    opt_hw: tuple[int, int] = (960, 960),
    max_batch: int = DEFAULT_MAX_BATCH,
    opt_queries: int = DEFAULT_OPT_QUERIES,
    max_queries: int = 1024,
    workspace_gb: int = DEFAULT_WORKSPACE_GB,
    engine_preset: str = "default",
):
    """Build a padding-free detector. Mixed presets use batch one and large FP16 exports."""
    from OWLv2torch.torch_version.trt_presets import detector_graph, validate_preset

    validate_preset(engine_preset, "large" if (image_size, patch_size) == (1008, 14) else "base")
    if engine_preset != "default":
        max_batch = 1
    with detector_graph(onnx_file_path, engine_preset) as graph:
        return _build_detector_graph(graph, engine_file_path, image_size, patch_size, opt_hw,
                                     max_batch, opt_queries, max_queries, workspace_gb)


def _build_detector_graph(onnx_file_path, engine_file_path, image_size, patch_size, opt_hw,
                          max_batch, opt_queries, max_queries, workspace_gb):
    logger = trt.Logger(trt.Logger.WARNING)
    builder = trt.Builder(logger)
    config = builder.create_builder_config()
    config.set_memory_pool_limit(trt.MemoryPoolType.WORKSPACE, workspace_gb * (1 << 30))
    network = builder.create_network(1 << int(trt.NetworkDefinitionCreationFlag.STRONGLY_TYPED))
    parser = trt.OnnxParser(network, logger)
    if not parser.parse_from_file(str(onnx_file_path)):
        for error in range(parser.num_errors):
            print(parser.get_error(error))
        return None
    profile = builder.create_optimization_profile()
    profile.set_shape("image", (1, 3, patch_size, patch_size), (1, 3, *opt_hw),
                      (max_batch, 3, image_size, image_size))
    text_dim = network.get_input(1).shape[1]
    profile.set_shape(QUERY_INPUT, (1, text_dim), (opt_queries, text_dim), (max_queries, text_dim))
    config.add_optimization_profile(profile)
    engine_bytes = builder.build_serialized_network(network, config)
    if engine_bytes is None:
        return None
    with open(engine_file_path, "wb") as f:
        f.write(engine_bytes)
    return trt.Runtime(logger).deserialize_cuda_engine(engine_bytes)


def build_profile_engine(onnx_file_path: str, engine_file_path: str, shapes: dict,
                         workspace_gb: int = DEFAULT_WORKSPACE_GB):
    """Engine with one optimization profile; ``shapes`` maps each input to ``(min, opt, max)``."""
    logger = trt.Logger(trt.Logger.WARNING)
    builder = trt.Builder(logger)
    config = builder.create_builder_config()
    config.set_memory_pool_limit(trt.MemoryPoolType.WORKSPACE, workspace_gb * (1 << 30))
    network = builder.create_network(1 << int(trt.NetworkDefinitionCreationFlag.STRONGLY_TYPED))
    parser = trt.OnnxParser(network, logger)
    if not parser.parse_from_file(str(onnx_file_path)):
        for error in range(parser.num_errors):
            print(parser.get_error(error))
        return None
    profile = builder.create_optimization_profile()
    for name, (lo, opt, hi) in shapes.items():
        profile.set_shape(name, lo, opt, hi)
    config.add_optimization_profile(profile)
    engine_bytes = builder.build_serialized_network(network, config)
    if engine_bytes is None:
        return None
    with open(engine_file_path, "wb") as f:
        f.write(engine_bytes)
    return trt.Runtime(logger).deserialize_cuda_engine(engine_bytes)


def build_pruned_detector_engines(
    front_onnx: str,
    back_onnx: str,
    front_engine: str,
    back_engine: str,
    image_size: int = 960,
    patch_size: int = 16,
    vision_dim: int = 768,
    text_dim: int = 512,
    opt_keep: float = 0.25,
    max_batch: int = DEFAULT_MAX_BATCH,
    opt_queries: int = DEFAULT_OPT_QUERIES,
    max_queries: int = 1024,
    workspace_gb: int = DEFAULT_WORKSPACE_GB,
):
    """Engines for ``export.export_pruned_detector_parts``.

    The back engine is tuned for one image keeping ``opt_keep`` of the grid:
    adaptively pruned batches run it per image.
    """
    tokens = (image_size // patch_size) ** 2
    opt_tokens = max(1, round(opt_keep * tokens))
    front = build_profile_engine(front_onnx, front_engine, {
        "image": ((1, 3, patch_size, patch_size), (1, 3, image_size, image_size),
                  (max_batch, 3, image_size, image_size)),
    }, workspace_gb)
    back = build_profile_engine(back_onnx, back_engine, {
        "tokens": ((1, 2, vision_dim), (1, 1 + opt_tokens, vision_dim), (max_batch, 1 + tokens, vision_dim)),
        "token_index": ((1, 1), (1, opt_tokens), (max_batch, tokens)),
        QUERY_INPUT: ((1, text_dim), (opt_queries, text_dim), (max_queries, text_dim)),
    }, workspace_gb)
    return front, back


def _parse_args():
    from OWLv2torch.torch_version.trt_presets import ENGINE_PRESETS, preset_path

    p = argparse.ArgumentParser(description="Build an OWLv2 TRT engine (tower, heads or large detector).")
    p.add_argument("--onnx")
    p.add_argument("--engine")
    p.add_argument("--engine-preset", choices=ENGINE_PRESETS,
                   help="Build a large padding-free detector from --onnx. Mixed presets use batch one.")
    p.add_argument("--min-batch", type=int, default=DEFAULT_MIN_BATCH)
    p.add_argument("--opt-batch", type=int, default=DEFAULT_OPT_BATCH)
    p.add_argument("--max-batch", type=int, default=DEFAULT_MAX_BATCH)
    p.add_argument("--min-queries", type=int, default=DEFAULT_MIN_QUERIES)
    p.add_argument("--opt-queries", type=int, default=DEFAULT_OPT_QUERIES)
    p.add_argument("--max-queries", type=int, default=DEFAULT_MAX_QUERIES)
    p.add_argument("--workspace-gb", type=int, default=DEFAULT_WORKSPACE_GB)
    args = p.parse_args()
    if args.engine_preset:
        if not args.onnx:
            p.error("--engine-preset requires --onnx pointing to a large FP16 detector export")
        if not args.engine:
            from pathlib import Path
            args.engine = str(preset_path(Path(args.onnx).with_suffix(".engine"), args.engine_preset))
    else:
        args.onnx = args.onnx or "owlv2_vis_base.onnx"
        args.engine = args.engine or "owlv2_vis_base.engine"
    return args


if __name__ == "__main__":
    args = _parse_args()
    options = dict(max_batch=args.max_batch, opt_queries=args.opt_queries,
                   max_queries=args.max_queries, workspace_gb=args.workspace_gb)
    if args.engine_preset:
        engine = build_detector_engine(
            args.onnx, args.engine, image_size=1008, patch_size=14, opt_hw=(1008, 1008),
            engine_preset=args.engine_preset, **options,
        )
    else:
        engine = build_engine(
            args.onnx, args.engine, min_batch=args.min_batch, opt_batch=args.opt_batch,
            min_queries=args.min_queries, **options,
        )
    if engine:
        print(f"TensorRT engine has been created and saved to {args.engine}")
    else:
        raise SystemExit("Failed to create TensorRT engine.")
