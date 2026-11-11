# Repository agent guidance

- Do not add, propose, or recommend automated tests unless the user explicitly requests them.
- Prefer lightweight syntax, import, or manual smoke checks when verification is needed.
- Use `svm_backend="torch"` for new FLAME experiments; reserve sklearn for explicit reference comparisons and legacy checkpoint compatibility.
- When recreating feature or proposal caches, or running any bulk inference, use the fast inference path instead of the plain square `OwlV2` forward (numbers in the README's "Faster and more accurate zero-shot inference" and "Token pruning" sections):
  - `OwlV2TRT(output_dir="trt_engines")`, or `OwlV2TRT.from_checkpoint(...)` for a fine-tune; in torch, compile the encoder in place and set `torch.backends.cuda.matmul.allow_fp16_accumulation = True`.
  - `set_preprocessing(pad_drop=True)` always (free, and slightly more accurate); add `blur=0.5` for base on natural images, and `long_side=768` when speed matters more than ~0.005 mAP.
  - `load_token_scorer()` for the pretrained weights on natural images (bundled scorer, 60% keep). On aerial tiles skip it or keep at least 80%. A fine-tune uses the scorer in its own checkpoint.
  - Encode the text queries once (`encode_detection_queries`) and call `forward_object_detection_from_embeddings`.
  - Padding drop and pruning change which tokens a cache holds (`detection_token_index` maps them to the full grid), so such a cache is not interchangeable with a full-grid one: rebuild the support and eval caches with the same settings, and record the settings with the cache. Pruning has not been measured on FLAME caches; padding drop and TensorRT have matched torch on detection mAP.
