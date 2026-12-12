"""In-memory replay of augmented images after a frozen OWLv2 prefix."""

import torch


class FeatureReplay:
    """Fill one FP16 bank during training, then reshuffle individual views each epoch."""

    def __init__(self, model, args, batches):
        self.model = model
        vision = model.vision_model
        encoder = vision.encoder
        split = len(encoder.layers) - args.vision_blocks
        if not 0 < split < len(encoder.layers):
            raise ValueError("Feature replay requires a frozen prefix and trainable final blocks")
        if (
            encoder.active_prune() or getattr(encoder, "window", None)
            or getattr(encoder, "merge", None) or args.train_token_keep != 1
            or args.grad_checkpointing or args.vision_lora_blocks or model.point_slot_grid != 1
        ):
            raise ValueError("Feature replay supports plain dense vision blocks only")
        if (
            args.resume or args.category_stream_fraction is not None or args.mosaic_prob
            or args.pseudo_label_threshold is not None or not args.batched_loss
        ):
            raise ValueError(
                "Feature replay requires --batched-loss, --mosaic-prob 0 and a fresh uniform supervised run"
            )
        layers = tuple(encoder.layers)
        self.prefix = layers[:split]
        self.suffix = layers[split:]
        frozen = (vision.patch_embedding, vision.position_embedding, vision.pre_layernorm, *self.prefix)
        if vision.class_embedding.requires_grad or any(p.requires_grad for m in frozen for p in m.parameters()):
            raise ValueError("Cannot replay trainable vision features")
        self.encode = torch.compile(self._encode) if args.compile else self._encode
        self.finish = torch.compile(self._finish) if args.compile and not args.compile_step else self._finish
        self.batch = args.batch_size
        self.batches = batches
        self.targets = []
        self.remaining = []
        self.generator = torch.Generator().manual_seed(args.seed)
        shape = (batches * self.batch * args.cache_aug_epochs, vision.num_positions, model.vision_dim)
        size = shape[0] * shape[1] * shape[2] * 2
        print(f"Feature replay: {shape[0]} augmented views, {size / 2**30:.2f} GiB, "
              f"FP16 after {split} frozen blocks, full {vision.num_patches}-patch training grid")
        self.bank = torch.empty(shape, device=vision.class_embedding.device, dtype=torch.float16)

    def _encode(self, images):
        x = self.model.vision_model.embed_patches(images)
        for layer in self.prefix:
            x = layer(x)
        return x

    @torch.no_grad()
    def capture(self, images, targets):
        offset = len(self.targets)
        stored = self.bank[offset:offset + self.batch]
        stored.copy_(self.encode(images))
        self.targets.extend(targets)
        return stored

    def _finish(self, x):
        for layer in self.suffix:
            x = layer(x)
        return x

    def detect(self, states, token_ids):
        model = self.model
        text, mask = model.encode_detection_queries(token_ids, token_ids == 0)
        dense = self.finish(states.float())
        feats, grid = model._detection_image_features_from_vision(dense)
        return model._detection_heads(
            feats, grid, text.expand(len(states), -1, -1), mask.expand(len(states), -1),
            model.detection_box_bias,
        )

    def __len__(self):
        return self.batches

    def __iter__(self):
        if len(self.targets) != len(self.bank):
            raise RuntimeError("Augmented feature bank is incomplete")
        # Visit every stored view once per cycle, without repeating batch groupings.
        if not self.remaining:
            order = torch.randperm(len(self.bank), generator=self.generator)
            self.remaining = list(order.split(self.batch))
        for _ in range(self.batches):
            ids = self.remaining.pop()
            yield {
                "images": self.bank.index_select(0, ids.to(self.bank.device)),
                "targets": [self.targets[i] for i in ids.tolist()],
            }
