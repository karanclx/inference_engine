"""Materialize one decoder block at a time, independent of shard boundaries."""

import torch

from inference_engine.quantization import quantize_projections


def _names(model, shards, packed):
    names = {}
    for key in shards.mapping:
        target = key if packed else key.removeprefix("model.")
        if target in names:
            raise ValueError(f"duplicate parameter: {target}")
        names[target] = key
    expected = model.state_dict().keys()
    missing = expected - names.keys()
    extra = names.keys() - expected
    if model.config.tie_word_embeddings and not packed:
        extra.discard("lm_head.weight")
    if missing or extra:
        raise RuntimeError(f"Missing keys: {sorted(missing)}, unexpected keys: {sorted(extra)}")
    return names


def _assign(module, prefix, shards, names, packed):
    template = module.state_dict()
    keys = {names[prefix + key]: key for key in template}
    state = {keys[key]: tensor for key, tensor in shards.read(keys)}
    if packed:
        from inference_engine.int4_checkpoint import _validate

        _validate(state, template)
    else:
        for key, tensor in state.items():
            if not tensor.is_floating_point():
                raise ValueError(f"expected floating-point checkpoint tensor: {prefix}{key}")
    module.load_state_dict(state, strict=True, assign=True)


def _finish(module, dtype):
    module.to(dtype=dtype)
    if dtype == torch.float16:
        # Limit temporary finite checks even for very large vocabularies.
        for parameter in module.parameters():
            for chunk in parameter.flatten().split(1024 * 1024):
                if not chunk.isfinite().all():
                    raise ValueError("checkpoint has non-finite weights after FP16 conversion")


@torch.no_grad()
def stream_weights(model, shards, precision, *, scales=None, packed=False):
    names = _names(model, shards, packed)
    dtype = torch.float32 if precision == "fp32" else torch.float16
    if scales is not None:
        from inference_engine.awq import fold_layer, validate_scales

        clip = validate_scales(model, scales)

    _assign(model.embed_tokens, "embed_tokens.", shards, names, packed)
    if model.lm_head is None and "lm_head.weight" in names:
        for _, head in shards.read([names["lm_head.weight"]]):
            if not head.is_floating_point() or not torch.equal(head, model.embed_tokens.weight):
                raise ValueError("checkpoint contains conflicting tied weights")
        del head
    if not packed:
        _finish(model.embed_tokens, dtype)

    for index, layer in enumerate(model.layers):
        _assign(layer, f"layers.{index}.", shards, names, packed)
        if not packed:
            if scales is not None:
                fold_layer(layer, index, scales, clip=clip)
            if precision in ("int8", "int4"):
                quantize_projections([layer], precision)
            _finish(layer, dtype)

    for name in ("norm", "lm_head"):
        module = getattr(model, name)
        if module is not None:
            _assign(module, name + ".", shards, names, packed)
            if not packed:
                _finish(module, dtype)
    return model.requires_grad_(False).eval()
