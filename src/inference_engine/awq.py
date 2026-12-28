"""Offline activation-aware channel scaling for the native INT4 layout."""

import torch
from torch.nn import functional as F

from inference_engine.awq_clip import apply_clip, search_clip, targets, validate_clip
from inference_engine.int4 import Int4Linear
from inference_engine.llama_layers import rotary_tables
from inference_engine.quantization import quantize_projections


EXPONENTS = (0., .2, .4, .6, .8, 1.)


def _search(inputs, projections):
    """Minimize joint linear output MSE on the actual packed weight grid."""
    x = inputs.flatten(0, -2).float()
    importance = x.abs().mean(0).clamp_min(1e-5)
    best_error = float("inf")
    best = None
    for alpha in EXPONENTS:
        scale = importance.pow(alpha)
        scale = (scale / (scale.min() * scale.max()).sqrt()).clamp(.01, 100)
        error = 0.
        for projection in projections:
            weight = projection.weight.float()
            scaled = weight * scale
            if scaled.abs().max() > 65504:
                error = float("inf")
                break
            restored = Int4Linear(scaled).dequantize().float() / scale
            # Bias cancels in the difference. Avoid storing reference outputs.
            error += F.linear(x, restored - weight).square().sum().item()
        if error < best_error:
            best_error, best = error, scale
    if best is None:
        raise ValueError("no finite AWQ scale candidate")
    return best


def _groups(layer):
    if hasattr(layer.mlp, "experts"):
        raise ValueError("AWQ calibration requires dense MLPs")
    attn, mlp = layer.self_attn, layer.mlp
    return {
        "qkv": (layer.input_layernorm, (attn.q_proj, attn.k_proj, attn.v_proj)),
        "gate_up": (layer.post_attention_layernorm, (mlp.gate_proj, mlp.up_proj)),
        "down": (mlp.up_proj, (mlp.down_proj,)),
    }


@torch.no_grad()
def calibrate(model, ids, *, clip=False):
    """Collect clean FP32 activations, retaining only one block's intermediates."""
    if (ids.ndim != 2 or not ids.numel() or ids.size(1) > model.config.max_position_embeddings
            or ids.dtype != torch.long or ids.min() < 0 or ids.max() >= model.config.vocab_size):
        raise ValueError("expected a nonempty batch of valid calibration token IDs")
    if model.embed_tokens.weight.dtype != torch.float32 or model.inv_freq.device.type != "cpu":
        raise ValueError("calibrate a floating-point CPU decoder in FP32")
    tables = rotary_tables(torch.arange(ids.size(1)), model.inv_freq)
    hidden = model.embed_tokens(ids)
    scales = {}
    for index, layer in enumerate(model.layers):
        groups = _groups(layer)
        x = layer.input_layernorm(hidden)
        scales[f"{index}.qkv"] = _search(x, groups["qkv"][1])
        if clip:
            qkv = scales[f"{index}.qkv"]
            attn = layer.self_attn
            scales[f"{index}.clip.v"] = search_clip(attn.v_proj.weight * qkv, x / qkv)

            def capture_output_input(module, args):
                scales[f"{index}.clip.o"] = search_clip(module.weight, args[0])

            with attn.o_proj.register_forward_pre_hook(capture_output_input):
                hidden = hidden + attn(x, tables, None)[0]
        else:
            hidden = hidden + layer.self_attn(x, tables, None)[0]
        x = layer.post_attention_layernorm(hidden)
        scales[f"{index}.gate_up"] = _search(x, groups["gate_up"][1])
        mlp = layer.mlp
        product = F.silu(mlp.gate_proj(x)) * mlp.up_proj(x)
        scales[f"{index}.down"] = _search(product, groups["down"][1])
        if clip:
            first, down = scales[f"{index}.gate_up"], scales[f"{index}.down"]
            # Match both the input and output scaling of up_proj at load time.
            scales[f"{index}.clip.gate"] = search_clip(mlp.gate_proj.weight * first, x / first)
            up = mlp.up_proj.weight * first / down[:, None]
            scales[f"{index}.clip.up"] = search_clip(up, x / first)
            scales[f"{index}.clip.down"] = search_clip(mlp.down_proj.weight * down, product / down)
        hidden = hidden + mlp.down_proj(product)
    return scales


@torch.no_grad()
def validate_scales(model, scales):
    """Check calibration against shapes before changing any layer."""
    expected = {f"{i}.{name}": consumers[0].in_features
                for i, layer in enumerate(model.layers)
                for name, (_, consumers) in _groups(layer).items()}
    clip = any(".clip." in key for key in scales)
    clip_keys = {f"{i}.clip.{name}" for i, layer in enumerate(model.layers)
                 for name in targets(layer)} if clip else set()
    if scales.keys() != expected.keys() | clip_keys:
        raise ValueError("unexpected AWQ scale keys")
    if clip:
        for i, layer in enumerate(model.layers):
            for name, projection in targets(layer).items():
                validate_clip(projection, scales[f"{i}.clip.{name}"])
    for key, width in expected.items():
        s = scales[key]
        if (s.shape != (width,) or s.dtype != torch.float32
                or not torch.isfinite(s).all() or (s <= 0).any()):
            raise ValueError(f"invalid AWQ scale for {key}")
    return clip


@torch.no_grad()
def fold_layer(layer, index, scales, *, clip):
    """Cancel each column multiplier in its producer before INT4 packing."""
    # Only widen one block at a time when loading a BF16 checkpoint.
    for name, (producer, consumers) in _groups(layer.float()).items():
        scale = scales[f"{index}.{name}"]
        # In SwiGLU only the linear up branch can absorb the inverse.
        divisor = scale if producer.weight.ndim == 1 else scale[:, None]
        producer.weight.div_(divisor)
        for projection in consumers:
            projection.weight.mul_(scale)
    if clip:
        for name, projection in targets(layer).items():
            apply_clip(projection.weight, scales[f"{index}.clip.{name}"])


@torch.no_grad()
def fold_scales(model, scales, *, pack=False):
    clip = validate_scales(model, scales)
    for index, layer in enumerate(model.layers):
        fold_layer(layer, index, scales, clip=clip)
        if pack:
            quantize_projections([layer], "int4")
