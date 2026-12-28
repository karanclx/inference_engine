"""One-time output-channel packing for inference, after loading and quantization."""

import torch
from torch import nn

from inference_engine.int4 import Int4Linear
from inference_engine.metal_moe import ExpertBank, kernels
from inference_engine.moe import SparseMoE, feed_forwards
from inference_engine.quantization import Int8Linear


def merge(parts):
    """Stack independent output rows without rounding packed weights again."""
    first = parts[0]
    if any(type(p) is not type(first) or (p.bias is None) != (first.bias is None)
           for p in parts):
        raise ValueError("projection types and bias presence must match")

    def join(name, dim=0):
        return torch.cat([getattr(p, name) for p in parts], dim=dim)

    bias = None if first.bias is None else join("bias")
    if isinstance(first, nn.Linear):
        weight = join("weight")
        merged = nn.Linear(weight.size(1), weight.size(0), bias=bias is not None, device="meta")
        merged.weight = nn.Parameter(weight, requires_grad=False)
        if bias is not None:
            merged.bias = nn.Parameter(bias, requires_grad=False)
    elif isinstance(first, (Int4Linear, Int8Linear)):
        # Bypass the float-to-quantized constructors. All input groups
        # already use the correct scales, including calibrated AWQ weights.
        merged = type(first).__new__(type(first))
        nn.Module.__init__(merged)
        if isinstance(first, Int4Linear):
            if any(p.in_features != first.in_features for p in parts):
                raise ValueError("INT4 input widths must match")
            merged.fused_projection = True
            merged.in_features = first.in_features
            merged.out_features = sum(p.out_features for p in parts)
            merged.register_buffer("packed", join("packed"))
            merged.register_buffer("metadata", join("metadata", 1))
            merged.use_metal_prefill = first.use_metal_prefill
            merged.use_metal_decode = first.use_metal_decode
        else:
            merged.register_buffer("codes", join("codes"))
            merged.register_buffer("scale", join("scale"))
        merged.register_buffer("bias", bias)
    else:
        raise TypeError("unsupported projection type")
    return merged.eval()


@torch.no_grad()
def fuse_projections(model, *, metal_experts=False):
    """Convert a loaded native decoder in place, one projection group at a time."""
    if model.training:
        raise ValueError("projection fusion requires an eval model")
    for layer in model.layers:
        attn = layer.self_attn
        if attn.qkv_proj is None:
            attn.qkv_proj = merge((attn.q_proj, attn.k_proj, attn.v_proj))
            del attn.q_proj, attn.k_proj, attn.v_proj
        for _, mlp in feed_forwards(layer.mlp):
            if mlp.gate_up_proj is None:
                mlp.gate_up_proj = merge((mlp.gate_proj, mlp.up_proj))
                del mlp.gate_proj, mlp.up_proj
        group = layer.mlp
        if (metal_experts and isinstance(group, SparseMoE)
                and not isinstance(group.experts, ExpertBank) and kernels() is not None):
            pair = group.experts[0].gate_up_proj
            if (isinstance(pair, nn.Linear) and pair.weight.dtype == torch.half
                    and not pair.in_features % 4 and not group.experts[0].width % 4
                    and pair.weight.numel() * len(group.experts) < 2**31):
                group.experts = ExpertBank(group.experts).eval()
    return model


def split_projection_state(model):
    """Expose original tensor names and shapes when exporting a fused decoder."""
    layouts = {}
    for i, layer in enumerate(model.layers):
        layouts[f"layers.{i}.self_attn.qkv_proj"] = (
            ("q_proj", "k_proj", "v_proj"), layer.self_attn.qkv_sizes
        )
        if isinstance(layer.mlp, SparseMoE) and isinstance(layer.mlp.experts, ExpertBank):
            layouts[f"layers.{i}.mlp.experts"] = None
        for path, mlp in feed_forwards(layer.mlp):
            layouts[f"layers.{i}.{path}.gate_up_proj"] = (
                ("gate_proj", "up_proj"), (mlp.width,) * 2
            )
    state = {}
    for key, tensor in model.state_dict().items():
        path, _, field = key.rpartition(".")
        if path not in layouts:
            state[key] = tensor
            continue
        if layouts[path] is None:
            for i, weight in enumerate(tensor.unbind()):
                if field == "gate_up":
                    gate, up = weight.chunk(2, dim=0)
                    state[f"{path}.{i}.gate_proj.weight"] = gate
                    state[f"{path}.{i}.up_proj.weight"] = up
                else:
                    state[f"{path}.{i}.down_proj.weight"] = weight
            continue
        names, sizes = layouts[path]
        parent = path.rpartition(".")[0]
        parts = tensor.split(sizes, dim=1 if field == "metadata" else 0)
        for name, part in zip(names, parts, strict=True):
            state[f"{parent}.{name}.{field}"] = part
    return state
