"""Resident PEFT LoRA factors and request-local projection updates."""

from dataclasses import dataclass
from itertools import groupby
import json
import math
from pathlib import Path
import re

import torch
from safetensors import safe_open
from torch.nn import functional as F


_KEY = re.compile(
    r"(?:base_model\.model\.)?model\.layers\.(\d+)\.(self_attn|mlp)\."
    r"(q_proj|k_proj|v_proj|o_proj|gate_proj|up_proj|down_proj)\.lora_([AB])\.weight"
)


@dataclass(frozen=True)
class Update:
    columns: slice
    a: torch.Tensor
    b: torch.Tensor
    scale: float


def _target(model, index, block, name):
    """Map a PEFT projection to its live module and logical output slice."""
    if index >= len(model.layers):
        raise ValueError("LoRA layer outside the decoder")
    layer = model.layers[index]
    h = model.config.hidden_size
    if block == "self_attn":
        attn = layer.self_attn
        widths = attn.qkv_sizes
        if name == "o_proj":
            return attn.o_proj, 0, widths[0], h
        names, merged = ("q_proj", "k_proj", "v_proj"), attn.qkv_proj
        parent = attn
    else:
        parent = layer.mlp
        if not hasattr(parent, "width"):
            raise ValueError("LoRA on routed experts is unsupported")
        if name == "down_proj":
            return parent.down_proj, 0, parent.width, h
        names, merged = ("gate_proj", "up_proj"), parent.gate_up_proj
        widths = (parent.width, parent.width)
    if name not in names:
        raise ValueError(f"invalid LoRA target {block}.{name}")
    i = names.index(name)
    if merged is None:
        return getattr(parent, name), 0, h, widths[i]
    return merged, sum(widths[:i]), h, widths[i]


def load_adapter(model, directory, *, base_name):
    """Load local, unmerged, uniform-rank LoRA. Never execute adapter code."""
    root = Path(directory)
    config = json.loads((root / "adapter_config.json").read_text(encoding="utf-8"))
    if not isinstance(config, dict) or config.get("peft_type") != "LORA":
        raise ValueError("expected a PEFT LoRA configuration")
    if (config.get("bias", "none") != "none" or any(config.get(k) for k in (
            "use_dora", "lora_bias", "fan_in_fan_out", "modules_to_save",
            "rank_pattern", "alpha_pattern", "layer_replication", "target_parameters",
            "alora_invocation_tokens", "trainable_token_indices", "use_qalora"))):
        raise ValueError("unsupported LoRA variant or additional trainable parameters")
    expected = config.get("base_model_name_or_path")
    if expected is not None and not isinstance(expected, str):
        raise ValueError("expected a base model name")
    if expected and expected != str(base_name):
        if not (Path(expected).is_dir()
                and Path(expected).resolve() == Path(base_name).resolve()):
            raise ValueError(f"adapter expects base model {expected!r}")
    rank, alpha = config.get("r"), config.get("lora_alpha")
    if (type(rank) is not int or rank <= 0 or type(alpha) not in (int, float)
            or not math.isfinite(alpha) or alpha <= 0 or type(config.get("use_rslora", False)) is not bool):
        raise ValueError("expected positive LoRA rank and alpha")
    scale = alpha / (math.sqrt(rank) if config.get("use_rslora") else rank)
    base = model.embed_tokens.weight
    pairs = {}
    with safe_open(root / "adapter_model.safetensors", framework="pt", device="cpu") as src:
        for key in src.keys():
            match = _KEY.fullmatch(key)
            if not match:
                raise ValueError(f"unsupported LoRA tensor {key}")
            index, block, name, side = match.groups()
            pair = pairs.setdefault((int(index), block, name), {})
            if side in pair:
                raise ValueError(f"duplicate LoRA factor {key}")
            pair[side] = src.get_tensor(key)
    if not pairs:
        raise ValueError("empty LoRA adapter")
    updates = {}
    for target, pair in pairs.items():
        module, start, inputs, outputs = _target(model, *target)
        if (set(pair) != {"A", "B"} or pair["A"].shape != (rank, inputs)
                or pair["B"].shape != (outputs, rank)):
            raise ValueError(f"missing or incompatible LoRA factors for {target}")
        factors = []
        for t in (pair["A"], pair["B"]):
            if not t.is_floating_point() or not torch.isfinite(t.to(base.dtype)).all():
                raise ValueError(f"invalid LoRA weights for {target}")
            # Own a snapshot even on CPU when the source is memory mapped.
            factors.append(t.to(base, copy=True).contiguous())
        updates.setdefault(module, []).append(Update(slice(start, start + outputs), *factors, scale))
    return updates


class LoRABatch:
    """A fixed row order for one scheduler batch. Base parameters never change."""

    def __init__(self, adapters, names):
        self.names = tuple(names)
        self.updates = {}
        start = 0
        for name, group in groupby(self.names):
            end = start + sum(1 for _ in group)
            if name is not None:
                if name not in adapters:
                    raise ValueError(f"unknown LoRA adapter {name!r}")
                for module, updates in adapters[name].items():
                    self.updates.setdefault(module, []).append((slice(start, end), updates))
            start = end

    def __call__(self, module, x):
        output = module(x)
        for rows, updates in self.updates.get(module, ()):
            for update in updates:
                delta = F.linear(F.linear(x[rows], update.a), update.b)
                output[rows, ..., update.columns].add_(delta, alpha=update.scale)
        return output
