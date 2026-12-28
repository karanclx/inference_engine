"""Versioned native W4A16 safetensors for the scratch decoder."""

import hashlib
import json
from dataclasses import asdict
from pathlib import Path
from tempfile import TemporaryDirectory

import torch
from safetensors import safe_open
from safetensors.torch import save_file
from torch import nn

from inference_engine.checkpoint_files import Shards
from inference_engine.int4 import GROUP_SIZE, Int4Linear
from inference_engine.llama import TransformerDecoder
from inference_engine.moe import feed_forwards
from inference_engine.projections import split_projection_state


FORMAT = {"version": 1, "group_size": GROUP_SIZE, "layout": "uint8-low-first-fp16-scale-center"}


def _metadata(config):
    encoded = json.dumps(config, sort_keys=True).encode()
    return {"format": "native-int4-v1", "config_sha256": hashlib.sha256(encoded).hexdigest()}


def _shell(spec):
    with torch.device("meta"):
        model = TransformerDecoder(spec)
    # Preserve the real FP32 rotary frequencies derived from the config.
    for child in model.children():
        child.half()
    for layer in model.layers:
        for block in (layer.self_attn, *(m for _, m in feed_forwards(layer.mlp))):
            for name, projection in block.named_children():
                if isinstance(projection, nn.Linear):
                    setattr(block, name, Int4Linear.checkpoint_shell(projection))
    return model


def _validate(state, template):
    if state.keys() != template.keys():
        raise ValueError("missing or unexpected native INT4 tensors")
    for key, tensor in state.items():
        expected = template[key]
        if tensor.dtype != expected.dtype or tensor.shape != expected.shape:
            raise ValueError(f"invalid native INT4 dtype or shape for {key}")
        if tensor.is_floating_point():
            for chunk in tensor.flatten().split(1024 * 1024):
                if not chunk.isfinite().all():
                    raise ValueError(f"non-finite native INT4 tensor: {key}")
        if key.endswith(".metadata") and (tensor[..., 0] <= 0).any():
            raise ValueError(f"non-positive INT4 scale: {key}")


def save_int4(model, directory, *, tokenizer=None):
    """Save an already packed decoder. Include a tokenizer for a runnable bundle."""
    destination = Path(directory)
    if destination.exists():
        raise FileExistsError(destination)
    spec = model.config
    config = dict(asdict(spec), model_type=spec.model_type, architectures=[spec.causal_lm],
                  native_int4=FORMAT)
    if spec.model_type == "mixtral":
        config["num_local_experts"] = config.pop("num_experts")
    # Transformers uses the original version when identifying local tokenizers.
    if getattr(model, "source_transformers_version", None):
        config["transformers_version"] = model.source_transformers_version
    state = {key: value.cpu().contiguous() for key, value in split_projection_state(model).items()}
    _validate(state, _shell(spec).state_dict())
    destination.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=destination.parent) as tmp:
        staging = Path(tmp)
        if tokenizer is not None:
            tokenizer.save_pretrained(staging)
        if hasattr(model, "generation_config"):
            model.generation_config.save_pretrained(staging)
        (staging / "config.json").write_text(json.dumps(config, indent=2) + "\n")
        save_file(state, str(staging / "model.safetensors"), metadata=_metadata(config))
        staging.rename(destination)


def load_int4(spec, config, weights):
    """Assign mmap-backed packed tensors directly to the native projection buffers."""
    if config["native_int4"] != FORMAT:
        raise ValueError("unsupported native INT4 format or group size")
    model = _shell(spec)
    if isinstance(weights, Shards):
        from inference_engine.stream_weights import stream_weights

        if any(meta != _metadata(config) for meta in weights.metadata.values()):
            raise ValueError("native INT4 config does not match shard metadata")
        return stream_weights(model, weights, "int4", packed=True)
    with safe_open(weights, framework="pt", device="cpu") as source:
        if source.metadata() != _metadata(config):
            raise ValueError("native INT4 config does not match weight metadata")
        state = {key: source.get_tensor(key) for key in source.keys()}
    _validate(state, model.state_dict())
    model.load_state_dict(state, strict=True, assign=True)
    return model.requires_grad_(False).eval()
