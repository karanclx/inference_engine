"""Bind AWQ scale files to a specific checkpoint and packing scheme."""

import hashlib

from safetensors import safe_open
from safetensors.torch import save_file

from inference_engine.int4 import GROUP_SIZE


def _metadata(config, weights):
    with open(weights, "rb") as source:
        digest = hashlib.file_digest(source, "sha256").hexdigest()
    return {"format": "native-awq-v1", "group_size": str(GROUP_SIZE),
            "config": hashlib.sha256(config.read_bytes()).hexdigest(), "weights": digest}


def save_scales(path, scales, config, weights):
    save_file(scales, str(path), metadata=_metadata(config, weights))


def load_scales(path, config, weights):
    with safe_open(path, framework="pt", device="cpu") as source:
        if source.metadata() != _metadata(config, weights):
            raise ValueError("AWQ scales do not match this checkpoint or INT4 format")
        return {key: source.get_tensor(key) for key in source.keys()}
