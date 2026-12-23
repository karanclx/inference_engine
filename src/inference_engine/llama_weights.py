"""Load single-file Llama safetensors without instantiating a reference model."""

import json
from pathlib import Path

import torch
from huggingface_hub import hf_hub_download
from safetensors import safe_open

from inference_engine.llama import LlamaDecoder, LlamaSpec


def load_llama(name: str, *, local_files_only: bool = False) -> LlamaDecoder:
    def resolve(filename):
        if Path(name).is_dir():
            return Path(name) / filename
        return Path(hf_hub_download(name, filename, local_files_only=local_files_only))

    spec = LlamaSpec.parse(json.loads(resolve("config.json").read_text()))
    # Build shapes only. Avoid allocating a second, random set of weights.
    with torch.device("meta"):
        decoder = LlamaDecoder(spec)
    state = {}
    with safe_open(resolve("model.safetensors"), framework="pt", device="cpu") as source:
        for key in source.keys():
            target = key.removeprefix("model.")
            if target in state:
                raise ValueError(f"duplicate parameter: {target}")
            state[target] = source.get_tensor(key).float()
    if spec.tie_word_embeddings and "lm_head.weight" in state:
        if not torch.equal(state.pop("lm_head.weight"), state["embed_tokens.weight"]):
            raise ValueError("checkpoint contains conflicting tied weights")
    decoder.load_state_dict(state, strict=True, assign=True)
    return decoder.requires_grad_(False).eval()
