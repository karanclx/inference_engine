"""Load indexed or single-file decoder safetensors without instantiating a reference model."""

import json

import torch
from safetensors import safe_open

from inference_engine.architectures import parse_architecture
from inference_engine.checkpoint_files import Checkpoint, Shards
from inference_engine.llama import TransformerDecoder
from inference_engine.precision import PRECISIONS
from inference_engine.quantization import quantize_projections


def load_decoder(name: str | Checkpoint, *, local_files_only: bool = False,
                 precision="fp32", awq_scales=None) -> TransformerDecoder:
    if precision not in PRECISIONS:
        raise ValueError("precision must be fp32, fp16, int8 or int4")

    if awq_scales is not None and precision != "int4":
        raise ValueError("AWQ scales require int4 precision")

    checkpoint = name if isinstance(name, Checkpoint) else Checkpoint(
        name, local_files_only=local_files_only
    )
    config = checkpoint.config
    raw = json.loads(config.read_text())
    spec = parse_architecture(raw)
    if awq_scales is not None and any(spec.uses_experts(i) for i in range(spec.num_hidden_layers)):
        raise ValueError("dense AWQ scales cannot be applied to MoE experts")
    if "native_int4" in raw:
        from inference_engine.int4_checkpoint import load_int4

        if precision != "int4" or awq_scales is not None:
            raise ValueError("prequantized checkpoints require int4 precision without AWQ scales")
        decoder = load_int4(spec, raw, checkpoint.weights)
        decoder.prequantized = True
        decoder.source_transformers_version = raw.get("transformers_version")
        return decoder

    weights = checkpoint.weights
    # Build shapes only. Avoid allocating a second, random set of weights.
    with torch.device("meta"):
        decoder = TransformerDecoder(spec)
    decoder.source_transformers_version = raw.get("transformers_version")
    if isinstance(weights, Shards):
        from inference_engine.stream_weights import stream_weights

        scales = None
        if awq_scales is not None:
            from inference_engine.awq_file import load_scales

            scales = load_scales(awq_scales, config, weights)
        return stream_weights(decoder, weights, precision, scales=scales)

    state = {}
    with safe_open(weights, framework="pt", device="cpu") as source:
        for key in source.keys():
            target = spec.tensor_name(key)
            if target in state:
                raise ValueError(f"duplicate parameter: {target}")
            state[target] = source.get_tensor(key)
            if not state[target].is_floating_point():
                raise ValueError(f"expected floating-point checkpoint tensor: {target}")
    if spec.tie_word_embeddings and "lm_head.weight" in state:
        if not torch.equal(state.pop("lm_head.weight"), state["embed_tokens.weight"]):
            raise ValueError("checkpoint contains conflicting tied weights")
    decoder.load_state_dict(state, strict=True, assign=True)
    state.clear()
    decoder.requires_grad_(False)
    if awq_scales is not None:
        from inference_engine.awq import fold_scales
        from inference_engine.awq_file import load_scales

        scales = load_scales(awq_scales, config, weights)
        fold_scales(decoder, scales, pack=True)
    elif precision in ("int8", "int4"):
        quantize_projections(decoder.layers, precision)
    # Keep the original rotary frequencies in FP32, including on long contexts.
    dtype = torch.float32 if precision == "fp32" else torch.float16
    for child in decoder.children():
        child.to(dtype=dtype)
    if dtype == torch.float16 and any(not p.isfinite().all() for p in decoder.parameters()):
        raise ValueError("checkpoint has non-finite weights after FP16 conversion")
    return decoder.eval()


# Compatibility for the original Llama-only entry point.
load_llama = load_decoder
