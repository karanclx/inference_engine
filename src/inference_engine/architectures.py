"""Checkpoint contracts for dense decoders sharing the same transformer stack."""

from dataclasses import dataclass


@dataclass(frozen=True)
class DecoderSpec:
    vocab_size: int
    hidden_size: int
    intermediate_size: int
    num_hidden_layers: int
    num_attention_heads: int
    num_key_value_heads: int
    max_position_embeddings: int
    head_dim: int
    rms_norm_eps: float
    rope_theta: float
    tie_word_embeddings: bool
    eos_token_id: int | list[int] | None
    sliding_window: int | None = None
    layer_types: tuple[str, ...] | None = None
    is_encoder_decoder = False
    qkv_bias = False
    qk_norm = False
    default_head_dim = None
    model_type = ""
    causal_lm = ""

    def __post_init__(self):
        w = self.sliding_window
        if w is not None and (type(w) is not int or not 1 <= w <= 2**31 - 1):
            raise ValueError("sliding_window must be a positive integer")
        if self.layer_types is not None:
            if (len(self.layer_types) != self.num_hidden_layers
                    or any(t not in ("full_attention", "sliding_attention") for t in self.layer_types)
                    or ("sliding_attention" in self.layer_types and w is None)):
                raise ValueError("expected one valid attention type per layer and a window for SWA")

    def window_for(self, index):
        if self.layer_types is not None and self.layer_types[index] == "full_attention":
            return None
        return self.sliding_window

    @classmethod
    def parse(cls, raw):
        if raw.get("model_type") != cls.model_type:
            raise ValueError(f"expected {cls.model_type} config")
        if raw.get("architectures") and raw["architectures"] != [cls.causal_lm]:
            raise ValueError(f"expected {cls.causal_lm} weights")
        if (raw.get("hidden_act", "silu") != "silu"
                or raw.get("partial_rotary_factor", 1) != 1
                or any(raw.get(k) for k in (
                    "rope_scaling", "rope_interleaved", "mlp_bias", "quantization_config",
                    "is_encoder_decoder", "num_experts", "rope_parameters",
                ))):
            raise ValueError("expected dense attention, SiLU and standard split-half RoPE")
        enabled = raw.get("use_sliding_window")
        if enabled is not None and type(enabled) is not bool:
            raise ValueError("expected boolean use_sliding_window")
        window = None if enabled is False else raw.get("sliding_window")
        if enabled and window is None:
            raise ValueError("missing sliding_window")
        types = raw.get("layer_types")
        if types is not None:
            if not isinstance(types, (tuple, list)):
                raise ValueError("expected a list of layer types")
            types = tuple(types)
        elif window is not None and "max_window_layers" in raw:
            # Transformers Qwen uses full attention below this layer index.
            full = raw["max_window_layers"]
            if type(full) is not int or full < 0:
                raise ValueError("invalid max_window_layers")
            types = tuple("full_attention" if i < full else "sliding_attention"
                          for i in range(raw["num_hidden_layers"]))
        heads = raw["num_attention_heads"]
        kv_heads = raw.get("num_key_value_heads", heads)
        if heads < 1 or kv_heads < 1 or heads % kv_heads:
            raise ValueError("query heads must divide evenly into KV groups")
        width = raw["hidden_size"]
        dim = raw.get("head_dim", cls.default_head_dim or width // heads)
        if (type(dim) is not int or dim < 2 or dim % 2
                or (cls.default_head_dim is None and dim * heads != width)):
            raise ValueError("invalid attention head dimensions")
        return cls(
            vocab_size=raw["vocab_size"], hidden_size=width,
            intermediate_size=raw["intermediate_size"],
            num_hidden_layers=raw["num_hidden_layers"], num_attention_heads=heads,
            num_key_value_heads=kv_heads, max_position_embeddings=raw["max_position_embeddings"],
            head_dim=dim, rms_norm_eps=raw.get("rms_norm_eps", 1e-6),
            rope_theta=raw.get("rope_theta", 10000.0),
            tie_word_embeddings=raw.get("tie_word_embeddings", False),
            eos_token_id=raw.get("eos_token_id"), sliding_window=window, layer_types=types,
        )


class LlamaSpec(DecoderSpec):
    model_type = "llama"
    causal_lm = "LlamaForCausalLM"

    @classmethod
    def parse(cls, raw):
        if raw.get("attention_bias"):
            raise ValueError("expected bias-free attention")
        return super().parse(raw)


class MistralSpec(LlamaSpec):
    """Dense Mistral uses Llama-shaped weights and a nullable local window."""

    model_type = "mistral"
    causal_lm = "MistralForCausalLM"

    @classmethod
    def parse(cls, raw):
        raw = dict(raw)
        raw.setdefault("sliding_window", 4096)
        if raw.get("head_dim") is None:
            raw.pop("head_dim", None)
        if raw.get("qkv_bias"):
            raise ValueError("expected bias-free Mistral")
        return super().parse(raw)


class Qwen2Spec(DecoderSpec):
    model_type = "qwen2"
    causal_lm = "Qwen2ForCausalLM"
    qkv_bias = True

    @classmethod
    def parse(cls, raw):
        if raw.get("attention_bias") is False or raw.get("qkv_bias") is False:
            raise ValueError("expected biased Qwen2 Q/K/V projections")
        return super().parse(raw)


class Qwen3Spec(DecoderSpec):
    """Dense Qwen3 projects to a head width independent of residual width."""

    model_type = "qwen3"
    causal_lm = "Qwen3ForCausalLM"
    qk_norm = True
    default_head_dim = 128

    @classmethod
    def parse(cls, raw):
        if raw.get("attention_bias") or raw.get("qkv_bias") or not raw.get("qk_norm", True):
            raise ValueError("expected bias-free Qwen3 with query and key normalization")
        return super().parse(raw)


ARCHITECTURES = {spec.model_type: spec for spec in (LlamaSpec, MistralSpec, Qwen2Spec, Qwen3Spec)}


def parse_architecture(raw):
    family = raw.get("model_type")
    if family not in ARCHITECTURES:
        raise ValueError(f"unsupported model_type {family!r}, expected llama, qwen2 or qwen3")
    return ARCHITECTURES[family].parse(raw)
