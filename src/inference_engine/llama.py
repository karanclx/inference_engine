"""Inference-only Llama decoder. No Transformers model or cache classes."""

from dataclasses import dataclass

import torch
from torch import nn

from inference_engine.kv_cache import StaticKVCache
from inference_engine.paged_cache import PagedKVCache
from inference_engine.llama_layers import DecoderBlock, RMSNorm, rotary_tables


@dataclass(frozen=True)
class LlamaSpec:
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
    is_encoder_decoder = False

    @classmethod
    def parse(cls, raw: dict):
        if (
            raw.get("model_type") != "llama" or raw.get("hidden_act", "silu") != "silu"
            or raw.get("partial_rotary_factor", 1) != 1
            or any(raw.get(key) for key in (
                "rope_scaling", "rope_interleaved", "attention_bias", "mlp_bias",
                "sliding_window", "quantization_config", "is_encoder_decoder",
            ))
        ):
            raise ValueError("expected a dense bias-free Llama with standard split-half RoPE")
        heads = raw["num_attention_heads"]
        kv_heads = raw.get("num_key_value_heads", heads)
        if heads < 1 or kv_heads < 1 or heads % kv_heads:
            raise ValueError("query heads must divide evenly into KV groups")
        width = raw["hidden_size"]
        dim = raw.get("head_dim", width // heads)
        if dim < 2 or dim % 2 or dim * heads != width:
            raise ValueError("invalid Llama head dimensions")
        return cls(
            vocab_size=raw["vocab_size"], hidden_size=width,
            intermediate_size=raw["intermediate_size"],
            num_hidden_layers=raw["num_hidden_layers"], num_attention_heads=heads,
            num_key_value_heads=kv_heads, max_position_embeddings=raw["max_position_embeddings"],
            head_dim=dim, rms_norm_eps=raw.get("rms_norm_eps", 1e-6),
            rope_theta=raw.get("rope_theta", 10000.0),
            tie_word_embeddings=raw.get("tie_word_embeddings", False),
            eos_token_id=raw.get("eos_token_id"),
        )


KV = tuple[torch.Tensor, torch.Tensor]


@dataclass
class DecoderOutput:
    logits: torch.Tensor
    past_key_values: tuple[KV, ...] | StaticKVCache | PagedKVCache | None


class LlamaDecoder(nn.Module):
    def __init__(self, cfg: LlamaSpec):
        super().__init__()
        self.config = cfg
        self.embed_tokens = nn.Embedding(cfg.vocab_size, cfg.hidden_size)
        self.layers = nn.ModuleList(DecoderBlock(cfg) for _ in range(cfg.num_hidden_layers))
        self.norm = RMSNorm(cfg.hidden_size, cfg.rms_norm_eps)
        self.lm_head = None if cfg.tie_word_embeddings else nn.Linear(
            cfg.hidden_size, cfg.vocab_size, bias=False
        )
        # This derived buffer must be real even when loading parameters on meta.
        powers = torch.arange(0, cfg.head_dim, 2, dtype=torch.float32, device="cpu") / cfg.head_dim
        self.register_buffer("inv_freq", 1 / (cfg.rope_theta ** powers), persistent=False)

    def forward(
        self, input_ids, *, past_key_values=None, use_cache=False, logits_to_keep=0,
        left_padding=None,
    ):
        batch, length = input_ids.shape
        if not length:
            raise ValueError("at least one token is required")
        past = past_key_values
        offset = 0
        storage = past if isinstance(past, (StaticKVCache, PagedKVCache)) else None
        if storage is not None:
            if not use_cache:
                raise ValueError("preallocated state requires use_cache=True")
            offset = storage.length
            past = storage.prepare(self, batch, length)
        elif past is not None:
            if len(past) != len(self.layers):
                raise ValueError("expected one KV pair per decoder block")
            offset = past[0][0].size(2)
            shape = (batch, self.config.num_key_value_heads, offset, self.config.head_dim)
            if any(k.shape != shape or v.shape != shape for k, v in past):
                raise ValueError("inconsistent KV dimensions")
        if isinstance(storage, PagedKVCache) and storage.chunked:
            offset = storage.length or storage.starts[0]
        elif isinstance(storage, PagedKVCache) and not offset:
            # Right-align the suffix queries with the entire key history.
            offset = max(storage.prompts) - length
        end = offset + length
        if end > self.config.max_position_embeddings:
            raise ValueError("context window exceeded")
        positions = torch.arange(offset, end, device=input_ids.device)
        padding_mask = None
        if isinstance(storage, PagedKVCache):
            if left_padding is not None:
                raise ValueError("paged cache derives padding from prompt lengths")
            # Single-row chunks already use absolute, unpadded positions.
            if not storage.chunked and storage.length:
                positions = torch.tensor(storage.lengths, device=input_ids.device)[:, None, None]
            elif not storage.chunked and min(storage.prompts) != end:
                left_padding = torch.tensor(
                    [end - n for n in storage.prompts], device=input_ids.device
                )
        if left_padding is not None:
            if left_padding.shape != (batch,):
                raise ValueError("expected one left-padding count per row")
            # Storage positions are shared. RoPE starts at zero for each real prompt.
            positions = (positions - left_padding[:, None, None]).clamp_min(0)
            padding_mask = torch.arange(end, device=input_ids.device) < left_padding[:, None]
            padding_mask = padding_mask[:, None, None, :]
        tables = rotary_tables(positions, self.inv_freq)
        x = self.embed_tokens(input_ids)
        tables = tuple(t.to(x.dtype) for t in tables)
        present = []
        for index, layer in enumerate(self.layers):
            x, kv = layer(x, tables, None if past is None else past[index], offset, padding_mask)
            if use_cache and storage is None:
                present.append(kv)
        hidden = self.norm(x[:, -logits_to_keep:])
        weight = self.embed_tokens.weight if self.lm_head is None else self.lm_head.weight
        logits = nn.functional.linear(hidden, weight).float()
        if storage is not None:
            storage.commit(end)
            return DecoderOutput(logits, storage)
        return DecoderOutput(logits, tuple(present) if use_cache else None)
