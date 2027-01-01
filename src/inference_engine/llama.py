"""Shared Llama and Qwen decoder. No Transformers model or cache classes."""

from dataclasses import dataclass, replace
from operator import call

import torch
from torch import nn

from inference_engine.architectures import DecoderSpec, LlamaSpec
from inference_engine.kv_cache import StaticKVCache
from inference_engine.paged_cache import PagedKVCache
from inference_engine.llama_layers import DecoderBlock, RMSNorm, rotary_tables


KV = tuple[torch.Tensor, torch.Tensor]


@dataclass
class DecoderOutput:
    logits: torch.Tensor
    past_key_values: tuple[KV, ...] | StaticKVCache | PagedKVCache | None


class TransformerDecoder(nn.Module):
    _profiler = None

    def __init__(self, cfg: DecoderSpec):
        super().__init__()
        self.config = cfg
        self.embed_tokens = nn.Embedding(cfg.vocab_size, cfg.hidden_size)
        self.layers = nn.ModuleList(DecoderBlock(cfg, i) for i in range(cfg.num_hidden_layers))
        self.norm = RMSNorm(cfg.hidden_size, cfg.rms_norm_eps)
        self.lm_head = None if cfg.tie_word_embeddings else nn.Linear(
            cfg.hidden_size, cfg.vocab_size, bias=False
        )
        # This derived buffer must be real even when loading parameters on meta.
        powers = torch.arange(0, cfg.head_dim, 2, dtype=torch.float32, device="cpu") / cfg.head_dim
        self.register_buffer("inv_freq", 1 / (cfg.rope_theta ** powers), persistent=False)

    def set_sliding_window(self, size):
        """Override every layer before creating any caches, for controlled experiments."""
        self.config = replace(self.config, sliding_window=size, layer_types=None)
        for layer in self.layers:
            layer.self_attn.window = size

    def forward(
        self, input_ids, *, past_key_values=None, use_cache=False, logits_to_keep=0,
        left_padding=None, lora=None,
    ):
        batch, length = input_ids.shape
        if not length:
            raise ValueError("at least one token is required")
        past = past_key_values
        if lora is not None and len(lora.names) != batch:
            raise ValueError("expected one adapter selection per row")
        if isinstance(past, PagedKVCache):
            names = lora.names if lora is not None else (None,) * batch
            if names != past.adapters:
                raise ValueError("KV cache adapter mismatch")
        trace = self._profiler.begin(past, batch, length) if self._profiler else None
        project = call if lora is None else lora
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
        transfer = storage.transfer if isinstance(storage, PagedKVCache) else None
        logits = None
        if isinstance(storage, PagedKVCache) and storage.pool.graphs is not None and length == 1:
            logits = storage.pool.graphs.run(input_ids, positions, past, eligible=(
                lora is None and self._profiler is None and transfer is None
                and torch.is_inference_mode_enabled() and not torch.is_autocast_enabled()
            ))
        if logits is None:
            logits, present = self._run_layers(
                input_ids, positions, past, offset, padding_mask, project, trace, transfer,
                collect=use_cache and storage is None, logits_to_keep=logits_to_keep,
            )
        if storage is not None:
            if trace:
                trace.mark("cache_commit")
            storage.commit(end)
        if trace:
            trace.finish()
        if storage is not None:
            return DecoderOutput(logits, storage)
        return DecoderOutput(logits, tuple(present) if use_cache else None)

    def _run_layers(self, input_ids, positions, past, offset=0, padding_mask=None, project=call,
                    trace=None, transfer=None, *, collect=False, logits_to_keep=1):
        """Tensor work shared by eager forwards and fixed-address decode capture."""
        tables = rotary_tables(positions, self.inv_freq)
        x = self.embed_tokens(input_ids)
        tables = tuple(t.to(x.dtype) for t in tables)
        present = []
        for index, layer in enumerate(self.layers):
            if transfer:
                if trace:
                    trace.layer = index
                    trace.mark("transfer_wait")
                transfer.wait(index)
            if trace:
                trace.layer = index
                trace.mark("input_norm")
            x, kv = layer(x, tables, None if past is None else past[index], offset, padding_mask, project, trace)
            if collect:
                if past is None and layer.self_attn.qkv_proj is not None:
                    # A V view would pin the entire QKV activation in the tuple cache.
                    kv = (kv[0], kv[1].clone(memory_format=torch.contiguous_format))
                present.append(kv)
        if trace:
            trace.layer = None
            trace.mark("output_head")
        hidden = self.norm(x[:, -logits_to_keep:])
        weight = self.embed_tokens.weight if self.lm_head is None else self.lm_head.weight
        logits = nn.functional.linear(hidden, weight).float()
        return logits, present


# Preserve the original import for callers constructing small Llama models.
LlamaDecoder = TransformerDecoder
