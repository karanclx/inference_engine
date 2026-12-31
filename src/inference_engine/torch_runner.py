"""One local causal LM. The caller owns scheduling, this module owns decoding."""

from collections.abc import Iterator
from dataclasses import dataclass
from inspect import signature

import torch
from tokenizers.decoders import DecodeStream
from transformers import AutoTokenizer

from inference_engine.devices import resolve_device
from inference_engine.kv_cache import StaticKVCache
from inference_engine.precision import PRECISIONS


@dataclass(frozen=True, slots=True)
class TokenStep:
    token_id: int
    text: str
    prompt_tokens: int
    completion_tokens: int
    finish_reason: str | None


def select_token(logits: torch.Tensor, temperature: float | None) -> int:
    """Sample from one vocabulary row. Omitted temperature means greedy."""
    if not temperature:
        return int(logits.argmax().item())
    scores = logits.float()
    # Subtract before scaling to avoid overflow for small temperatures.
    probs = torch.softmax((scores - scores.max()) / temperature, dim=-1)
    return int(torch.multinomial(probs, num_samples=1).item())


def _check_kv(mode, preallocate):
    if mode not in ("auto", "int8") or (mode == "int8" and not preallocate):
        raise ValueError("use auto or enable preallocation for int8 KV cache")


class TorchRunner:
    def __init__(
        self, name, model, tokenizer, *, device="cpu", use_cache=True, preallocate=False,
        kv_cache_dtype="auto",
    ):
        _check_kv(kv_cache_dtype, preallocate)
        self.kv_cache_dtype = kv_cache_dtype
        if preallocate:
            from inference_engine.llama import TransformerDecoder

            if not use_cache or not isinstance(model, TransformerDecoder):
                raise ValueError("preallocation requires a cached scratch decoder")
        self.preallocate = preallocate
        if model.config.is_encoder_decoder or not tokenizer.is_fast:
            raise ValueError("expected a decoder-only model and fast tokenizer")
        self.name = name
        self.adapters = {}
        self.device = resolve_device(device)
        self.model = model.to(self.device).eval()
        self.tokenizer = tokenizer
        self.use_cache = use_cache
        self.context = model.config.max_position_embeddings
        eos = getattr(model, "generation_config", model.config).eos_token_id
        if eos is None:
            eos = model.config.eos_token_id
        if eos is None:
            eos = tokenizer.eos_token_id
        self.eos = set(eos if isinstance(eos, (list, tuple)) else [eos])
        # Avoid allocating [1, prompt_length, vocabulary] on supporting models.
        self._last_only = "logits_to_keep" in signature(model.forward).parameters

    @classmethod
    def load(
        cls, name: str, *, device="cpu", use_cache=True, local_files_only=False, scratch=False,
        preallocate=False, precision="fp32", awq_scales=None, kv_cache_dtype="auto",
        fuse_projections=False, sliding_window=None, lora_adapters=None, metal_mlp=False,
        autotune_mlp=None,
    ):
        """Load once at startup. Never execute custom repository code."""
        _check_kv(kv_cache_dtype, preallocate)
        if sliding_window is not None and (
                not scratch or type(sliding_window) is not int or not 1 <= sliding_window <= 2**31 - 1):
            raise ValueError("sliding_window requires a positive size and the scratch decoder")
        if metal_mlp and autotune_mlp is not None:
            raise ValueError("choose Metal MLP or autotuning, not both")
        device = resolve_device(device)
        if metal_mlp or autotune_mlp is not None:
            if not scratch or device.type != "mps" or precision not in ("fp16", "int4"):
                raise ValueError("Metal MLP requires the FP16 or INT4 scratch decoder on MPS")
            fuse_projections = True
        if fuse_projections and not scratch:
            raise ValueError("projection fusion requires the scratch decoder")
        if preallocate and (not scratch or not use_cache):
            raise ValueError("preallocation requires a cached scratch decoder")
        if precision not in PRECISIONS or (precision != "fp32" and not scratch):
            raise ValueError("use fp32, or select the scratch backend for fp16, int8 or int4")
        if awq_scales is not None and precision != "int4":
            raise ValueError("AWQ scales require int4 precision")
        if lora_adapters and (not scratch or awq_scales is not None):
            raise ValueError("LoRA requires a native decoder without AWQ folding")
        options = dict(local_files_only=local_files_only, trust_remote_code=False)
        tokenizer = AutoTokenizer.from_pretrained(name, use_fast=True, **options)
        if scratch:
            from inference_engine.llama_weights import load_decoder

            model = load_decoder(name, local_files_only=local_files_only, precision=precision,
                                 awq_scales=awq_scales)
            if sliding_window is not None:
                model.set_sliding_window(sliding_window)
            if fuse_projections:
                from inference_engine.projections import fuse_projections as pack

                pack(model, metal_experts=device.type == "mps")
                if metal_mlp:
                    from inference_engine.llama_layers import SwiGLU

                    for layer in model.layers:
                        if isinstance(layer.mlp, SwiGLU):
                            layer.mlp.use_metal_mlp = True
            if model.config.model_type in ("qwen2", "qwen3", "mistral", "mixtral", "qwen3_moe"):
                # Instruct checkpoints may stop on both end-of-turn and end-of-text.
                from transformers import GenerationConfig

                try:
                    model.generation_config = GenerationConfig.from_pretrained(
                        name, local_files_only=local_files_only
                    )
                except OSError:
                    # Locally exported weights need not have generation_config.json.
                    pass
        else:
            from transformers import AutoModelForCausalLM

            model = AutoModelForCausalLM.from_pretrained(
                name, use_safetensors=True, dtype=torch.float32, **options
            )
        runner = cls(
            name, model, tokenizer, device=device, use_cache=use_cache, preallocate=preallocate,
            kv_cache_dtype=kv_cache_dtype,
        )

        if autotune_mlp is not None:
            from inference_engine.mlp_tuning import configure

            runner.mlp_tuning = configure(model, precision, autotune_mlp)

        if lora_adapters:
            from inference_engine.lora import load_adapter

            if getattr(model, "prequantized", False):
                raise ValueError("prequantized INT4 checkpoints lack LoRA scaling metadata")
            for alias, path in lora_adapters.items():
                if not isinstance(alias, str) or not alias.strip():
                    raise ValueError("expected a nonempty adapter name")
                runner.adapters[alias] = load_adapter(model, path, base_name=name)
        return runner

    @torch.inference_mode()
    def forward(self, ids: list[int], cache=None, *, lora=None):
        """Prefill with the full prompt, then evaluate only uncached IDs."""
        inputs = torch.tensor([ids], dtype=torch.long, device=self.device)
        result = self.model(
            input_ids=inputs, use_cache=self.use_cache, past_key_values=cache,
            **({"lora": lora} if lora is not None else {}),
            **({"logits_to_keep": 1} if self._last_only else {}),
        )
        return result.logits[0, -1], result.past_key_values

    def tokens(
        self, prompt: str, max_tokens: int, temperature: float | None = None, *, adapter=None
    ) -> Iterator[TokenStep]:
        """All mutable state, including the KV cache, belongs to this request."""
        options = {}
        if adapter is not None:
            from inference_engine.lora import LoRABatch

            options["lora"] = LoRABatch(self.adapters, [adapter])
        ids = self.tokenizer.encode(prompt, add_special_tokens=True)
        prompt_len = len(ids)
        if not prompt_len or max_tokens < 1 or prompt_len + max_tokens > self.context:
            raise ValueError("invalid token budget for this model's context window")
        decoder = DecodeStream(skip_special_tokens=True)
        # The final sampled ID is returned without another forward pass.
        storage = StaticKVCache(
            self.model, prompt_len + max_tokens - 1, kv_cache_dtype=self.kv_cache_dtype
        ) if self.preallocate else None
        cache = storage
        try:
            for count in range(1, max_tokens + 1):
                logits, cache = self.forward(ids if count == 1 or cache is None else ids[-1:], cache, **options)
                token = select_token(logits, temperature)
                del logits
                ids.append(token)
                if token in self.eos:
                    yield TokenStep(token, "", prompt_len, count, "stop")
                    return
                text = decoder.step(self.tokenizer.backend_tokenizer, token) or ""
                reason = "length" if count == max_tokens else None
                yield TokenStep(token, text, prompt_len, count, reason)
        finally:
            if storage is not None:
                storage.close()
