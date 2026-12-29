"""Scratch-model batch steps with independent generation state for each row."""

from dataclasses import dataclass, field
from typing import Protocol

import torch
from tokenizers.decoders import DecodeStream

from inference_engine.disk_kv import DiskSnapshot
from inference_engine.kv_cache import StaticKVCache
from inference_engine.lora import LoRABatch
from inference_engine.paged_cache import PagedKVCache
from inference_engine.sampling import RowSampler
from inference_engine.torch_runner import TokenStep, TorchRunner, select_token


class Constraint(Protocol):
    def advance(self, logits: torch.Tensor, sampler: RowSampler | None) -> tuple[int, bool]: ...


@dataclass(frozen=True)
class BatchInput:
    ids: list[int]
    limit: int
    temperature: float | None
    sampler: RowSampler | None = None
    constraint: Constraint | None = None
    adapter: str | None = None
    factors: dict | None = field(default=None, repr=False, compare=False)


class BatchDecoder:
    """Run one shared forward per step, keeping sampling and text state per row."""

    def __init__(self, runner: TorchRunner, rows: list[BatchInput], pool=None, *, remember=False):
        self.pool = pool
        self.runner = runner
        self.rows = rows
        self.adapters = tuple(row.adapter for row in rows)
        # Rows retain their generation through compaction and preemption.
        factors = {row.adapter: row.factors if row.factors is not None else runner.adapters[row.adapter]
                   for row in rows if row.adapter is not None}
        self.lora = LoRABatch(factors, self.adapters) if factors else None
        self.decoders = [DecodeStream(skip_special_tokens=True) for _ in rows]
        self.counts = [0] * len(rows)
        self.history = [[] for _ in rows] if remember else None
        self.replay_ids = None
        self.host_slots = None
        self.lookahead = None
        self.cache = None
        self.padding = None
        self.inputs = None

    def _look_ahead(self):
        if self.lookahead is not None:
            row, self.lookahead = self.lookahead, None
            self.pool.prefetch(row.ids, row.adapter)

    def _prefill(self):
        prompts = [row.ids for row in self.rows]
        if self.pool is not None:
            self.cache = PagedKVCache(self.pool, list(map(len, prompts)), adapters=self.adapters)
            if self.pool.prefix is not None:
                prompts = self.cache.match(prompts)
                self._look_ahead()
        width = max(map(len, prompts))
        pads = [width - len(ids) for ids in prompts]
        if self.pool is None and any(pads):
            self.padding = torch.tensor(pads, device=self.runner.device)
        self.inputs = torch.tensor(
            [[0] * n + ids for n, ids in zip(pads, prompts, strict=True)],
            device=self.runner.device, dtype=torch.long,
        )
        if self.pool is not None:
            return
        capacity = width + max(row.limit for row in self.rows) - 1
        self.cache = StaticKVCache(
            self.runner.model, capacity, len(self.rows), kv_cache_dtype=self.runner.kv_cache_dtype
        )

    def restore(self, checkpoint):
        """Resume the text decoder and feed the last prediction exactly once."""
        self.history = [checkpoint.tokens]
        self.counts = [len(checkpoint.tokens)]
        self.decoders = [checkpoint.decoder]
        self.replay_ids = self.rows[0].ids + checkpoint.tokens
        self.host_slots = checkpoint.slots

    @torch.inference_mode()
    def prompt_step(self, budget):
        """Advance a single paged prompt. Only its last chunk samples a token."""
        ids = self.replay_ids if self.replay_ids is not None else self.rows[0].ids
        if self.cache is None and self.host_slots is not None:
            # The most recent prediction is pending, exactly as in normal decode.
            length = len(ids) - 1
            self.cache = PagedKVCache(self.pool, [length], adapters=self.adapters)
            self.pool.grow(self.cache.tables, [length])
            restored = True
            if isinstance(self.host_slots, DiskSnapshot):
                host = self.pool.host
                restored = host.disk.resume(host, self.cache.tables[0], self.host_slots)
            elif self.pool.host.transfers:
                self.cache.loads.append((self.cache.tables[0].copy(), self.host_slots, None))
            else:
                self.pool.host.resume(self.cache.tables[0], self.host_slots)
            if restored:
                self.cache.lengths = [length]
            else:
                # Discard even verified pages on a partial read and replay privately.
                self.cache.close()
                self.cache = None
            self.host_slots = None
        if self.cache is None:
            self.cache = PagedKVCache(self.pool, [len(ids)], chunked=True, adapters=self.adapters)
            # Replay contains generated tokens, which must stay private.
            if self.pool.prefix is not None and self.replay_ids is None:
                self.cache.match([ids])
                self._look_ahead()
        start = self.cache.length or self.cache.starts[0]
        end = min(len(ids), start + budget)
        self.inputs = torch.tensor([ids[start:end]], device=self.runner.device)
        if end == len(ids):
            return end - start, self.step([True])
        self.runner.model(
            self.inputs, lora=self.lora, use_cache=True, past_key_values=self.cache, logits_to_keep=1
        )
        return end - start, None

    @torch.inference_mode()
    def step(self, active: list[bool]) -> list[TokenStep | Exception | None]:
        if self.cache is None:
            self._prefill()
        logits = self.runner.model(
            self.inputs, lora=self.lora, use_cache=True, past_key_values=self.cache,
            logits_to_keep=1, left_padding=self.padding,
        ).logits[:, -1]
        # Transfer a fully controlled batch once. Keep the compact argmax
        # transfer for greedy and mixed batches, including inactive rows.
        if all(row.constraint is not None for row in self.rows):
            # Forced edges need no scores. Only branching rows read logits.
            tokens = [0] * len(self.rows)
        elif all(row.sampler is not None for row in self.rows):
            logits = logits.cpu()
            tokens = [0] * len(self.rows)
        else:
            tokens = logits.argmax(dim=-1).tolist()
        results = []
        for i, row in enumerate(self.rows):
            if not active[i]:
                results.append(None)
                continue
            self.counts[i] += 1
            complete = False
            if row.constraint is not None:
                try:
                    tokens[i], complete = row.constraint.advance(logits[i], row.sampler)
                except Exception as exc:
                    # A failed grammar must not abort unrelated rows.
                    results.append(exc)
                    continue
            elif row.sampler is not None:
                tokens[i] = row.sampler.draw(logits[i])
            elif row.temperature:
                tokens[i] = select_token(logits[i], row.temperature)
            token = tokens[i]
            if self.history is not None:
                self.history[i].append(token)
            if token in self.runner.eos:
                text, reason = "", "stop"
            else:
                text = self.decoders[i].step(self.runner.tokenizer.backend_tokenizer, token) or ""
                reason = "length" if self.counts[i] == row.limit else None
                if complete:
                    reason = "stop"
            results.append(TokenStep(token, text, len(row.ids), self.counts[i], reason))
        self.inputs = torch.tensor(tokens, device=self.runner.device).unsqueeze(1)
        return results

    def prefix_length(self, index):
        # The most recent prediction is the next input and has no KV entry yet.
        return len(self.rows[index].ids) + self.counts[index] - 1

    def remaining(self, index):
        return self.rows[index].limit - self.counts[index]

    @classmethod
    @torch.inference_mode()
    def merge(cls, sources):
        """Continue selected rows in order, preserving tokenization and KV history."""
        runner = sources[0][0].runner
        merged = cls(runner, [batch.rows[i] for batch, i in sources])
        merged.decoders = [batch.decoders[i] for batch, i in sources]
        if sources[0][0].history is not None:
            merged.history = [batch.history[i] for batch, i in sources]
        merged.counts = [batch.counts[i] for batch, i in sources]
        merged.inputs = torch.cat([batch.inputs[i:i+1] for batch, i in sources])
        if sources[0][0].pool is not None:
            merged.pool = sources[0][0].pool
            merged.cache = PagedKVCache.move([(batch.cache, i) for batch, i in sources])
            return merged
        rows = [(batch.cache, i, batch.prefix_length(i)) for batch, i in sources]
        remaining = max(batch.remaining(i) for batch, i in sources)
        merged.cache = StaticKVCache.repack(runner.model, rows, remaining)
        pads = [merged.cache.length - length for _, _, length in rows]
        if any(pads):
            merged.padding = torch.tensor(pads, device=runner.device)
        return merged

    def close(self):
        if self.cache is not None:
            self.cache.close()
