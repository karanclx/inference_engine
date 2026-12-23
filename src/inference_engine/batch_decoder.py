"""Fixed-membership decode steps for dynamically formed scratch-model batches."""

from dataclasses import dataclass

import torch
from tokenizers.decoders import DecodeStream

from inference_engine.kv_cache import StaticKVCache
from inference_engine.torch_runner import TokenStep, TorchRunner, select_token


@dataclass(frozen=True)
class BatchInput:
    ids: list[int]
    limit: int
    temperature: float | None


class BatchDecoder:
    """Run one shared forward per step, keeping sampling and text state per row."""

    def __init__(self, runner: TorchRunner, rows: list[BatchInput]):
        self.runner = runner
        self.rows = rows
        self.decoders = [DecodeStream(skip_special_tokens=True) for _ in rows]
        self.count = 0
        self.cache = None
        self.padding = None
        self.inputs = None

    def _prefill(self):
        width = max(len(row.ids) for row in self.rows)
        pads = [width - len(row.ids) for row in self.rows]
        if any(pads):
            self.padding = torch.tensor(pads, device=self.runner.device)
        self.inputs = torch.tensor(
            [[0] * n + row.ids for n, row in zip(pads, self.rows, strict=True)],
            device=self.runner.device, dtype=torch.long,
        )
        capacity = width + max(row.limit for row in self.rows) - 1
        self.cache = StaticKVCache(self.runner.model, capacity, len(self.rows))

    @torch.inference_mode()
    def step(self, active: list[bool]) -> list[TokenStep | None]:
        if self.cache is None:
            self._prefill()
        logits = self.runner.model(
            self.inputs, use_cache=True, past_key_values=self.cache,
            logits_to_keep=1, left_padding=self.padding,
        ).logits[:, -1]
        self.count += 1
        # Greedy rows share one device-to-host synchronization.
        tokens = logits.argmax(dim=-1).tolist()
        results = []
        for i, row in enumerate(self.rows):
            if not active[i]:
                results.append(None)
                continue
            if row.temperature:
                tokens[i] = select_token(logits[i], row.temperature)
            token = tokens[i]
            if token in self.runner.eos:
                text, reason = "", "stop"
            else:
                text = self.decoders[i].step(self.runner.tokenizer.backend_tokenizer, token) or ""
                reason = "length" if self.count == row.limit else None
            results.append(TokenStep(token, text, len(row.ids), self.count, reason))
        self.inputs = torch.tensor(tokens, device=self.runner.device).unsqueeze(1)
        return results

    def close(self):
        if self.cache is not None:
            self.cache.close()
