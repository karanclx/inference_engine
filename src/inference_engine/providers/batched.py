"""FIFO dynamic batching for one preallocated scratch decoder per event loop."""

import asyncio
import math
from collections import Counter, deque
from collections.abc import AsyncGenerator
from dataclasses import dataclass

from inference_engine.batch_decoder import BatchDecoder, BatchInput
from inference_engine.models import InferenceRequest, ModelSpec
from inference_engine.provider import ProviderResult
from inference_engine.providers.pytorch import PyTorchProvider
from inference_engine.torch_runner import TorchRunner


@dataclass(eq=False)
class _Job:
    row: BatchInput
    deadline: float
    output: asyncio.Queue[str | ProviderResult | Exception]
    active: bool = True


class DynamicBatchProvider(PyTorchProvider):
    """Collect compatible requests until size, padded token budget or time wins.

    The engine bounds outstanding submissions. A single worker drains each
    batch before forming another. Finished rows stay masked from delivery.
    """

    def __init__(
        self, runner: TorchRunner, *, max_batch_size=4, wait_ms=2.0, max_batch_tokens=None
    ):
        super().__init__(runner)
        if not runner.preallocate:
            raise ValueError("dynamic batching requires a preallocated scratch runner")
        if type(max_batch_size) is not int or max_batch_size < 1:
            raise ValueError("max_batch_size must be a positive integer")
        if type(wait_ms) not in (int, float) or not math.isfinite(wait_ms) or wait_ms < 0:
            raise ValueError("wait_ms must be nonnegative and finite")
        if max_batch_tokens is None:
            max_batch_tokens = runner.context
        if type(max_batch_tokens) is not int or max_batch_tokens < 1:
            raise ValueError("max_batch_tokens must be a positive integer")
        self.max_batch_size = max_batch_size
        self.max_batch_tokens = max_batch_tokens
        self._wait = wait_ms / 1000
        self._pending: deque[_Job] = deque()
        self._changed = asyncio.Event()
        self._worker = None
        self.batch_sizes = Counter()

    async def stream(
        self, request: InferenceRequest, model: ModelSpec
    ) -> AsyncGenerator[str | ProviderResult, None]:
        if model.upstream_model != self.runner.name:
            raise ValueError("requested model differs from the loaded checkpoint")
        ids = await asyncio.to_thread(
            self.runner.tokenizer.encode, request.prompt, add_special_tokens=True
        )
        limit = request.max_tokens or model.max_tokens
        if not ids or len(ids) + limit > self.runner.context:
            raise ValueError("invalid token budget for this model's context window")
        if len(ids) + limit - 1 > self.max_batch_tokens:
            raise ValueError("request exceeds the batch KV budget")

        # Each step produces at most one message per row. A slow reader can
        # buffer up to its requested limit without blocking unrelated streams.
        job = _Job(
            BatchInput(ids, limit, request.temperature),
            asyncio.get_running_loop().time() + self._wait,
            asyncio.Queue(maxsize=limit),
        )
        self._pending.append(job)
        self._changed.set()
        if self._worker is None or self._worker.done():
            self._worker = asyncio.create_task(self._drain())
        try:
            while True:
                item = await job.output.get()
                if isinstance(item, Exception):
                    raise RuntimeError("batch execution failed") from item
                yield item
                if isinstance(item, ProviderResult):
                    return
        finally:
            job.active = False
            if job in self._pending:
                self._pending.remove(job)
                self._changed.set()

    def _size(self):
        width = limit = size = 0
        for job in self._pending:
            width = max(width, len(job.row.ids))
            limit = max(limit, job.row.limit)
            capacity = width + limit - 1
            if capacity > self.runner.context or (size + 1) * capacity > self.max_batch_tokens:
                break
            size += 1
            if size == self.max_batch_size:
                break
        return size

    async def _drain(self):
        loop = asyncio.get_running_loop()
        while self._pending:
            size = self._size()
            deadline = self._pending[0].deadline
            if size == len(self._pending) and size < self.max_batch_size and loop.time() < deadline:
                self._changed.clear()
                try:
                    async with asyncio.timeout_at(deadline):
                        await self._changed.wait()
                except TimeoutError:
                    pass
                continue
            jobs = [self._pending.popleft() for _ in range(size)]
            self.batch_sizes[size] += 1
            try:
                await self._run(jobs)
            except Exception as exc:
                for job in jobs:
                    if job.active:
                        job.output.put_nowait(exc)
                        job.active = False

    async def _run(self, jobs):
        batch = BatchDecoder(self.runner, [job.row for job in jobs])
        try:
            while any(job.active for job in jobs):
                steps = await asyncio.to_thread(batch.step, [job.active for job in jobs])
                for job, step in zip(jobs, steps, strict=True):
                    if not job.active or step is None:
                        continue
                    if step.finish_reason:
                        job.active = False
                        job.output.put_nowait(ProviderResult(
                            step.text, step.finish_reason,
                            {"prompt_tokens": step.prompt_tokens,
                             "completion_tokens": step.completion_tokens},
                        ))
                    elif step.text:
                        job.output.put_nowait(step.text)
        finally:
            batch.close()
