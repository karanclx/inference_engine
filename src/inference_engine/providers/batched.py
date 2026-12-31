"""FIFO dynamic batching for one preallocated scratch decoder per event loop."""

import asyncio
import math
from collections import Counter, deque
from collections.abc import AsyncGenerator
from dataclasses import dataclass
from time import perf_counter

from inference_engine.batch_decoder import BatchDecoder, BatchInput
from inference_engine.choices import ChoiceCursor
from inference_engine.errors import PromptLimitError
from inference_engine.lora_runtime import ResidentAdapter
from inference_engine.models import InferenceRequest, ModelSpec
from inference_engine.provider import ProviderResult
from inference_engine.providers.pytorch import PyTorchProvider
from inference_engine.sampling import RowSampler
from inference_engine.slo import request_started
from inference_engine.text_generation import StopBuffer, TextRequest
from inference_engine.torch_runner import TorchRunner


@dataclass(eq=False)
class _Job:
    row: BatchInput
    deadline: float
    output: asyncio.Queue[str | ProviderResult | Exception]
    active: bool = True
    stop: StopBuffer | None = None
    bypasses: int = 0
    started: float = 0
    last_token: float | None = None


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
        self.admission = None
        self._schema_compiler = None
        self._schema_lock = asyncio.Lock()

    async def _schema_cursor(self, schema):
        def build():
            from inference_engine.json_schema import SchemaCompiler

            return SchemaCompiler(self.runner)

        async with self._schema_lock:
            if self._schema_compiler is None:
                self._schema_compiler = await asyncio.to_thread(build)
        return await asyncio.to_thread(self._schema_compiler.cursor, schema)

    def _fits_kv(self, tokens):
        return tokens <= self.max_batch_tokens

    async def stream(
        self, request: InferenceRequest, model: ModelSpec
    ) -> AsyncGenerator[str | ProviderResult, None]:
        if model.upstream_model != self.runner.name:
            raise ValueError("requested model differs from the loaded checkpoint")
        factors = model.factors if isinstance(model, ResidentAdapter) else None
        if model.adapter is not None and factors is None and model.adapter not in self.runner.adapters:
            raise ValueError("unknown LoRA adapter")
        started = request_started.get() or perf_counter()
        ids = await asyncio.to_thread(
            self.runner.tokenizer.encode, request.prompt,
            add_special_tokens=not isinstance(request, TextRequest) or request.add_special_tokens,
        )
        limit = request.max_tokens or model.max_tokens
        choice = None
        if isinstance(request, TextRequest) and request.choices is not None:
            choice = await asyncio.to_thread(ChoiceCursor, self.runner, request.choices, limit)
            limit = choice.longest
        if not ids or len(ids) + limit > self.runner.context:
            raise PromptLimitError("invalid token budget for this model's context window")
        if not self._fits_kv(len(ids) + limit - 1):
            raise PromptLimitError("request exceeds the batch KV budget")

        schema = None
        if isinstance(request, TextRequest) and request.json_schema is not None:
            schema = await self._schema_cursor(request.json_schema)
        elif isinstance(request, TextRequest) and request.tool_plan is not None:
            schema = await self._schema_cursor(request.tool_plan)
        constraint = schema or choice
        sampler = None
        if (isinstance(request, TextRequest) and request.temperature
                and (request.seed is not None or request.top_k or request.top_p < 1 or constraint is not None)):
            sampler = RowSampler(request.temperature, request.top_k, request.top_p, request.seed)

        # Each step produces at most one message per row. A slow reader can
        # buffer up to its requested limit without blocking unrelated streams.
        job = _Job(
            BatchInput(ids, limit, request.temperature, sampler, constraint, model.adapter, factors),
            asyncio.get_running_loop().time() + self._wait,
            asyncio.Queue(maxsize=limit), started=started,
            stop=StopBuffer(request.stop) if isinstance(request, TextRequest) and request.stop else None,
        )
        fragments = []
        if self.admission:
            self.admission.consider(job, self._pending, self.slo)
        self._pending.append(job)
        self._changed.set()
        if self._worker is None or self._worker.done():
            self._worker = asyncio.create_task(self._drain())
        try:
            while True:
                item = await job.output.get()
                if isinstance(item, Exception):
                    raise RuntimeError("batch execution failed") from item
                if schema is not None:
                    if isinstance(item, str):
                        fragments.append(item)
                    elif item.finish_reason == "stop":
                        fragments.append(item.output)
                        await asyncio.to_thread(schema.validate, "".join(fragments))
                yield item
                if isinstance(item, ProviderResult):
                    return
        finally:
            if self.admission:
                self.admission.release(job)
            job.active = False
            if job in self._pending:
                self._pending.remove(job)
                self._changed.set()

    @property
    def row_limit(self):
        return self.max_batch_size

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
            if size == len(self._pending) and size < self.row_limit and loop.time() < deadline:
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
                self._publish(jobs, steps)
        finally:
            batch.close()

    @staticmethod
    def _publish(jobs, steps):
        for job, step in zip(jobs, steps, strict=True):
            if not job.active or step is None:
                continue
            if isinstance(step, Exception):
                job.active = False
                job.output.put_nowait(step)
                continue
            text, reason = step.text, step.finish_reason
            if job.stop:
                text, reason = job.stop.push(text, reason)
            if reason:
                job.active = False
                job.output.put_nowait(ProviderResult(
                    text, reason,
                    {"prompt_tokens": step.prompt_tokens,
                     "completion_tokens": step.completion_tokens},
                ))
            elif text:
                job.output.put_nowait(text)
