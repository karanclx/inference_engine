"""Async serving adapter for a resident TorchRunner."""

import asyncio
from collections.abc import AsyncGenerator, Iterator
from contextlib import aclosing

from inference_engine.models import InferenceRequest, ModelSpec
from inference_engine.provider import ProviderResult
from inference_engine.speculative import SpeculativeRunner
from inference_engine.torch_runner import TokenStep, TorchRunner


class PyTorchProvider:
    """Share one model per provider. Serialize forwards, interleave requests."""

    def __init__(self, runner: TorchRunner | SpeculativeRunner):
        self.runner = runner
        self._device = asyncio.Lock()

    async def _advance(self, steps: Iterator[TokenStep]) -> TokenStep:
        # Cancelling an await cannot stop a running native kernel. Keep the
        # lock until the worker really finishes, even after a caller timeout.
        await self._device.acquire()
        worker = asyncio.create_task(asyncio.to_thread(next, steps, None))

        def finished(task):
            self._device.release()
            if not task.cancelled():
                task.exception()  # Observe errors even if the caller left.

        worker.add_done_callback(finished)
        step = await asyncio.shield(worker)
        if step is None:
            raise RuntimeError("decoder ended without a stop reason")
        return step

    async def stream(
        self, request: InferenceRequest, model: ModelSpec
    ) -> AsyncGenerator[str | ProviderResult, None]:
        if model.upstream_model != self.runner.name:
            raise ValueError("requested model differs from the loaded checkpoint")
        if model.adapter is not None and not isinstance(self.runner, TorchRunner):
            raise ValueError("speculation with LoRA is unsupported")
        steps = self.runner.tokens(
            request.prompt, request.max_tokens or model.max_tokens, request.temperature,
            **({"adapter": model.adapter} if model.adapter is not None else {}),
        )
        while True:
            step = await self._advance(steps)
            if step.finish_reason:
                yield ProviderResult(
                    output=step.text,
                    finish_reason=step.finish_reason,
                    usage={
                        "prompt_tokens": step.prompt_tokens,
                        "completion_tokens": step.completion_tokens,
                    },
                )
                return
            if step.text:
                yield step.text

    async def generate(self, request: InferenceRequest, model: ModelSpec) -> ProviderResult:
        parts = []
        async with aclosing(self.stream(request, model)) as stream:
            async for item in stream:
                if isinstance(item, ProviderResult):
                    parts.append(item.output)
                    return ProviderResult("".join(parts), item.finish_reason, item.usage)
                parts.append(item)
        raise RuntimeError("missing terminal result")
