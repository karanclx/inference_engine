"""Core request orchestration, independent of HTTP and provider SDKs."""

from __future__ import annotations

import asyncio
from collections.abc import AsyncIterator
from contextlib import aclosing, asynccontextmanager
from dataclasses import replace
from math import isfinite
from time import perf_counter
from typing import Mapping

from inference_engine.errors import EngineBusyError, InferenceTimeoutError, ProviderError
from inference_engine.models import InferenceRequest, InferenceResponse, ModelSpec, StreamEvent
from inference_engine.provider import Provider, ProviderResult, StreamingProvider
from inference_engine.registry import ModelRegistry


class InferenceEngine:
    """Resolve a model, enforce engine limits, call its provider, normalize output."""

    def __init__(
        self,
        registry: ModelRegistry,
        providers: Mapping[str, Provider],
        *,
        timeout_seconds: float = 60.0,
        max_concurrency: int = 100,
        max_queue_size: int = 100,
    ) -> None:
        if (
            type(timeout_seconds) not in (float, int)
            or timeout_seconds <= 0
            or not isfinite(timeout_seconds)
        ):
            raise ValueError("timeout_seconds must be greater than zero")
        if type(max_concurrency) is not int or max_concurrency <= 0:
            raise ValueError("max_concurrency must be greater than zero")
        if type(max_queue_size) is not int or max_queue_size < 0:
            raise ValueError("max_queue_size must be a nonnegative integer")
        self._admission_limit = max_concurrency + max_queue_size
        self._pending = 0
        self._registry = registry
        self._providers = dict(providers)
        self._timeout_seconds = timeout_seconds
        self._capacity = asyncio.Semaphore(max_concurrency)

    def _resolve(
        self, request: InferenceRequest
    ) -> tuple[InferenceRequest, ModelSpec, Provider]:
        model = self._registry.get(request.model)
        provider = self._providers.get(model.provider)
        if provider is None:
            raise ProviderError(f"provider is not configured: {model.provider}")
        if request.max_tokens is not None and request.max_tokens > model.max_tokens:
            raise ValueError(
                f"max_tokens exceeds the model limit of {model.max_tokens}"
            )

        if request.max_tokens is None:
            request = replace(request, max_tokens=model.max_tokens)

        return request, model, provider

    @asynccontextmanager
    async def _admit(self) -> AsyncIterator[tuple[float, float]]:
        # On a single event loop no other task can run between check and increment.
        if self._pending >= self._admission_limit:
            raise EngineBusyError("inference capacity exhausted")
        started = perf_counter()
        self._pending += 1
        try:
            async with asyncio.timeout(self._timeout_seconds):
                async with self._capacity:
                    yield started, perf_counter()
        except (TimeoutError, InferenceTimeoutError) as exc:
            raise InferenceTimeoutError("inference request timed out") from exc
        except Exception as exc:
            # Even adapter-defined ProviderError messages may contain secrets.
            raise ProviderError("provider request failed") from exc
        finally:
            self._pending -= 1

    async def infer(self, request: InferenceRequest) -> InferenceResponse:
        request, model, provider = self._resolve(request)
        async with self._admit() as (started, admitted):
            result = await provider.generate(request, model)
            if not isinstance(result, ProviderResult):
                raise TypeError("expected ProviderResult")

        return InferenceResponse(
            request_id=request.request_id,
            model=model.name,
            output=result.output,
            provider=model.provider,
            latency_ms=(perf_counter() - started) * 1000,
            finish_reason=result.finish_reason,
            usage=result.usage,
            queue_ms=(admitted - started) * 1000,
        )

    @asynccontextmanager
    async def stream(self, request: InferenceRequest) -> AsyncIterator[AsyncIterator[StreamEvent]]:
        """Use async with so even a break closes the upstream generator promptly."""
        request, model, provider = self._resolve(request)
        if not isinstance(provider, StreamingProvider):
            raise ProviderError("provider does not support streaming")

        # The producer owns the deadline. Never run consumer code inside a
        # timeout scope, which could cancel unrelated work between reads.
        events: asyncio.Queue[StreamEvent | BaseException] = asyncio.Queue(maxsize=1)
        closing = False

        async def produce() -> None:
            try:
                async with self._admit() as (started, admitted):
                    final = await _pump(
                        provider, request, model, started, admitted, events
                    )
            except (Exception, asyncio.CancelledError) as exc:
                if not closing:
                    await events.put(exc)
            else:
                # The runtime is finished. Release capacity before final delivery.
                await events.put(final)

        async def read() -> AsyncIterator[StreamEvent]:
            while True:
                item = await events.get()
                if isinstance(item, BaseException):
                    raise item
                yield item
                if item.done:
                    return

        task = asyncio.create_task(produce())
        try:
            async with aclosing(read()) as iterator:
                yield iterator
        finally:
            closing = True
            task.cancel()
            await asyncio.gather(task, return_exceptions=True)


async def _pump(
    provider: StreamingProvider,
    request: InferenceRequest,
    model: ModelSpec,
    started: float,
    admitted: float,
    events: asyncio.Queue[StreamEvent | BaseException],
) -> StreamEvent:
    first = previous = None
    async with aclosing(provider.stream(request, model)) as source:
        async for item in source:
            final = item if isinstance(item, ProviderResult) else None
            text = final.output if final else item
            if not isinstance(text, str):
                raise TypeError("expected a string delta or ProviderResult")
            if not text and final is None:
                continue

            elapsed = (perf_counter() - started) * 1000
            gap = rate = None
            if text:
                if first is None:
                    first = elapsed
                if previous is not None:
                    gap = elapsed - previous
                previous = elapsed
            if final and final.decode_duration_ns:
                count = final.usage.get("completion_tokens")
                if count is not None:
                    rate = count * 1e9 / final.decode_duration_ns

            event = StreamEvent(
                request_id=request.request_id,
                model=model.name,
                provider=model.provider,
                delta=text,
                elapsed_ms=elapsed,
                queue_ms=(admitted - started) * 1000,
                first_text_ms=first,
                chunk_gap_ms=gap,
                finish_reason=final.finish_reason if final else None,
                usage=final.usage if final else {},
                decode_tokens_per_second=rate,
            )
            if final:
                return event
            await events.put(event)
    raise ValueError("stream ended without a final result")
