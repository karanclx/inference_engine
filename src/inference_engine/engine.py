"""Core request orchestration, independent of HTTP and provider SDKs."""

from __future__ import annotations

import asyncio
from dataclasses import replace
from math import isfinite
from time import perf_counter
from typing import Mapping

from inference_engine.errors import EngineBusyError, InferenceTimeoutError, ProviderError
from inference_engine.models import InferenceRequest, InferenceResponse
from inference_engine.provider import Provider, ProviderResult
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

    async def infer(self, request: InferenceRequest) -> InferenceResponse:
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

        # On a single event loop no other task can run between check and increment.
        if self._pending >= self._admission_limit:
            raise EngineBusyError("inference capacity exhausted")
        started = perf_counter()
        self._pending += 1
        try:
            async with asyncio.timeout(self._timeout_seconds):
                async with self._capacity:
                    admitted = perf_counter()
                    result = await provider.generate(request, model)
                    if not isinstance(result, ProviderResult):
                        raise TypeError("expected ProviderResult")
        except (TimeoutError, InferenceTimeoutError) as exc:
            raise InferenceTimeoutError("inference request timed out") from exc
        except Exception as exc:
            # Even adapter-defined ProviderError messages may contain secrets.
            raise ProviderError("provider request failed") from exc
        finally:
            self._pending -= 1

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
