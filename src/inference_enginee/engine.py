"""Core request orchestration, independent of HTTP and provider SDKs."""

from __future__ import annotations

import asyncio
from time import perf_counter
from typing import Mapping

from inference_enginee.errors import InferenceTimeoutError, ProviderError
from inference_enginee.models import InferenceRequest, InferenceResponse
from inference_enginee.provider import Provider
from inference_enginee.registry import ModelRegistry


class InferenceEngine:
    """Resolve a model, enforce engine limits, call its provider, normalize output."""

    def __init__(
        self,
        registry: ModelRegistry,
        providers: Mapping[str, Provider],
        *,
        timeout_seconds: float = 60.0,
        max_concurrency: int = 100,
    ) -> None:
        if timeout_seconds <= 0:
            raise ValueError("timeout_seconds must be greater than zero")
        if max_concurrency <= 0:
            raise ValueError("max_concurrency must be greater than zero")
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

        started = perf_counter()
        try:
            async with self._capacity:
                async with asyncio.timeout(self._timeout_seconds):
                    result = await provider.generate(request, model)
        except TimeoutError as exc:
            raise InferenceTimeoutError("provider request timed out") from exc
        except ProviderError:
            raise
        except Exception as exc:
            # Keep provider internals out of the public exception message.
            raise ProviderError("provider request failed") from exc

        return InferenceResponse(
            request_id=request.request_id,
            model=model.name,
            output=result.output,
            provider=model.provider,
            latency_ms=(perf_counter() - started) * 1000,
            finish_reason=result.finish_reason,
            usage=result.usage,
        )
