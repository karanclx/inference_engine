"""Provider adapter contract and normalized provider result."""

from __future__ import annotations

from collections.abc import AsyncGenerator
from dataclasses import dataclass, field
from types import MappingProxyType
from typing import Mapping, Protocol, runtime_checkable

from inference_engine.models import InferenceRequest, ModelSpec


@dataclass(frozen=True, slots=True)
class ProviderResult:
    output: str
    finish_reason: str = "stop"
    usage: Mapping[str, int] = field(default_factory=dict)
    decode_duration_ns: int | None = None

    def __post_init__(self) -> None:
        if self.decode_duration_ns is not None and (
            type(self.decode_duration_ns) is not int or self.decode_duration_ns < 0
        ):
            raise ValueError("invalid decode duration")
        if not isinstance(self.output, str):
            raise ValueError("output must be text")
        if not isinstance(self.finish_reason, str) or not self.finish_reason.strip():
            raise ValueError("finish_reason must be nonempty text")
        if not isinstance(self.usage, Mapping) or any(
            not isinstance(k, str) or type(v) is not int or v < 0
            for k, v in self.usage.items()
        ):
            raise ValueError("usage must map strings to nonnegative counts")
        object.__setattr__(self, "usage", MappingProxyType(dict(self.usage)))


class Provider(Protocol):
    """Implement this interface to connect a model vendor or local runtime."""

    async def generate(self, request: InferenceRequest, model: ModelSpec) -> ProviderResult:
        """Generate one complete response within the engine's output budget.

        Use model.upstream_model for routing. The engine resolves an omitted
        request.max_tokens before calling this method. Propagate cancellation
        so the engine can release its concurrency permit promptly.
        """


@runtime_checkable
class StreamingProvider(Provider, Protocol):
    """Optional capability. Yield text deltas, then one final ProviderResult.

    The final output contains only any remaining text. The engine closes the
    generator on completion, cancellation, timeout, or early consumer exit.
    """

    def stream(
        self, request: InferenceRequest, model: ModelSpec
    ) -> AsyncGenerator[str | ProviderResult, None]:
        ...
