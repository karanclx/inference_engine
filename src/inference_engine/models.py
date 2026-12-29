"""Shared, vendor-neutral inference data types."""

from __future__ import annotations

from dataclasses import dataclass, field
from types import MappingProxyType
from typing import Mapping
from uuid import uuid4


@dataclass(frozen=True, slots=True)
class InferenceRequest:
    """One user request to generate a completion from a named model."""

    model: str
    prompt: str
    max_tokens: int | None = None
    temperature: float | None = None
    request_id: str = field(default_factory=lambda: str(uuid4()))
    metadata: Mapping[str, str] = field(default_factory=dict)

    def __post_init__(self) -> None:
        for key in ("model", "prompt", "request_id"):
            _require_text(key, getattr(self, key))
        if self.max_tokens is not None:
            _check_limit(self.max_tokens)
        if self.temperature is not None and (
            type(self.temperature) not in (float, int) or not 0 <= self.temperature <= 2
        ):
            raise ValueError("temperature must be between 0 and 2")
        if not isinstance(self.metadata, Mapping) or any(
            not isinstance(k, str) or not isinstance(v, str)
            for k, v in self.metadata.items()
        ):
            raise ValueError("metadata must map strings to strings")
        object.__setattr__(self, "metadata", MappingProxyType(dict(self.metadata)))


@dataclass(frozen=True, slots=True)
class InferenceResponse:
    """Normalized result returned by the engine, regardless of provider."""

    request_id: str
    model: str
    output: str
    provider: str
    latency_ms: float
    finish_reason: str = "stop"
    usage: Mapping[str, int] = field(default_factory=dict)
    queue_ms: float = 0.0


@dataclass(frozen=True, slots=True)
class ModelSpec:
    """Logical model name mapped to a provider and provider-specific model ID."""

    name: str
    provider: str
    upstream_model: str
    max_tokens: int = 4096
    adapter: str | None = None

    def __post_init__(self) -> None:
        for key in ("name", "provider", "upstream_model"):
            _require_text(key, getattr(self, key))
        if self.adapter is not None:
            _require_text("adapter", self.adapter)
        _check_limit(self.max_tokens)


def _require_text(key: str, value: str) -> None:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{key} must be a nonempty string")


def _check_limit(value: int) -> None:
    if type(value) is not int or value <= 0:
        raise ValueError("max_tokens must be a positive integer")


@dataclass(frozen=True, slots=True)
class StreamEvent:
    """Append delta once. A finish reason marks the single terminal event."""

    request_id: str
    model: str
    provider: str
    delta: str
    elapsed_ms: float
    queue_ms: float
    first_text_ms: float | None
    chunk_gap_ms: float | None = None
    finish_reason: str | None = None
    usage: Mapping[str, int] = field(default_factory=dict)
    decode_tokens_per_second: float | None = None

    @property
    def done(self) -> bool:
        return self.finish_reason is not None

    @property
    def tpot_ms(self) -> float | None:
        """End-to-end estimate using the backend's final completion count."""
        count = self.usage.get("completion_tokens", 0)
        if not self.done or self.first_text_ms is None or count < 2:
            return None
        return (self.elapsed_ms - self.first_text_ms) / (count - 1)
