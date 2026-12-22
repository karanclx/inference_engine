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

    def __post_init__(self) -> None:
        for key in ("name", "provider", "upstream_model"):
            _require_text(key, getattr(self, key))
        _check_limit(self.max_tokens)


def _require_text(key: str, value: str) -> None:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{key} must be a nonempty string")


def _check_limit(value: int) -> None:
    if type(value) is not int or value <= 0:
        raise ValueError("max_tokens must be a positive integer")
