"""Shared, vendor-neutral inference data types."""

from __future__ import annotations

from dataclasses import dataclass, field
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
        if not self.model.strip():
            raise ValueError("model must not be empty")
        if not self.prompt.strip():
            raise ValueError("prompt must not be empty")
        if self.max_tokens is not None and self.max_tokens <= 0:
            raise ValueError("max_tokens must be greater than zero")
        if self.temperature is not None and not 0 <= self.temperature <= 2:
            raise ValueError("temperature must be between 0 and 2")
        if not self.request_id.strip():
            raise ValueError("request_id must not be empty")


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


@dataclass(frozen=True, slots=True)
class ModelSpec:
    """Logical model name mapped to a provider and provider-specific model ID."""

    name: str
    provider: str
    upstream_model: str
    max_tokens: int = 4096

    def __post_init__(self) -> None:
        if not self.name.strip() or not self.provider.strip() or not self.upstream_model.strip():
            raise ValueError("name, provider, and upstream_model must not be empty")
        if self.max_tokens <= 0:
            raise ValueError("max_tokens must be greater than zero")

