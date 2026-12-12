"""Provider adapter contract and normalized provider result."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Mapping, Protocol

from inference_enginee.models import InferenceRequest, ModelSpec


@dataclass(frozen=True, slots=True)
class ProviderResult:
    output: str
    finish_reason: str = "stop"
    usage: Mapping[str, int] = field(default_factory=dict)


class Provider(Protocol):
    """Implement this interface to connect a model vendor or local runtime."""

    async def generate(self, request: InferenceRequest, model: ModelSpec) -> ProviderResult:
        """Generate output using the supplied logical request and model mapping."""

