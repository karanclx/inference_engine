"""In-memory model registry; later this can be backed by config or a service."""

from __future__ import annotations

from collections.abc import Iterable

from inference_engine.errors import UnknownModelError
from inference_engine.models import ModelSpec


class ModelRegistry:
    def __init__(self, models: Iterable[ModelSpec]) -> None:
        self._models: dict[str, ModelSpec] = {}
        for model in models:
            if model.name in self._models:
                raise ValueError(f"duplicate model name: {model.name}")
            self._models[model.name] = model

    def get(self, name: str) -> ModelSpec:
        try:
            return self._models[name]
        except KeyError as exc:
            raise UnknownModelError(f"unknown model: {name}") from exc

    def names(self) -> tuple[str, ...]:
        return tuple(self._models)
