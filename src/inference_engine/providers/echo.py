"""A deterministic local provider for development and wiring checks."""

from inference_engine.models import InferenceRequest, ModelSpec
from inference_engine.provider import ProviderResult


class EchoProvider:
    async def generate(self, request: InferenceRequest, model: ModelSpec) -> ProviderResult:
        del model
        return ProviderResult(output=f"Echo: {request.prompt}")

    async def stream(self, request: InferenceRequest, model: ModelSpec):
        """Two deterministic chunks for testing consumers without a runtime."""
        yield "Echo: "
        yield request.prompt
        yield ProviderResult(output="")
