"""A deterministic local provider for development and wiring checks."""

from inference_engine.models import InferenceRequest, ModelSpec
from inference_engine.provider import ProviderResult


class EchoProvider:
    async def generate(self, request: InferenceRequest, model: ModelSpec) -> ProviderResult:
        del model
        return ProviderResult(output=f"Echo: {request.prompt}")
