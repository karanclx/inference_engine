"""Non-streaming Ollama generation with a caller-owned connection pool."""

import httpx

from inference_engine.models import InferenceRequest, ModelSpec
from inference_engine.provider import ProviderResult


class OllamaProvider:
    def __init__(self, client: httpx.AsyncClient) -> None:
        self._client = client

    async def generate(self, request: InferenceRequest, model: ModelSpec) -> ProviderResult:
        options: dict[str, int | float] = {"num_predict": request.max_tokens or model.max_tokens}
        if request.temperature is not None:
            options["temperature"] = request.temperature

        try:
            response = await self._client.post(
                "/api/generate",
                json={
                    "model": model.upstream_model,
                    "prompt": request.prompt,
                    "stream": False,
                    "options": options,
                },
            )
        except httpx.TimeoutException as exc:
            raise TimeoutError("Ollama transport timed out") from exc

        response.raise_for_status()
        data = response.json()
        if not isinstance(data, dict) or data.get("done") is not True or "error" in data:
            raise ValueError("incomplete Ollama response")
        usage = {
            key: data[field]
            for key, field in (
                ("prompt_tokens", "prompt_eval_count"),
                ("completion_tokens", "eval_count"),
            )
            if field in data
        }
        return ProviderResult(
            output=data["response"],
            finish_reason=data.get("done_reason", "stop"),
            usage=usage,
        )
