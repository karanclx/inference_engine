"""Buffered and newline-delimited Ollama generation over a shared client."""

import json
from collections.abc import AsyncGenerator

import httpx

from inference_engine.models import InferenceRequest, ModelSpec
from inference_engine.provider import ProviderResult


def _payload(request: InferenceRequest, model: ModelSpec, *, stream: bool) -> dict:
    options: dict[str, int | float] = {"num_predict": request.max_tokens or model.max_tokens}
    if request.temperature is not None:
        options["temperature"] = request.temperature
    return {
        "model": model.upstream_model,
        "prompt": request.prompt,
        "stream": stream,
        "options": options,
    }


def _parse(data: dict) -> str | ProviderResult:
    if not isinstance(data, dict) or "error" in data or type(data.get("done")) is not bool:
        raise ValueError("invalid Ollama record")
    if not isinstance(data.get("response"), str):
        raise ValueError("invalid Ollama text")
    if not data["done"]:
        return data["response"]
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
        decode_duration_ns=data.get("eval_duration"),
    )


class OllamaProvider:
    def __init__(self, client: httpx.AsyncClient) -> None:
        self._client = client

    async def generate(self, request: InferenceRequest, model: ModelSpec) -> ProviderResult:
        try:
            response = await self._client.post(
                "/api/generate", json=_payload(request, model, stream=False)
            )
        except httpx.TimeoutException as exc:
            raise TimeoutError("Ollama transport timed out") from exc
        response.raise_for_status()
        result = _parse(response.json())
        if not isinstance(result, ProviderResult):
            raise ValueError("incomplete Ollama response")
        return result

    async def stream(
        self, request: InferenceRequest, model: ModelSpec
    ) -> AsyncGenerator[str | ProviderResult, None]:
        try:
            async with self._client.stream(
                "POST", "/api/generate", json=_payload(request, model, stream=True)
            ) as response:
                response.raise_for_status()
                async for line in response.aiter_lines():
                    if not line.strip():
                        continue
                    item = _parse(json.loads(line))
                    yield item
                    if isinstance(item, ProviderResult):
                        return
        except httpx.TimeoutException as exc:
            raise TimeoutError("Ollama transport timed out") from exc
        raise ValueError("Ollama stream ended without a final record")
