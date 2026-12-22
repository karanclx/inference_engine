"""Run an installed Ollama model on the loopback interface."""

import argparse
import asyncio

import httpx

from inference_engine import InferenceEngine, InferenceRequest, ModelRegistry, ModelSpec
from inference_engine.providers.ollama import OllamaProvider


async def main(model: str, prompt: str) -> None:
    registry = ModelRegistry([ModelSpec("chat", "ollama", model, max_tokens=128)])
    async with httpx.AsyncClient(
        base_url="http://127.0.0.1:11434", timeout=None, trust_env=False
    ) as client:
        engine = InferenceEngine(
            registry,
            {"ollama": OllamaProvider(client)},
            timeout_seconds=120,
            max_concurrency=1,
            max_queue_size=4,
        )
        result = await engine.infer(InferenceRequest("chat", prompt, temperature=0))
        print(result.output)
        print(f"{result.finish_reason} | {dict(result.usage)} | {result.latency_ms:.1f} ms")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("prompt")
    parser.add_argument("--model", default="llama3")
    args = parser.parse_args()
    asyncio.run(main(args.model, args.prompt))
