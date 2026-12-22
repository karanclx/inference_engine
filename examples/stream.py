"""Print incremental text to stdout and a timing summary to stderr."""

import argparse
import asyncio
import sys
from contextlib import AsyncExitStack

from inference_engine import InferenceEngine, InferenceRequest, ModelRegistry, ModelSpec
from inference_engine.providers.echo import EchoProvider


def metric(value: float | None) -> str:
    return "n/a" if value is None else f"{value:.2f}"


async def main(prompt: str, model: str | None) -> None:
    async with AsyncExitStack() as stack:
        if model is None:
            name, adapter = "echo", EchoProvider()
        else:
            import httpx

            from inference_engine.providers.ollama import OllamaProvider

            client = await stack.enter_async_context(httpx.AsyncClient(
                base_url="http://127.0.0.1:11434", timeout=None, trust_env=False
            ))
            name, adapter = "ollama", OllamaProvider(client)

        engine = InferenceEngine(
            ModelRegistry([ModelSpec("chat", name, model or "echo", 128)]),
            {name: adapter}, max_concurrency=1, max_queue_size=4, timeout_seconds=120,
        )
        request = InferenceRequest("chat", prompt, temperature=0)
        chunks = 0
        max_gap = None
        async with engine.stream(request) as events:
            async for event in events:
                if event.delta:
                    print(event.delta, end="", flush=True)
                    chunks += 1
                if event.chunk_gap_ms is not None:
                    max_gap = max(max_gap or 0, event.chunk_gap_ms)
                if event.done:
                    print(flush=True)
                    print(
                        f"{event.finish_reason} | {chunks} text chunks | {dict(event.usage)}\n"
                        f"queue {event.queue_ms:.2f} ms | first text {metric(event.first_text_ms)} ms"
                        f" | total {event.elapsed_ms:.2f} ms | max gap {metric(max_gap)} ms\n"
                        f"estimated TPOT {metric(event.tpot_ms)} ms/token"
                        f" | runtime decode {metric(event.decode_tokens_per_second)} tokens/s",
                        file=sys.stderr,
                    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("prompt")
    parser.add_argument("--model", help="installed Ollama model (default is offline Echo)")
    args = parser.parse_args()
    asyncio.run(main(args.prompt, args.model))
