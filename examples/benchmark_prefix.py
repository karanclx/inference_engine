"""Compare paged continuous batching with and without prompt reuse."""

import argparse
import asyncio
import json
from concurrent.futures import ThreadPoolExecutor
from statistics import median
from time import perf_counter

import torch

from inference_engine import InferenceEngine, InferenceRequest, ModelRegistry, ModelSpec
from inference_engine.providers.continuous import ContinuousBatchProvider
from inference_engine.torch_runner import TorchRunner


def prompts(workload):
    context = "The observatory records the position of each star every night. " * 20
    for i in range(12):
        start = f"{i}. " if workload == "miss" else ""
        end = i if workload == "shared" else 0
        yield f"{start}{context}Observation {end}. The next observation"


async def trial(runner, texts, enabled):
    provider = ContinuousBatchProvider(
        runner, page_size=16, max_batch_tokens=2048, max_batch_size=4,
        wait_ms=10, prefix_cache=enabled,
    )
    registry = ModelRegistry([ModelSpec("bench", "local", runner.name, 8)])
    engine = InferenceEngine(registry, {"local": provider}, max_concurrency=4)

    async def consume(prompt):
        request = InferenceRequest("bench", prompt, temperature=0)
        start = perf_counter()
        first = None
        parts = []
        async with engine.stream(request) as events:
            async for event in events:
                if event.delta and first is None:
                    first = (perf_counter() - start) * 1000
                parts.append(event.delta)
                if event.done:
                    if first is None or event.request_id != request.request_id:
                        raise AssertionError("invalid stream")
                    return "".join(parts), event.usage, event.finish_reason, first
        raise AssertionError("incomplete stream")

    results = []
    start = perf_counter()
    for i in range(0, len(texts), 4):
        results.extend(await asyncio.gather(*(consume(p) for p in texts[i:i + 4])))
    elapsed = perf_counter() - start
    await provider._worker
    pool = provider.pool
    cache = pool.prefix
    idle = len(cache.idle) if cache else 0
    if len(pool.free) + idle != pool.count or provider.batch_sizes != {4: 3}:
        raise AssertionError("unexpected pool or batch accounting")
    tokens = sum(r[1]["completion_tokens"] for r in results)
    metrics = {
        "seconds": elapsed,
        "output_tokens": tokens,
        "tokens_per_second": tokens / elapsed,
        "cold_first_ms": median(r[3] for r in results[:4]),
        "later_first_ms": median(r[3] for r in results[4:]),
        "prompt_tokens": sum(r[1]["prompt_tokens"] for r in results),
        "hits": cache.hits if cache else 0,
        "reused_tokens": cache.reused_tokens if cache else 0,
        "evictions": cache.evictions if cache else 0,
    }
    return [r[:3] for r in results], metrics


async def main(args):
    asyncio.get_running_loop().set_default_executor(ThreadPoolExecutor(max_workers=1))
    runner = TorchRunner.load(
        args.model, device=args.device, local_files_only=args.offline,
        scratch=True, preallocate=True,
    )
    results = {}
    for workload in ("identical", "shared", "miss"):
        texts = list(prompts(workload))
        samples = {"paged": [], "prefix": []}
        expected = None
        for i in range(args.repeats + 1):
            for mode in (list(samples) if i % 2 == 0 else list(reversed(samples))):
                outputs, metrics = await trial(runner, texts, mode == "prefix")
                if expected is None:
                    expected = outputs
                if outputs != expected:
                    raise AssertionError(f"output mismatch on {workload} with {mode}")
                if mode == "prefix" and metrics["hits"] != (0 if workload == "miss" else 8):
                    raise AssertionError(f"unexpected hit count for {workload}")
                if i:
                    samples[mode].append(metrics)
        results[workload] = {
            "medians": {mode: {k: median(r[k] for r in runs) for k in runs[0]}
                        for mode, runs in samples.items()},
            "samples": samples,
        }
    print(json.dumps({"config": vars(args), "torch": torch.__version__, "results": results}, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default="HuggingFaceTB/SmolLM2-135M")
    parser.add_argument("--device", choices=("cpu", "mps", "cuda"), default="cpu")
    parser.add_argument("--offline", action="store_true")
    parser.add_argument("--repeats", type=int, default=4)
    args = parser.parse_args()
    if args.repeats < 1:
        parser.error("positive repeats required")
    asyncio.run(main(args))
