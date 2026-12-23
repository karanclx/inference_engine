"""Paired streaming benchmark. Keep total output fixed as length variance changes."""

import argparse
import asyncio
import json
from concurrent.futures import ThreadPoolExecutor
from statistics import median
from time import perf_counter

import torch

from inference_engine import InferenceEngine, InferenceRequest, ModelRegistry, ModelSpec
from inference_engine.providers.batched import DynamicBatchProvider
from inference_engine.providers.continuous import ContinuousBatchProvider
from inference_engine.torch_runner import TorchRunner


async def trial(runner, provider_type, limits, wait_ms):
    provider = provider_type(runner, max_batch_size=4, wait_ms=wait_ms)
    registry = ModelRegistry([ModelSpec("chat", "local", runner.name, max(limits))])
    engine = InferenceEngine(registry, {"local": provider}, max_concurrency=len(limits))
    prompt = "List the first twenty prime numbers in order."

    async def consume(limit):
        request = InferenceRequest("chat", prompt, max_tokens=limit, temperature=0)
        started = perf_counter()
        first = None
        parts = []
        async with engine.stream(request) as events:
            async for event in events:
                if event.delta:
                    if first is None:
                        first = perf_counter() - started
                    parts.append(event.delta)
                if event.done:
                    if (event.request_id != request.request_id or first is None
                            or event.usage.get("completion_tokens") != limit):
                        raise AssertionError("expected a complete fixed-length stream")
                    return "".join(parts), first, perf_counter() - started
        raise AssertionError("missing terminal event")

    started = perf_counter()
    results = await asyncio.gather(*(consume(n) for n in limits))
    elapsed = perf_counter() - started
    if provider_type is DynamicBatchProvider and provider.batch_sizes != {4: 3}:
        raise RuntimeError("partial initial batches, increase --wait-ms and retry")
    metrics = {
        "seconds": elapsed,
        "output_tokens_per_second": sum(limits) / elapsed,
        "median_first_ms": median(r[1] for r in results) * 1000,
        "median_total_ms": median(r[2] for r in results) * 1000,
        "last_completion_ms": max(r[2] for r in results) * 1000,
        "admission_sizes": dict(provider.batch_sizes),
    }
    if isinstance(provider, ContinuousBatchProvider):
        metrics["refilled_rows"] = provider.refilled_rows
        metrics["forward_sizes"] = dict(provider.forward_sizes)
    return [r[0] for r in results], metrics


async def main(args):
    # Both providers tokenize through asyncio.to_thread. A single FIFO worker
    # prevents tokenizer races from scrambling the intended length order.
    asyncio.get_running_loop().set_default_executor(ThreadPoolExecutor(max_workers=1))
    runner = TorchRunner.load(
        args.model, scratch=True, preallocate=True, local_files_only=args.offline,
        device=args.device,
    )
    modes = {"dynamic": DynamicBatchProvider, "continuous": ContinuousBatchProvider}
    results = {}
    for workload, limits in {
        "uniform": [16] * 12,
        "interleaved": [40, 8, 8, 8] * 3,
        "clustered": [40] * 3 + [8] * 9,
    }.items():
        samples = {name: [] for name in modes}
        expected = None
        for i in range(args.repeats + 1):
            for name in (list(modes) if i % 2 == 0 else list(reversed(modes))):
                texts, metrics = await trial(runner, modes[name], limits, args.wait_ms)
                if expected is None:
                    expected = texts
                if texts != expected:
                    raise AssertionError(f"stream output mismatch in {workload} with {name}")
                if i:
                    samples[name].append(metrics)
        medians = {
            name: {
                field: median(s[field] for s in runs)
                for field in ("seconds", "output_tokens_per_second", "median_first_ms",
                              "median_total_ms", "last_completion_ms")
            }
            for name, runs in samples.items()
        }
        results[workload] = {"output_limits": limits, "medians": medians, "samples": samples}
    print(json.dumps({"config": vars(args), "torch": torch.__version__, "results": results}, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default="HuggingFaceTB/SmolLM2-135M")
    parser.add_argument("--device", choices=("cpu", "mps", "cuda"), default="cpu")
    parser.add_argument("--offline", action="store_true")
    parser.add_argument("--wait-ms", type=float, default=2)
    parser.add_argument("--repeats", type=int, default=4)
    args = parser.parse_args()
    if args.repeats < 1:
        parser.error("positive repeats required")
    asyncio.run(main(args))
