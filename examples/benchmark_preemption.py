"""Compare conservative and optimistic admission under a fixed KV budget."""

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


async def trial(runner, limits, enabled):
    provider = ContinuousBatchProvider(
        runner, max_batch_size=2, max_batch_tokens=64, page_size=16, wait_ms=20,
        max_step_tokens=24, preempt=enabled,
    )
    registry = ModelRegistry([ModelSpec("bench", "local", runner.name, max(limits))])
    engine = InferenceEngine(registry, {"local": provider}, max_concurrency=2)
    prompt = "List the first twenty prime numbers in order."

    async def consume(limit):
        request = InferenceRequest("bench", prompt, max_tokens=limit, temperature=0)
        times, parts = [], []
        async with engine.stream(request) as events:
            async for event in events:
                if event.delta:
                    parts.append(event.delta)
                    times.append((perf_counter() - start) * 1000)
                if event.done:
                    if event.request_id != request.request_id or event.usage["completion_tokens"] != limit:
                        raise AssertionError("expected fixed-length completion")
                    return ("".join(parts), event.usage, event.finish_reason), times
        raise AssertionError("missing terminal event")

    start = perf_counter()
    results = await asyncio.gather(*(consume(limit) for limit in limits))
    elapsed = perf_counter() - start
    await provider._worker
    if sorted(provider.pool.free) != list(range(provider.pool.count)):
        raise AssertionError("page leak")
    if provider.preemptions != provider.resumptions or provider.peak_step_tokens > 24:
        raise AssertionError("scheduler accounting mismatch")
    return [r[0] for r in results], {
        "seconds": elapsed,
        "tokens_per_second": sum(limits) / elapsed,
        "last_first_text_ms": max(times[0] for _, times in results),
        "max_text_gap_ms": max(b - a for _, times in results for a, b in zip(times, times[1:])),
        "preemptions": provider.preemptions,
        "resumptions": provider.resumptions,
        "recomputed_tokens": provider.recomputed_tokens,
        "peak_pages": provider.pool.peak_pages,
        "forwards": sum(provider.forward_sizes.values()),
    }


async def main(args):
    asyncio.get_running_loop().set_default_executor(ThreadPoolExecutor(max_workers=1))
    runner = TorchRunner.load(args.model, scratch=True, preallocate=True, device=args.device,
                              local_files_only=args.offline)
    results = {}
    for workload, limits in {"fits": (16, 16), "staggered": (40, 16), "pressure": (40, 40)}.items():
        samples = {"reserved": [], "optimistic": []}
        expected = None
        for i in range(args.repeats + 1):
            for mode in (list(samples) if i % 2 == 0 else list(reversed(samples))):
                outputs, metrics = await trial(runner, limits, mode == "optimistic")
                if expected is None:
                    expected = outputs
                if outputs != expected:
                    raise AssertionError("greedy output mismatch")
                if bool(metrics["preemptions"]) != (workload == "pressure" and mode == "optimistic"):
                    raise AssertionError("unexpected pressure for this checkpoint")
                if i:
                    samples[mode].append(metrics)
        results[workload] = {
            "limits": limits, "prompt_tokens": expected[0][1]["prompt_tokens"],
            "medians": {mode: {k: median(r[k] for r in runs) for k in runs[0]}
                        for mode, runs in samples.items()},
            "samples": samples,
        }
    print(json.dumps(dict(config=vars(args), torch=torch.__version__, results=results), indent=2))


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
