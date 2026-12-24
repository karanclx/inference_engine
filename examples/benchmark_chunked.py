"""Measure an active stream's largest text gap when a long prompt arrives."""

import argparse
import asyncio
import json
from statistics import median
from time import perf_counter

import torch

from inference_engine import InferenceEngine, InferenceRequest, ModelRegistry, ModelSpec
from inference_engine.providers.continuous import ContinuousBatchProvider
from inference_engine.torch_runner import TorchRunner


async def trial(runner, budget):
    provider = ContinuousBatchProvider(
        runner, max_batch_size=2, wait_ms=0, page_size=16, max_batch_tokens=1024,
        max_step_tokens=budget,
    )
    registry = ModelRegistry([ModelSpec("bench", "local", runner.name, 32)])
    engine = InferenceEngine(registry, {"local": provider}, max_concurrency=2)
    active = InferenceRequest("bench", "List the first twenty prime numbers in order.",
                              max_tokens=32, temperature=0)
    late = InferenceRequest("bench", "The observatory records the position of each star every night. "
                            * 40 + "The next observation", max_tokens=8, temperature=0)
    ready = asyncio.Event()

    async def consume(request):
        if request is late:
            await ready.wait()
        start = perf_counter()
        times = []
        text = []
        async with engine.stream(request) as events:
            async for event in events:
                if event.delta:
                    times.append((perf_counter() - start) * 1000)
                    text.append(event.delta)
                    if request is active:
                        ready.set()
                if event.done:
                    if not times or event.request_id != request.request_id:
                        raise AssertionError("incomplete stream")
                    return ("".join(text), event.usage, event.finish_reason), times
        raise AssertionError("missing terminal event")

    start = perf_counter()
    first, second = await asyncio.gather(consume(active), consume(late))
    elapsed = perf_counter() - start
    await provider._worker
    if provider.refilled_rows != 1 or len(provider.pool.free) != provider.pool.count:
        raise AssertionError("expected one refill and a fully released pool")
    if budget and (provider.peak_step_tokens > budget or not provider.partial_prefills):
        raise AssertionError("expected bounded partial prefill steps")
    tokens = sum(r[0][1]["completion_tokens"] for r in (first, second))
    return (first[0], second[0]), {
        "max_active_gap_ms": max(b - a for a, b in zip(first[1], first[1][1:])),
        "late_first_ms": second[1][0],
        "late_prompt_tokens": second[0][1]["prompt_tokens"],
        "output_tokens": tokens,
        "tokens_per_second": tokens / elapsed,
        "partial_prefills": provider.partial_prefills,
        "seconds": elapsed,
    }


async def main(args):
    runner = TorchRunner.load(args.model, scratch=True, preallocate=True,
                              local_files_only=args.offline, device=args.device)
    modes = {"whole": None, "chunked": args.step_tokens}
    samples = {mode: [] for mode in modes}
    expected = None
    for i in range(args.repeats + 1):
        for mode in (list(modes) if i % 2 == 0 else list(reversed(modes))):
            outputs, metrics = await trial(runner, modes[mode])
            if expected is None:
                expected = outputs
            if outputs != expected:
                raise AssertionError("stream output mismatch")
            if i:
                samples[mode].append(metrics)
    medians = {mode: {key: median(r[key] for r in runs) for key in runs[0]}
               for mode, runs in samples.items()}
    print(json.dumps(dict(config=vars(args), torch=torch.__version__,
                          medians=medians, samples=samples), indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default="HuggingFaceTB/SmolLM2-135M")
    parser.add_argument("--device", choices=("cpu", "mps", "cuda"), default="cpu")
    parser.add_argument("--offline", action="store_true")
    parser.add_argument("--repeats", type=int, default=4)
    parser.add_argument("--step-tokens", type=int, default=64)
    args = parser.parse_args()
    if args.repeats < 1 or args.step_tokens < 2:
        parser.error("positive repeats and at least two step tokens required")
    asyncio.run(main(args))
