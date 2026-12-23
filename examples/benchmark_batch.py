"""Compare serialized and dynamically batched streaming with the same resident weights."""

import argparse
import asyncio
import json
from statistics import median

import torch

from inference_engine import InferenceEngine, InferenceRequest, ModelRegistry, ModelSpec
from inference_engine.benchmark import benchmark
from inference_engine.providers.batched import DynamicBatchProvider
from inference_engine.providers.pytorch import PyTorchProvider
from inference_engine.torch_runner import TorchRunner


async def main(args):
    runner = TorchRunner.load(
        args.model, scratch=True, preallocate=True, device=args.device, local_files_only=args.offline
    )
    registry = ModelRegistry([ModelSpec("chat", "local", args.model, args.max_tokens)])
    request = InferenceRequest("chat", "List the first twenty prime numbers in order.", temperature=0)
    dynamic = DynamicBatchProvider(runner, max_batch_size=args.batch_size, wait_ms=args.wait_ms)
    providers = {"serial": PyTorchProvider(runner), "dynamic": dynamic}
    results = []
    for clients in args.clients:
        engines = {
            key: InferenceEngine(registry, {"local": provider}, max_concurrency=clients)
            for key, provider in providers.items()
        }
        trials = {key: [] for key in engines}
        for i in range(args.repeats + 1):
            # Exclude one full-concurrency warmup per path and alternate run order.
            for key in (list(engines) if i % 2 == 0 else list(reversed(engines))):
                dynamic.batch_sizes.clear()
                run = await benchmark(
                    engines[key], request, concurrency=clients, requests=args.requests, warmup=0
                )
                if any(s.status != "ok" or s.completion_tokens != args.max_tokens
                       for s in run.samples):
                    raise RuntimeError("benchmark requires successful, equal-length completions")
                if i:
                    times = run.summary(first_text_ms=500, latency_ms=3000)
                    trials[key].append({
                        "seconds": run.seconds,
                        "output_tokens_per_second": times["output_tokens_per_second"],
                        "p50_ms": times["latency_ms"]["p50"],
                        "p95_ms": times["latency_ms"]["p95"],
                        "first_text_p50_ms": times["first_text_ms"]["p50"],
                        "batch_sizes": dict(dynamic.batch_sizes) if key == "dynamic" else None,
                    })
        summary = {}
        for key, runs in trials.items():
            summary[key] = {
                field: median(r[field] for r in runs)
                for field in runs[0] if field != "batch_sizes"
            }
        results.append({"clients": clients, "medians": summary, "trials": trials})
    print(json.dumps({"config": vars(args), "torch": torch.__version__, "results": results}, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default="HuggingFaceTB/SmolLM2-135M")
    parser.add_argument("--device", choices=("cpu", "mps", "cuda"), default="cpu")
    parser.add_argument("--offline", action="store_true")
    parser.add_argument("--clients", nargs="+", type=int, default=[1, 4])
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--wait-ms", type=float, default=2)
    parser.add_argument("--requests", type=int, default=8)
    parser.add_argument("--max-tokens", type=int, default=16)
    parser.add_argument("--repeats", type=int, default=4)
    args = parser.parse_args()
    if min(*args.clients, args.repeats) < 1 or max(args.clients) > args.requests:
        parser.error("positive repeats and 1 <= clients <= requests required")
    asyncio.run(main(args))
