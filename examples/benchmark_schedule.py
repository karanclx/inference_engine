"""Compare FIFO and bounded longest-prefix scheduling on identical queued bursts."""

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


async def trial(runner, args, prompts, capacity, policy):
    provider = ContinuousBatchProvider(
        runner, page_size=16, max_batch_tokens=capacity, max_batch_size=2,
        wait_ms=10, prefix_cache=True, schedule_policy=policy, attention=args.attention,
    )
    registry = ModelRegistry([ModelSpec("bench", "local", runner.name, 4)])
    engine = InferenceEngine(registry, {"local": provider}, max_concurrency=len(prompts))

    async def submit(prompt):
        result = await engine.infer(InferenceRequest("bench", prompt, temperature=0))
        return (result.output, result.usage, result.finish_reason), result.latency_ms

    start = perf_counter()
    results = await asyncio.gather(*(submit(prompt) for prompt in prompts))
    elapsed = perf_counter() - start
    await provider._worker
    pool = provider.pool
    prefix = pool.prefix
    if pool.available != pool.count or prefix.requests != len(prompts):
        raise AssertionError("unexpected page or prefix accounting")
    tokens = sum(result[1]["completion_tokens"] for result, _ in results)
    return [result for result, _ in results], dict(
        seconds=elapsed, tokens_per_second=tokens / elapsed, output_tokens=tokens,
        median_latency_ms=median(ms for _, ms in results), max_latency_ms=max(ms for _, ms in results),
        hits=prefix.hits, reused_tokens=prefix.reused_tokens, evictions=prefix.evictions,
        promotions=provider.prefix_promotions,
    )


async def main(args):
    # Serialize tokenizer submissions so the two policies see the same arrival order.
    asyncio.get_running_loop().set_default_executor(ThreadPoolExecutor(max_workers=1))
    runner = TorchRunner.load(args.model, device=args.device, precision=args.precision,
                              local_files_only=args.offline, scratch=True, preallocate=True)
    results = {}
    context = "The observatory records the position of each star every night. " * 24
    for workload, groups in (("interleaved", 4), ("unique", 12)):
        prompts = [f"Document {i % groups}. {context}Question {i}. The answer is" for i in range(12)]
        longest = max(len(runner.tokenizer.encode(p)) for p in prompts)
        capacity = 2 * ((longest + 3 + 15) // 16) * 16
        samples = {"fifo": [], "lpm": []}
        expected = None
        for i in range(args.repeats + 1):
            for policy in (list(samples) if i % 2 == 0 else list(reversed(samples))):
                output, data = await trial(runner, args, prompts, capacity, policy)
                if expected is None:
                    expected = output
                if output != expected:
                    raise AssertionError(f"text, usage or finish mismatch for {workload}")
                if i:
                    samples[policy].append(data)
        results[workload] = {
            "capacity_tokens": capacity,
            "medians": {k: {m: median(row[m] for row in runs) for m in runs[0]}
                        for k, runs in samples.items()},
            "samples": samples,
        }
    print(json.dumps(dict(config=vars(args), torch=torch.__version__, results=results), indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default="HuggingFaceTB/SmolLM2-135M")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--precision", default="fp32")
    parser.add_argument("--attention", default="torch")
    parser.add_argument("--offline", action="store_true")
    parser.add_argument("--repeats", type=int, default=6)
    options = parser.parse_args()
    if options.repeats < 1:
        parser.error("need at least one measured pair")
    asyncio.run(main(options))
