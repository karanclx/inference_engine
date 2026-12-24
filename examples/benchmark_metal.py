"""Paired full-model MPS prefill and decode plus a continuous streaming workload."""

import argparse
import asyncio
import json
from concurrent.futures import ThreadPoolExecutor
from statistics import median
from time import perf_counter

import torch

from benchmark_continuous import trial
from inference_engine.paged_cache import PagePool, PagedKVCache
from inference_engine.providers.continuous import ContinuousBatchProvider
from inference_engine.torch_runner import TorchRunner


@torch.inference_mode()
def measure(model, pool, ids, steps):
    batch, length = ids.shape
    cache = PagedKVCache(pool, [length] * batch)

    def forward(inputs):
        return model(inputs, past_key_values=cache, use_cache=True, logits_to_keep=1).logits

    try:
        torch.mps.synchronize()
        start = perf_counter()
        logits = [forward(ids)]
        torch.mps.synchronize()
        first = perf_counter()
        for _ in range(steps):
            logits.append(forward(logits[-1][:, -1].argmax(-1, keepdim=True)))
        torch.mps.synchronize()
        end = perf_counter()
        return torch.cat(logits, 1).cpu(), {
            "prefill_ms": (first - start) * 1000,
            "decode_ms_per_step": (end - first) * 1000 / steps,
            "decode_tokens_per_second": batch * steps / (end - first),
        }
    finally:
        cache.close()


def paired(model, ids, args):
    capacity = ((ids.size(1) + args.steps + 15) // 16) * 16 * ids.size(0)
    pools = {name: PagePool(model, capacity, 16, attention=name)
             for name in ("torch", "metal-decode", "metal")}
    runs = {name: [] for name in pools}
    worst = 0.0
    for i in range(args.repeats + 1):
        outputs = {}
        order = list(pools)
        shift = i % len(order)
        for name in order[shift:] + order[:shift]:
            outputs[name], metrics = measure(model, pools[name], ids, args.steps)
            if i:
                runs[name].append(metrics)
        a = outputs["torch"]
        for name in ("metal-decode", "metal"):
            b = outputs[name]
            torch.testing.assert_close(a.argmax(-1), b.argmax(-1))
            torch.testing.assert_close(a, b, atol=1e-3, rtol=1e-4)
            worst = max(worst, (a - b).abs().max().item())
    return {"max_logit_error": worst, "samples": runs,
            "medians": {k: {m: median(r[m] for r in rows) for m in rows[0]}
                        for k, rows in runs.items()}}


async def main(args):
    asyncio.get_running_loop().set_default_executor(ThreadPoolExecutor(max_workers=1))
    runner = TorchRunner.load(args.model, scratch=True, preallocate=True,
                              local_files_only=args.offline, device="mps")
    tokens = runner.tokenizer.encode("List the first twenty prime numbers in order.")
    results = {}
    for length in args.lengths:
        prompt = (tokens * ((length + len(tokens) - 1) // len(tokens)))[:length]
        ids = torch.tensor([prompt] * 4, device="mps")
        results[length] = paired(runner.model, ids, args)

    streaming = {"torch": [], "metal": []}
    expected = None
    for i in range(args.repeats + 1):
        for name in (list(streaming) if i % 2 == 0 else list(reversed(streaming))):
            texts, metrics = await trial(
                runner, ContinuousBatchProvider, [40, 8, 8, 8] * 3, 10,
                page_size=16, max_batch_tokens=256, attention=name,
            )
            if expected is None:
                expected = texts
            if texts != expected:
                raise AssertionError("different streamed text")
            if i:
                streaming[name].append(metrics)
    summary = {name: median(r["output_tokens_per_second"] for r in runs)
               for name, runs in streaming.items()}
    print(json.dumps(dict(config=vars(args), torch=torch.__version__, batch_size=4,
                          page_size=16, results=results, streaming=streaming,
                          median_stream_tokens_per_second=summary), indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default="HuggingFaceTB/SmolLM2-135M")
    parser.add_argument("--offline", action="store_true")
    parser.add_argument("--lengths", type=int, nargs="+", default=[16, 128, 512])
    parser.add_argument("--steps", type=int, default=24)
    parser.add_argument("--repeats", type=int, default=6)
    args = parser.parse_args()
    if min(*args.lengths, args.steps, args.repeats) < 1:
        parser.error("positive lengths, steps and repeats required")
    asyncio.run(main(args))
