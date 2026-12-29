"""Isolate asynchronous copies and admission policy against synchronous HostKV."""

import argparse
import asyncio
import json
from statistics import median

import torch

from benchmark_host_kv import TEXTS, TorchRunner, prefixes, pressure


async def main(args):
    args.attention = "metal-decode" if args.device == "mps" else "torch"
    args.precision = "fp16" if args.device == "mps" else "fp32"
    runner = TorchRunner.load(args.model, device=args.device, precision=args.precision,
                              scratch=True, local_files_only=args.offline, preallocate=True,
                              fuse_projections=True, kv_cache_dtype=args.kv_cache_dtype)
    runner.eos.clear()
    tokens = runner.tokenizer.encode(" ".join(TEXTS))
    streams = [[i + 100] + (tokens * (1 + args.length // len(tokens)))[:args.length]
               for i in range(6)]
    modes = {"sync": (False, "always"), "async": (True, "always"),
             "selective": (False, "reuse"), "combined": (True, "reuse")}
    results = {}
    for workload, order in (("hot", [0] * 6), ("alternating", [0, 1] * 3),
                            ("miss", list(range(6))), ("preempt", None)):
        samples = {name: [] for name in modes}
        for i in range(args.repeats + 1):
            offset = i % len(modes)
            outputs = {}
            for name in list(modes)[offset:] + list(modes)[:offset]:
                asynchronous, policy = modes[name]
                options = dict(async_kv=asynchronous, offload_policy=policy,
                               min_spill_tokens=128 if policy == "reuse" else 0)
                if order is None:
                    outputs[name], metrics = await pressure(runner, args, "tiered", **options)
                    if metrics["replay"] != (80 if policy == "reuse" else 0):
                        raise AssertionError("unexpected preemption path")
                else:
                    y, metrics = prefixes(runner, args, [streams[j] for j in order], "tiered", **options)
                    if not torch.isfinite(y).all():
                        raise AssertionError("nonfinite logits")
                    outputs[name] = y.argmax(-1).tolist()
                    expected = (2 if policy == "reuse" else 4) if workload == "alternating" else 0
                    if metrics["host_hits"] != expected:
                        raise AssertionError(f"{workload} {name} unexpected hits: {metrics}")
                if i:
                    samples[name].append(metrics)
            if any(output != outputs["sync"] for output in outputs.values()):
                raise AssertionError(f"{workload}: output mismatch")
        medians = {m: {k: median(row[k] for row in rows) for k in rows[0]}
                   for m, rows in samples.items()}
        results[workload] = dict(medians=medians, samples=samples)
    print(json.dumps(dict(config=vars(args), torch=torch.__version__, results=results),
                     indent=2, allow_nan=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default="Qwen/Qwen3-0.6B")
    parser.add_argument("--device", choices=["cpu", "mps"], default="mps")
    parser.add_argument("--kv-cache-dtype", choices=["auto", "int8"], default="auto")
    parser.add_argument("--length", type=int, default=256)
    parser.add_argument("--repeats", type=int, default=4)
    parser.add_argument("--offline", action="store_true")
    args = parser.parse_args()
    if args.length < 16 or args.length % 16 or args.repeats < 1:
        parser.error("use a positive multiple of 16 for length and positive repeats")
    asyncio.run(main(args))
