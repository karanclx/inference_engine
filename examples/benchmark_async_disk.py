"""Compare synchronous SSD, queued SSD and one-request lookahead at equal capacity."""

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
    streams = [[100 + i] + (tokens * (1 + args.length // len(tokens)))[:args.length]
               for i in range(12)]
    workloads = dict(cpu_fit=[0, 1] * 3, overflow=[0, 1, 2] * 3,
                     unique=list(range(6)), preempt=None)
    modes = ["sync", "async", "prefetch"]
    output = {}
    for name, order in workloads.items():
        samples = {mode: [] for mode in modes}
        for i in range(args.repeats + 1):
            outputs = {}
            offset = i % len(modes)
            for mode in modes[offset:] + modes[:offset]:
                options = dict(async_kv=True, offload_policy=args.policy)
                options.update(async_disk=mode != "sync", kv_prefetch=mode == "prefetch",
                               disk_kv_tokens=max(80, 4 * args.length), disk_kv_dir=args.disk_dir)
                if order is None:
                    # Five pages at preemption exceed the four-page CPU budget.
                    outputs[mode], metrics = await pressure(
                        runner, args, "tiered", cpu_kv_tokens=64, **options)
                else:
                    scores, metrics = prefixes(runner, args, [streams[j] for j in order],
                                                "tiered", **options)
                    if not torch.isfinite(scores).all():
                        raise AssertionError("nonfinite prefix logits")
                    outputs[mode] = scores.argmax(-1).tolist()
                if args.policy == "always":
                    if name == "overflow" and not (metrics["disk_hits"] or metrics.get("io_completed")):
                        raise AssertionError("no disk prefix hit")
                    if name == "preempt" and metrics["disk_resumes"] != 1:
                        raise AssertionError("no disk snapshot restored")
                if i:
                    samples[mode].append(metrics)
            if any(value != outputs["sync"] for value in outputs.values()):
                raise AssertionError(f"{name}: predictions differ")
        summaries = {k: {field: median(row[field] for row in trials) for field in trials[0]}
                     for k, trials in samples.items()}
        output[name] = dict(medians=summaries, samples=samples)
    print(json.dumps(dict(config=vars(args), torch=torch.__version__, results=output),
                     indent=2, allow_nan=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default="Qwen/Qwen3-0.6B")
    parser.add_argument("--device", choices=("cpu", "mps"), default="mps")
    parser.add_argument("--kv-cache-dtype", choices=("auto", "int8"), default="auto")
    parser.add_argument("--length", type=int, default=256)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--policy", choices=("always", "reuse", "adaptive"), default="always")
    parser.add_argument("--disk-dir")
    parser.add_argument("--offline", action="store_true")
    args = parser.parse_args()
    if args.length < 16 or args.length % 16 or args.repeats < 1:
        parser.error("length must be a positive multiple of 16 and repeats must be positive")
    asyncio.run(main(args))
