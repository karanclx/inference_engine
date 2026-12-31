"""Compare deadline and workload scheduling on paired streaming HTTP arrivals."""

import argparse
import asyncio
from dataclasses import replace
import json
from random import Random
from statistics import median
from types import SimpleNamespace

import torch

from benchmark_slo import trial
from inference_engine.load_test import percentiles, workload
from inference_engine.providers.workload import WorkloadPolicy
from inference_engine.slo import add_targets, targets
from inference_engine.torch_runner import TorchRunner


def mixed(traffic, seed):
    """Shuffle six interactive and two of each remaining shape per 12 arrivals."""
    rng = Random(seed)
    result = []
    for i, request in enumerate(traffic):
        if i % 12 == 0:
            shapes = [(False, 8)] * 6 + [(False, 48), (True, 8), (True, 48)] * 2
            rng.shuffle(shapes)
        long_prompt, limit = shapes.pop()
        context = "The satellite measures the temperature of the ocean. " * (10 if long_prompt else 0)
        prompt = f"Example {i}. " + context + "List the first twenty prime numbers in order. 2,"
        result.append(replace(request, prompt=prompt, max_tokens=limit))
    return result


def by_class(policy, traffic, rows):
    groups = {}
    for request, row in zip(traffic, rows, strict=True):
        if row["status"] == "ok":
            label = policy.classify(SimpleNamespace(ids=range(row["prompt_tokens"]), limit=request.max_tokens))
            groups.setdefault(label, []).append(row)
    return {label: dict(completed=len(items), good=sum(r["met"] for r in items),
                        ttft_ms=percentiles(r["ttft_ms"] for r in items))
            for label, items in groups.items()}


async def main(args):
    runner = TorchRunner.load(args.model, device="mps", precision="int4", scratch=True,
                              fuse_projections=True, preallocate=True, local_files_only=args.offline)
    policy = WorkloadPolicy(targets(args), args.step)
    results = {}
    for pattern in args.patterns:
        samples = {"slo": [], "workload": []}
        checks = []
        for i in range(args.repeats + 1):
            trace = workload(args.requests if i else 6, args.rate, pattern, args.seed + i,
                             args.cancel_every if i else 0)
            if not args.original:
                trace = mixed(trace, args.seed + i)
            rows = {}
            for name in (list(samples) if i % 2 else list(reversed(samples))):
                report = await trial(runner, name, trace, args, admission=args.mode,
                                     adaptive_min_rows=args.adaptive_min_rows)
                rows[name] = report["rows"]
                if i:
                    summary = report["summary"]
                    summary["classes"] = by_class(policy, trace, rows[name])
                    samples[name].append(summary)
            if i:
                pairs = [(a, b) for a, b in zip(*rows.values(), strict=True)
                         if a["status"] == b["status"] == "ok"]
                checks.append(dict(compared=len(pairs), identical=sum(
                    a["output_sha256"] == b["output_sha256"] for a, b in pairs)))
        fields = ("goodput_rps", "output_tps", "good", "completed_rps", "peak_pages")
        medians = {name: {key: median(row[key] for row in trials) for key in fields}
                   for name, trials in samples.items()}
        results[pattern] = dict(medians=medians, trials=samples, output_checks=checks)
    print(json.dumps(dict(config=vars(args), gpu=torch.backends.mps.get_name(),
                          torch=str(torch.__version__), results=results), indent=2, allow_nan=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default="Qwen/Qwen3-0.6B")
    parser.add_argument("--patterns", nargs="+", choices=("poisson", "fixed", "burst"),
                        default=["poisson", "burst"])
    parser.add_argument("--mode", choices=("off", "shadow", "enforce"), default="off")
    parser.add_argument("--adaptive-min-rows", type=int)
    parser.add_argument("--original", action="store_true", help="use the previous two-shape trace")
    parser.add_argument("--offline", action="store_true")
    for name, default in dict(requests=24, seed=60, batch=4, slots=16, queue=32,
                              capacity=1024, step=64, repeats=4, cancel_every=0).items():
        parser.add_argument("--" + name.replace("_", "-"), type=int, default=default)
    parser.add_argument("--rate", type=float, default=8)
    add_targets(parser)
    args = parser.parse_args()
    if args.repeats < 1:
        parser.error("at least one repeat required")
    if args.adaptive_min_rows is not None and not 1 <= args.adaptive_min_rows <= min(
            args.batch, args.slots, args.step):
        parser.error("invalid adaptive floor for batch, slots or step")
    asyncio.run(main(args))
