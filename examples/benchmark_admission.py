"""Replay the same HTTP arrivals against SLO scheduling with and without prediction."""

import argparse
import asyncio
import json
from statistics import median

import torch

from benchmark_slo import trial
from inference_engine.load_test import workload
from inference_engine.slo import add_targets
from inference_engine.torch_runner import TorchRunner


async def main(args):
    runner = TorchRunner.load(args.model, device="mps", precision="int4", scratch=True,
                              fuse_projections=True, preallocate=True, local_files_only=args.offline)
    results = {}
    for pattern in args.patterns:
        samples = {"off": [], args.mode: []}
        checks = []
        for i in range(args.repeats + 1):
            traffic = workload(args.requests if i else 6, args.rate, pattern, args.seed + i,
                               args.cancel_every if i else 0)
            rows = {}
            for mode in (list(samples) if i % 2 else list(reversed(samples))):
                report = await trial(runner, "slo", traffic, args, admission=mode)
                rows[mode] = report["rows"]
                if i:
                    samples[mode].append(report["summary"])
            if i:
                pairs = [(a, b) for a, b in zip(rows["off"], rows[args.mode], strict=True)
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
    parser.add_argument("--mode", choices=("shadow", "enforce"), default="enforce")
    parser.add_argument("--offline", action="store_true")
    for name, default in dict(requests=36, seed=57, batch=4, slots=16, queue=32,
                              capacity=1024, step=64, repeats=4, cancel_every=0).items():
        parser.add_argument("--" + name.replace("_", "-"), type=int, default=default)
    parser.add_argument("--rate", type=float, default=12)
    add_targets(parser)
    args = parser.parse_args()
    if args.repeats < 1:
        parser.error("at least one repeat required")
    asyncio.run(main(args))
