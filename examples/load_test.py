"""Load-test a running completions endpoint. Emit JSON without prompts or generated text."""

import argparse
import asyncio
import json
from math import isfinite
import os
from pathlib import Path

from inference_engine.load_test import Arrival, run, workload
from inference_engine.slo import add_targets, targets


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--url", default="http://127.0.0.1:8000/v1/completions")
    parser.add_argument("--model", default="local")
    parser.add_argument("--api-key-env", help="environment variable containing the endpoint key")
    parser.add_argument("--requests", type=int, default=100)
    parser.add_argument("--rate", type=float, default=10, help="offered requests per second")
    parser.add_argument("--pattern", choices=("poisson", "fixed", "burst"), default="poisson")
    parser.add_argument("--seed", type=int, default=57)
    parser.add_argument("--cancel-every", type=int, default=0)
    parser.add_argument("--trace", type=Path, help="ordered JSONL arrivals overriding generated traffic")
    parser.add_argument("--concurrency", type=int, default=128)
    parser.add_argument("--timeout", type=float, default=30)
    parser.add_argument("--min-goodput", type=float, help="exit 1 if achieved requests/s is lower")
    add_targets(parser)
    args = parser.parse_args()
    if args.min_goodput is not None and (not isfinite(args.min_goodput) or args.min_goodput < 0):
        parser.error("min-goodput must be finite and nonnegative")
    try:
        if args.trace:
            with args.trace.open(encoding="utf-8") as stream:
                traffic = [Arrival(**json.loads(line)) for line in stream if line.strip()]
        else:
            traffic = workload(args.requests, args.rate, args.pattern, args.seed, args.cancel_every)
        key = os.environ[args.api_key_env] if args.api_key_env else None
        report = asyncio.run(run(args.url, args.model, traffic, targets(args), concurrency=args.concurrency,
                                 timeout=args.timeout, api_key=key))
    except (KeyError, OSError, ValueError, TypeError) as exc:
        parser.error(str(exc))
    report["config"] = dict(model=args.model, concurrency=args.concurrency, timeout=args.timeout,
                            traffic="trace" if args.trace else args.pattern,
                            seed=None if args.trace else args.seed, rate=None if args.trace else args.rate,
                            cancel_every=None if args.trace else args.cancel_every)
    print(json.dumps(report, indent=2, allow_nan=False))
    if not report["summary"]["all"]["completed"]:
        raise SystemExit(1)
    if args.min_goodput is not None and report["summary"]["goodput_rps"] < args.min_goodput:
        raise SystemExit(1)
