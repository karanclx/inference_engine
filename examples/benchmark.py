"""Sweep streaming client concurrency against Echo or a local Ollama model."""

import argparse
import asyncio
import json
import math
import sys
from contextlib import AsyncExitStack
from dataclasses import asdict

from inference_engine import InferenceEngine, InferenceRequest, ModelRegistry, ModelSpec
from inference_engine.benchmark import benchmark
from inference_engine.providers.echo import EchoProvider


def arguments():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", help="Ollama model name (default uses offline Echo)")
    parser.add_argument("--prompt", default="List the first twenty prime numbers in order.")
    parser.add_argument("--max-tokens", type=int, default=32)
    parser.add_argument("--concurrency", type=int, nargs="+", default=[1, 2, 4])
    parser.add_argument("--requests", type=int, default=20, help="attempts per concurrency")
    parser.add_argument("--warmup", type=int, default=1, help="serial warmups per level")
    parser.add_argument("--slots", type=int, default=1, help="active engine permits")
    parser.add_argument("--queue", type=int, default=16, help="engine waiting slots")
    parser.add_argument("--first-ms", type=float, default=500)
    parser.add_argument("--total-ms", type=float, default=3000)
    parser.add_argument("--json", action="store_true", help="emit summary and raw samples")
    args = parser.parse_args()
    if not all(1 <= c <= args.requests for c in args.concurrency):
        parser.error("each concurrency must be between 1 and --requests")
    if min(args.slots, args.max_tokens) < 1 or min(args.warmup, args.queue) < 0:
        parser.error("invalid slots, token limit, warmup or queue")
    if not all(math.isfinite(x) and x > 0 for x in (args.first_ms, args.total_ms)):
        parser.error("targets must be positive and finite")
    if not args.prompt.strip() or (args.model is not None and not args.model.strip()):
        parser.error("empty prompt or model")
    return args


def show(row):
    def fmt(number):
        return "-" if number is None else f"{number:.2f}"

    print(f"clients={row['concurrency']}  {row['statuses']}  "
          f"met={row['met_targets']}/{row['attempts']}  "
          f"req/s={row['requests_per_second']:.2f}  "
          f"good/s={row['goodput_per_second']:.2f}  "
          f"output tokens/s={fmt(row['output_tokens_per_second'])}")
    print(f"  finish reasons: {row['finish_reasons']}")
    for key in ("latency_ms", "first_text_ms", "queue_ms", "tpot_ms"):
        values = row[key]
        times = " / ".join(fmt(values[p]) for p in ("p50", "p95", "p99"))
        print(f"  {key:<15} p50 / p95 / p99 = {times}  (n={values['n']})")


async def main(args):
    async with AsyncExitStack() as stack:
        if args.model:
            import httpx

            from inference_engine.providers.ollama import OllamaProvider

            client = await stack.enter_async_context(httpx.AsyncClient(
                base_url="http://127.0.0.1:11434", timeout=None, trust_env=False
            ))
            provider = OllamaProvider(client)
        else:
            provider = EchoProvider()
        engine = InferenceEngine(
            ModelRegistry([ModelSpec("bench", "local", args.model or "echo", args.max_tokens)]),
            {"local": provider}, timeout_seconds=120,
            max_concurrency=args.slots, max_queue_size=args.queue,
        )
        request = InferenceRequest("bench", args.prompt, temperature=0)
        config = {k: v for k, v in vars(args).items() if k not in ("json", "prompt")}
        config.update(prompt_chars=len(args.prompt), temperature=0, timeout_seconds=120)
        if not args.json:
            print(f"{args.model or 'Echo'} | slots={args.slots} queue={args.queue} | "
                  f"targets first <= {args.first_ms:g} ms, total <= {args.total_ms:g} ms")
        rows = []
        failed = False
        for level in args.concurrency:
            run = await benchmark(
                engine, request, concurrency=level, requests=args.requests, warmup=args.warmup
            )
            row = run.summary(first_text_ms=args.first_ms, latency_ms=args.total_ms)
            failed |= row["completed"] == 0
            if args.json:
                rows.append({**row, "samples": [asdict(s) for s in run.samples]})
            else:
                show(row)
        if args.json:
            print(json.dumps({"config": config, "runs": rows}, allow_nan=False))
        return int(failed)


if __name__ == "__main__":
    try:
        sys.exit(asyncio.run(main(arguments())))
    except RuntimeError as exc:
        sys.exit(f"{exc}. Check the local server and model, or use --warmup 0 to count errors.")
