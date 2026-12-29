"""Run sequential local streaming comparisons. See benchmarks/README.md."""

import argparse
import asyncio
from datetime import datetime, timezone
from hashlib import file_digest, sha256
import json
from pathlib import Path
import platform
import subprocess
import sys

import aiohttp
from transformers import AutoTokenizer

from inference_engine.public_benchmark import prompts, scenario
from public_servers import serve


def digest(path):
    with path.open("rb") as source:
        return file_digest(source, "sha256").hexdigest()


def arguments():
    parser = argparse.ArgumentParser(description=__doc__)
    engines = ("native", "mlx", "llama", "ollama")
    parser.add_argument("--engines", choices=engines, nargs="+", default=engines)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--mlx-path", type=Path)
    parser.add_argument("--gguf", type=Path)
    parser.add_argument("--llama-server", default="llama-server")
    parser.add_argument("--llama-build", help="release tag for tarball builds lacking version metadata")
    parser.add_argument("--ollama", default="ollama")
    parser.add_argument("--length", type=int, default=128)
    parser.add_argument("--steps", type=int, default=32)
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument("--concurrency", type=int, nargs="+", default=[1, 4])
    parser.add_argument("--timeout", type=int, default=180)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if min(args.length, args.steps, args.repeats, args.timeout, *args.concurrency) < 1:
        parser.error("workload parameters must be positive")
    if len(set(args.engines)) != len(args.engines) or len(set(args.concurrency)) != len(args.concurrency):
        parser.error("duplicate engines or concurrency levels")
    if "mlx" in args.engines and not args.mlx_path:
        parser.error("MLX requires --mlx-path")
    if {"llama", "ollama"}.intersection(args.engines) and not args.gguf:
        parser.error("llama.cpp and Ollama require --gguf")
    if args.output.exists():
        parser.error("choose a fresh output file to preserve prior samples")
    return args


async def run(args):
    tokenizer = AutoTokenizer.from_pretrained(args.checkpoint, local_files_only=True)
    texts = prompts(tokenizer, args.length, sum(args.concurrency) * (args.repeats + 1))
    weights = {}
    for name, path in (("checkpoint", args.checkpoint), ("mlx", args.mlx_path)):
        if path:
            weights[name] = {p.name: digest(p) for p in sorted(path.glob("*.safetensors"))}
            if not weights[name]:
                raise ValueError(f"missing {name} weights")
    if args.gguf:
        weights["gguf"] = digest(args.gguf)
    report = dict(schema=1, utc=datetime.now(timezone.utc).isoformat(), macos=platform.mac_ver()[0],
                  chip=subprocess.check_output(["sysctl", "-n", "machdep.cpu.brand_string"], text=True).strip(),
                  checkpoint=args.checkpoint.name, artifacts_sha256=weights,
                  native_revision=subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
                  prompts_sha256=sha256(json.dumps(texts).encode()).hexdigest(),
                  length=args.length, steps=args.steps, repeats=args.repeats,
                  concurrency=args.concurrency, engines={})
    for engine in args.engines:
        print(f"Starting {engine}", file=sys.stderr, flush=True)
        with serve(engine, args) as (url, label):
            cases = {}
            timeout = aiohttp.ClientTimeout(total=args.timeout)
            async with aiohttp.ClientSession(url, timeout=timeout) as client:
                start = 0
                for count in args.concurrency:
                    row = await scenario(client, engine, texts[start:], args.length, args.steps,
                                         count, args.repeats)
                    start += count * (args.repeats + 1)
                    cases[str(count)] = row
                    print(engine, count, row["summary"], file=sys.stderr, flush=True)
            report["engines"][engine] = dict(version=label, cases=cases)
    with args.output.open("x") as output:
        output.write(json.dumps(report, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    asyncio.run(run(arguments()))
