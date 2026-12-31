"""Tune a paged MPS server offline, then validate on separate prompts."""

import argparse
import asyncio
from itertools import permutations
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

from inference_engine.execution_plan import export_plan, identity
from inference_engine.execution_tuning import baselines, replay, summarize, tune
from inference_engine.mlp_tuning import save_cache
from inference_engine.torch_runner import TorchRunner


def prompts(path, held_out=False):
    if path:
        data = json.loads(path.read_text(encoding="utf-8"))
        if (not isinstance(data, list) or not 1 <= len(data) <= 32
                or any(not isinstance(s, str) or not s.strip() for s in data)):
            raise ValueError("workload must be a JSON list of 1 to 32 nonempty strings")
        return data
    if held_out:
        return ["The first ten prime numbers are", "Explain why oceans have tides in simple terms.",
                "A radio telescope records pulses every minute. " * 5 + "The data shows",
                "A microscope reveals the structure of a cell. " * 12 + "The next step is"]
    return ["The first ten square numbers are", "Explain why the sky is blue in simple terms.",
            "The weather station records wind speed every hour. " * 5 + "The results show",
            "The satellite measures the temperature of the ocean. " * 12 + "The next step is"]


async def validate(runner, choices, args, workload, winner):
    plans = dict(baselines(args.batch_size), selected=winner)
    samples = {name: [] for name in plans}
    matched = dict.fromkeys(plans, True)
    expected, _ = await replay(runner, plans[args.reference], choices, args.batch_tokens,
                               workload, args.tokens)
    for i, order in enumerate([tuple(plans)] + list(permutations(plans))):
        for name in order:
            result, metrics = await replay(runner, plans[name], choices, args.batch_tokens,
                                           workload, args.tokens)
            matched[name] &= result == expected
            if i:
                samples[name].append(metrics)
    if not matched[args.reference]:
        raise RuntimeError("unstable validation baseline")
    return dict(matched=matched, trials=samples,
                medians={name: summarize(rows) for name, rows in samples.items()})


async def main(args):
    calibration, check = prompts(args.workload), prompts(args.validation, True)
    with TemporaryDirectory() as directory:
        runner = TorchRunner.load(args.model, device="mps", scratch=True, preallocate=True,
                                  local_files_only=args.offline, precision=args.precision,
                                  kv_cache_dtype=args.kv_cache_dtype, autotune_mlp=directory,
                                  awq_scales=args.awq_scales)
    choices = runner.model.layers[0].mlp.mlp_plan
    if not choices or any(getattr(layer.mlp, "mlp_plan", None) != choices for layer in runner.model.layers):
        raise ValueError("execution tuning requires a dense model")
    if runner.model.config.head_dim not in (64, 128):
        raise ValueError("execution tuning requires head dimension 64 or 128")
    key = identity(runner, args.precision, args.batch_tokens, args.batch_size, args.awq_scales)
    lengths = [[len(runner.tokenizer.encode(p)) for p in wave] for wave in (calibration, check)]
    if max(map(max, lengths)) + args.tokens > min(runner.context, args.batch_tokens):
        raise ValueError("a prompt exceeds the context or KV budget")
    start = perf_counter()
    winner, sweep = await tune(runner, choices, args.batch_tokens, args.batch_size, calibration,
                               args.tokens, args.rounds, args.goal, args.reference)
    seconds = perf_counter() - start
    validation = await validate(runner, choices, args, check, winner)
    report = dict(goal=args.goal, reference=args.reference, prompt_lengths=lengths, limit=args.tokens, rounds=args.rounds,
                  sweep_seconds=seconds, **sweep, validation=validation,
                  proposed=export_plan(key, winner, choices))
    if not validation["matched"]["selected"]:
        print(json.dumps(report, indent=2, allow_nan=False))
        raise RuntimeError("validation output mismatch, no plan saved")
    save_cache(args.output, report["proposed"])
    print(json.dumps(report, indent=2, allow_nan=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default="Qwen/Qwen3-0.6B")
    parser.add_argument("--precision", choices=("fp16", "int4"), default="int4")
    parser.add_argument("--kv-cache-dtype", choices=("auto", "int8"), default="auto")
    parser.add_argument("--batch-tokens", type=int, default=4096)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--tokens", type=int, default=8)
    parser.add_argument("--rounds", type=int, default=3)
    parser.add_argument("--awq-scales")
    parser.add_argument("--reference", choices=("packed", "mlp"), default="packed",
                        help="require exact outputs against packed torch or Metal decode with MLP tuning")
    parser.add_argument("--goal", choices=("balanced", "throughput"), default="balanced")
    parser.add_argument("--workload", type=Path)
    parser.add_argument("--validation", type=Path)
    parser.add_argument("--offline", action="store_true")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if (args.batch_tokens < 16 or args.batch_tokens % 16 or args.batch_size < 1
            or args.tokens < 2 or args.rounds < 3):
        parser.error("use a positive 16-aligned KV budget, positive batch, >=2 tokens and >=3 rounds")
    asyncio.run(main(args))
