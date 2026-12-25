"""Compare legacy temperature sampling with per-request seeds and vocabulary filters."""

import asyncio
import json
from statistics import median
from time import perf_counter

import torch

from inference_engine import InferenceRequest
from inference_engine.server import arguments, build_engine
from inference_engine.text_generation import TextRequest


async def main(args):
    if args.echo or args.max_tokens < 24:
        raise ValueError("use a model and allow at least 24 tokens")
    engine, model, _ = build_engine(args)
    modes = {
        "temperature": {},
        "seeded": {"seed": 42},
        "nucleus": {"seed": 42, "top_p": 0.9},
        "top_k_nucleus": {"seed": 42, "top_k": 50, "top_p": 0.9},
    }
    results = {}
    for level in (1, 4):
        samples = {key: [] for key in modes}
        expected = {}
        for trial in range(9):
            order = list(modes)
            shift = trial % len(order)
            for key in order[shift:] + order[:shift]:
                requests = []
                for i in range(level):
                    params = modes[key].copy()
                    if params:
                        params["seed"] += i
                    cls = TextRequest if params else InferenceRequest
                    requests.append(cls(model.name, "The first twenty prime numbers are",
                                        max_tokens=24, temperature=0.8, **params))
                torch.manual_seed(42)
                start = perf_counter()
                answers = await asyncio.gather(*(engine.infer(r) for r in requests))
                elapsed = perf_counter() - start
                tokens = sum(a.usage["completion_tokens"] for a in answers)
                if tokens != level * 24:
                    raise AssertionError("expected a full wave of 24-token completions")
                if modes[key]:
                    outputs = [(a.output, a.usage, a.finish_reason) for a in answers]
                    if expected.setdefault(key, outputs) != outputs:
                        raise AssertionError(f"seeded replay mismatch for {key}")
                if trial:
                    samples[key].append(tokens / elapsed)
        results[level] = {"median_tokens_per_second": {k: median(v) for k, v in samples.items()},
                          "samples": samples}
    print(json.dumps(dict(config=vars(args), torch=torch.__version__, modes=modes,
                          temperature=0.8, output_tokens=24, results=results), indent=2))


if __name__ == "__main__":
    asyncio.run(main(arguments()))
