"""Paired full-sort and lossless-key top-p generation on one resident model."""

import asyncio
import json
from statistics import median
from time import perf_counter
from unittest.mock import patch

import numpy as np
import torch

from inference_engine.logit_sort import stable_descending
from inference_engine.sampling import RowSampler
from inference_engine.server import arguments, build_engine
from inference_engine.text_generation import TextRequest


def baseline(scores):
    return scores.sort(descending=True, stable=True)


async def main(args):
    if args.echo or args.max_tokens < 24:
        raise ValueError("use a model and allow 24 output tokens")
    engine, model, _ = build_engine(args)
    paths = {"torch": baseline, "compact": stable_descending}
    results = {}
    for level in (1, 4):
        requests = [TextRequest(model.name, "The first twenty prime numbers are",
                                max_tokens=24, temperature=.8, top_p=.9, seed=42 + i)
                    for i in range(level)]
        expected = None
        samples = {key: [] for key in paths}
        for trial in range(9):
            for key in (list(paths) if trial % 2 == 0 else list(reversed(paths))):
                # Only the sort changes. Each draw records the ID even for
                # special tokens that disappear during detokenization.
                ids = {}
                original = RowSampler.draw

                def record(sampler, logits):
                    token = original(sampler, logits)
                    ids.setdefault(sampler, []).append(token)
                    return token

                with patch("inference_engine.sampling.stable_descending", paths[key]), \
                        patch.object(RowSampler, "draw", record):
                    start = perf_counter()
                    answers = await asyncio.gather(*(engine.infer(r) for r in requests))
                    elapsed = perf_counter() - start
                if len(ids) != level or any(len(row) != 24 for row in ids.values()):
                    raise AssertionError("expected 24 draws per request")
                outputs = [(a.output, a.usage, a.finish_reason) for a in answers]
                sequences = {row.generator.initial_seed(): tokens for row, tokens in ids.items()}
                if expected is None:
                    expected = outputs, sequences
                if expected != (outputs, sequences):
                    raise AssertionError("seeded token IDs or responses changed")
                if trial:
                    samples[key].append(level * 24 / elapsed)
        results[level] = {"median_tokens_per_second": {k: median(v) for k, v in samples.items()},
                          "samples": samples}
    print(json.dumps(dict(config=vars(args), torch=torch.__version__, numpy=np.__version__,
                          baseline="de1c3fe", temperature=.8, top_p=.9,
                          output_tokens=24, results=results), indent=2))


if __name__ == "__main__":
    asyncio.run(main(arguments()))
