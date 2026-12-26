"""Measure format compliance and latency with and without constrained decoding."""

import asyncio
import json
from statistics import median
from time import perf_counter

import torch

from inference_engine.server import arguments, build_engine
from inference_engine.text_generation import TextRequest


LABELS = ("route_0", "route_1", "route_2", "route_3")
QUERIES = ("Where is my package?", "I need a refund.", "Reset my password.", "Talk to a human.")


async def main(args):
    if args.echo:
        raise ValueError("a real checkpoint is required")
    engine, model, tokenizer = build_engine(args)
    sizes = {len(tokenizer.encode(s, add_special_tokens=False)) for s in LABELS}
    if len(sizes) != 1:
        raise ValueError("use a tokenizer giving each label the same number of tokens")
    limit = sizes.pop()
    results = {}
    for level in (1, 4):
        samples = {"prompt_only": [], "choice": []}
        examples = {}
        for trial in range(9):
            for mode in (list(samples) if trial % 2 == 0 else list(reversed(samples))):
                requests, targets = [], []
                for i in range(level):
                    query = QUERIES[(i + trial) % len(QUERIES)]
                    targets.append(LABELS[(i + trial) % len(LABELS)])
                    prompt = ("Return only one label. Shipping: route_0. Refund: route_1. "
                              f"Account: route_2. Other: route_3.\nQuestion: {query}\nLabel: ")
                    requests.append(TextRequest(model.name, prompt, max_tokens=limit, temperature=0,
                                                choices=LABELS if mode == "choice" else None))
                start = perf_counter()
                answers = await asyncio.gather(*(engine.infer(r) for r in requests))
                elapsed = perf_counter() - start
                outputs = [a.output for a in answers]
                valid = sum(s in LABELS for s in outputs)
                correct = sum(a == b for a, b in zip(outputs, targets, strict=True))
                tokens = sum(a.usage["completion_tokens"] for a in answers)
                if tokens != level * limit:
                    raise AssertionError("expected matched token counts")
                if mode == "choice" and (valid != level or any(a.finish_reason != "stop" for a in answers)):
                    raise AssertionError("constraint violation")
                if trial:
                    examples[mode] = outputs
                    samples[mode].append(dict(valid=valid, correct=correct, tokens=tokens,
                                              wave_ms=elapsed * 1000,
                                              tokens_per_second=tokens / elapsed))
        results[level] = {
            "summary": {key: dict(valid=sum(r["valid"] for r in rows), requests=len(rows) * level,
                                  correct=sum(r["correct"] for r in rows),
                                  median_wave_ms=median(r["wave_ms"] for r in rows),
                                  median_tokens_per_second=median(r["tokens_per_second"] for r in rows))
                        for key, rows in samples.items()},
            "last_outputs": examples, "samples": samples,
        }
    print(json.dumps(dict(baseline="d15090b", config=vars(args), torch=torch.__version__,
                          labels=LABELS, max_tokens=limit, results=results), indent=2))


if __name__ == "__main__":
    asyncio.run(main(arguments()))
