"""Compare prompt-only and grammar-constrained ticket extraction on the same model."""

import asyncio
import json
from importlib.metadata import version
from statistics import median
from time import perf_counter

from jsonschema import Draft202012Validator
import torch

from inference_engine.server import arguments, build_engine
from inference_engine.text_generation import TextRequest

SCHEMA = {
    "type": "object",
    "properties": {
        "topic": {"type": "string", "enum": ["billing", "shipping"]},
        "urgent": {"type": "boolean"},
    },
    "required": ["topic", "urgent"], "additionalProperties": False,
}
CASES = [
    ("Urgent! My card was charged twice.", "billing", True),
    ("When will my parcel arrive?", "shipping", False),
    ("Please explain this invoice when convenient.", "billing", False),
    ("Send my package immediately!", "shipping", True),
]


async def main(args):
    if args.echo or args.max_tokens < 24:
        raise ValueError("use a checkpoint with at least 24 output tokens")
    engine, model, _ = build_engine(args)
    validator = Draft202012Validator(SCHEMA)
    results = {}
    for level in (1, 4):
        samples = {"prompt_only": [], "schema": []}
        examples = {}
        for trial in range(9):
            cases = [CASES[(trial + i) % len(CASES)] for i in range(level)]
            for mode in (list(samples) if trial % 2 == 0 else list(reversed(samples))):
                requests = [TextRequest(
                    model.name, 'Return only JSON with topic ("billing" or "shipping") and urgent '
                    f'(true or false).\nTicket: {ticket}\nJSON: ', max_tokens=24, temperature=0,
                    json_schema=SCHEMA if mode == "schema" else None,
                ) for ticket, _, _ in cases]
                start = perf_counter()
                answers = await asyncio.gather(*(engine.infer(r) for r in requests))
                elapsed = perf_counter() - start
                valid = correct = 0
                for answer, (_, topic, urgent) in zip(answers, cases, strict=True):
                    try:
                        value = json.loads(answer.output)
                    except ValueError:
                        continue
                    if validator.is_valid(value):
                        valid += 1
                        correct += value == {"topic": topic, "urgent": urgent}
                if mode == "schema" and (valid != level or any(a.finish_reason != "stop" for a in answers)):
                    raise AssertionError("incomplete or invalid constrained response")
                tokens = sum(a.usage["completion_tokens"] for a in answers)
                if trial:
                    examples[mode] = [a.output for a in answers]
                    samples[mode].append(dict(valid=valid, correct=correct, tokens=tokens,
                                              wave_ms=elapsed * 1000, tokens_per_second=tokens / elapsed))
        results[level] = {
            "summary": {key: dict(requests=level * len(rows), valid=sum(r["valid"] for r in rows),
                                  correct=sum(r["correct"] for r in rows),
                                  tokens=sum(r["tokens"] for r in rows),
                                  median_wave_ms=median(r["wave_ms"] for r in rows),
                                  median_tokens_per_second=median(r["tokens_per_second"] for r in rows))
                        for key, rows in samples.items()},
            "last_outputs": examples, "samples": samples,
        }
    print(json.dumps(dict(baseline="98fd866", config=vars(args), torch=torch.__version__,
                          xgrammar=version("xgrammar"), schema=SCHEMA, results=results), indent=2))


if __name__ == "__main__":
    asyncio.run(main(arguments()))
