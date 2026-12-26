"""Paired single-stream speculative decoding with exact greedy token checks."""

import argparse
import json
from dataclasses import asdict
from statistics import median
from time import perf_counter

import torch

from inference_engine.precision import PRECISIONS
from inference_engine.speculative import SpeculationStats, SpeculativeRunner
from inference_engine.torch_runner import TorchRunner


PROMPTS = {
    "repeated": "red green blue " * 16,
    "structured": " ".join(f"Item {i}: check the logs." for i in range(1, 9)) + " Item",
    "prose": "On a winter morning, the astronomer opened the dome and discovered",
}


def trial(runner, prompt, limit):
    stats = SpeculationStats()
    speculative = isinstance(runner, SpeculativeRunner)
    options = {"stats": stats} if speculative else {}
    start = perf_counter()
    steps = list(runner.tokens(prompt, limit, temperature=0, **options))
    seconds = perf_counter() - start
    if not speculative:
        stats.target_forwards = len(steps)
    return steps, {
        **asdict(stats), "seconds": seconds, "output_tokens": len(steps),
        "tokens_per_second": len(steps) / seconds,
        "tokens_per_target_forward": len(steps) / stats.target_forwards,
        "acceptance": stats.accepted / stats.proposed if stats.proposed else None,
    }


def main(args):
    def load(name, scales=None):
        return TorchRunner.load(name, device=args.device, scratch=True, preallocate=True,
                                local_files_only=args.offline, precision=args.precision,
                                awq_scales=scales)

    target = load(args.model, args.awq_scales)
    draft = load(args.draft_model) if args.draft_model else None
    modes = {"baseline": target, "speculative": SpeculativeRunner(target, args.lookahead, draft)}
    results = {}
    for name, prompt in PROMPTS.items():
        runs = {mode: [] for mode in modes}
        expected = None
        for i in range(args.repeats + 1):
            for mode in (list(modes) if i % 2 == 0 else list(reversed(modes))):
                steps, metrics = trial(modes[mode], prompt, args.max_tokens)
                if expected is None:
                    expected = steps
                if steps != expected:
                    raise AssertionError(f"greedy token or stream mismatch on {name}")
                if i:
                    runs[mode].append(metrics)
        results[name] = {
            "prompt_tokens": expected[0].prompt_tokens, "finish_reason": expected[-1].finish_reason,
            "medians": {mode: {key: median(r[key] for r in samples)
                              for key in samples[0] if all(r[key] is not None for r in samples)}
                        for mode, samples in runs.items()},
            "samples": runs,
        }
    print(json.dumps({"config": vars(args), "torch": torch.__version__, "results": results},
                     indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default="HuggingFaceTB/SmolLM2-135M")
    parser.add_argument("--draft-model")
    parser.add_argument("--awq-scales", help="calibrated scale file for the INT4 target")
    parser.add_argument("--precision", choices=PRECISIONS, default="fp32")
    parser.add_argument("--device", choices=("cpu", "mps", "cuda"), default="cpu")
    parser.add_argument("--offline", action="store_true")
    parser.add_argument("--lookahead", type=int, default=4)
    parser.add_argument("--max-tokens", type=int, default=48)
    parser.add_argument("--repeats", type=int, default=4)
    args = parser.parse_args()
    if min(args.lookahead, args.max_tokens, args.repeats) < 1:
        parser.error("positive lookahead, token limit and repeats required")
    main(args)
