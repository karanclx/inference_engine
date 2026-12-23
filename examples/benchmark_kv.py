"""Paired, fixed-length scratch-decoder benchmark on one resident model."""

import argparse
import json
from statistics import median
from time import perf_counter

import torch

from inference_engine.kv_cache import StaticKVCache
from inference_engine.torch_runner import TorchRunner


@torch.inference_mode()
def trial(runner, prompt, steps, preallocate):
    # argmax().item() synchronizes the device after every forward, as in generation.
    start = perf_counter()
    cache = StaticKVCache(runner.model, len(prompt) + steps) if preallocate else None
    logits, cache = runner.forward(prompt, cache)
    token = logits.argmax().item()
    prefilled = perf_counter()
    ids = [token]
    for _ in range(steps):
        logits, cache = runner.forward([token], cache)
        token = logits.argmax().item()
        ids.append(token)
    end = perf_counter()
    if preallocate:
        if cache.length != len(prompt) + steps:
            raise AssertionError("cache length mismatch")
        cache.close()
    return ids, {
        "prefill_ms": (prefilled - start) * 1000,
        "decode_ms": (end - prefilled) * 1000,
        "total_ms": (end - start) * 1000,
    }


def compare(runner, length, steps, repeats):
    seed = runner.tokenizer.encode("A sequence of words for a reproducible attention benchmark. ")
    prompt = (seed * (length // len(seed) + 1))[:length]
    modes = ("cat", "preallocated")
    samples = {mode: [] for mode in modes}
    reference = None
    for i in range(repeats + 1):
        # Warm each path once. Reverse the order in successive measured pairs.
        for mode in (modes if i % 2 == 0 else modes[::-1]):
            tokens, measurements = trial(runner, prompt, steps, mode == "preallocated")
            if reference is None:
                reference = tokens
            if tokens != reference:
                raise AssertionError(f"greedy token mismatch at length {length} in {mode}")
            if i:
                samples[mode].append(measurements)

    cfg = runner.model.config
    stride = (2 * cfg.num_hidden_layers * cfg.num_key_value_heads * cfg.head_dim
              * runner.model.embed_tokens.weight.element_size())
    row = {
        "prompt_tokens": length,
        "matched_ids_per_trial": len(reference),
        "reserved_bytes": stride * (length + steps),
        "cat_old_prefix_bytes": stride * (steps * length + steps * (steps - 1) // 2),
    }
    for mode, runs in samples.items():
        row[mode] = {
            "median_ms_per_decode": median(s["decode_ms"] for s in runs) / steps,
            "median_total_ms": median(s["total_ms"] for s in runs),
            "samples": runs,
        }
    return row


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default="HuggingFaceTB/SmolLM2-135M")
    parser.add_argument("--device", choices=("cpu", "mps", "cuda"), default="cpu")
    parser.add_argument("--offline", action="store_true")
    parser.add_argument("--lengths", nargs="+", type=int, default=[32, 512])
    parser.add_argument("--steps", type=int, default=64)
    parser.add_argument("--repeats", type=int, default=4)
    args = parser.parse_args()
    if min(*args.lengths, args.steps, args.repeats) < 1:
        parser.error("lengths, steps and repeats must be positive")
    runner = TorchRunner.load(
        args.model, scratch=True, device=args.device, local_files_only=args.offline
    )
    if max(args.lengths) + args.steps > runner.context:
        parser.error("prompt and decode steps exceed the model context")
    print(json.dumps({
        "config": vars(args),
        "torch": torch.__version__,
        "results": [compare(runner, n, args.steps, args.repeats) for n in args.lengths],
    }, indent=2))
