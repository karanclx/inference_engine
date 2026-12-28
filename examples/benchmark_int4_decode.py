"""Compare packed ATen and automatic Metal decode on identical cached tokens."""

import argparse
import json
from statistics import median
from unittest.mock import patch

import torch
from torch.nn import functional as F

from benchmark_kv_int8 import trial
from benchmark_precision import TEXTS
from inference_engine.int4 import Int4Linear
from inference_engine.int4_decode import decode, kernels
from inference_engine.paged_cache import PagePool, PagedKVCache
from inference_engine.torch_runner import TorchRunner


def select(layers, mode):
    for layer in layers:
        layer.use_metal_decode = mode == "auto"


def compare(model, layers, pool, ids, length):
    # Verify dispatch outside the timed runs and compare every batch row.
    calls = 0

    def counted(*args):
        nonlocal calls
        y = decode(*args)
        calls += int(y is not None)
        return y

    predictions = []
    for mode in ("aten", "auto"):
        select(layers, mode)
        cache = PagedKVCache(pool, [length] * len(ids))
        try:
            def forward(tokens):
                return model(tokens, past_key_values=cache, use_cache=True, logits_to_keep=1).logits

            forward(ids[:, :length])
            with patch("inference_engine.int4.decode", counted):
                logits = [forward(ids[:, i:i + 1]) for i in range(length, ids.size(1))]
            predictions.append(torch.cat(logits, dim=1).flatten(0, 1).cpu().float().log_softmax(-1))
        finally:
            cache.close()
    ref, test = predictions
    if len(ids) > 1 and not calls:
        raise RuntimeError("no optimized projections executed")
    return dict(metal_calls=calls, positions=len(ref),
                top1_matches=int((ref.argmax(-1) == test.argmax(-1)).sum()),
                mean_kl_nats=F.kl_div(test, ref, log_target=True, reduction="batchmean").item())


@torch.inference_mode()
def main(args):
    runner = TorchRunner.load(args.model, device="mps", precision="int4", scratch=True,
                              preallocate=True, local_files_only=args.offline)
    layers = [m for m in runner.model.modules() if isinstance(m, Int4Linear)]
    if not layers or kernels() is None or not all(m.uses_metal() for m in layers):
        raise RuntimeError("requires packed ATen and native Metal support")
    tokens = runner.tokenizer.encode(" ".join(TEXTS))
    result = dict(config=vars(args), torch=torch.__version__, projections=len(layers))
    width = args.length + args.steps
    for batch in args.batches:
        stream = tokens * (1 + (width + batch * 17) // len(tokens))
        ids = torch.tensor([stream[i * 17:i * 17 + width] for i in range(batch)], device="mps")
        pool = PagePool(runner.model, batch * ((width + 15) // 16) * 16, 16, attention="metal-decode")
        quality = compare(runner.model, layers, pool, ids, args.length)
        runs = {"aten": [], "auto": []}
        for i in range(args.repeats + 1):
            for mode in (runs if i % 2 == 0 else reversed(runs)):
                select(layers, mode)
                metrics = trial(runner, pool, ids, args.length, args.steps)
                if i:
                    runs[mode].append(metrics["decode_tokens_per_second"])
        medians = {mode: median(samples) for mode, samples in runs.items()}
        result[f"batch_{batch}"] = dict(quality=quality, median_tokens_per_second=medians,
                                        speedup=medians["auto"] / medians["aten"], samples=runs)
    print(json.dumps(result, indent=2, allow_nan=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default="Qwen/Qwen3-0.6B")
    parser.add_argument("--offline", action="store_true")
    parser.add_argument("--length", type=int, default=64)
    parser.add_argument("--steps", type=int, default=16)
    parser.add_argument("--repeats", type=int, default=6)
    parser.add_argument("--batches", nargs="+", type=int, choices=range(1, 9), default=[1, 2, 4, 8])
    args = parser.parse_args()
    if min(args.length, args.steps, args.repeats) < 1:
        parser.error("length, steps and repeats must be positive")
    main(args)
