"""Compare chunked FP32 scores and tiled online softmax on the same FP16 model."""

import argparse
import json
from statistics import median
from time import perf_counter
from unittest.mock import patch

import torch
from torch.nn import functional as F

from benchmark_precision import TEXTS
from inference_engine import flash_prefill
from inference_engine.llama_layers import GroupedAttention
from inference_engine.paged_cache import PagePool, PagedKVCache
from inference_engine.torch_runner import TorchRunner


def trial(model, pool, ids):
    cache = PagedKVCache(pool, [ids.size(1)] * len(ids))
    try:
        torch.mps.synchronize()
        start = perf_counter()
        output = model(ids, past_key_values=cache, use_cache=True, logits_to_keep=1)
        torch.mps.synchronize()
        elapsed = 1000 * (perf_counter() - start)
        if not torch.isfinite(output.logits).all():
            raise ValueError("non-finite logits")
        return elapsed
    finally:
        cache.close()
        if pool.available != pool.count:
            raise AssertionError("leaked KV pages")


def compare(model, layers, ids):
    scores = []
    calls = 0
    original = flash_prefill.prefill

    def counted(*args):
        nonlocal calls
        y = original(*args)
        calls += int(y is not None)
        return y

    with patch.object(flash_prefill, "prefill", counted):
        for mode in (False, True):
            for layer in layers:
                layer.use_flash_prefill = mode
            logits = model(ids, logits_to_keep=16).logits.flatten(0, 1)
            scores.append(logits.cpu().double().log_softmax(-1))
    if calls != len(layers):
        raise AssertionError(f"only {calls} of {len(layers)} layers used Metal prefill")
    ref, test = scores
    return dict(metal_calls=calls, positions=len(ref),
                top1_matches=int((ref.argmax(-1) == test.argmax(-1)).sum()),
                mean_kl_nats=F.kl_div(test, ref, log_target=True, reduction="batchmean").item())


@torch.inference_mode()
def main(args):
    runner = TorchRunner.load(args.model, precision="fp16", device="mps", scratch=True,
                              preallocate=True, local_files_only=args.offline)
    model = runner.model
    layers = [m for m in model.modules() if isinstance(m, GroupedAttention)]
    if not layers or flash_prefill.kernels() is None:
        raise RuntimeError("requires native decoder and Metal shaders")
    tokens = runner.tokenizer.encode(" ".join(TEXTS))
    result = dict(config=vars(args), torch=torch.__version__, head_dim=layers[0].dim)
    for batch, length in [(1, n) for n in args.lengths] + [(4, 256)]:
        stream = tokens * (1 + (length + batch * 17) // len(tokens))
        ids = torch.tensor([stream[i * 17:i * 17 + length] for i in range(batch)], device="mps")
        pool = PagePool(model, batch * ((length + 15) // 16) * 16, 16, attention="metal-decode")
        quality = compare(model, layers, ids)
        runs = {"chunked": [], "flash": []}
        for i in range(args.repeats + 1):
            for mode in (runs if i % 2 == 0 else reversed(runs)):
                for layer in layers:
                    layer.use_flash_prefill = mode == "flash"
                elapsed = trial(model, pool, ids)
                if i:
                    runs[mode].append(elapsed)
        medians = {mode: median(samples) for mode, samples in runs.items()}
        result[f"batch_{batch}_length_{length}"] = dict(
            quality=quality, median_ms=medians, speedup=medians["chunked"] / medians["flash"],
            samples_ms=runs)
    print(json.dumps(result, indent=2, allow_nan=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default="Qwen/Qwen3-0.6B")
    parser.add_argument("--offline", action="store_true")
    parser.add_argument("--lengths", nargs="+", type=int, default=[64, 256, 1024, 2048])
    parser.add_argument("--repeats", type=int, default=4)
    args = parser.parse_args()
    if min(args.lengths) < 16 or args.repeats < 1:
        parser.error("lengths must be at least 16 and repeats positive")
    main(args)
