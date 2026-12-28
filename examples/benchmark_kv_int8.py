"""Compare FP16 and INT8 paged KV on identical weights and teacher-forced tokens."""

import argparse
import json
from statistics import median
from time import perf_counter

import torch
from torch.nn import functional as F

from benchmark_precision import TEXTS
from inference_engine.paged_cache import PagePool, PagedKVCache
from inference_engine.torch_runner import TorchRunner


@torch.inference_mode()
def trial(runner, pool, ids, length, steps, *, quality=False):
    cache = PagedKVCache(pool, [length] * len(ids))

    def sync():
        if runner.device.type == "mps":
            torch.mps.synchronize()

    def forward(tokens):
        return runner.model(tokens, past_key_values=cache, use_cache=True, logits_to_keep=1).logits

    try:
        sync()
        start = perf_counter()
        logits = forward(ids[:, :length])
        sync()
        first = perf_counter()
        rows = []
        for i in range(length, length + steps):
            logits = forward(ids[:, i:i + 1])
            if quality:
                rows.append(logits[0, 0])
        sync()
        end = perf_counter()
        if quality:
            return torch.stack(rows).cpu()
        if not torch.isfinite(logits).all():
            raise AssertionError("non-finite logits")
        return dict(prefill_ms=(first - start) * 1000,
                    decode_tokens_per_second=steps * len(ids) / (end - first))
    finally:
        cache.close()
        if pool.available != pool.count:
            raise AssertionError("leaked pages")


def quality(runner, pools):
    predictions = {mode: [] for mode in pools}
    labels = []
    for text in TEXTS:
        ids = torch.tensor([runner.tokenizer.encode(text)], device=runner.device)
        length = 8
        steps = ids.shape[1] - length - 1
        if steps < 1:
            raise ValueError("quality text too short")
        labels.append(ids[0, length + 1:].cpu())
        for mode, pool in pools.items():
            predictions[mode].append(trial(runner, pool, ids, length, steps, quality=True))
    ref, test = (torch.cat(predictions[m]).float().log_softmax(-1) for m in ("auto", "int8"))
    target = torch.cat(labels)
    return dict(positions=len(target), top1_agreement=(ref.argmax(-1) == test.argmax(-1)).float().mean().item(),
                mean_kl_nats=F.kl_div(test, ref, log_target=True, reduction="batchmean").item(),
                fp16_nll=F.nll_loss(ref, target).item(), int8_nll=F.nll_loss(test, target).item())


def main(args):
    runner = TorchRunner.load(args.model, precision="fp16", scratch=True, preallocate=True,
                              device=args.device, local_files_only=args.offline)
    results = dict(config=vars(args), torch=torch.__version__)
    tokens = runner.tokenizer.encode(" ".join(TEXTS))
    capacity = max(max(args.lengths) + args.steps, len(tokens))
    capacity = (capacity + 15) // 16 * 16
    pools = {mode: PagePool(runner.model, 4 * capacity, 16, attention=args.attention,
                            kv_cache_dtype=mode) for mode in ("auto", "int8")}
    results["bytes_per_token"] = {m: p.reserved_bytes // (4 * capacity) for m, p in pools.items()}
    results["quality"] = quality(runner, pools)
    for length in args.lengths:
        for batch in (1, 4):
            prompt = (tokens * (1 + capacity // len(tokens)))[:length + args.steps]
            ids = torch.tensor([prompt] * batch, device=args.device)
            runs = {mode: [] for mode in pools}
            for i in range(args.repeats + 1):
                for mode in (list(pools) if i % 2 == 0 else list(reversed(pools))):
                    result = trial(runner, pools[mode], ids, length, args.steps)
                    if i:
                        runs[mode].append(result)
            medians = {m: {k: median(r[k] for r in rows) for k in rows[0]}
                       for m, rows in runs.items()}
            results[f"length_{length}_batch_{batch}"] = dict(medians=medians, samples=runs)
    print(json.dumps(results, indent=2, allow_nan=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default="Qwen/Qwen3-0.6B")
    parser.add_argument("--offline", action="store_true")
    parser.add_argument("--device", choices=("cpu", "mps"), default="cpu")
    parser.add_argument("--attention", choices=("torch", "metal", "metal-decode"), default="torch")
    parser.add_argument("--lengths", type=int, nargs="+", default=[128, 512])
    parser.add_argument("--steps", type=int, default=16)
    parser.add_argument("--repeats", type=int, default=4)
    args = parser.parse_args()
    if min(*args.lengths, args.steps, args.repeats) < 1:
        parser.error("lengths, steps and repeats must be positive")
    main(args)
