"""Compare packed, forced Metal and startup-tuned MLPs on one resident model."""

import argparse
from itertools import permutations
import json
from statistics import median
from tempfile import TemporaryDirectory
from time import perf_counter

import torch

from benchmark_mlp import compare
from benchmark_profiler import trial
from inference_engine.mlp_tuning import configure
from inference_engine.paged_cache import PagePool, PagedKVCache
from inference_engine.torch_runner import TorchRunner


POLICIES = ("packed", "metal", "auto")


def calibrate(model, precision):
    with TemporaryDirectory() as directory:
        start = perf_counter()
        cold = configure(model, precision, directory)
        first = perf_counter()
        warm = configure(model, precision, directory)
        end = perf_counter()
    if cold["cache_hit"] or not warm["cache_hit"] or cold["records"] != warm["records"]:
        raise AssertionError("expected a reusable tuning cache")
    return dict(**cold, cold_ms=(first-start)*1000, reload_ms=(end-first)*1000)


def benchmark(runner, batch, length, steps, cycles):
    model = runner.model
    plans = [layer.mlp.mlp_plan for layer in model.layers]
    ids = runner.tokenizer.encode("Explain how a transformer processes a new token. ")
    prompt = torch.tensor([(ids * (1 + length // len(ids)))[:length]] * batch, device="mps")
    pool = PagePool(model, batch * ((length + steps + 15) // 16) * 16, 16, attention="metal-decode")

    def select(policy):
        for layer, plan in zip(model.layers, plans, strict=True):
            layer.mlp.mlp_plan = plan if policy == "auto" else None
            layer.mlp.use_metal_mlp = policy == "metal"

    def logits(history):
        cache = PagedKVCache(pool, [length] * batch)
        try:
            inputs = [prompt] + [torch.tensor(t, device="mps")[:, None] for t in history[:3]]
            return torch.cat([model(x, use_cache=True, past_key_values=cache,
                                    logits_to_keep=1).logits.cpu() for x in inputs])
        finally:
            cache.close()

    predictions = {}
    samples = {p: [] for p in POLICIES}
    for i, order in enumerate([POLICIES] + list(permutations(POLICIES)) * cycles):
        for policy in order:
            select(policy)
            tokens, stats, _ = trial(model, pool, prompt, steps, "off")
            predictions[policy] = tokens
            if i:
                samples[policy].append({k: v for k, v in stats.items() if k != "resolve_ms"})
    medians = {p: {k: median(row[k] for row in rows) for k in rows[0]} for p, rows in samples.items()}
    checks = {}
    reference = predictions["packed"]
    select("packed")
    baseline = logits(reference)
    for policy in ("metal", "auto"):
        select(policy)
        error = compare(baseline, logits(reference))
        if error["relative_l2"] > .02:
            raise AssertionError(error)
        matches = sum(a == b for x, y in zip(reference, predictions[policy], strict=True)
                      for a, b in zip(x, y, strict=True))
        checks[policy] = dict(logit_error=error, matched=matches, total=batch * len(reference))
    return dict(batch=batch, length=length, medians=medians, trials=samples, checks=checks,
                prefill=plans[0].get((batch, length), "packed"), decode=plans[0][batch, 1])


@torch.inference_mode()
def main(args):
    runner = TorchRunner.load(args.model, scratch=True, preallocate=True, device="mps",
                              precision=args.precision, fuse_projections=True,
                              local_files_only=args.offline)
    if any(not hasattr(layer.mlp, "mlp_plan") for layer in runner.model.layers):
        raise ValueError("this benchmark requires an entirely dense model")
    tuning = calibrate(runner.model, args.precision)
    runs = [benchmark(runner, b, t, args.decode, args.cycles) for b, t in ((1, 32), (1, 128), (4, 128))]
    print(json.dumps(dict(config=vars(args), tuning=tuning, generation=runs), indent=2, allow_nan=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default="Qwen/Qwen3-0.6B")
    parser.add_argument("--precision", choices=("fp16", "int4"), default="int4")
    parser.add_argument("--offline", action="store_true")
    parser.add_argument("--decode", type=int, default=16)
    parser.add_argument("--cycles", type=int, default=1, help="six timed rounds per cycle")
    args = parser.parse_args()
    if min(args.decode, args.cycles) < 1:
        parser.error("positive decode and cycle counts required")
    main(args)
