"""Measure profiler overhead on identical paged greedy forwards, excluding export."""

import argparse
from contextlib import nullcontext
import json
import sys
from statistics import median
from time import perf_counter

import torch

from inference_engine.layer_profiler import LayerProfiler
from inference_engine.paged_cache import PagePool, PagedKVCache
from inference_engine.profile_report import export, summarize
from inference_engine.torch_runner import TorchRunner


@torch.inference_mode()
def trial(model, pool, prompt, steps, mode):
    cache = PagedKVCache(pool, [prompt.shape[1]] * prompt.shape[0])
    context = nullcontext() if mode == "off" else LayerProfiler(
        model, steps=steps, every=8 if mode == "sampled" else 1)
    x = prompt
    predictions = []
    try:
        start = perf_counter()
        with context as profiler:
            for i in range(steps + 1):
                logits = model(x, use_cache=True, past_key_values=cache, logits_to_keep=1).logits
                x = logits[:, -1].argmax(-1, keepdim=True)
                # Match streaming delivery. Each step ends when the token reaches the host.
                predictions.append(x.cpu().flatten().tolist())
                if not i:
                    first = perf_counter()
            last = perf_counter()
        end = perf_counter()
    finally:
        cache.close()
    if pool.available != pool.count:
        raise AssertionError("leaked KV pages")
    stats = dict(prefill_ms=(first-start)*1000, decode_ms=(last-first)*1000/steps,
                 generation_ms=(last-start)*1000, resolve_ms=(end-last)*1000,
                 output_tokens_s=len(predictions)*prompt.shape[0]/(last-start))
    return predictions, stats, profiler.report if profiler else None


def main(args):
    precision = "fp32" if args.device == "cpu" else "fp16"
    attention = "metal-decode" if args.device == "mps" else "torch"
    runner = TorchRunner.load(args.model, scratch=True, preallocate=True, device=args.device,
                              local_files_only=args.offline, precision=precision, fuse_projections=True)
    prompt = runner.tokenizer.encode("Describe how a transformer processes a new token in detail. ")
    ids = (prompt * (args.length // len(prompt) + 1))[:args.length]
    x = torch.tensor([ids] * args.batch, device=runner.device)
    capacity = ((args.length + args.decode + 15) // 16) * 16 * args.batch
    pool = PagePool(runner.model, capacity, 16, attention=attention)
    modes = ["off", "sampled", "full"]
    samples = {mode: [] for mode in modes}
    reference = None
    captures = []
    for i in range(args.repeats + 1):
        k = i % len(modes)
        for mode in modes[k:] + modes[:k]:
            predicted, stats, report = trial(runner.model, pool, x, args.decode, mode)
            if reference is None:
                reference = predicted
            if predicted != reference:
                raise AssertionError("profiler changed greedy predictions")
            if report is not None:
                expected = args.decode if mode == "full" else (args.decode + 7) // 8
                if report["selected"] != {"prefill": 1, "decode": expected} or len(report["samples"]) != expected + 1:
                    raise AssertionError("unexpected capture schedule")
            if i:
                samples[mode].append(stats)
                if mode == "full":
                    captures.append(report)
    medians = {mode: {name: median(s[name] for s in runs) for name in runs[0]}
               for mode, runs in samples.items()}
    for mode, row in medians.items():
        row["overhead_pct"] = 100 * (row["generation_ms"] / medians["off"]["generation_ms"] - 1)
    # Choose the trial nearest median instrumented wall time, never the fastest.
    j = min(range(args.repeats), key=lambda n: abs(
        samples["full"][n]["generation_ms"] - medians["full"]["generation_ms"]))
    capture = captures[j]
    if args.output:
        print(export(capture, args.output), file=sys.stderr)
    print(json.dumps(dict(config=vars(args), precision=precision, attention=attention,
                          torch=str(torch.__version__), medians=medians, samples=samples,
                          representative_trial=j, profile=summarize(capture)), indent=2, allow_nan=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default="Qwen/Qwen3-0.6B")
    parser.add_argument("--device", choices=("cpu", "mps", "cuda"), default="mps")
    parser.add_argument("--length", type=int, default=128)
    parser.add_argument("--batch", type=int, default=1)
    parser.add_argument("--decode", type=int, default=16)
    parser.add_argument("--repeats", type=int, default=6)
    parser.add_argument("--offline", action="store_true")
    parser.add_argument("--output", help="parent directory for a representative capture")
    args = parser.parse_args()
    if min(args.length, args.batch, args.decode, args.repeats) < 1:
        parser.error("batch, length, decode and repeats must be positive")
    main(args)
