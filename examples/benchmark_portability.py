"""Compare paged attention backends on one resident model, with fixed token counts."""

import argparse
import json
from statistics import median
from time import perf_counter

import torch

from inference_engine.batch_decoder import BatchDecoder, BatchInput
from inference_engine.devices import device_name, resolve_device, synchronize
from inference_engine.paged_cache import PagePool
from inference_engine.torch_runner import TorchRunner


@torch.inference_mode()
def trial(runner, pool, rows, steps):
    batch = BatchDecoder(runner, rows, pool, remember=True)
    active = [True] * len(rows)
    try:
        synchronize(runner.device)
        if runner.device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(runner.device)
            baseline = torch.cuda.memory_allocated(runner.device)
        start = perf_counter()
        batch.step(active)
        synchronize(runner.device)
        first = perf_counter()
        for _ in range(steps):
            batch.step(active)
        synchronize(runner.device)
        end = perf_counter()
        peak = None
        if runner.device.type == "cuda":
            peak = torch.cuda.max_memory_allocated(runner.device) - baseline
        return (first - start) * 1000, (end - first) * 1000 / steps, batch.history, peak
    finally:
        batch.close()
        if pool.available != pool.count:
            raise RuntimeError("leaked pages")


def compare(runner, args, length):
    tokens = runner.tokenizer.encode("The ocean absorbs heat from the atmosphere. ",
                                     add_special_tokens=False)
    rows = [BatchInput((tokens * (1 + (length + i) // len(tokens)))[i:i + length],
                       args.steps + 1, 0) for i in range(args.batch)]
    capacity = args.batch * ((length + args.steps + 15) // 16) * 16
    pools = {name: PagePool(runner.model, capacity, 16, attention=name)
             for name in args.backends}
    samples = {name: [] for name in pools}
    for iteration in range(args.repeats + 1):
        for name in (list(pools) if iteration % 2 else list(reversed(pools))):
            result = trial(runner, pools[name], rows, args.steps)
            if iteration:
                samples[name].append(result)
    report = {}
    for name, runs in samples.items():
        decode = median(r[1] for r in runs)
        report[name] = dict(first_ms=round(median(r[0] for r in runs), 3),
                            step_ms=round(decode, 3), decode_tok_s=round(1000 * args.batch / decode, 2))
        if runner.device.type == "cuda":
            report[name]["peak_extra_bytes"] = max(r[3] for r in runs)
    report["matching_sequences"] = sum(
        x == y for a, b in zip(*samples.values(), strict=True)
        for x, y in zip(a[2], b[2], strict=True))
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", type=device_name, default="auto")
    parser.add_argument("--backends", nargs=2, choices=("torch", "sdpa", "triton"),
                        default=["torch", "sdpa"], help="baseline followed by candidate")
    parser.add_argument("--model", default="Qwen/Qwen3-0.6B")
    parser.add_argument("--offline", action="store_true")
    parser.add_argument("--precision", choices=("fp32", "fp16", "int4"), default="fp16")
    parser.add_argument("--lengths", nargs="+", type=int, default=[64, 256])
    parser.add_argument("--batch", type=int, default=2)
    parser.add_argument("--steps", type=int, default=8)
    parser.add_argument("--repeats", type=int, default=5)
    args = parser.parse_args()
    if min(*args.lengths, args.batch, args.steps, args.repeats) < 1:
        parser.error("sizes and counts must be positive")
    device = resolve_device(args.device)
    if args.backends[0] == args.backends[1]:
        parser.error("choose two different backends")
    if "triton" in args.backends and device.type != "cuda":
        parser.error("Triton benchmarking requires NVIDIA CUDA")
    runner = TorchRunner.load(args.model, device=device, precision=args.precision,
                              scratch=True, preallocate=True, fuse_projections=True,
                              local_files_only=args.offline)
    if max(args.lengths) + args.steps > runner.context:
        parser.error("workload exceeds model context")
    print(json.dumps(dict(config=vars(args), device=str(device), torch=torch.__version__,
                          cuda=torch.version.cuda,
                          gpu=torch.cuda.get_device_name(device) if device.type == "cuda" else None,
                          results={n: compare(runner, args, n) for n in args.lengths}), indent=2))


if __name__ == "__main__":
    main()
