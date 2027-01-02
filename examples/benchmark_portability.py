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


def compare(runner, args, length, tuning=None):
    tokens = runner.tokenizer.encode("The ocean absorbs heat from the atmosphere. ",
                                     add_special_tokens=False)
    rows = [BatchInput((tokens * (1 + (length + i) // len(tokens)))[i:i + length],
                       args.steps + 1, 0) for i in range(args.batch)]
    capacity = args.batch * ((length + args.steps + 15) // 16) * 16
    report = {}
    if tuning is not None:
        pools = {"fixed": PagePool(runner.model, capacity, 16, attention="triton"),
                 "tuned": PagePool(runner.model, capacity, 16, attention="triton", triton_tuning=tuning)}
    elif args.graph_compare:
        from inference_engine.cuda_graphs import DecodeGraphs

        pools = {name: PagePool(runner.model, capacity, 16, attention=args.graph_compare)
                 for name in ("eager", "staged" if args.stage_only else "graph")}
        candidate = list(pools.values())[1]
        synchronize(runner.device)
        if runner.device.type == "cuda":
            before = torch.cuda.memory_allocated(runner.device)
        start = perf_counter()
        graphs = DecodeGraphs(candidate, [args.batch], capture=not args.stage_only)
        candidate.graphs = graphs
        synchronize(runner.device)
        report["setup_ms"] = round((perf_counter() - start) * 1000, 3)
        report["shapes"] = len(graphs.shapes)
        if runner.device.type == "cuda":
            report["setup_allocated_bytes"] = torch.cuda.memory_allocated(runner.device) - before
    else:
        pools = {name: PagePool(runner.model, capacity, 16, attention=name)
                 for name in args.backends}
    samples = {name: [] for name in pools}
    for iteration in range(args.repeats + 1):
        for name in (list(pools) if iteration % 2 else list(reversed(pools))):
            result = trial(runner, pools[name], rows, args.steps)
            if iteration:
                samples[name].append(result)
        if not iteration and args.graph_compare:
            warm = (graphs.replays, graphs.staged, graphs.fallbacks)
    if args.graph_compare:
        report.update(replays=graphs.replays - warm[0], staged_steps=graphs.staged - warm[1],
                      fallbacks=graphs.fallbacks - warm[2])
        if not report["replays"] and not report["staged_steps"]:
            raise RuntimeError("all steps ran eagerly, shorten the context or use Triton")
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
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--autotune-triton", metavar="DIR",
                       help="compare fixed and tuned Triton decode on the same model")
    group.add_argument("--graph-compare", choices=("sdpa", "triton"),
                       help="compare eager and graph decode on the same backend")
    parser.add_argument("--stage-only", action="store_true",
                        help="diagnose static input handling without recording CUDA graphs")
    group.add_argument("--backends", nargs=2, choices=("torch", "sdpa", "triton"),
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
    if args.graph_compare or args.autotune_triton:
        args.backends = ()
    if args.stage_only and not args.graph_compare:
        parser.error("--stage-only requires --graph-compare")
    if args.graph_compare and not args.stage_only and device.type != "cuda":
        parser.error("graph replay requires CUDA, use --stage-only for a diagnostic")
    if ("triton" in args.backends or args.graph_compare == "triton" or args.autotune_triton) and device.type != "cuda":
        parser.error("Triton benchmarking requires NVIDIA CUDA")
    runner = TorchRunner.load(args.model, device=device, precision=args.precision,
                              scratch=True, preallocate=True, fuse_projections=True,
                              local_files_only=args.offline)
    if max(args.lengths) + args.steps > runner.context:
        parser.error("workload exceeds model context")
    tuning = setup = None
    if args.autotune_triton:
        from inference_engine.triton_tuning import tune_model

        capacity = args.batch * ((max(args.lengths) + args.steps + 15) // 16) * 16
        synchronize(device)
        start = perf_counter()
        tuning, hit = tune_model(runner, args.autotune_triton, 16, capacity, args.batch, ())
        synchronize(device)
        setup = dict(cache_hit=hit, ms=round((perf_counter() - start) * 1000, 3),
                     choices=[dict(batch=b, bucket=k, **c._asdict()) for (b, k), c in tuning.items()])
    print(json.dumps(dict(config=vars(args), tuning=setup, device=str(device), torch=torch.__version__,
                          cuda=torch.version.cuda,
                          gpu=torch.cuda.get_device_name(device) if device.type == "cuda" else None,
                          results={n: compare(runner, args, n, tuning) for n in args.lengths}), indent=2))


if __name__ == "__main__":
    main()
