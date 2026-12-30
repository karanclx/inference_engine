"""Compare fresh and persistent SSD pools in pairs of real worker processes."""

import argparse
import json
from pathlib import Path
from statistics import median
import subprocess
import sys
from tempfile import TemporaryDirectory
from time import perf_counter


def worker(args):
    import torch
    from benchmark_host_kv import TEXTS, TorchRunner

    start = perf_counter()
    runner = TorchRunner.load(args.model, device=args.device, precision=args.precision,
                              scratch=True, local_files_only=args.offline, preallocate=True,
                              fuse_projections=True, kv_cache_dtype=args.kv_cache_dtype)
    tokens = runner.tokenizer.encode(" ".join(TEXTS))
    body = (tokens * (1 + 256 // len(tokens)))[:256]
    rows = [[100 + i] + body for i in range(args.documents)]
    result = dict(torch=str(torch.__version__), load_ms=(perf_counter() - start) * 1000)
    with torch.inference_mode():
        # Warm the same kernels in a separate pool with unrelated tokens.
        run(runner, [[120] + body], args, False)
        for mode in args.worker.split(","):
            result[mode] = run(runner, rows, args, mode != "temporary")
    print(json.dumps(result, allow_nan=False))


def run(runner, rows, args, persist):
    import torch
    from inference_engine.paged_cache import PagePool, PagedKVCache

    start = perf_counter()
    pool = PagePool(runner.model, 272, 16, prefix_cache=True, cpu_kv_tokens=512,
                    disk_kv_tokens=256 * args.documents, disk_kv_dir=args.disk_dir, persist_kv=persist,
                    async_kv=True, async_disk=True, kv_prefetch=True,
                    kv_cache_dtype=args.kv_cache_dtype, attention=args.attention)
    host = pool.host
    disk = host.disk
    opened = perf_counter()
    predictions = []
    try:
        for i, ids in enumerate(rows):
            cache = PagedKVCache(pool, [len(ids)])
            try:
                suffix = cache.match([ids])
                if i + 1 < len(rows):
                    pool.prefetch(rows[i + 1])
                x = torch.tensor(suffix, device=runner.device)
                logits = runner.model(x, use_cache=True, past_key_values=cache, logits_to_keep=1).logits.cpu()
                if not torch.isfinite(logits).all():
                    raise AssertionError("nonfinite logits")
                predictions.append(logits[0, -1].argmax().item())
            finally:
                cache.close()
        host.drain()
        if disk.errors or host.transfers.failed or host.io.failed or disk.available != disk.count:
            raise AssertionError("disk failure or unreleased pages")
    finally:
        host.close()
    end = perf_counter()
    return dict(init_ms=(opened - start) * 1000, requests_ms=(end - opened) * 1000,
                total_ms=(end - start) * 1000, predictions=predictions,
                recovered=disk.persistent.recovered if persist else 0,
                reused=pool.prefix.reused_tokens, pages_written=disk.written,
                pages_read=disk.read, prefetched=host.io.completed, nocache=int(disk.nocache))


def benchmark(args):
    samples = {mode: [] for mode in ("temporary", "cold", "warm")}
    loads = []
    for i in range(args.repeats):
        with TemporaryDirectory(dir=args.disk_dir) as directory:
            for phase in ("cold", "warm"):
                modes = ["temporary", phase]
                if (i + int(phase == "warm")) % 2:
                    modes.reverse()
                cmd = [sys.executable, str(Path(__file__).resolve()), *sys.argv[1:],
                       "--disk-dir", directory, "--worker", ",".join(modes)]
                result = json.loads(subprocess.check_output(cmd, text=True))
                loads.append(result["load_ms"])
                for mode in modes:
                    sample = result[mode]
                    if sample["predictions"] != result["temporary"]["predictions"]:
                        raise AssertionError("prefix predictions differ")
                    if mode == "warm" and (sample["recovered"] != 16 * args.documents
                                            or sample["reused"] != 256 * args.documents):
                        raise AssertionError(f"incomplete recovery {sample}")
                    if mode != "warm" and (sample["recovered"] or sample["reused"]):
                        raise AssertionError("unexpected cold hit")
                    samples[mode].append(sample)
    medians = {k: {field: median(row[field] for row in trials)
                   for field in trials[0] if field != "predictions"} for k, trials in samples.items()}
    print(json.dumps(dict(config=vars(args), torch=result["torch"], model_load_ms=loads,
                          medians=medians, samples=samples), indent=2, allow_nan=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default="Qwen/Qwen3-0.6B")
    parser.add_argument("--device", choices=("cpu", "mps"), default="mps")
    parser.add_argument("--kv-cache-dtype", choices=("auto", "int8"), default="auto")
    parser.add_argument("--documents", type=int, default=6)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--disk-dir")
    parser.add_argument("--offline", action="store_true")
    parser.add_argument("--worker", help=argparse.SUPPRESS)
    args = parser.parse_args()
    if not 1 <= args.documents <= 128:
        parser.error("choose between 1 and 128 documents")
    if args.repeats < 1:
        parser.error("positive repeat count required")
    args.precision = "fp16" if args.device == "mps" else "fp32"
    args.attention = "metal-decode" if args.device == "mps" else "torch"
    if args.worker:
        worker(args)
    else:
        benchmark(args)
