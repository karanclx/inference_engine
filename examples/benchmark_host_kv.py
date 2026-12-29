"""Compare a fixed paged device cache with and without a host KV tier."""

import argparse
import asyncio
import json
from statistics import median
from time import perf_counter

import torch

from benchmark_precision import TEXTS
from inference_engine import InferenceEngine, InferenceRequest, ModelRegistry, ModelSpec
from inference_engine.paged_cache import PagePool, PagedKVCache
from inference_engine.providers.continuous import ContinuousBatchProvider
from inference_engine.torch_runner import TorchRunner


def stats(pool):
    host = pool.host
    if pool.available != pool.count or (host and host.available != host.count):
        raise AssertionError("leaked KV pages")
    return dict(device_bytes=pool.reserved_bytes, host_bytes=host.reserved_bytes if host else 0,
                reused_tokens=pool.prefix.reused_tokens, device_evictions=pool.prefix.evictions,
                host_hits=host.hits if host else 0, written_pages=host.written if host else 0,
                restored_pages=host.restored if host else 0,
                host_evictions=host.prefix.evictions if host else 0)


@torch.inference_mode()
def prefixes(runner, args, rows, mode, **options):
    host = mode == "tiered"
    extra = 2 * args.length if mode == "larger_device" else 0
    pool = PagePool(runner.model, args.length + 16 + extra, 16, prefix_cache=True,
                    attention=args.attention, kv_cache_dtype=args.kv_cache_dtype,
                    cpu_kv_tokens=2 * args.length if host else 0, **options)
    logits, elapsed = [], []
    started = perf_counter()
    for index, ids in enumerate(rows):
        cache = PagedKVCache(pool, [len(ids)])
        try:
            if args.device == "mps":
                torch.mps.synchronize()
            start = perf_counter()
            suffix = cache.match([ids])
            if pool.kv_prefetch and index + 1 < len(rows):
                pool.prefetch(rows[index + 1])
            x = torch.tensor(suffix, device=runner.device)
            y = runner.model(x, past_key_values=cache, use_cache=True, logits_to_keep=1).logits
            if args.device == "mps":
                torch.mps.synchronize()
            elapsed.append((perf_counter() - start) * 1000)
            logits.append(y[0, -1].cpu())
        finally:
            cache.close()
    if pool.host:
        pool.host.drain()
    drained = (perf_counter() - started) * 1000
    metrics = dict(total_ms=sum(elapsed), later_ms=median(elapsed[2:]), **stats(pool))
    if options:
        metrics.update(drained_ms=drained, **transfer_stats(pool.host))
    if pool.host:
        pool.host.close()
    return torch.stack(logits), metrics


def transfer_stats(host):
    queue = host.transfers
    if queue and (queue.failed or queue.pending):
        raise AssertionError("unfinished or failed KV copies")
    result = dict(stalls=queue.stalls if queue else 0, dropped=queue.dropped if queue else 0,
                  skipped_pages=host.policy.skipped_pages, skipped_spills=host.policy.skipped_snapshots)
    if disk := host.disk:
        if disk.available != disk.count:
            raise AssertionError("leaked disk KV slots")
        result.update(nocache=int(disk.nocache), disk_hits=disk.hits, disk_written=disk.written, disk_read=disk.read,
                      disk_bytes=disk.count * disk.page_bytes, disk_errors=disk.errors,
                      disk_resumes=disk.resumes, disk_evictions=disk.prefix.evictions)
        if disk.queue:
            if disk.queue.pending or disk.queue.failed:
                raise AssertionError("unfinished or failed disk transfer")
            result.update({f"io_{name}": getattr(disk.queue, name)
                           for name in ("submitted", "dropped", "prefetches", "completed", "waits")})
        if disk.errors:
            raise AssertionError("disk KV I/O failure")
    if host.feedback:
        host.feedback.collect()
        result.update({key: getattr(host.feedback, key) for key in (
            "demand", "prefill_ms", "read_ms", "write_ms", "probes", "bypassed")})
    return result


async def pressure(runner, args, mode, **options):
    host = mode == "tiered"
    large = mode == "larger_device"
    host_budget = options.pop("cpu_kv_tokens", 160 if host else 0)
    provider = ContinuousBatchProvider(
        runner, max_batch_size=2, wait_ms=100, page_size=16, max_step_tokens=160,
        max_batch_tokens=320 if large else 160, prefix_cache=True, preempt=True, attention=args.attention,
        cpu_kv_tokens=host_budget, **options,
    )
    engine = InferenceEngine(ModelRegistry([ModelSpec("local", "local", runner.name, 40)]),
                             {"local": provider})
    requests = [InferenceRequest("local", word * 65) for word in (" bird", " tree")]
    if any(len(runner.tokenizer.encode(r.prompt)) != 65 for r in requests):
        raise ValueError("pressure workload requires 65-token prompts")
    start = perf_counter()
    replies = await asyncio.gather(*(engine.infer(request) for request in requests))
    await provider._worker
    elapsed = 1000 * (perf_counter() - start)
    expected = 0 if large else 1
    if provider.preemptions != expected or provider.resumptions != expected:
        raise AssertionError("unexpected preemption count")
    metrics = dict(total_ms=elapsed, replay=provider.recomputed_tokens, **stats(provider.pool))
    if options:
        metrics.update(transfer_stats(provider.pool.host))
    if provider.pool.host:
        provider.pool.host.close()
    return [r.output for r in replies], metrics


async def main(args):
    args.attention = "metal-decode" if args.device == "mps" else "torch"
    args.precision = "fp16" if args.device == "mps" else "fp32"
    runner = TorchRunner.load(args.model, device=args.device, precision=args.precision,
                              scratch=True, local_files_only=args.offline, preallocate=True,
                              fuse_projections=True, kv_cache_dtype=args.kv_cache_dtype)
    runner.eos.clear()  # Keep decode workload constant across implementations.
    tokens = runner.tokenizer.encode(" ".join(TEXTS))
    streams = [[i + 100] + (tokens * (1 + args.length // len(tokens)))[:args.length]
               for i in range(6)]
    output = {}
    for name, order in (("hot", [0] * 6), ("alternating", [0, 1] * 3),
                        ("miss", list(range(6))), ("preempt", None)):
        samples = {"device": [], "tiered": [], "larger_device": []}
        matches = {"tiered": 0, "larger_device": 0}
        for i in range(args.repeats + 1):
            results = {}
            modes = list(samples)
            offset = i % len(modes)
            for mode in modes[offset:] + modes[:offset]:
                host = mode == "tiered"
                if order is None:
                    result, metrics = await pressure(runner, args, mode)
                else:
                    result, metrics = prefixes(runner, args, [streams[j] for j in order], mode)
                    expected = 4 if name == "alternating" and host else 0
                    if metrics["host_hits"] != expected:
                        raise AssertionError(f"unexpected host hits: {metrics}")
                results[mode] = result
                if i:
                    samples[mode].append(metrics)
            if order is None:
                # The larger pool never splits the batch. Its FP reduction order
                # can differ from both preempting paths, especially with INT8 KV.
                if results["tiered"] != results["device"]:
                    raise AssertionError("offload versus recomputation output mismatch")
                if i:
                    for mode in matches:
                        matches[mode] += sum(x == y for x, y in zip(
                            results["device"], results[mode], strict=True))
            else:
                a = results["device"]
                if not all(torch.isfinite(r).all() for r in results.values()):
                    raise AssertionError("nonfinite logits")
                if any(not torch.equal(a.argmax(-1), r.argmax(-1)) for r in results.values()):
                    raise AssertionError("prefix prediction mismatch")
        medians = {k: {field: median(r[field] for r in trials) for field in trials[0]}
                   for k, trials in samples.items()}
        output[name] = dict(medians=medians, samples=samples)
        if order is None:
            output[name]["completion_matches_vs_device"] = dict(total=2 * args.repeats, **matches)
    print(json.dumps(dict(config=vars(args), torch=torch.__version__, results=output), indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default="Qwen/Qwen3-0.6B")
    parser.add_argument("--device", choices=["cpu", "mps"], default="mps")
    parser.add_argument("--kv-cache-dtype", choices=["auto", "int8"], default="auto")
    parser.add_argument("--length", type=int, default=256)
    parser.add_argument("--repeats", type=int, default=6)
    parser.add_argument("--offline", action="store_true")
    args = parser.parse_args()
    if args.length < 16 or args.length % 16 or args.repeats < 1:
        parser.error("use a positive multiple of 16 for length and positive repeats")
    asyncio.run(main(args))
