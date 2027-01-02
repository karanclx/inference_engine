"""Startup-only measurements using the actual decoder and an isolated scratch pool."""

from statistics import median
from time import perf_counter

import torch

from .batch_decoder import BatchDecoder, BatchInput
from .devices import synchronize
from .paged_cache import PagePool
from .scheduling_cost import SchedulingCost


def timed(call):
    start = perf_counter()
    call()
    return (perf_counter() - start) * 1000


def sample(call):
    call()
    return median(timed(call) for _ in range(5))


@torch.inference_mode()
def calibrate(runner, *, capacity, page, batch, step, attention, cpu=False, disk=False,
              directory=None, cuda_graphs=(), triton_tuning=None):
    if any(type(n) is not int or n < 1 for n in (page, capacity, batch)) or capacity % page:
        raise ValueError("expected positive batch and page-aligned KV capacity")
    if step is not None and (type(step) is not int or step < 1):
        raise ValueError("expected a positive prefill step")
    start = perf_counter()
    costs = SchedulingCost(page, step)
    size = min(capacity, max(page, 512 // page * page))
    if size < 2 or runner.context < 2:
        raise ValueError("scheduler calibration requires at least two tokens")
    probes = {1, min(2, batch), min(4, batch)}
    pool = PagePool(runner.model, size, page, prefix_cache=True, attention=attention,
                    triton_tuning=triton_tuning,
                    cuda_graphs=[b for b in cuda_graphs if b in probes and b * page <= size],
                    kv_cache_dtype=runner.kv_cache_dtype, cpu_kv_tokens=page if cpu else 0,
                    disk_kv_tokens=page if disk else 0, disk_kv_dir=directory if disk else None)
    # The private host is used only for the restore probe.
    host, pool.host = pool.host, None
    try:
        token = runner.tokenizer.encode(" hello", add_special_tokens=False)[0]

        def clear():
            while pool.prefix.idle:
                pool.free.append(pool.prefix.evict())

        def measure(b, length, keep=0):
            first, next_step = [], []
            for _ in range(4):
                if not keep:
                    clear()
                else:
                    while len(pool.prefix.edges) > keep // page:
                        pool.free.append(pool.prefix.evict())
                decoder = BatchDecoder(runner, [BatchInput([token] * length, 2, 0) for _ in range(b)], pool)
                try:
                    active = [True] * b
                    first.append(timed(lambda: decoder.step(active)))
                    next_step.append(timed(lambda: decoder.step(active)))
                finally:
                    decoder.close()
            return median(first[1:]), median(next_step[1:])

        for b in sorted(probes):
            limit = min(size // (page * b) * page - 1, runner.context - 1, 256)
            if limit < 1:
                continue
            costs.prefill[b], costs.decode[b] = {}, {}
            for length in sorted({min(n, limit) for n in (8, 16, 32, 64, 128, 256)}):
                prefill, decode = measure(b, length)
                costs.prefill[b][length] = prefill
                costs.decode[b][length] = decode

        # Probe a prefill tile rather than a single-token decode shape.
        suffix = min(16, size - 1, runner.context - 1)
        prefix = min(128, size - suffix - 1, runner.context - suffix - 1) // page * page
        if prefix:
            cold, _ = measure(1, suffix)
            measure(1, prefix)
            ids = [token] * (prefix + suffix)
            costs.lookup_ms = sample(lambda: [pool.prefix.local_tokens(ids) for _ in range(64)]) / 64
            warm, _ = measure(1, prefix + suffix, keep=prefix)
            costs.context_ms = max(0, warm - cold) / prefix
        if host:
            host._transfer([0], [0])

            def restore():
                host._transfer([0], [0], restore=True)
                synchronize(pool.layers[0].device)

            costs.host_ms = sample(restore)
            if host.disk:
                host.disk._write(0)
                costs.disk_ms = sample(lambda: host.disk._load(host.storage, [0], [0]))
    finally:
        if host:
            host.close()
    costs.startup_ms = (perf_counter() - start) * 1000
    return costs
