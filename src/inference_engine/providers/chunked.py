"""Decode-first token scheduling for paged continuous batches."""

import asyncio
from time import perf_counter

from inference_engine.batch_decoder import BatchDecoder
from inference_engine.providers.packing import group_size
from inference_engine.providers.preemption import Preemption


async def run_budgeted(provider, jobs):
    """Jobs stay ordered as decoding rows, one optional partial, then FIFO.

    Keep every admitted job in the caller's list for error propagation.
    Each iteration has one batched decode and at most one prefill forward.
    """
    recovery = Preemption(provider) if provider.preempt else None
    decode = partial = None
    try:
        while jobs:
            n = len(decode.rows) if decode else 0
            if partial and not jobs[n].active:
                partial.close()
                partial = None
            waiting = [job for job in jobs[n:] if job.active]
            keep = [i for i in range(n) if jobs[i].active]
            if recovery:
                if provider.pool.host and decode and len(keep) > provider.pool.available:
                    # Only a possible spill needs to move off the event loop.
                    partial = await asyncio.to_thread(
                        recovery.protect_decode, jobs, decode, keep, waiting, partial
                    )
                else:
                    partial = recovery.protect_decode(jobs, decode, keep, waiting, partial)
            if len(keep) != n:
                merged = None
                if keep:
                    merged = await asyncio.to_thread(BatchDecoder.merge, [(decode, i) for i in keep])
                decode.close()
                decode = merged
            # A cancellation during compaction must leave its row aligned
            # until the next tick. Never filter the merged rows a second time.
            jobs[:] = [jobs[i] for i in keep] + waiting
            if any(not job.active for job in jobs):
                continue
            if not jobs:
                return
            n = len(keep)
            count = 0
            if not recovery or not recovery.paused:
                count = provider._page_count([j.row for j in jobs])
            if count:
                jobs.extend(provider._pending.popleft() for _ in range(count))
                provider.batch_sizes[count] += 1
                provider.refilled_rows += count

            if provider.admission and provider.admission.simulator:
                for position, job in enumerate(jobs):
                    if job in provider.admission.live:
                        provider.admission.live[job].position = position
            if decode and (not recovery or not recovery.paused):
                provider._prefetch(jobs[n + int(partial is not None):])
            used = n
            if decode:
                await provider._step(decode, jobs[:n])
            if n < len(jobs) and jobs[n].active:
                budget = provider.max_step_tokens - used
                if provider.slo and decode:
                    budget = min(budget, provider.slo.budget)
                    if provider.scheduling_cost:
                        budget = provider.scheduling_cost.budget(
                            budget, n, max(decode.prefix_length(i) for i in range(n)),
                            provider.slo.targets.gap_ms, len(jobs) - n)
                size = 0
                if partial is None:
                    candidates = recovery.candidates(jobs, n) if recovery else jobs[n:]
                    if not candidates:
                        provider.peak_step_tokens = max(provider.peak_step_tokens, used)
                        continue
                    saved = recovery.paused.get(jobs[n]) if recovery else None
                    if saved is None:
                        size = group_size(candidates, budget)
                    rows = [j.row for j in candidates[:size or 1]]
                    partial = BatchDecoder(provider.runner, rows, provider.pool,
                                           remember=provider.preempt)
                    if saved:
                        partial.restore(saved)
                if not decode and (not recovery or not recovery.paused):
                    provider._prefetch(jobs[n + (size or 1):], batch=partial)
                if size:
                    await provider._step(partial, jobs[n:n + size])
                    used += size * max(
                        len(row.ids) - start for row, start in
                        zip(partial.rows, partial.cache.starts, strict=True)
                    )
                    ready = True
                else:
                    provider.forward_sizes[1] += 1
                    start = perf_counter() if provider.admission else None
                    cost, steps = await asyncio.to_thread(partial.prompt_step, budget)
                    if provider.admission:
                        provider.admission.record([jobs[n]], (perf_counter() - start) * 1000,
                                                  prefill_tokens=cost)
                        if provider.admission.simulator and steps is None and jobs[n] in provider.admission.live:
                            provider.admission.live[jobs[n]].prompt = len(jobs[n].row.ids) - partial.cache.length
                    used += cost
                    ready = steps is not None
                    if partial.replay_ids is not None:
                        # The very last input is a normal, previously pending decode.
                        provider.recomputed_tokens += cost - int(ready)
                        if ready:
                            recovery.discard(jobs[n])
                            provider.resumptions += 1
                    if ready:
                        provider._publish(jobs[n:n + 1], steps)
                    else:
                        provider.partial_prefills += 1
                if ready:
                    if decode is None:
                        decode = partial
                    else:
                        sources = [(decode, i) for i in range(n)]
                        sources.extend((partial, i) for i in range(len(partial.rows)))
                        merged = await asyncio.to_thread(BatchDecoder.merge, sources)
                        decode.close()
                        partial.close()
                        decode = merged
                    partial = None
            provider.peak_step_tokens = max(provider.peak_step_tokens, used)
    finally:
        if partial:
            partial.close()
        if recovery:
            recovery.close()
        if decode:
            decode.close()
