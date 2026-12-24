"""Decode-first token scheduling for paged continuous batches."""

import asyncio

from inference_engine.batch_decoder import BatchDecoder


def group_size(waiting, budget):
    """Charge left padding too. A zero result requests one partial row."""
    width = count = 0
    for job in waiting:
        width = max(width, len(job.row.ids))
        if width * (count + 1) > budget:
            break
        count += 1
    return count


async def run_budgeted(provider, jobs):
    """Jobs stay ordered as decoding rows, one optional partial, then FIFO.

    Keep every admitted job in the caller's list for error propagation.
    Each iteration has one batched decode and at most one prefill forward.
    """
    decode = partial = None
    try:
        while jobs:
            n = len(decode.rows) if decode else 0
            if partial and not jobs[n].active:
                partial.close()
                partial = None
            waiting = [job for job in jobs[n:] if job.active]
            keep = [i for i in range(n) if jobs[i].active]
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
            count = provider._page_count([j.row for j in jobs])
            if count:
                jobs.extend(provider._pending.popleft() for _ in range(count))
                provider.batch_sizes[count] += 1
                provider.refilled_rows += count

            used = n
            if decode:
                await provider._step(decode, jobs[:n])
            if n < len(jobs) and jobs[n].active:
                budget = provider.max_step_tokens - used
                size = 0 if partial else group_size(jobs[n:], budget)
                if partial is None:
                    rows = [j.row for j in jobs[n:n + (size or 1)]]
                    partial = BatchDecoder(provider.runner, rows, provider.pool)
                if size:
                    await provider._step(partial, jobs[n:n + size])
                    used += size * max(
                        len(row.ids) - start for row, start in
                        zip(partial.rows, partial.cache.starts, strict=True)
                    )
                    ready = True
                else:
                    provider.forward_sizes[1] += 1
                    cost, steps = await asyncio.to_thread(partial.prompt_step, budget)
                    used += cost
                    ready = steps is not None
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
        if decode:
            decode.close()
