"""Per-run recovery policy for optimistic paged admission."""

from dataclasses import dataclass

from tokenizers.decoders import DecodeStream

from inference_engine.disk_kv import DiskSnapshot


@dataclass
class Checkpoint:
    tokens: list[int]
    decoder: DecodeStream
    slots: list[int] | DiskSnapshot | None = None


class Preemption:
    """Preserve FIFO order. Rebuild victims only when they can finish safely."""

    def __init__(self, provider):
        self.provider = provider
        self.pool = provider.pool
        self.paused = {}

    def discard(self, job):
        saved = self.paused.pop(job)
        if saved.slots is not None:
            self.pool.host.discard(saved.slots)

    def close(self):
        for job in list(self.paused):
            self.discard(job)

    def protect_decode(self, jobs, decode, keep, waiting, partial):
        """Make room before any writes, including simultaneous page crossings."""
        for job in list(self.paused):
            if not job.active:
                self.discard(job)
        if decode is None:
            return partial
        cache = decode.cache
        cache.retire(keep)
        growth = {i: self.pool.pages(cache.lengths[i] + 1) - len(cache.tables[i])
                  for i in keep}
        needed = sum(growth.values())
        if partial is not None:
            # A partial owns private suffix pages but has emitted no output.
            # Drop it first if older rows would crowd out its remaining prompt.
            remaining = self.pool.pages(partial.cache.prompts[0]) - len(partial.cache.tables[0])
            if needed + remaining > self.pool.available:
                partial.close()
                partial = None
                self.provider.prefill_restarts += 1

        victims = []
        while needed > self.pool.available:
            # A single request must fit the pool, as checked at submission.
            i = keep.pop()
            slots = self.pool.host.spill(cache.tables[i], cache.lengths[i]) if self.pool.host else None
            self.paused[jobs[i]] = Checkpoint(decode.history[i], decode.decoders[i], slots)
            victims.append(jobs[i])
            needed -= growth[i]
            cache.release_row(i)
            self.provider.preemptions += 1
        waiting[:0] = reversed(victims)
        return partial

    def candidates(self, jobs, n):
        """Bound new prefills by reclaimable pages after this tick's decode."""
        head = jobs[n]
        if head in self.paused:
            # Reserve future growth for the survivors and one victim to avoid
            # repeatedly replaying the same prefix at the next page boundary.
            required = sum(self.pool.pages(len(j.row.ids) + j.row.limit - 1)
                           for j in jobs[:n + 1])
            return [head] if required <= self.pool.count else []
        available = self.pool.available
        for i in range(n, len(jobs)):
            available -= self.pool.pages(len(jobs[i].row.ids))
            if available < 0 or jobs[i] in self.paused:
                return jobs[n:i]
        return jobs[n:]
