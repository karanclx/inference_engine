"""Bounded CPU storage for reusable prefixes and private preemption snapshots."""

import torch

from inference_engine.prefix_cache import PrefixCache


class HostKV:
    """One worker owns the host free list, prefix trie and device page pool.

    Prefix entries have independent host page IDs. Private snapshots never
    enter the trie and cannot be evicted until their scheduler releases them.
    """

    def __init__(self, pool, capacity):
        self.size = pool.size
        self.count = capacity // self.size
        self.free = list(reversed(range(self.count)))
        self.prefix = PrefixCache(self.size)
        self.device = pool.layers + [s for s in pool.scales if s is not None]
        self.storage = [torch.empty((self.count, *x.shape[1:]), dtype=x.dtype, device="cpu")
                        for x in self.device]
        self.reserved_bytes = sum(x.nbytes for x in self.storage)
        self.written = self.restored = self.hits = 0
        self.snapshots = self.resumes = self.fallbacks = 0

    @property
    def available(self):
        return len(self.free) + len(self.prefix.idle)

    def _allocate(self, count):
        if count > self.available:
            raise ValueError("CPU KV pool exhausted")
        for _ in range(count - len(self.free)):
            self.free.append(self.prefix.evict())
        return [self.free.pop() for _ in range(count)]

    @torch.inference_mode()
    def _transfer(self, pages, slots, *, restore=False):
        """Coalesce contiguous runs. Finish copies before recycling either side."""
        if len(pages) != len(slots):
            raise ValueError("unpaired CPU and device pages")
        start = 0
        while start < len(pages):
            end = start + 1
            while (end < len(pages) and pages[end] == pages[end - 1] + 1
                   and slots[end] == slots[end - 1] + 1):
                end += 1
            device = slice(pages[start], pages[end - 1] + 1)
            host = slice(slots[start], slots[end - 1] + 1)
            for x, y in zip(self.device, self.storage, strict=True):
                if restore:
                    x[device].copy_(y[host])
                else:
                    y[host].copy_(x[device])
            start = end
        if restore:
            self.restored += len(pages)
        else:
            self.written += len(pages)

    def backup(self, ids, adapter, table):
        """Write through only missing complete pages, root first."""
        count = min(len(ids) // self.size, self.available)
        if not count:
            return
        tokens = ids[:count * self.size]
        slots = self.prefix.acquire(tokens, adapter, complete=True)
        try:
            reused = len(slots)
            if reused < count:
                added = self._allocate(count - reused)
                slots.extend(added)
                self._transfer(table[reused:count], added)
                self.prefix.publish(tokens, slots, reused, self.free, adapter)
        finally:
            self.prefix.release(slots, self.free)

    def promote(self, pool, ids, adapter, table):
        """Restore the suffix after the device hit and publish it for sharing."""
        slots = self.prefix.acquire(ids, adapter)
        try:
            start = len(table)
            if len(slots) <= start:
                return
            end = len(slots) * self.size
            pool.grow([table], [end])
            self._transfer(table[start:], slots[start:], restore=True)
            pool.prefix.publish(ids[:end], table, start, pool.free, adapter)
            self.hits += 1
            pool.prefix.hits += int(start == 0)
            pool.prefix.reused_tokens += end - start * self.size
        finally:
            self.prefix.release(slots, self.free)

    def spill(self, pages):
        if len(pages) > self.available:
            self.fallbacks += 1
            return None
        slots = self._allocate(len(pages))
        try:
            self._transfer(pages, slots)
        except BaseException:
            self.free.extend(slots)
            raise
        self.snapshots += 1
        return slots

    def resume(self, pages, slots):
        self._transfer(pages, slots, restore=True)
        self.resumes += 1
