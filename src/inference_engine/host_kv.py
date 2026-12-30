"""Bounded CPU storage for reusable prefixes and private preemption snapshots."""

from time import perf_counter

import torch

from inference_engine.disk_kv import DiskKV, DiskSnapshot
from inference_engine.kv_policy import OffloadPolicy
from inference_engine.kv_transfers import LayerTransfer, TransferQueue
from inference_engine.prefix_cache import PrefixCache


class HostKV:
    """One worker owns the host free list, prefix trie and device page pool.

    Prefix entries have independent host page IDs. Private snapshots never
    enter the trie and cannot be evicted until their scheduler releases them.
    """

    def __init__(self, pool, capacity, *, async_kv=False, policy="always", min_tokens=0,
                 disk_tokens=0, disk_dir=None, async_disk=False, namespace=None):
        self.size = pool.size
        self.count = capacity // self.size
        self.policy = OffloadPolicy(policy, self.count, self.size, min_tokens)
        self.feedback = self.policy.feedback
        self.transfers = TransferQueue(pool.layers[0].device) if async_kv else None
        self.layers = len(pool.layers)
        self.free = list(reversed(range(self.count)))
        self.device = pool.layers + [s for s in pool.scales if s is not None]
        self.storage = [torch.empty((self.count, *x.shape[1:]), dtype=x.dtype, device="cpu")
                        for x in self.device]
        self.reserved_bytes = sum(x.nbytes for x in self.storage)
        self.disk = (DiskKV(self.storage, self.size, disk_tokens, disk_dir,
                            asynchronous=async_disk, namespace=namespace)
                     if disk_tokens else None)
        self.io = self.disk.queue if self.disk else None
        self.prefix = PrefixCache(self.size, self.disk.prefix if self.disk else None)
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
    def _transfer(self, pages, slots, *, restore=False, layer=None, storage=None):
        """Coalesce contiguous runs. Finish copies before recycling either side."""
        if len(pages) != len(slots):
            raise ValueError("unpaired CPU and device pages")
        if self.feedback and layer is None:
            started = perf_counter()
        storage = self.storage if storage is None else storage
        indices = range(len(self.device)) if layer is None else range(layer, len(self.device), self.layers)
        start = 0
        while start < len(pages):
            end = start + 1
            while (end < len(pages) and pages[end] == pages[end - 1] + 1
                   and slots[end] == slots[end - 1] + 1):
                end += 1
            device = slice(pages[start], pages[end - 1] + 1)
            host = slice(slots[start], slots[end - 1] + 1)
            for index in indices:
                x, y = self.device[index], storage[index]
                if restore:
                    x[device].copy_(y[host])
                else:
                    y[host].copy_(x[device])
            start = end
        if layer is not None or storage is not self.storage:
            return
        if self.feedback:
            self.feedback.copied(restore, len(pages), perf_counter() - started)
        if restore:
            self.restored += len(pages)
        else:
            self.written += len(pages)

    def drain(self):
        if self.transfers:
            self.transfers.poll(drain=True)
        if self.io:
            self.io.poll(drain=True)
        if self.feedback:
            self.feedback.collect()

    def close(self):
        try:
            if self.transfers:
                self.transfers.close()
        finally:
            if self.disk:
                self.disk.close()

    def discard(self, slots):
        if isinstance(slots, DiskSnapshot):
            self.disk.free.extend(slots.slots)
            self.disk.private_pages -= len(slots.slots)
        else:
            self.free.extend(slots)

    def backup(self, ids, adapter, table, *, device_hit=0):
        """Write through only missing complete pages, root first."""
        queue = self.transfers
        if queue:
            queue.poll()
            if len(queue.pending) >= queue.limit:
                queue.dropped += 1
                return
        if self.io:
            self.io.poll()
        count = self.policy.admit(ids, adapter, min(len(ids) // self.size, self.available),
                                  device_hit=device_hit, free=len(self.free),
                                  busy=bool(queue and len(queue.pending) >= queue.limit // 2))
        if not count:
            return
        tokens = ids[:count * self.size]
        slots = self.prefix.acquire(tokens, adapter, complete=True)
        reused = len(slots)

        def finish(success):
            try:
                if success:
                    self.prefix.publish(tokens, slots, reused, self.free, adapter)
                    if self.disk:
                        self.disk.backup(tokens, adapter, self, slots)
            finally:
                self.prefix.release(slots, self.free)

        if reused == count:
            finish(False)
            return
        try:
            added = self._allocate(count - reused)
            slots.extend(added)
            if queue:
                queue.backup(self._transfer, table[reused:count], added, finish)
                return
            self._transfer(table[reused:count], added)
        except BaseException:
            finish(False)
            raise
        finish(True)

    def promote(self, pool, ids, adapter, table, loads):
        """Restore the suffix after the device hit and publish it for sharing."""
        if self.transfers:
            self.transfers.poll()
        if self.io:
            self.io.poll(demand=(ids, adapter))
        slots = self.prefix.acquire(ids, adapter)
        deferred = False
        try:
            start = len(table)
            on_disk = self.disk and self.disk.prefix.match_tokens(ids, adapter) > start * self.size
            if len(slots) <= start and not on_disk:
                return
            if self.feedback and not self.feedback.restore():
                return
            if on_disk:
                self.disk.promote(ids, adapter, self, slots, start)
            if len(slots) <= start:
                return
            end = len(slots) * self.size
            pool.grow([table], [end])
            if self.transfers:
                loads.append((table[start:], slots[start:], slots))
                deferred = True
            else:
                self._transfer(table[start:], slots[start:], restore=True)
                pool.prefix.publish(ids[:end], table, start, pool.free, adapter)
            self.hits += 1
            pool.prefix.hits += int(start == 0)
            pool.prefix.reused_tokens += end - start * self.size
        finally:
            if not deferred:
                self.prefix.release(slots, self.free)

    def restore_layers(self, loads):
        elapsed = 0.0

        def copy(layer):
            nonlocal elapsed
            if self.feedback:
                started = perf_counter()
            for pages, slots, _ in loads:
                self._transfer(pages, slots, restore=True, layer=layer)
            if self.feedback:
                elapsed += perf_counter() - started
                if layer == self.layers - 1:
                    self.feedback.copied(True, sum(len(p) for p, _, _ in loads), elapsed)
        return LayerTransfer(self.transfers, self.layers, copy)

    def spill(self, pages, tokens=None):
        queue = self.transfers
        if queue and self.feedback:
            queue.poll()
        if not self.policy.snapshot(len(pages) * self.size if tokens is None else tokens,
                                    pages=len(pages), free=len(self.free),
                                    busy=bool(queue and len(queue.pending) >= queue.limit // 2)):
            return None
        self.drain()
        if len(pages) > self.available:
            if self.disk:
                saved = self.disk.spill(self, pages, len(pages) * self.size if tokens is None else tokens)
                if saved is not None:
                    return saved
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
