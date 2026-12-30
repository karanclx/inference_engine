"""Worker-local spill file. Only the pool owner mutates metadata or stages I/O."""

import os
import sys
from dataclasses import dataclass
from tempfile import TemporaryFile
from zlib import crc32

import torch

from inference_engine.disk_transfers import DiskTransfers
from inference_engine.persistent_kv import PersistentKV
from inference_engine.prefix_cache import PrefixCache


@dataclass(frozen=True)
class DiskSnapshot:
    slots: tuple[int, ...]


class DiskKV:
    """Fixed offsets, one staging page and a separate trie of complete prefixes."""

    def __init__(self, storage, page_size, tokens, directory, *, asynchronous=False, namespace=None):
        self.count = tokens // page_size
        self.size = page_size
        self.page_bytes = sum(x[0].nbytes for x in storage)
        self.buffer = bytearray(self.page_bytes)
        self.stage = []
        offset = 0
        for x in storage:
            view = torch.frombuffer(self.buffer, dtype=x.dtype, count=x[0].numel(), offset=offset)
            self.stage.append(view.view_as(x[:1]))
            offset += x[0].nbytes
        self.prefix = PrefixCache(page_size)
        self.free = list(reversed(range(self.count)))
        self.checks = {}
        self.written = self.read = self.hits = self.errors = 0
        self.snapshots = self.resumes = self.private_pages = 0
        # Private snapshots and adapter generations only use this anonymous file.
        self.file = TemporaryFile(dir=directory, buffering=0)
        try:
            self.persistent = PersistentKV(directory, namespace, self) if namespace else None
        except BaseException:
            self.file.close()
            raise
        self.queue = DiskTransfers() if asynchronous else None
        self.nocache = False
        if sys.platform == "darwin":
            import fcntl

            try:
                fcntl.fcntl(self.file, fcntl.F_NOCACHE, 1)
                if self.persistent:
                    fcntl.fcntl(self.persistent.file, fcntl.F_NOCACHE, 1)
                self.nocache = True
            except (AttributeError, OSError):
                pass  # Filesystems without the hint still support ordinary I/O.

    @property
    def available(self):
        return len(self.free) + len(self.prefix.idle)

    def _allocate(self, count):
        for _ in range(count - len(self.free)):
            self.free.append(self.prefix.evict())
        return [self.free.pop() for _ in range(count)]

    def _write(self, slot, data=None):
        data = self.buffer if data is None else data
        self.file.seek(slot * self.page_bytes)
        if self.file.write(data) != self.page_bytes:
            raise OSError("short KV write")
        self.checks[slot] = crc32(data)
        self.written += 1

    def _read(self, slot, data=None):
        data = self.buffer if data is None else data
        if self.persistent and slot not in self.checks:
            self.persistent.read(slot, data)
            self.read += 1
            return
        self.file.seek(slot * self.page_bytes)
        if (self.file.readinto(data) != self.page_bytes
                or crc32(data) != self.checks[slot]):
            raise OSError("incomplete or corrupt KV page")
        self.read += 1

    def close(self):
        try:
            if self.queue:
                self.queue.close()
        finally:
            self.file.close()
            if self.persistent:
                self.persistent.file.close()

    @torch.inference_mode()
    def _store(self, storage, slots, path, reused, tokens, adapter):
        for i in range(reused, len(path)):
            for target, source in zip(self.stage, storage, strict=True):
                target[0].copy_(source[slots[i]])
            if self.persistent and adapter is None:
                self.persistent.write(path[i], path[i - 1] if i else None,
                                      tokens[i * self.size:(i + 1) * self.size], self.buffer)
                self.checks.pop(path[i], None)
                self.written += 1
            else:
                self._write(path[i])
        if self.persistent and adapter is None:
            os.fsync(self.persistent.file.fileno())

    def backup(self, ids, adapter, host, slots):
        queue = self.queue
        if queue:
            queue.poll()
            if len(queue.pending) >= queue.limit:
                queue.dropped += 1
                return
        count = min(len(slots), self.available)
        tokens = ids[:count * self.size]
        path = self.prefix.acquire(tokens, adapter, complete=True)
        reused = len(path)
        if reused == count:
            self.prefix.release(path, self.free)
            return
        path.extend(self._allocate(count - reused))
        # The caller releases its CPU path immediately after submission.
        held = host.prefix.acquire(tokens, adapter, complete=True) if queue else slots

        def finish(success):
            try:
                if success:
                    self.prefix.publish(tokens, path, reused, self.free, adapter)
                else:
                    self.errors += 1
            finally:
                self.prefix.release(path, self.free)
                if queue:
                    host.prefix.release(held, host.free)

        def work():
            self._store(host.storage, held, path, reused, tokens, adapter)

        if queue:
            queue.submit(count - reused, work, finish)
            return
        try:
            work()
        except OSError:
            finish(False)
        except BaseException:
            finish(False)
            raise
        else:
            finish(True)

    @torch.inference_mode()
    def _load(self, storage, pages, added):
        for page, slot in zip(pages, added, strict=True):
            self._read(page)
            for target, source in zip(storage, self.stage, strict=True):
                target[slot].copy_(source[0])

    def prefetch(self, ids, adapter, host, device_hit):
        """Reserve one complete missing CPU suffix without touching device pages."""
        queue = self.queue
        queue.poll()
        if queue.read_key is not None or queue.ready is not None or len(queue.pending) >= queue.limit:
            return False
        length = self.prefix.match_tokens(ids, adapter)
        if length <= device_hit:
            return False
        slots = host.prefix.acquire(ids, adapter)
        start = len(slots)
        end = length // self.size
        if end <= start or end - start > host.available:
            host.prefix.release(slots, host.free)
            return False
        path = self.prefix.acquire(ids, adapter)
        added = host._allocate(end - start)
        tokens = tuple(ids[:length])

        def finish(success):
            self.prefix.release(path, self.free)
            try:
                if success:
                    slots.extend(added)
                    host.prefix.publish(tokens, slots, start, host.free, adapter)
                    # A competing backup must not evict the next prompt before handoff.
                    queue.ready = host.prefix, slots, host.free
                else:
                    host.free.extend(added)
                    self.errors += 1
                    self._invalidate()
            finally:
                if queue.ready is None:
                    host.prefix.release(slots, host.free)

        queue.submit(len(added), lambda: self._load(host.storage, path[start:], added),
                     finish, key=(tokens, adapter))
        return True

    def _invalidate(self):
        # In-flight paths and private snapshots remain reserved.
        while self.prefix.idle:
            self.free.append(self.prefix.evict())

    @torch.inference_mode()
    def promote(self, ids, adapter, host, slots, device_hit):
        """Extend a pinned CPU path. Publish only after all reads validate."""
        path = self.prefix.acquire(ids, adapter)
        start = len(slots)
        end = min(len(path), start + host.available)
        try:
            if end <= max(start, device_hit):
                return
            added = host._allocate(end - start)
            try:
                args = host.storage, path[start:end], added
                if self.queue:
                    self.queue.executor.submit(self._load, *args).result()
                else:
                    self._load(*args)
            except BaseException as error:
                host.free.extend(added)
                if not isinstance(error, OSError):
                    raise
                self.errors += 1
                # Drop descendants too. Private snapshot slots stay reserved.
                self.prefix.release(path, self.free)
                path.clear()
                self._invalidate()
                return
            slots.extend(added)
            host.prefix.publish(ids[:end * self.size], slots, start, host.free, adapter)
            self.hits += 1
        finally:
            self.prefix.release(path, self.free)

    @torch.inference_mode()
    def spill(self, host, pages, tokens):
        if len(pages) > self.available:
            return None
        slots = self._allocate(len(pages))
        pending = None
        try:
            for i, page in enumerate(pages):
                host._transfer([page], [0], storage=self.stage)
                valid = tokens - i * self.size
                if valid < self.size:
                    for x in self.stage:
                        x[0, valid:].zero_()
                if self.queue:
                    if pending:
                        pending.result()
                    pending = self.queue.executor.submit(self._write, slots[i], bytes(self.buffer))
                else:
                    self._write(slots[i])
            if pending:
                pending.result()
        except BaseException as error:
            if pending:
                pending.exception()
            self.free.extend(slots)
            if not isinstance(error, OSError):
                raise
            self.errors += 1
            return None
        self.private_pages += len(slots)
        self.snapshots += 1
        return DiskSnapshot(tuple(slots))

    @torch.inference_mode()
    def resume(self, host, pages, snapshot):
        pending = None
        if self.queue:
            self.queue.poll(drain=True)
            scratch = bytearray(self.page_bytes)
            pending = self.queue.executor.submit(self._read, snapshot.slots[0], scratch)
        try:
            for i, (page, slot) in enumerate(zip(pages, snapshot.slots, strict=True)):
                if pending:
                    pending.result()
                    self.buffer[:] = scratch
                    if i + 1 < len(pages):
                        pending = self.queue.executor.submit(self._read, snapshot.slots[i + 1], scratch)
                else:
                    self._read(slot)
                host._transfer([page], [0], storage=self.stage, restore=True)
        except OSError:
            self.errors += 1
            return False
        finally:
            if pending:
                pending.exception()
        self.resumes += 1
        return True
