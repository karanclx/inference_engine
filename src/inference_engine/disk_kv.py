"""Worker-local spill file. Only the pool owner mutates metadata or stages I/O."""

import sys
from dataclasses import dataclass
from tempfile import TemporaryFile
from zlib import crc32

import torch

from inference_engine.prefix_cache import PrefixCache


@dataclass(frozen=True)
class DiskSnapshot:
    slots: tuple[int, ...]


class DiskKV:
    """Fixed offsets, one staging page and a separate trie of complete prefixes."""

    def __init__(self, storage, page_size, tokens, directory):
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
        self.snapshots = self.resumes = 0
        # The file grows on demand. Never open or deserialize an existing cache.
        self.file = TemporaryFile(dir=directory, buffering=0)
        self.nocache = False
        if sys.platform == "darwin":
            import fcntl

            try:
                fcntl.fcntl(self.file, fcntl.F_NOCACHE, 1)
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

    def _write(self, slot):
        self.file.seek(slot * self.page_bytes)
        if self.file.write(self.buffer) != self.page_bytes:
            raise OSError("short KV write")
        self.checks[slot] = crc32(self.buffer)
        self.written += 1

    def _read(self, slot):
        self.file.seek(slot * self.page_bytes)
        if (self.file.readinto(self.buffer) != self.page_bytes
                or crc32(self.buffer) != self.checks[slot]):
            raise OSError("incomplete or corrupt KV page")
        self.read += 1

    @torch.inference_mode()
    def backup(self, ids, adapter, storage, slots):
        count = min(len(slots), self.available)
        tokens = ids[:count * self.size]
        path = self.prefix.acquire(tokens, adapter, complete=True)
        reused = len(path)
        try:
            path.extend(self._allocate(count - reused))
            for i in range(reused, count):
                for target, source in zip(self.stage, storage, strict=True):
                    target[0].copy_(source[slots[i]])
                self._write(path[i])
            self.prefix.publish(tokens, path, reused, self.free, adapter)
        except OSError:
            self.errors += 1
        finally:
            self.prefix.release(path, self.free)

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
                for page, slot in zip(path[start:end], added, strict=True):
                    self._read(page)
                    for target, source in zip(host.storage, self.stage, strict=True):
                        target[slot].copy_(source[0])
            except BaseException as error:
                host.free.extend(added)
                if not isinstance(error, OSError):
                    raise
                self.errors += 1
                # Drop descendants too. Private snapshot slots stay reserved.
                self.prefix.release(path, self.free)
                path.clear()
                while self.prefix.idle:
                    self.free.append(self.prefix.evict())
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
        try:
            for i, page in enumerate(pages):
                host._transfer([page], [0], storage=self.stage)
                valid = tokens - i * self.size
                if valid < self.size:
                    for x in self.stage:
                        x[0, valid:].zero_()
                self._write(slots[i])
        except BaseException as error:
            self.free.extend(slots)
            if not isinstance(error, OSError):
                raise
            self.errors += 1
            return None
        self.snapshots += 1
        return DiskSnapshot(tuple(slots))

    @torch.inference_mode()
    def resume(self, host, pages, snapshot):
        try:
            for page, slot in zip(pages, snapshot.slots, strict=True):
                self._read(slot)
                host._transfer([page], [0], storage=self.stage, restore=True)
        except OSError:
            self.errors += 1
            return False
        self.resumes += 1
        return True
