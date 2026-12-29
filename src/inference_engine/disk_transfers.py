"""One file owner, bounded outstanding paths and scheduler-only trie updates."""

from collections import deque
from concurrent.futures import ThreadPoolExecutor


class DiskTransfers:
    limit = 4

    def __init__(self):
        self.executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="kv-disk")
        self.pending = deque()
        self.read_key = None
        self.submitted = self.dropped = self.failed = 0
        self.prefetches = self.completed = self.waits = 0
        self.pending_pages = self.read_pages = 0
        self.ready = None

    def submit(self, pages, work, finish, *, key=None):
        try:
            future = self.executor.submit(work)
        except BaseException:
            finish(False)
            raise
        self.pending.append((future, pages, finish, key))
        self.submitted += 1
        self.pending_pages += pages
        if key is not None:
            self.read_key = key
            self.read_pages = pages
            self.prefetches += 1

    def poll(self, *, drain=False, demand=None):
        """Join only through a matching read. Completed writes retire in FIFO order."""
        wait = False
        if demand is not None and self.read_key is not None:
            ids, adapter = demand
            tokens, root = self.read_key
            wait = root == adapter and len(ids) > len(tokens) and tuple(ids[:len(tokens)]) == tokens
        while self.pending:
            future, pages, finish, key = self.pending[0]
            if not future.done():
                if not wait and not drain:
                    break
                if wait and key is not None:
                    self.waits += 1
            error = future.exception()
            self.pending.popleft()
            self.pending_pages -= pages
            self.failed += int(error is not None)
            if key is not None:
                self.completed += int(error is None)
                self.read_key = None
                self.read_pages = 0
                wait = False
            finish(error is None)
        if drain or demand is not None:
            self.release_ready()

    def release_ready(self):
        if self.ready is not None:
            prefix, slots, free = self.ready
            prefix.release(slots, free)
            self.ready = None

    def close(self):
        try:
            self.poll(drain=True)
        finally:
            self.executor.shutdown(wait=True)
