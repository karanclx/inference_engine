"""Per-pool copy worker. Only the scheduler owner may update page metadata."""

from collections import deque
from concurrent.futures import ThreadPoolExecutor
from threading import Event

import torch


class LayerTransfer:
    """Signal each layer only after both its KV and any quantization scales arrive."""

    def __init__(self, queue, layers, copy):
        self.ready = [Event() for _ in range(layers)]
        self.future = queue.submit(self._run, copy)
        self.future.add_done_callback(self._wake)

    def _wake(self, future):
        # On failure, signal remaining layers only after the exception is visible.
        for event in self.ready:
            event.set()

    def _run(self, copy):
        for index, event in enumerate(self.ready):
            copy(index)
            event.set()

    def wait(self, index):
        self.ready[index].wait()
        if self.future.done():
            self.future.result()


class TransferQueue:
    """Bound outstanding speculative writes and fence device page recycling."""

    limit = 4

    def __init__(self, device):
        self.device = device
        self.executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="kv-copy")
        self.pending = deque()
        self.submitted = self.failed = self.stalls = self.dropped = 0
        self.pending_pages = 0

    def submit(self, function, *args):
        # Record on the producer stream, before handing the work to a new thread.
        event = None
        if self.device.type == "cuda":
            event = torch.cuda.current_stream(self.device).record_event()
        elif self.device.type == "mps":
            event = torch.mps.Event()
            event.record()

        def run():
            if event is not None:
                event.synchronize()
            function(*args)

        return self.executor.submit(run)

    def backup(self, copy, pages, slots, finish):
        future = self.submit(copy, pages, slots)
        self.pending.append((future, frozenset(pages), finish))
        self.pending_pages += len(pages)
        self.submitted += 1

    def poll(self, reuse=(), *, drain=False):
        """Finish in FIFO order, waiting only through the last conflicting read."""
        through = len(self.pending) if drain else 0
        if reuse:
            for i, (_, pages, _) in enumerate(self.pending):
                if not pages.isdisjoint(reuse):
                    through = i + 1
        while self.pending:
            future, pages, finish = self.pending[0]
            if not future.done():
                if through <= 0:
                    break
                self.stalls += 1
            self.pending.popleft()
            self.pending_pages -= len(pages)
            through -= 1
            # A failed optional backup is a cache miss. Never publish partial data.
            error = future.exception()
            self.failed += int(error is not None)
            finish(error is None)

    def close(self):
        try:
            self.poll(drain=True)
        finally:
            self.executor.shutdown(wait=True)
