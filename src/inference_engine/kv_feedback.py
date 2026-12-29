"""Per-pool cost estimates and decisions. No prompt text or device tensors retained."""

from collections import deque
from math import isfinite
from time import perf_counter


class KVFeedback:
    """Learn milliseconds per page and the fraction of traffic needing a second tier."""

    def __init__(self, page_size):
        self.size = page_size
        self.prefill_ms = self.write_ms = self.read_ms = 0.0
        self.demand = 0.0
        self.requests = self.probes = self.bypassed = 0
        self.rejections = {"read": 0, "write": 0, "spill": 0}
        self._events = deque()
        # Copy threads only append. Policy updates belong to the scheduler.
        self._copies = deque(maxlen=128)

    def copied(self, restore, pages, seconds):
        if pages:
            self._copies.append(("read" if restore else "write", seconds * 1000 / pages))

    def observe(self, kind, ms):
        if not isfinite(ms) or ms <= 0:
            return
        field = kind + "_ms"
        old = getattr(self, field)
        setattr(self, field, .75 * old + .25 * ms if old else ms)

    @staticmethod
    def _stamp(device):
        if device.type == "cpu":
            return perf_counter()
        import torch

        if device.type == "cuda":
            event = torch.cuda.Event(enable_timing=True)
            event.record(torch.cuda.current_stream(device))
        elif device.type == "mps":
            event = torch.mps.Event(enable_timing=True)
            event.record()
        else:
            return None
        return event

    def begin(self, device, tokens):
        self.collect()
        if tokens >= self.size and len(self._events) < 8:
            stamp = self._stamp(device)
            if stamp is not None:
                return device, tokens, stamp
        return None

    def finish(self, sample):
        device, tokens, start = sample
        end = self._stamp(device)
        if device.type == "cpu":
            self.observe("prefill", (end - start) * 1000 * self.size / tokens)
        else:
            self._events.append((start, end, tokens))

    def collect(self):
        while self._copies:
            self.observe(*self._copies.popleft())
        # Query completed GPU events only. Never synchronize inference to time it.
        while self._events and self._events[0][1].query():
            start, end, tokens = self._events.popleft()
            self.observe("prefill", start.elapsed_time(end) * self.size / tokens)

    def _try(self, kind, profitable):
        if profitable:
            self.rejections[kind] = 0
            return True
        # Periodic probes prevent an old slow sample from disabling a path forever.
        self.rejections[kind] += 1
        if self.rejections[kind] >= 8:
            self.rejections[kind] = 0
            self.probes += 1
            return True
        return False

    def admit(self, count, repeated, device_hit, free, busy):
        self.collect()
        if not count:
            return 0
        # Repetition that already hits on device saves no compute via CPU.
        useful = max(0, repeated - device_hit) / count
        self.demand = .65 * self.demand + .35 * useful
        self.requests += 1
        if busy:
            return 0
        if self.requests <= 2 and free >= count:
            return count
        if repeated <= device_hit and (self.demand < .25 or free < count):
            return 0
        # Charge for evicting warm pages. A repeated path is stronger evidence
        # than a workload-wide prediction about a never-before-seen page.
        chance = max(self.demand, .75 if repeated > device_hit else 0)
        target = count if free >= count and self.demand >= .25 else repeated
        if not target:
            return 0
        penalty = 1 + max(0, target - free) / target
        saved = chance * (self.prefill_ms - self.read_ms)
        known = self.prefill_ms and self.write_ms
        if not self._try("write", not known or saved > self.write_ms * penalty):
            return 0
        return target

    def prefer_read(self):
        return not self.prefill_ms or not self.read_ms or self.read_ms < self.prefill_ms

    def restore(self):
        self.collect()
        use = self._try("read", self.prefer_read())
        self.bypassed += int(not use)
        return use

    def snapshot(self, tokens, pages, free, busy):
        self.collect()
        if busy:
            return False
        if not self.prefill_ms or not self.write_ms:
            return True
        # Until a read has been measured, use the write rate in both directions.
        copy_ms = pages * (self.write_ms + (self.read_ms or self.write_ms))
        evictions = max(0, pages - free)
        cost = copy_ms + evictions * self.demand * self.prefill_ms
        return self._try("spill", cost < self.prefill_ms * tokens / self.size)
