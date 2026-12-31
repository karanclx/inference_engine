"""Feedback control for the number of rows admitted to a paged batch."""

from collections import Counter
from math import ceil


class AdaptiveConcurrency:
    """Bounded additive increase and multiplicative decrease per decode window."""

    window = 8

    def __init__(self, ceiling: int, floor: int, gap_ms: float):
        if type(floor) is not int or not 1 <= floor <= ceiling:
            raise ValueError("minimum concurrency must be between 1 and the effective batch size")
        self.ceiling = self.limit = self.lowest = ceiling
        self.floor = floor
        self.gap_ms = gap_ms
        self.changes = Counter()
        self.previous_slow = False
        self.windows = self.preemptions = 0
        self._reset()

    def _reset(self):
        self.samples = self.late = self.tight = self.healthy = 0
        self.demand = False
        self.spilled = False

    def observe(self, *, gap, width, queued, available, pages, preemptions):
        """One vote per decode forward, independent of the number of rows."""
        if not gap or width > self.limit:
            # Old rows can still be draining after a reduction.
            return
        if width == 1 and not queued and preemptions == self.preemptions:
            # Throttling future batches cannot speed up a lone sequence.
            return
        self.samples += 1
        self.late += gap > self.gap_ms
        self.tight += available * 10 <= pages
        self.healthy += gap <= .8 * self.gap_ms and available * 5 >= pages
        self.demand |= width == self.limit and queued
        self.spilled |= preemptions > self.preemptions
        self.preemptions = preemptions
        if self.samples < self.window:
            return

        self.windows += 1
        reason = None
        if self.spilled:
            reason = "preemption"
        elif self.tight >= 4:
            reason = "kv_pressure"
        elif self.late >= 4 or (self.previous_slow and self.late >= 2):
            reason = "gap"
        # Let SLO prefill throttling absorb a short stall. Require fresh
        # evidence at the new width after any cut.
        self.previous_slow = reason is None and self.late >= 2
        old = self.limit
        if reason:
            self.limit = max(self.floor, old - ceil(old / 4))
        elif self.demand and self.healthy >= 7 and not self.late:
            reason = "recovery"
            self.limit = min(self.ceiling, old + 1)
        if old != self.limit:
            self.changes[reason] += 1
            self.lowest = min(self.lowest, self.limit)
        self._reset()
