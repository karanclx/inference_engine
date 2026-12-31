"""Bounded earliest-deadline admission and feedback for chunked prefill."""

from itertools import islice
from time import perf_counter

from .prefix_policy import LOOKAHEAD, MAX_BYPASSES


class SLOPolicy:
    def __init__(self, targets, step):
        self.targets = targets
        self.ceiling = self.budget = step
        # Tiny chunks can cost more than a full 32-row Metal tile under pressure.
        self.floor = min(32, max(1, step // 2)) if step else None
        self.promotions = self.reductions = 0
        self.first = self.first_misses = self.gaps = self.gap_misses = 0

    def deadline(self, job):
        return job.started + self.targets.first(len(job.row.ids), job.row.limit) / 1000

    def priority(self, job, now):
        return self.deadline(job)

    def fits_promotion(self, job, cost, head_cost, available, rank, now):
        return cost <= min(available, head_cost)

    def first_token(self, job, missed):
        """Optional per-class accounting on actual execution only."""

    def admit(self, pending, slots, available, cost, *, now=None):
        if slots < 1 or len(pending) < 2:
            return
        window = list(islice(pending, LOOKAHEAD))
        selected = []
        now = perf_counter() if now is None else now
        ranks = {job: self.priority(job, now) for job in window}
        costs = {job: cost(job.row) for job in window}
        while window and len(selected) < slots:
            head = window[0]
            best = 0
            for index, job in enumerate(window):
                # Protect expired jobs and bound the number of overtakes per job.
                if job.bypasses >= MAX_BYPASSES or self.deadline(job) <= now:
                    break
                if (ranks[job] < ranks[window[best]]
                        and self.fits_promotion(job, costs[job], costs[head], available, ranks[job], now)):
                    best = index
            if costs[window[best]] > available:
                break
            if best:
                self.promotions += 1
                for skipped in window[:best]:
                    skipped.bypasses += 1
            chosen = window.pop(best)
            selected.append(chosen)
            available -= costs[chosen]
        for _ in range(len(window) + len(selected)):
            pending.popleft()
        pending.extendleft(reversed(selected + window))

    def observe(self, jobs, steps):
        now = perf_counter()
        worst = 0
        for job, step in zip(jobs, steps, strict=True):
            if not job.active or step is None or isinstance(step, Exception):
                continue
            if job.last_token is None:
                self.first += 1
                missed = now > self.deadline(job)
                self.first_misses += missed
                self.first_token(job, missed)
            else:
                gap = (now - job.last_token) * 1000
                self.gaps += 1
                self.gap_misses += gap > self.targets.gap_ms
                worst = max(worst, gap)
            job.last_token = now
        if self.ceiling and worst:
            if worst > self.targets.gap_ms and self.budget > self.floor:
                self.budget = max(self.floor, self.budget // 2)
                self.reductions += 1
            elif worst < .8 * self.targets.gap_ms:
                self.budget = min(self.ceiling, self.budget + max(1, self.ceiling // 16))
        return worst
