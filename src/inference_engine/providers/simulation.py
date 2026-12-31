"""CPU-only, bounded preview of the paged decode-first scheduling loop."""

from collections import Counter, deque
from copy import copy
from dataclasses import dataclass
from math import ceil
from time import perf_counter

from .packing import group_size


@dataclass
class Row:
    job: object
    pages: int
    left: int
    context: int
    offset: int = 0
    partial: bool = False
    cached: bool = False


@dataclass
class Prediction:
    first_ms: float
    wait_ms: float
    rounds: int
    packed: int
    reused: int


class Simulator:
    """Keep only aggregate statistics between forecasts. Discard every virtual row."""

    max_rows = 32
    max_rounds = 128
    max_tokens = 32768

    def __init__(self):
        self.samples = Counter()
        self.fractions = {}
        self.calls = self.fallbacks = self.rounds = self.packed = self.reused = 0
        self.elapsed_ms = self.baseline_error_ms = 0.0

    def finish(self, label, length, limit):
        self.samples[label] += 1
        fraction = length / limit
        self.fractions[label] = .8 * self.fractions.get(label, fraction) + .2 * fraction

    def remaining(self, label, limit, produced):
        expected = limit
        if self.samples[label] >= 8:
            expected = ceil(limit * self.fractions[label])
        return min(limit - produced, max(1, expected - produced))

    def predict(self, gate, candidate, pending, policy):
        start = perf_counter()
        self.calls += 1
        result = self._run(gate, candidate, pending, copy(policy), start)
        self.elapsed_ms += (perf_counter() - start) * 1000
        if result is None:
            self.fallbacks += 1
        else:
            self.rounds += result.rounds
            self.packed += result.packed
            self.reused += result.reused
        return result

    def _run(self, gate, candidate, pending, policy, now):
        if len(gate.live) >= self.max_rows or sum(len(j.row.ids) for j in gate.live) + len(
                candidate.row.ids) > self.max_tokens:
            return None
        pool, costs = gate.pool, gate.costs
        active, waiting = [], []
        queued = set(pending)
        queue = deque(copy(j) for j in pending)
        probe = copy(candidate)
        queue.append(probe)
        elapsed = wait = 0.0
        packed = reused = 0
        published = {}

        def pages(row):
            return pool.pages(len(row.ids) + row.limit - 1)

        def make(job, produced=1):
            row = job.row
            left = self.remaining(policy.classify(row), row.limit, produced)
            return Row(job, pages(row), left, len(row.ids) + produced - 1)

        # Already admitted prompts cannot be overtaken by a new arrival.
        for job in sorted(gate.live, key=lambda j: gate.live[j].position):
            if job in queued:
                continue
            work = gate.live[job]
            if job.last_token is not None:
                active.append(make(job, job.row.limit - work.decode))
            else:
                row = make(job)
                if work.spent_ms:
                    row.offset = len(job.row.ids) - work.prompt
                    row.partial = True
                    row.cached = work.cached
                waiting.append(row)

        def start_prompt(state):
            nonlocal reused
            row = state.job.row
            device, cpu, disk, backfill = policy._tiers(row)
            length = device + cpu + disk
            # Only earlier completed forwards can create new reusable pages.
            path = published.get(row.adapter, {})
            matched = 0
            for end in range(pool.size, len(row.ids), pool.size):
                path = path.get(tuple(row.ids[end - pool.size:end]))
                if path is None:
                    break
                matched = end
            reused += max(0, matched - length)
            state.offset = max(length, matched)
            extra = costs.lookup_ms
            if matched < length:
                extra += (length - max(device, matched)) / pool.size * costs.host_ms
                extra += (disk + backfill) / pool.size * costs.disk_ms
            return extra

        for iteration in range(1, self.max_rounds + 1):
            slots = gate.batch - len(active) - len(waiting)
            available = pool.count - sum(r.pages for r in active + waiting)
            if slots > 0 and queue:
                policy.admit(queue, slots, available, pages, now=now + elapsed / 1000)
                while slots and queue:
                    state = make(queue[0])
                    if state.pages > available:
                        break
                    queue.popleft()
                    waiting.append(state)
                    available -= state.pages
                    slots -= 1

            n = len(active)
            budget = gate.step - n
            if active:
                # With no prefill, jump directly to the next release.
                ticks = 1 if waiting else min(r.left for r in active)
                context = max(r.context for r in active)
                elapsed += ticks * costs.forward(costs.decode, n, context + (ticks - 1) / 2)
                for r in active:
                    r.left -= ticks
                    r.context += ticks
                active = [r for r in active if r.left > 0]
                if waiting:
                    budget = costs.budget(min(budget, policy.budget), n, context + 1,
                                          policy.targets.gap_ms, len(waiting))
            if not waiting:
                if not n:
                    return None
                continue

            count = 0 if waiting[0].partial else group_size((r.job for r in waiting), budget)
            group = waiting[:count or 1]
            packed += len(group) - 1
            if any(r.job is probe and not r.partial for r in group):
                wait = elapsed
            extra = sum(start_prompt(r) for r in group if not r.partial)
            width = min(budget, max(len(r.job.row.ids) - r.offset for r in group))
            context = max(r.offset for r in group)
            duration = costs.forward(costs.prefill, len(group), width) + context * costs.context_ms + extra
            if len(group) == 1:
                state = group[0]
                if not state.partial:
                    state.cached = bool(state.offset)
                duration *= gate.prefill_scale[state.cached]
            elapsed += duration
            if not count and context + width < len(group[0].job.row.ids):
                state.offset += width
                state.partial = True
                continue
            del waiting[:len(group)]
            for state in group:
                if state.job is probe:
                    return Prediction(elapsed, wait, iteration, packed, reused)
                row = state.job.row
                path = published.setdefault(row.adapter, {})
                for end in range(pool.size, len(row.ids) + 1, pool.size):
                    path = path.setdefault(tuple(row.ids[end - pool.size:end]), {})
                if state.left:
                    active.append(state)
        return None
