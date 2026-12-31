"""Per-worker estimates for paged admission. All updates run on the event loop."""

from collections import Counter, deque
from copy import copy
from dataclasses import dataclass
from heapq import heappop, heappush
from math import ceil, isfinite
from time import perf_counter

from inference_engine.errors import AdmissionRejected
from .prefix_policy import LOOKAHEAD


@dataclass
class Work:
    pages: int
    prompt: int
    decode: int
    estimate: float
    target: float
    reason: str | None


class Admission:
    """Predict queue delay with a virtual decode clock and serialized prefill."""

    def __init__(self, mode, pool, batch, step, targets, *, kv_waves=2.0, min_success=.8):
        if mode not in ("shadow", "enforce"):
            raise ValueError("admission mode must be shadow or enforce")
        if not isfinite(kv_waves) or kv_waves < 1 or not 0 < min_success <= 1:
            raise ValueError("use KV waves >= 1 and a success fraction in (0, 1]")
        self.mode = mode
        self.pool = pool
        self.batch = batch
        self.step = step
        self.targets = targets
        self.kv_waves = kv_waves
        self.min_success = min_success
        self.live = {}
        self.decisions = Counter()
        self.residuals = {"short": deque(maxlen=64), "bulk": deque(maxlen=64)}
        self.prefill_ms = .5  # per token, plus a small fixed cost per launch
        self.decode_ms = 10.0  # per batched decode step
        self.last_ttft_ms = self.last_wait_ms = self.last_margin_ms = 0.0
        self.predictions = self.misses = self.shadow_hits = self.shadow_misses = 0
        self.absolute_error_ms = 0.0

    @property
    def pages(self):
        return sum(work.pages for work in self.live.values())

    def _prefill(self, tokens):
        launches = ceil(tokens / self.step) if self.step else int(tokens > 0)
        return tokens * self.prefill_ms + launches * min(6.0, self.decode_ms)

    def ahead(self, job, pending, policy):
        """Preview bounded priority ordering without changing live bypass counters."""
        if not pending or len(pending) >= LOOKAHEAD:
            return list(self.live.values())
        # The scheduler can reorder waiting rows, never active ones. The
        # virtual clock below separately charges waits for actual KV space.
        queued = set(pending)
        active = [work for key, work in self.live.items() if key not in queued]
        originals = {copy(key): key for key in pending}
        probe = copy(job)
        window = deque([*originals, probe])
        copy(policy).admit(window, len(window), self.pages + self.pool.count,
                           lambda row: self.pool.pages(len(row.ids) + row.limit - 1))
        for item in window:
            if item is probe:
                break
            active.append(self.live[originals[item]])
        return active

    def forecast(self, pages, ahead=None):
        # Decode rows advance together. Advance the virtual clock only when
        # another request must finish to free a slot or enough physical pages.
        releases = []
        ticks = reserved = 0
        prompt_ms = 0.0
        for work in self.live.values() if ahead is None else ahead:
            while releases and (len(releases) >= self.batch or reserved + work.pages > self.pool.count):
                ticks, freed = heappop(releases)
                reserved -= freed
            prompt_ms += self._prefill(work.prompt)
            heappush(releases, (ticks + work.decode, work.pages))
            reserved += work.pages
        while releases and (len(releases) >= self.batch or reserved + pages > self.pool.count):
            ticks, freed = heappop(releases)
            reserved -= freed
        return prompt_ms + ticks * self.decode_ms

    def consider(self, job, pending=(), policy=None):
        row = job.row
        length = len(row.ids)
        pages = self.pool.pages(length + row.limit - 1)
        target = self.targets.first(length, row.limit)
        elapsed = max(0.0, (perf_counter() - job.started) * 1000)
        wait = self.forecast(pages, self.ahead(job, pending, policy))
        estimate = getattr(policy, "prompt_work", None)
        prompt_work = estimate(row) if estimate else length
        prediction = elapsed + wait + self._prefill(prompt_work)
        tier = "short" if length + row.limit <= self.targets.short_tokens else "bulk"
        errors = self.residuals[tier]
        margin = 0.0
        if len(errors) >= 8:
            # Keep a cold-start outlier from consuming the entire deadline.
            margin = min(target / 4, max(0.0, sorted(errors)[ceil(len(errors) * self.min_success) - 1]))
        self.last_wait_ms, self.last_ttft_ms, self.last_margin_ms = wait, prediction, margin
        reason = None
        if elapsed >= target:
            reason = "expired"
        elif self.pages + pages > self.kv_waves * self.pool.count:
            reason = "kv_pressure"
        elif self.live and prediction + margin > target and (
                len(self.live) >= self.batch or self.pages + pages > self.pool.count):
            reason = "deadline"
        if reason:
            reject = self.mode == "enforce"
            self.decisions[("reject" if reject else "shadow", reason)] += 1
            if reject:
                raise AdmissionRejected(reason, max(1, ceil(wait / 1000)))
        else:
            self.decisions["accept", "ok"] += 1
        self.live[job] = Work(pages, prompt_work, row.limit - 1, prediction, target, reason)

    def release(self, job):
        self.live.pop(job, None)

    def record(self, jobs, elapsed_ms, *, prefill_tokens=0):
        # Clip one-off cold compilation and host stalls to 4x the current rate.
        if prefill_tokens:
            fixed = min(6.0, self.decode_ms)
            sample = max(.001, elapsed_ms - fixed) / prefill_tokens
            self.prefill_ms = .8 * self.prefill_ms + .2 * min(sample, 4 * self.prefill_ms)
            if len(jobs) == 1 and jobs[0] in self.live:
                work = self.live[jobs[0]]
                work.prompt = max(0, work.prompt - prefill_tokens)
        else:
            self.decode_ms = .8 * self.decode_ms + .2 * min(max(.01, elapsed_ms), 4 * self.decode_ms)

    def observe(self, jobs, steps):
        now = perf_counter()
        for job, result in zip(jobs, steps, strict=True):
            work = self.live.get(job)
            if not work or not job.active or result is None or isinstance(result, Exception):
                continue
            if job.last_token is None:
                actual = (now - job.started) * 1000
                error = actual - work.estimate
                tier = "short" if len(job.row.ids) + job.row.limit <= self.targets.short_tokens else "bulk"
                self.residuals[tier].append(error)
                self.predictions += 1
                self.absolute_error_ms += abs(error)
                self.misses += actual > work.target
                if work.reason:
                    self.shadow_hits += actual <= work.target
                    self.shadow_misses += actual > work.target
            work.prompt = 0
            work.decode = max(0, job.row.limit - result.completion_tokens)
