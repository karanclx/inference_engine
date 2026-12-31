"""Bounded workload preference within the paged deadline scheduler."""

from collections import Counter

from .slo_policy import SLOPolicy


class WorkloadPolicy(SLOPolicy):
    """Prefer rows that release capacity soon when deadlines are close."""

    def __init__(self, targets, step):
        super().__init__(targets, step)
        self.prompt_cutoff = max(1, min(step or targets.short_tokens, targets.short_tokens // 2))
        self.output_cutoff = max(1, targets.short_tokens // 4)
        self.started_by_class = Counter()
        self.missed_by_class = Counter()

    def classify(self, row):
        long_prompt = len(row.ids) > self.prompt_cutoff
        long_output = row.limit > self.output_cutoff
        if long_prompt:
            return "bulk" if long_output else "prefill"
        return "decode" if long_output else "interactive"

    def prompt_work(self, row):
        return len(row.ids)

    def priority(self, job, now):
        deadline = self.deadline(job)
        # Rank alone changes. The real deadline still governs expiry, feedback
        # and predictive admission. Urgent requests lose all size penalties.
        if deadline - now <= self.targets.gap_ms / 1000:
            return deadline
        units = {"interactive": 0, "decode": 1, "prefill": 2, "bulk": 3}
        target = self.targets.first(len(job.row.ids), job.row.limit)
        allowance = min(target / 4, 2 * self.targets.gap_ms)
        return deadline + units[self.classify(job.row)] * allowance / 3000

    def first_token(self, job, missed):
        label = self.classify(job.row)
        self.started_by_class[label] += 1
        self.missed_by_class[label] += missed
