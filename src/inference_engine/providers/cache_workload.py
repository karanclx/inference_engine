"""Discount reusable prompt work without reducing the physical KV reservation."""

from math import ceil

from .workload import WorkloadPolicy


class CacheWorkloadPolicy(WorkloadPolicy):
    def __init__(self, targets, step, pool, costs=None):
        super().__init__(targets, step)
        self.pool = pool
        self.costs = costs
        self.discounts = 0

    def _tiers(self, row):
        ids, adapter = row.ids, row.adapter
        prefix = self.pool.prefix
        device = prefix.local_tokens(ids, adapter)
        cpu = disk = 0
        host = self.pool.host
        if host and (not prefix.allow_secondary or prefix.allow_secondary()):
            resident = host.prefix.local_tokens(ids, adapter)
            cpu = max(0, resident - device)
            if host.disk:
                # Disk promotion pins the CPU path before allocating missing pages.
                pinned_idle = sum(p in host.prefix.idle for p in host.prefix._matches(ids, adapter))
                capacity = resident + max(0, host.available - pinned_idle) * prefix.size
                staged = min(capacity, host.disk.prefix.local_tokens(ids, adapter))
                disk = max(0, staged - max(device, resident))
        return device, cpu, disk, max(0, device - resident) if disk else 0

    def estimate(self, row):
        device, cpu, disk, backfill = self._tiers(row)
        cached = device + cpu + disk
        suffix = len(row.ids) - cached
        return suffix, self.costs.prompt(suffix, cached, cpu, disk, backfill)

    def prompt_work(self, row):
        """Estimate prefill in cold-token equivalents from read-only trie probes."""
        if self.costs:
            length = len(row.ids)
            suffix, ms = self.estimate(row)
            if suffix == length:
                return length
            return min(length, ceil(length * ms / self.costs.prompt(length)))
        device, cpu, disk, backfill = self._tiers(row)
        # Retain a context-length charge even for device hits. For a disk
        # restore, the CPU path must also be backfilled up to the device hit.
        work = len(row.ids) - device - cpu - disk + device / 16 + cpu / 2 + disk * 7 / 8
        if disk:
            work += backfill * 3 / 8
        return min(len(row.ids), ceil(work))

    def priority(self, job, now):
        rank = super().priority(job, now)
        deadline = self.deadline(job)
        if deadline - now <= self.targets.gap_ms / 1000:
            return rank
        length = len(job.row.ids)
        work = self.prompt_work(job.row)
        if work >= length:
            return rank
        self.discounts += 1
        target = self.targets.first(length, job.row.limit)
        allowance = min(target / 4, 2 * self.targets.gap_ms) / 1000
        # Remove the proportional prefill penalty and give hits with a
        # small suffix a tie-break bounded by half a gap target.
        share = 1 - work / length
        penalty = 2 * allowance / 3 if length > self.prompt_cutoff else 0
        bonus = min(allowance / 3, self.targets.gap_ms / 2000)
        return rank - share * (penalty + bonus * max(0, 1 - work / self.prompt_cutoff))

    def fits_promotion(self, job, cost, head_cost, available, rank, now):
        if cost <= min(available, head_cost):
            return True
        return cost + head_cost <= available and rank < super().priority(job, now)
