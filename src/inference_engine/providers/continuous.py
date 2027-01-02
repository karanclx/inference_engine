"""Iteration-level admission and retirement for the scratch PyTorch provider."""

import asyncio
from collections import Counter
from time import perf_counter

from inference_engine.batch_decoder import BatchDecoder
from inference_engine.paged_cache import PagePool
from inference_engine.providers.admission import Admission
from inference_engine.providers.batched import DynamicBatchProvider
from inference_engine.providers.cache_workload import CacheWorkloadPolicy
from inference_engine.providers.chunked import run_budgeted
from inference_engine.providers.prefix_policy import prioritize
from inference_engine.providers.concurrency import AdaptiveConcurrency
from inference_engine.providers.slo_policy import SLOPolicy
from inference_engine.providers.workload import WorkloadPolicy
from inference_engine.slo import Targets


class ContinuousBatchProvider(DynamicBatchProvider):
    """Refill a running batch between decode steps with optional KV preemption.

    Initial admission uses the parent FIFO window. Once decoding starts, never
    wait for more work. Each iteration permits at most one extra prefill so
    queued arrivals cannot indefinitely starve ongoing generations.
    """

    def __init__(
        self, runner, *, page_size=None, prefix_cache=False, max_step_tokens=None,
        preempt=False, attention="torch", cuda_graphs=(), triton_tuning=None,
        schedule_policy="fifo", cpu_kv_tokens=0,
        async_kv=False, offload_policy="always", min_spill_tokens=0,
        disk_kv_tokens=0, disk_kv_dir=None, async_disk=False, kv_prefetch=False,
        persist_kv=False, slo_targets=None, admission_control="off", admission_kv_waves=2.0,
        admission_min_success=.8, adaptive_min_rows=None, scheduling_cost=None, simulate_batches=False, **options
    ):
        super().__init__(runner, **options)
        if page_size is None and (
                disk_kv_tokens or disk_kv_dir is not None or async_disk or kv_prefetch or persist_kv):
            raise ValueError("disk KV requires paging")
        if attention != "torch" and page_size is None:
            raise ValueError("selected attention backend requires paging")
        if async_kv or offload_policy != "always" or min_spill_tokens:
            if not cpu_kv_tokens:
                raise ValueError("transfer settings require a CPU KV budget")
            if (offload_policy == "reuse" and not prefix_cache) or (min_spill_tokens and not preempt):
                raise ValueError("admission requires prefixes and spill thresholds require preemption")
        if cpu_kv_tokens and not (prefix_cache or preempt):
            raise ValueError("CPU KV offload requires prefix caching or preemption")
        if prefix_cache and page_size is None:
            raise ValueError("prefix caching requires a page size")
        if schedule_policy not in ("fifo", "lpm", "slo", "workload", "cache-workload"):
            raise ValueError("schedule_policy must be fifo, lpm, slo, workload or cache-workload")
        if schedule_policy in ("lpm", "cache-workload") and not prefix_cache:
            raise ValueError(f"{schedule_policy} scheduling requires prefix caching")
        policy = {"slo": SLOPolicy, "workload": WorkloadPolicy, "cache-workload": CacheWorkloadPolicy}.get(schedule_policy)
        if policy and page_size is None:
            raise ValueError("SLO scheduling requires paging")
        if scheduling_cost and (policy is not CacheWorkloadPolicy or scheduling_cost.page != page_size
                                or scheduling_cost.step != max_step_tokens):
            raise ValueError("calibration requires matching cache-workload page and step settings")
        if simulate_batches and (not scheduling_cost or not max_step_tokens or preempt or admission_control == "off"):
            raise ValueError("batch simulation needs calibrated chunking and admission without preemption")
        self.scheduling_cost = scheduling_cost
        self.schedule_policy = schedule_policy
        self.prefix_promotions = 0
        if max_step_tokens is not None:
            if page_size is None or type(max_step_tokens) is not int or max_step_tokens < 1:
                raise ValueError("max_step_tokens requires paging and a positive integer")
            # Leave room for at least one token per admitted row.
            self.max_batch_size = min(self.max_batch_size, max_step_tokens)
        targets = slo_targets or Targets()
        if type(preempt) is not bool or (preempt and max_step_tokens is None):
            raise ValueError("preempt must be a boolean and requires max_step_tokens when enabled")
        self.concurrency = None
        if adaptive_min_rows is not None:
            if not policy:
                raise ValueError("adaptive concurrency requires SLO scheduling")
            self.concurrency = AdaptiveConcurrency(
                self.max_batch_size, adaptive_min_rows, targets.gap_ms)
        self.preempt = preempt
        self.preemptions = self.resumptions = self.recomputed_tokens = 0
        self.prefill_restarts = 0
        self.max_step_tokens = max_step_tokens
        self.peak_step_tokens = 0
        self.partial_prefills = 0
        if cuda_graphs and (page_size is None or max(cuda_graphs) > self.max_batch_size):
            raise ValueError("CUDA graph sizes require paging and must fit the batch limit")
        self.pool = None if page_size is None else PagePool(
            runner.model, self.max_batch_tokens, page_size,
            prefix_cache=prefix_cache, attention=attention, kv_cache_dtype=runner.kv_cache_dtype,
            cuda_graphs=cuda_graphs, triton_tuning=triton_tuning,
            cpu_kv_tokens=cpu_kv_tokens, async_kv=async_kv, offload_policy=offload_policy,
            async_disk=async_disk, kv_prefetch=kv_prefetch, persist_kv=persist_kv,
            min_spill_tokens=min_spill_tokens, disk_kv_tokens=disk_kv_tokens, disk_kv_dir=disk_kv_dir,
        )
        if policy is CacheWorkloadPolicy:
            self.slo = policy(targets, max_step_tokens, self.pool, scheduling_cost)
        else:
            self.slo = policy(targets, max_step_tokens) if policy else None
        if admission_control != "off":
            if not self.slo:
                raise ValueError("predictive admission requires SLO scheduling")
            self.admission = Admission(admission_control, self.pool, self.max_batch_size,
                                       max_step_tokens, self.slo.targets, kv_waves=admission_kv_waves,
                                       min_success=admission_min_success, costs=scheduling_cost,
                                       simulate=simulate_batches)
        self.repacked_tokens = 0
        self.refilled_rows = 0
        self.forward_sizes = Counter()

    def _fits_kv(self, tokens):
        if self.pool is None:
            return super()._fits_kv(tokens)
        return self.pool.pages(tokens) <= self.pool.count

    @property
    def row_limit(self):
        return self.concurrency.limit if self.concurrency else self.max_batch_size

    def _page_count(self, rows):
        slots = self.row_limit - len(rows)
        if slots <= 0:
            return 0
        # Optimistic scheduling checks actual decode growth before each write.
        def cost(row):
            return self.pool.pages(len(row.ids) + (0 if self.preempt else row.limit - 1))

        available = self.pool.count - sum(cost(row) for row in rows)
        if self.slo:
            self.slo.admit(self._pending, slots, available, cost)
        if self.schedule_policy == "lpm":
            self.prefix_promotions += prioritize(
                self._pending, slots, available, cost, self.pool.prefix
            )
        count = 0
        for job in self._pending:
            available -= cost(job.row)
            if available < 0 or count >= slots:
                break
            count += 1
        return count

    def _size(self):
        return super()._size() if self.pool is None else self._page_count([])

    def _refill_count(self, batch, live):
        slots = self.row_limit - len(live)
        if slots <= 0 or not self._pending:
            return 0
        if self.pool is not None:
            return self._page_count([batch.rows[i] for i in live])
        width = max(batch.prefix_length(i) for i in live)
        remaining = max(batch.remaining(i) for i in live)
        count = 0
        for job in self._pending:
            # A new row first runs prefill separately. Its first prediction
            # consumes one output token before it joins the live decode rows.
            width = max(width, len(job.row.ids))
            remaining = max(remaining, job.row.limit - 1)
            capacity = width + remaining
            if (capacity > self.runner.context or
                    (len(live) + count + 1) * capacity > self.max_batch_tokens):
                break
            count += 1
            if count == slots:
                break
        return count

    def _prefetch(self, waiting=(), batch=None):
        if self.pool and self.pool.kv_prefetch:
            job = waiting[0] if waiting else (self._pending[0] if self._pending else None)
            if job and job.active:
                if batch is not None and batch.cache is None:
                    batch.lookahead = job.row
                else:
                    self.pool.prefetch(job.row.ids, job.row.adapter)

    def _publish(self, jobs, steps):
        if self.admission:
            self.admission.observe(jobs, steps)
        if self.slo:
            gap = self.slo.observe(jobs, steps)
            if self.concurrency and gap:
                self.concurrency.observe(
                    gap=gap, width=len(jobs), queued=bool(self._pending),
                    available=self.pool.available, pages=self.pool.count, preemptions=self.preemptions)
                if self.admission:
                    self.admission.batch = self.row_limit
        super()._publish(jobs, steps)
        if self.admission:
            for job in jobs:
                if not job.active:
                    self.admission.release(job)

    async def _step(self, batch, jobs):
        self.forward_sizes[len(jobs)] += 1
        prefill = batch.cache is None
        start = perf_counter() if self.admission else None
        steps = await asyncio.to_thread(batch.step, [job.active for job in jobs])
        if self.admission:
            tokens = len(jobs) * max(len(job.row.ids) for job in jobs) if prefill else 0
            if prefill and self.schedule_policy == "cache-workload" and batch.cache is not None:
                tokens = len(jobs) * max(len(j.row.ids) - start_at for j, start_at in
                                         zip(jobs, batch.cache.starts, strict=True))
            self.admission.record(jobs, (perf_counter() - start) * 1000, prefill_tokens=tokens)
        self._publish(jobs, steps)

    async def _run(self, jobs):
        try:
            await self._run_batch(jobs)
        finally:
            if self.pool and self.pool.host and (self.pool.host.transfers or self.pool.host.io):
                await asyncio.to_thread(self.pool.host.drain)

    async def _run_batch(self, jobs):
        if self.max_step_tokens is not None:
            return await run_budgeted(self, jobs)
        batch = BatchDecoder(self.runner, [job.row for job in jobs], self.pool)
        try:
            while any(job.active for job in jobs):
                self._prefetch(batch=batch)
                await self._step(batch, jobs)
                live = [i for i, job in enumerate(jobs) if job.active]
                if not live:
                    return
                if self.pool is not None:
                    batch.cache.retire(live)
                count = self._refill_count(batch, live)
                if not count and len(live) == len(jobs):
                    continue

                sources = [(batch, i) for i in range(len(jobs))]
                incoming = None
                try:
                    if count:
                        new = [self._pending.popleft() for _ in range(count)]
                        # Keep every in-flight job visible to the parent's error handler.
                        jobs.extend(new)
                        self.refilled_rows += count
                        self.batch_sizes[count] += 1
                        incoming = BatchDecoder(self.runner, [job.row for job in new], self.pool)
                        await self._step(incoming, new)
                        sources.extend((incoming, i) for i in range(count))

                    # Recheck after prefill: cancellation can retire any row during an await.
                    keep = [i for i, job in enumerate(jobs) if job.active]
                    if not keep:
                        return
                    if keep == live and len(live) == len(batch.rows):
                        # All arrivals ended on their first token. The old layout still fits.
                        del jobs[len(batch.rows):]
                        continue
                    selected = [sources[i] for i in keep]
                    replacement = await asyncio.to_thread(BatchDecoder.merge, selected)
                    if self.pool is None:
                        self.repacked_tokens += sum(b.prefix_length(i) for b, i in selected)
                    batch.close()
                    batch = replacement
                    jobs[:] = [jobs[i] for i in keep]
                finally:
                    if incoming is not None:
                        incoming.close()
        finally:
            batch.close()
