"""Replay streaming requests through the real continuous batching scheduler."""

import asyncio
from dataclasses import asdict
from math import ceil
from statistics import median
from time import perf_counter

from . import InferenceEngine, InferenceRequest, ModelRegistry, ModelSpec
from .execution_plan import Plan, apply, kernels, schedules
from .providers.continuous import ContinuousBatchProvider


class Probe(ContinuousBatchProvider):
    def __init__(self, runner, **options):
        super().__init__(runner, **options)
        self.events = {}

    def _publish(self, jobs, steps):
        now = perf_counter()
        for job, step in zip(jobs, steps, strict=True):
            if job.active and step is not None and not isinstance(step, Exception):
                self.events.setdefault(job, []).append((now, step.token_id))
        super()._publish(jobs, steps)


def p95(values):
    return sorted(values)[ceil(.95 * len(values)) - 1] if values else 0.0


async def replay(runner, plan, choices, capacity, prompts, limit):
    """Time from submission through the terminal event, excluding pool construction."""
    apply(runner, plan, choices)
    provider = Probe(runner, **plan.options(capacity))
    spec = ModelSpec("tune", "local", runner.name, limit)
    engine = InferenceEngine(ModelRegistry([spec]), {"local": provider},
                             max_concurrency=len(prompts), timeout_seconds=120)

    async def consume(prompt):
        request = InferenceRequest("tune", prompt, temperature=0, max_tokens=limit)
        text = []
        async with engine.stream(request) as events:
            async for event in events:
                text.append(event.delta)
                if event.done:
                    return "".join(text), event.finish_reason, dict(event.usage)
        raise RuntimeError("incomplete tuning stream")

    start = perf_counter()
    try:
        async with asyncio.TaskGroup() as group:
            tasks = [group.create_task(consume(prompt)) for prompt in prompts]
        elapsed = perf_counter() - start
    finally:
        if provider._worker:
            await provider._worker
    if provider.pool.available != provider.pool.count or len(provider.events) != len(prompts):
        raise RuntimeError("incomplete streams or leaked KV pages")
    outputs = [task.result() for task in tasks]
    tokens = sorted((tuple(job.row.ids), tuple(token for _, token in row))
                    for job, row in provider.events.items())
    count = sum(len(row) for row in provider.events.values())
    if count != sum(output[2]["completion_tokens"] for output in outputs):
        raise RuntimeError("inconsistent token accounting")
    first = [(row[0][0] - start)*1000 for row in provider.events.values()]
    gaps = [(b[0] - a[0])*1000 for row in provider.events.values() for a, b in zip(row, row[1:])]
    return (outputs, tokens), dict(tokens_s=count/elapsed, ttft_ms=p95(first),
                                  itl_ms=p95(gaps), elapsed_ms=elapsed*1000,
                                  tokens=count, chunks=provider.partial_prefills)


def summarize(samples):
    return {k: median(row[k] for row in samples) for k in samples[0]}


def cost(metrics, base, goal):
    speed = base["tokens_s"] / metrics["tokens_s"]
    if goal == "throughput":
        return speed
    first = metrics["ttft_ms"] / base["ttft_ms"]
    gap = (metrics["itl_ms"] or .001) / (base["itl_ms"] or .001)
    return .5 * speed + .25 * first + .25 * gap


def baselines(batch):
    return {"packed": Plan(batch=batch), "mlp": Plan("metal-decode", "auto", batch)}


async def tune(runner, choices, capacity, batch, prompts, limit, rounds, goal, anchor="packed"):
    """Sweep kernel pairs, then scheduler options around the winning pair."""
    grid = kernels(batch)
    baseline = baselines(batch)[anchor]
    reference, _ = await replay(runner, baseline, choices, capacity, prompts, limit)
    records, rejected = {}, set()

    async def stage(plans):
        active = [p for p in plans if p not in records and p not in rejected]
        for i in range(rounds + 1):
            for plan in active:
                if plan in rejected:
                    continue
                result, sample = await replay(runner, plan, choices, capacity, prompts, limit)
                if result != reference:
                    if plan == baseline:
                        raise RuntimeError("unstable reference on tuning prompts")
                    rejected.add(plan)
                    records.pop(plan, None)
                elif i:
                    records.setdefault(plan, []).append(sample)
            active = active[1:] + active[:1]
        base = summarize(records[baseline])
        scores = {p: cost(summarize(rows), base, goal) for p, rows in records.items()}
        best = min(scores, key=scores.get)
        return best if scores[best] < .98 else baseline

    kernel = await stage(grid)
    winner = await stage(schedules(kernel, capacity))
    base = summarize(records[baseline])
    return winner, dict(candidates=[dict(plan=asdict(p), trials=rows, medians=summarize(rows),
                                         score=cost(summarize(rows), base, goal))
                                    for p, rows in records.items()],
                        rejected=[asdict(p) for p in sorted(rejected, key=str)])
