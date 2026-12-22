"""Closed-loop streaming benchmark. No prompt or generated text is retained."""

import asyncio
from collections import Counter
from dataclasses import dataclass, replace
from math import ceil, isfinite
from time import perf_counter
from uuid import uuid4

from inference_engine.engine import InferenceEngine
from inference_engine.errors import EngineBusyError, InferenceTimeoutError, ProviderError
from inference_engine.models import InferenceRequest


@dataclass(frozen=True, slots=True)
class Sample:
    status: str
    latency_ms: float
    first_text_ms: float | None = None
    queue_ms: float | None = None
    tpot_ms: float | None = None
    completion_tokens: int | None = None
    finish_reason: str | None = None


def _percentiles(values):
    """Nearest rank, excluding unavailable observations."""
    ordered = sorted(x for x in values if x is not None)
    n = len(ordered)
    return {
        "n": n,
        **{f"p{p}": ordered[ceil(n * p / 100) - 1] if n else None for p in (50, 95, 99)},
    }


@dataclass(frozen=True, slots=True)
class Run:
    concurrency: int
    seconds: float
    samples: tuple[Sample, ...]

    def summary(self, *, first_text_ms: float, latency_ms: float) -> dict:
        """Goodput counts only completions meeting both client-side targets."""
        for limit in (first_text_ms, latency_ms):
            if not isfinite(limit) or limit <= 0:
                raise ValueError("latency targets must be finite and positive")
        ok = [s for s in self.samples if s.status == "ok"]
        good = sum(
            s.first_text_ms is not None and s.first_text_ms <= first_text_ms
            and s.latency_ms <= latency_ms
            for s in ok
        )
        counts = [s.completion_tokens for s in ok if s.completion_tokens is not None]
        return {
            "concurrency": self.concurrency,
            "seconds": self.seconds,
            "attempts": len(self.samples),
            "statuses": dict(Counter(s.status for s in self.samples)),
            "completed": len(ok),
            "finish_reasons": dict(Counter(s.finish_reason for s in ok)),
            "met_targets": good,
            "requests_per_second": len(ok) / self.seconds,
            "goodput_per_second": good / self.seconds,
            "output_tokens_per_second": (
                sum(counts) / self.seconds if ok and len(counts) == len(ok) else None
            ),
            **{
                metric: _percentiles(getattr(s, metric) for s in ok)
                for metric in ("latency_ms", "first_text_ms", "queue_ms", "tpot_ms")
            },
        }


async def _measure(engine: InferenceEngine, template: InferenceRequest) -> Sample:
    request = replace(template, request_id=str(uuid4()))
    first = None
    started = perf_counter()
    try:
        async with engine.stream(request) as events:
            async for event in events:
                if first is None and event.delta:
                    first = (perf_counter() - started) * 1000
                if event.done:
                    return Sample(
                        "ok", (perf_counter() - started) * 1000, first,
                        event.queue_ms, event.tpot_ms,
                        event.usage.get("completion_tokens"), event.finish_reason,
                    )
    except EngineBusyError:
        status = "busy"
    except InferenceTimeoutError:
        status = "timeout"
    except ProviderError:
        status = "provider_error"
    else:
        status = "incomplete"
    return Sample(status, (perf_counter() - started) * 1000, first)


async def benchmark(
    engine: InferenceEngine,
    request: InferenceRequest,
    *,
    concurrency: int,
    requests: int,
    warmup: int = 1,
) -> Run:
    """Repeat a fixed prompt with at most concurrency outstanding requests."""
    if any(type(n) is not int for n in (concurrency, requests, warmup)) or not (
        1 <= concurrency <= requests and warmup >= 0
    ):
        raise ValueError("require 1 <= concurrency <= requests and warmup >= 0")
    for _ in range(warmup):
        sample = await _measure(engine, request)
        if sample.status != "ok":
            raise RuntimeError(f"warmup failed ({sample.status})")

    # Each worker takes the next index before awaiting. Avoid creating one
    # task per request, which would prequeue the whole workload on the client.
    indices = iter(range(requests))
    samples = []

    async def worker():
        for _ in indices:
            samples.append(await _measure(engine, request))

    started = perf_counter()
    async with asyncio.TaskGroup() as group:
        workers = [group.create_task(worker()) for _ in range(concurrency)]
    seconds = perf_counter() - started
    for task in workers:
        task.result()  # Propagate self-cancellation instead of reporting a partial run.
    return Run(concurrency, seconds, tuple(samples))
