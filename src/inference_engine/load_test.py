"""Open-loop streaming load for the local OpenAI-compatible completions endpoint."""

import asyncio
from collections import Counter
from dataclasses import asdict, dataclass
from hashlib import sha256
import json
from math import ceil, isfinite
import random
from time import perf_counter

import aiohttp


@dataclass(frozen=True)
class Arrival:
    at_ms: float
    prompt: str
    max_tokens: int
    cancel_ms: float | None = None

    def __post_init__(self):
        if (type(self.at_ms) not in (float, int) or not isfinite(self.at_ms) or self.at_ms < 0
                or not isinstance(self.prompt, str) or not self.prompt.strip()
                or type(self.max_tokens) is not int or self.max_tokens < 1):
            raise ValueError("expected a nonnegative arrival time, prompt and positive max_tokens")
        if self.cancel_ms is not None and (
                type(self.cancel_ms) not in (float, int) or not isfinite(self.cancel_ms)
                or self.cancel_ms <= 0):
            raise ValueError("cancel_ms must be positive and finite")


def workload(count, rate, pattern, seed, cancel_every=0):
    if (count < 1 or not isfinite(rate) or rate <= 0 or cancel_every < 0
            or pattern not in ("fixed", "poisson", "burst")):
        raise ValueError("invalid traffic configuration")
    rng = random.Random(seed)
    traffic = []
    at = 0.0
    for i in range(count):
        if pattern == "burst":
            at = (i // 12) * 12000 / rate
        elif i:
            at += 1000 * (rng.expovariate(rate) if pattern == "poisson" else 1 / rate)
        bulk = i % 6 < 2
        context = "The satellite measures the temperature of the ocean. " * (16 if bulk else 0)
        prompt = f"Example {i}. " + context + "List the first twenty prime numbers in order. 2,"
        cancel = 50 if cancel_every and (i + 1) % cancel_every == 0 else None
        traffic.append(Arrival(at, prompt, 24 if bulk else 8, cancel))
    return traffic


async def read_stream(response, start, limit, targets):
    """Validate the server's single-line SSE data frames, including terminal usage."""
    if response.status != 200:
        return dict(status=f"http_{response.status}")
    if response.content_type != "text/event-stream":
        return dict(status="invalid_stream")
    usage = reason = first = last = None
    digest = sha256()
    gap = 0.0
    async for line in response.content:
        line = line.strip()
        if not line or line.startswith(b":"):
            continue
        if not line.startswith(b"data:"):
            return dict(status="invalid_stream")
        data = line[5:].strip()
        if data == b"[DONE]":
            break
        item = json.loads(data)
        if item.get("error"):
            return dict(status="stream_error")
        if item.get("usage") is not None:
            usage = item["usage"]
        if item.get("choices"):
            choice, = item["choices"]
            text = choice["text"]
            if not isinstance(text, str) or reason is not None:
                return dict(status="invalid_stream")
            if text:
                now = perf_counter()
                if first is None:
                    first = now
                else:
                    gap = max(gap, (now-last)*1000)
                last = now
                digest.update(text.encode("utf-8"))
            reason = choice.get("finish_reason")
    else:
        return dict(status="truncated")
    if not usage or reason not in ("length", "stop"):
        return dict(status="invalid_stream")
    prompt, count = usage["prompt_tokens"], usage["completion_tokens"]
    if (type(prompt) is not int or prompt < 1 or type(count) is not int
            or not 1 <= count <= limit or (reason == "length" and count != limit)):
        return dict(status="invalid_usage")
    target = targets.first(prompt, limit)
    ttft = (first-start)*1000 if first is not None else None
    return dict(status="ok", finish=reason, prompt_tokens=prompt, output_tokens=count,
                tier="short" if prompt + limit <= targets.short_tokens else "bulk",
                ttft_ms=ttft, max_gap_ms=gap, output_sha256=digest.hexdigest(),
                met=ttft is not None and ttft <= target and gap <= targets.gap_ms)


def percentiles(values):
    ordered = sorted(v for v in values if v is not None)
    return {f"p{q}": ordered[ceil(len(ordered)*q/100)-1] if ordered else None
            for q in (50, 95, 99)}


def summarize(rows, seconds):
    complete = [r for r in rows if r["status"] == "ok"]
    good = sum(r["met"] for r in complete)
    result = dict(seconds=seconds, offered=len(rows), statuses=dict(Counter(r["status"] for r in rows)),
                  good=good, goodput_rps=good/seconds, completed_rps=len(complete)/seconds,
                  output_tps=sum(r["output_tokens"] for r in complete)/seconds,
                  launch_lag_ms=percentiles(r["lag_ms"] for r in rows))
    for tier in ("all", "short", "bulk"):
        group = [r for r in complete if tier == "all" or r["tier"] == tier]
        result[tier] = dict(completed=len(group), good=sum(r["met"] for r in group),
                            **{k: percentiles(r[k] for r in group)
                               for k in ("ttft_ms", "max_gap_ms", "latency_ms")})
    return result


async def run(url, model, arrivals, targets, *, concurrency=128, timeout=30, api_key=None):
    if (not arrivals or concurrency < 1 or not isfinite(timeout) or timeout <= 0
            or any(a.at_ms > b.at_ms for a, b in zip(arrivals, arrivals[1:]))):
        raise ValueError("use sorted arrivals, a positive concurrency cap and timeout")
    headers = {"Authorization": f"Bearer {api_key}"} if api_key else {}
    rows = [None] * len(arrivals)
    active = set()
    peak = 0

    async def send(index, spec, due):
        start = perf_counter()
        cancel = spec.cancel_ms is not None and spec.cancel_ms < timeout * 1000
        body = dict(model=model, prompt=spec.prompt, max_tokens=spec.max_tokens, temperature=0,
                    stream=True, stream_options={"include_usage": True})
        try:
            async with asyncio.timeout(spec.cancel_ms / 1000 if cancel else timeout):
                async with client.post(url, json=body, allow_redirects=False) as response:
                    row = await read_stream(response, start, spec.max_tokens, targets)
        except TimeoutError:
            row = dict(status="cancelled" if cancel else "timeout")
        except aiohttp.ClientError:
            row = dict(status="transport_error")
        except (ValueError, TypeError, KeyError, AttributeError, RecursionError):
            row = dict(status="invalid_stream")
        rows[index] = dict(row, lag_ms=(start-due)*1000, latency_ms=(perf_counter()-start)*1000)

    async with aiohttp.ClientSession(headers=headers, connector=aiohttp.TCPConnector(limit=concurrency),
                                     timeout=aiohttp.ClientTimeout(total=None)) as client:
        epoch = perf_counter()
        async with asyncio.TaskGroup() as group:
            for index, spec in enumerate(arrivals):
                due = epoch + spec.at_ms / 1000
                if due > perf_counter():
                    await asyncio.sleep(due - perf_counter())
                active.difference_update([task for task in active if task.done()])
                if len(active) >= concurrency:
                    rows[index] = dict(status="client_shed", lag_ms=(perf_counter()-due)*1000)
                    continue
                task = group.create_task(send(index, spec, due))
                active.add(task)
                peak = max(peak, len(active))
        seconds = perf_counter() - epoch
    return dict(targets=asdict(targets), peak_inflight=peak, summary=summarize(rows, seconds), rows=rows)
