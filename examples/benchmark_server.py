"""Compare direct vs SDK streams, or SDK metrics off vs on with --enable-metrics."""

import asyncio
import json
from statistics import median
from time import perf_counter

import aiohttp
import openai
import torch
from aiohttp import web

from inference_engine import InferenceRequest
from inference_engine.http_api import create_app
from inference_engine.server import arguments, build_engine


async def measure(engine, client, model, concurrency, remote):
    prompt = "List the first twenty prime numbers in order."

    async def consume():
        started = perf_counter()
        first = None
        parts = []
        usage = reason = None

        def append(delta):
            nonlocal first
            if delta:
                if first is None:
                    first = perf_counter() - started
                parts.append(delta)

        if remote:
            stream = await client.completions.create(
                model=model.name, prompt=prompt, max_tokens=24, temperature=0,
                stream=True, stream_options={"include_usage": True},
            )
            async with stream:
                async for chunk in stream:
                    if chunk.choices:
                        append(chunk.choices[0].text)
                        reason = chunk.choices[0].finish_reason
                    if chunk.usage:
                        usage = (chunk.usage.prompt_tokens, chunk.usage.completion_tokens)
        else:
            request = InferenceRequest(model.name, prompt, max_tokens=24, temperature=0)
            async with engine.stream(request) as events:
                async for event in events:
                    append(event.delta)
                    if event.done:
                        reason = event.finish_reason
                        usage = (event.usage["prompt_tokens"], event.usage["completion_tokens"])
        if not first or not usage or usage[1] != 24 or reason != "length":
            raise AssertionError("expected a complete 24-token response")
        return ("".join(parts), usage, reason), first, perf_counter() - started

    start = perf_counter()
    results = await asyncio.gather(*(consume() for _ in range(concurrency)))
    elapsed = perf_counter() - start
    return [r[0] for r in results], dict(
        tokens_per_second=24 * concurrency / elapsed,
        median_first_text_ms=1000 * median(r[1] for r in results),
        median_total_ms=1000 * median(r[2] for r in results),
        seconds=elapsed,
    )


async def main(args):
    if args.echo or args.max_tokens < 24:
        raise ValueError("use a real checkpoint and allow at least 24 output tokens")
    engine, model, tokenizer = build_engine(args)
    collector = engine.metrics
    app = create_app(engine, model, tokenizer=tokenizer, api_key="benchmark")
    server = web.AppRunner(app, handler_cancellation=True, access_log=None)
    await server.setup()
    results = {}
    try:
        await web.TCPSite(server, "127.0.0.1", 0).start()
        port = server.addresses[0][1]
        async with openai.AsyncOpenAI(
            api_key="benchmark", base_url=f"http://127.0.0.1:{port}/v1", max_retries=0,
        ) as client:
            if (await client.models.list()).data[0].id != model.name:
                raise AssertionError("model alias mismatch")
            for level in (1, 4):
                modes = ("metrics_off", "metrics_on") if collector else ("direct", "http_sdk")
                runs = {mode: [] for mode in modes}
                expected = None
                for i in range(11 if collector else 7):
                    for mode in (list(runs) if i % 2 == 0 else list(reversed(runs))):
                        # Switch only between fully consumed waves on this private server.
                        engine.metrics = collector if mode == "metrics_on" else None
                        outputs, metrics = await measure(engine, client, model, level, mode != "direct")
                        if expected is None:
                            expected = outputs
                        if outputs != expected:
                            raise AssertionError("text, usage or finish reason mismatch")
                        if i:
                            runs[mode].append(metrics)
                results[level] = {
                    "medians": {k: {m: median(r[m] for r in rows) for m in rows[0]}
                                for k, rows in runs.items()},
                    "samples": runs,
                }
            if collector:
                # Include warm-ups. Scrape outside timed intervals.
                from prometheus_client.parser import text_string_to_metric_families

                async with aiohttp.ClientSession() as session:
                    async with session.get(f"http://127.0.0.1:{port}/metrics",
                                           headers={"Authorization": "Bearer benchmark"}) as res:
                        res.raise_for_status()
                        samples = text_string_to_metric_families(await res.text())
                        totals = {s.name: s.value for family in samples for s in family.samples
                                  if not s.labels}
                if (totals["inference_generated_tokens_total"] != 55 * 24
                        or totals["inference_first_text_seconds_count"] != 55
                        or totals["inference_kv_available_pages"] != totals["inference_kv_pages"]):
                    raise AssertionError("unexpected stream accounting or unreleased KV pages")
    finally:
        engine.metrics = collector
        await server.cleanup()
    print(json.dumps(dict(config=vars(args), torch=torch.__version__, openai=openai.__version__,
                          aiohttp=aiohttp.__version__, results=results), indent=2))


if __name__ == "__main__":
    asyncio.run(main(arguments()))
