"""Paired FIFO vs deadline admission through a private loopback HTTP server."""

import argparse
import asyncio
import json
from statistics import median

from aiohttp import web
import torch

from inference_engine import InferenceEngine, ModelRegistry, ModelSpec
from inference_engine.http_api import create_app
from inference_engine.load_test import Arrival, run, workload
from inference_engine.providers.continuous import ContinuousBatchProvider
from inference_engine.slo import add_targets, targets
from inference_engine.torch_runner import TorchRunner


async def trial(runner, policy, traffic, args, *, admission="off", adaptive_min_rows=None,
                prefix_cache=False, prime=None, scheduling_cost=None, simulate=False):
    provider = ContinuousBatchProvider(
        runner, scheduling_cost=scheduling_cost, simulate_batches=simulate, max_batch_size=args.batch, max_batch_tokens=args.capacity,
        page_size=16, prefix_cache=prefix_cache, attention="metal-decode", max_step_tokens=args.step,
        schedule_policy=policy, adaptive_min_rows=adaptive_min_rows, slo_targets=targets(args), admission_control=admission)
    model = ModelSpec("local", "local", runner.name, 128)
    engine = InferenceEngine(ModelRegistry([model]), {"local": provider},
                             max_concurrency=args.slots, max_queue_size=args.queue)
    server = web.AppRunner(create_app(engine, model, tokenizer=runner.tokenizer),
                           handler_cancellation=True, access_log=None)
    await server.setup()
    try:
        await web.TCPSite(server, "127.0.0.1", 0).start()
        url = f"http://127.0.0.1:{server.addresses[0][1]}/v1/completions"
        if prime:
            warmup = await run(url, "local", [Arrival(0, prime, 1)], targets(args))
            if warmup["summary"]["statuses"] != {"ok": 1}:
                raise RuntimeError("failed to prime prefix")
            await provider._worker
            if gate := provider.admission:
                if gate.simulator:
                    gate.simulator = type(gate.simulator)()
                gate.class_counts.clear()
                gate.class_errors.clear()
                gate.absolute_error_ms = 0
                gate.predictions = gate.misses = gate.shadow_hits = gate.shadow_misses = 0
                gate.decisions.clear()
        prefix = provider.pool.prefix
        if prefix:
            hits, reused = prefix.hits, prefix.reused_tokens
        report = await run(url, "local", traffic, targets(args))
    finally:
        await server.cleanup()
        if provider._worker:
            await provider._worker
    if provider.pool.available != provider.pool.count or engine._pending or provider._pending:
        raise AssertionError("KV pages or requests still in use")
    summary = report["summary"]
    if not summary["all"]["completed"]:
        raise RuntimeError("no completed requests, check the model and offered load")
    summary.update(peak_pages=provider.pool.peak_pages, chunks=provider.partial_prefills,
                   promotions=provider.slo.promotions if provider.slo else 0,
                   reductions=provider.slo.reductions if provider.slo else 0)
    if prefix:
        summary["cache"] = dict(hits=prefix.hits - hits, reused=prefix.reused_tokens - reused,
                                discounts=getattr(provider.slo, "discounts", 0))
    if control := provider.concurrency:
        summary["concurrency"] = dict(ceiling=control.ceiling, floor=control.floor, final=control.limit,
                                      lowest=control.lowest, windows=control.windows, changes=dict(control.changes))
    if gate := provider.admission:
        if gate.live:
            raise AssertionError("leaked admission state")
        if sim := gate.simulator:
            summary["simulation"] = {k: getattr(sim, k) for k in
                                     ("calls", "fallbacks", "rounds", "packed", "reused", "elapsed_ms")}
            if gate.mode == "shadow":
                summary["simulation"]["baseline_mae_ms"] = sim.baseline_error_ms / max(1, gate.predictions)
        summary["admission"] = dict(
            decisions={f"{k}/{r}": n for (k, r), n in gate.decisions.items()},
            predictions=gate.predictions, misses=gate.misses,
            class_mae_ms={k: gate.class_errors[k] / n for k, n in gate.class_counts.items()},
            mae_ms=gate.absolute_error_ms / max(1, gate.predictions),
            shadow_hits=gate.shadow_hits, shadow_misses=gate.shadow_misses,
            decode_ms=gate.decode_ms, prefill_ms=gate.prefill_ms,
        )
    return report


async def main(args):
    runner = TorchRunner.load(args.model, device="mps", precision="int4", scratch=True,
                              fuse_projections=True, preallocate=True, local_files_only=args.offline)
    results = {}
    for pattern in args.patterns:
        trials = {"fifo": [], "slo": []}
        paired = []
        for i in range(args.repeats + 1):
            traffic = workload(args.requests if i else 6, args.rate, pattern, args.seed + i,
                               args.cancel_every if i else 0)
            reports = {}
            for policy in (("fifo", "slo") if i % 2 else ("slo", "fifo")):
                reports[policy] = await trial(runner, policy, traffic, args)
                if i:
                    trials[policy].append(reports[policy]["summary"])
            if i:
                pairs = [(a, b) for a, b in zip(reports["fifo"]["rows"], reports["slo"]["rows"],
                                               strict=True) if a["status"] == b["status"] == "ok"]
                paired.append(dict(compared=len(pairs), identical=sum(
                    a["output_sha256"] == b["output_sha256"] for a, b in pairs)))
        fields = ("goodput_rps", "output_tps", "good", "promotions", "reductions")
        medians = {name: {key: median(row[key] for row in rows) for key in fields}
                   for name, rows in trials.items()}
        results[pattern] = dict(medians=medians, trials=trials, output_checks=paired)
    print(json.dumps(dict(config=vars(args), gpu=torch.backends.mps.get_name(),
                          torch=str(torch.__version__), results=results), indent=2, allow_nan=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default="Qwen/Qwen3-0.6B")
    parser.add_argument("--patterns", nargs="+", choices=("poisson", "fixed", "burst"),
                        default=["poisson", "burst"])
    parser.add_argument("--offline", action="store_true")
    for name, default in dict(requests=36, seed=57, batch=4, slots=16, queue=32,
                              capacity=1024, step=64, repeats=4, cancel_every=0).items():
        parser.add_argument("--" + name.replace("_", "-"), type=int, default=default)
    parser.add_argument("--rate", type=float, default=12)
    add_targets(parser)
    args = parser.parse_args()
    if args.repeats < 1:
        parser.error("at least one repeat required")
    asyncio.run(main(args))
