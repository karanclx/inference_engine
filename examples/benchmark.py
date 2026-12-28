"""Sweep streaming client concurrency against Echo, Ollama or PyTorch."""

import argparse
import asyncio
import json
import math
import sys
from contextlib import AsyncExitStack
from dataclasses import asdict

from inference_engine import InferenceEngine, InferenceRequest, ModelRegistry, ModelSpec
from inference_engine.benchmark import benchmark
from inference_engine.precision import PRECISIONS
from inference_engine.providers.echo import EchoProvider


def arguments():
    parser = argparse.ArgumentParser(description=__doc__)
    backend = parser.add_mutually_exclusive_group()
    backend.add_argument("--model", help="Ollama model name (default uses offline Echo)")
    backend.add_argument("--torch-model", help="Transformers model ID or local directory")
    parser.add_argument("--speculative-tokens", type=int, help="verify up to K draft tokens")
    parser.add_argument("--draft-model", help="optional compatible scratch model instead of n-grams")
    parser.add_argument("--awq-scales", help="calibrated scale file for the INT4 target")
    parser.add_argument("--kv-cache-dtype", choices=("auto", "int8"), default="auto")
    parser.add_argument("--precision", choices=PRECISIONS, default="fp32")
    parser.add_argument("--device", choices=("cpu", "mps", "cuda"), default="cpu")
    parser.add_argument("--scratch", action="store_true", help="use the in-repo Llama decoder")
    parser.add_argument("--preallocate", action="store_true", help="reserve scratch KV storage once")
    parser.add_argument("--no-cache", action="store_true", help="disable PyTorch KV reuse")
    parser.add_argument("--batch-size", type=int, help="enable dynamic batching up to this many rows")
    parser.add_argument("--continuous", action="store_true", help="refill rows during decoding")
    parser.add_argument("--attention", choices=("torch", "metal", "metal-decode"), default="torch")
    parser.add_argument("--preempt", action="store_true", help="allow KV preemption and replay")
    parser.add_argument("--step-tokens", type=int, help="decode and prefill positions per iteration")
    parser.add_argument("--prefix-cache", action="store_true", help="reuse full prompt pages")
    parser.add_argument("--page-size", type=int, help="enable paged KV with this many tokens per page")
    parser.add_argument("--batch-wait-ms", type=float, default=2.0)
    parser.add_argument("--batch-tokens", type=int, help="KV positions per dense batch or page pool")
    parser.add_argument("--offline", action="store_true", help="only use cached PyTorch files")
    parser.add_argument("--prompt", default="List the first twenty prime numbers in order.")
    parser.add_argument("--max-tokens", type=int, default=32)
    parser.add_argument("--concurrency", type=int, nargs="+", default=[1, 2, 4])
    parser.add_argument("--requests", type=int, default=20, help="attempts per concurrency")
    parser.add_argument("--warmup", type=int, default=1, help="serial warmups per level")
    parser.add_argument("--slots", type=int, default=1, help="active engine permits")
    parser.add_argument("--queue", type=int, default=16, help="engine waiting slots")
    parser.add_argument("--first-ms", type=float, default=500)
    parser.add_argument("--total-ms", type=float, default=3000)
    parser.add_argument("--json", action="store_true", help="emit summary and raw samples")
    args = parser.parse_args()
    if args.awq_scales and (not args.torch_model or args.precision != "int4"):
        parser.error("--awq-scales requires --torch-model and --precision int4")
    if args.draft_model and not args.speculative_tokens:
        parser.error("--draft-model requires --speculative-tokens")
    if args.speculative_tokens is not None and (
        args.speculative_tokens < 1 or not args.preallocate or not args.scratch
    ):
        parser.error("positive --speculative-tokens requires --scratch --preallocate")
    if args.precision != "fp32" and not args.scratch:
        parser.error("fp16, int8 and int4 require --scratch")
    if args.speculative_tokens and args.batch_size is not None:
        parser.error("speculative decoding currently runs without --batch-size")
    if args.attention != "torch" and (args.device != "mps" or args.page_size is None):
        parser.error("Metal attention requires --device mps and --page-size")
    if args.preempt and args.step_tokens is None:
        parser.error("--preempt requires --step-tokens")
    if args.step_tokens is not None and (args.step_tokens < 1 or args.page_size is None):
        parser.error("--step-tokens must be positive and requires --page-size")
    if args.prefix_cache and args.page_size is None:
        parser.error("--prefix-cache requires --page-size")
    if args.page_size is not None:
        if not args.continuous or args.page_size < 1:
            parser.error("--page-size must be positive and requires --continuous")
        if args.batch_tokens is not None and args.batch_tokens % args.page_size:
            parser.error("--batch-tokens must be divisible by --page-size")
    if args.continuous and args.batch_size is None:
        parser.error("--continuous requires --batch-size")
    if args.batch_size is not None:
        if not args.preallocate or args.batch_size < 1:
            parser.error("dynamic batching requires --preallocate and a positive --batch-size")
        if args.batch_tokens is not None and args.batch_tokens < 1:
            parser.error("--batch-tokens must be positive")
        if not math.isfinite(args.batch_wait_ms) or args.batch_wait_ms < 0:
            parser.error("--batch-wait-ms must be finite and nonnegative")
    elif args.batch_tokens is not None or args.batch_wait_ms != 2.0:
        parser.error("configure --batch-size before setting batch limits")
    if args.kv_cache_dtype == "int8" and not args.preallocate:
        parser.error("INT8 KV cache requires --scratch --preallocate")
    if args.preallocate and (not args.scratch or args.no_cache):
        parser.error("--preallocate requires --scratch and caching")
    if not all(1 <= c <= args.requests for c in args.concurrency):
        parser.error("each concurrency must be between 1 and --requests")
    if min(args.slots, args.max_tokens) < 1 or min(args.warmup, args.queue) < 0:
        parser.error("invalid slots, token limit, warmup or queue")
    if not all(math.isfinite(x) and x > 0 for x in (args.first_ms, args.total_ms)):
        parser.error("targets must be positive and finite")
    if not args.torch_model and (args.scratch or args.no_cache or args.offline or args.device != "cpu"):
        parser.error("--scratch, --no-cache, --offline and accelerator devices require --torch-model")
    if any(x is not None and not x.strip() for x in (args.prompt, args.model, args.torch_model)):
        parser.error("empty prompt or model")
    return args


def show(row):
    def fmt(number):
        return "-" if number is None else f"{number:.2f}"

    print(f"clients={row['concurrency']}  {row['statuses']}  "
          f"met={row['met_targets']}/{row['attempts']}  "
          f"req/s={row['requests_per_second']:.2f}  "
          f"good/s={row['goodput_per_second']:.2f}  "
          f"output tokens/s={fmt(row['output_tokens_per_second'])}")
    print(f"  finish reasons: {row['finish_reasons']}")
    for key in ("latency_ms", "first_text_ms", "queue_ms", "tpot_ms"):
        values = row[key]
        times = " / ".join(fmt(values[p]) for p in ("p50", "p95", "p99"))
        print(f"  {key:<15} p50 / p95 / p99 = {times}  (n={values['n']})")


async def main(args):
    async with AsyncExitStack() as stack:
        checkpoint = args.torch_model or args.model or "echo"
        if args.torch_model:
            from inference_engine.providers.pytorch import PyTorchProvider
            from inference_engine.torch_runner import TorchRunner

            runner = await asyncio.to_thread(
                TorchRunner.load, checkpoint, device=args.device,
                use_cache=not args.no_cache, preallocate=args.preallocate,
                awq_scales=args.awq_scales, kv_cache_dtype=args.kv_cache_dtype,
                precision=args.precision, local_files_only=args.offline, scratch=args.scratch,
            )
            if args.speculative_tokens:
                from inference_engine.speculative import SpeculativeRunner

                runner = await asyncio.to_thread(
                    SpeculativeRunner.from_target, runner, args.speculative_tokens,
                    draft_model=args.draft_model, precision=args.precision, local_files_only=args.offline,
                )
            if args.batch_size is None:
                provider = PyTorchProvider(runner)
            else:
                from inference_engine.providers.batched import DynamicBatchProvider

                from inference_engine.providers.continuous import ContinuousBatchProvider

                provider_class = ContinuousBatchProvider if args.continuous else DynamicBatchProvider
                provider = provider_class(
                    runner, max_batch_size=args.batch_size, wait_ms=args.batch_wait_ms,
                    max_batch_tokens=args.batch_tokens,
                    **(dict(page_size=args.page_size, prefix_cache=args.prefix_cache,
                            max_step_tokens=args.step_tokens, preempt=args.preempt,
                            attention=args.attention)
                       if args.continuous else {}),
                )
        elif args.model:
            import httpx

            from inference_engine.providers.ollama import OllamaProvider

            client = await stack.enter_async_context(httpx.AsyncClient(
                base_url="http://127.0.0.1:11434", timeout=None, trust_env=False
            ))
            provider = OllamaProvider(client)
        else:
            provider = EchoProvider()
        engine = InferenceEngine(
            ModelRegistry([ModelSpec("bench", "local", checkpoint, args.max_tokens)]),
            {"local": provider}, timeout_seconds=120,
            max_concurrency=args.slots, max_queue_size=args.queue,
        )
        request = InferenceRequest("bench", args.prompt, temperature=0)
        config = {k: v for k, v in vars(args).items() if k not in ("json", "prompt")}
        config.update(prompt_chars=len(args.prompt), temperature=0, timeout_seconds=120)
        if not args.json:
            print(f"{checkpoint} | slots={args.slots} queue={args.queue} | "
                  f"targets first <= {args.first_ms:g} ms, total <= {args.total_ms:g} ms")
        rows = []
        failed = False
        for level in args.concurrency:
            if args.batch_size is not None:
                provider.batch_sizes.clear()
                if args.continuous:
                    provider.refilled_rows = 0
                    provider.peak_step_tokens = provider.partial_prefills = 0
                    provider.preemptions = provider.resumptions = 0
                    provider.recomputed_tokens = provider.prefill_restarts = 0
            run = await benchmark(
                engine, request, concurrency=level, requests=args.requests, warmup=args.warmup
            )
            row = run.summary(first_text_ms=args.first_ms, latency_ms=args.total_ms)
            if args.batch_size is not None:
                # The benchmark helper runs warmups serially before the timed trials.
                provider.batch_sizes[1] -= args.warmup
                row["batch_sizes"] = dict(+provider.batch_sizes)
                if args.continuous:
                    row["refilled_rows"] = provider.refilled_rows
                    if args.step_tokens:
                        row["scheduler_including_warmup"] = {
                            "peak_step_tokens": provider.peak_step_tokens,
                            "partial_prefills": provider.partial_prefills,
                            "preemptions": provider.preemptions,
                            "resumptions": provider.resumptions,
                            "recomputed_tokens": provider.recomputed_tokens,
                            "prefill_restarts": provider.prefill_restarts,
                        }
                    if not args.json:
                        print(f"  refilled rows: {provider.refilled_rows}")
                        if args.preempt:
                            print(f"  preemptions: {provider.preemptions}, "
                                  f"resumed: {provider.resumptions}, "
                                  f"recomputed tokens: {provider.recomputed_tokens}")
                if not args.json:
                    print(f"  batch size counts: {row['batch_sizes']}")
            failed |= row["completed"] == 0
            if args.json:
                rows.append({**row, "samples": [asdict(s) for s in run.samples]})
            else:
                show(row)
        if args.json:
            print(json.dumps({"config": config, "runs": rows}, allow_nan=False))
        return int(failed)


if __name__ == "__main__":
    try:
        sys.exit(asyncio.run(main(arguments())))
    except RuntimeError as exc:
        sys.exit(f"{exc}. Check the local server and model, or use --warmup 0 to count errors.")
