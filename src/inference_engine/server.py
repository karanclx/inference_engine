"""Serve one resident checkpoint on localhost with an OpenAI-compatible text API."""

import argparse
from math import isfinite
import os
import re

from aiohttp import web

from inference_engine import InferenceEngine, ModelRegistry, ModelSpec
from inference_engine.http_api import create_app
from inference_engine.devices import device_name, resolve_device
from inference_engine.precision import PRECISIONS
from inference_engine.slo import add_targets, targets


def arguments(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group()
    source.add_argument("--model", default="HuggingFaceTB/SmolLM2-135M")
    source.add_argument("--echo", action="store_true", help="offline transport check without weights")
    parser.add_argument("--served-model-name", default="local")
    parser.add_argument("--lora-modules", nargs="+", action="extend", default=[],
                        metavar="NAME=DIR", help="local PEFT adapters served as model names")
    parser.add_argument("--lora-root", help="enable runtime LoRA under this trusted directory")
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--enable-metrics", action="store_true", help="serve Prometheus at /metrics")
    parser.add_argument("--profile-dir", help="write a bounded native layer capture at server shutdown")
    parser.add_argument("--profile-steps", type=int, default=8, help="maximum samples per phase")
    parser.add_argument("--profile-skip", type=int, default=0, help="warmup forwards per phase")
    parser.add_argument("--profile-every", type=int, default=1, help="sample stride per phase")
    parser.add_argument("--offline", action="store_true")
    parser.add_argument("--device", type=device_name, metavar="auto|cpu|mps|cuda[:N]", default="cpu")
    parser.add_argument("--awq-scales", help="calibrated scale file for the INT4 target")
    parser.add_argument("--kv-cache-dtype", choices=("auto", "int8"), default="auto")
    parser.add_argument("--sliding-window", type=int,
                        help="override all attention layers with a local window including self")
    mlp = parser.add_mutually_exclusive_group()
    mlp.add_argument("--execution-plan", metavar="FILE",
                     help="load a measured paged MPS configuration from examples/tune_execution.py")
    mlp.add_argument("--autotune-mlp", metavar="DIR",
                     help="calibrate packed and fused MPS kernels at startup and cache results in DIR")
    mlp.add_argument("--metal-mlp", action="store_true",
                        help="fuse small dense FP16 or INT4 MLPs on MPS and enable projection packing")
    parser.add_argument("--fuse-projections", action="store_true",
                        help="pack QKV and gate/up once in the native decoder")
    parser.add_argument("--precision", choices=PRECISIONS, default="fp32")
    parser.add_argument("--attention", choices=("auto", "torch", "sdpa", "triton", "metal", "metal-decode"),
                        default="auto", help="auto selects SDPA on CUDA and torch elsewhere")
    parser.add_argument("--autotune-triton", metavar="DIR",
                        help="benchmark Triton paged decode at startup and cache launch choices")
    parser.add_argument("--cuda-graphs", type=int, nargs="+", default=(), metavar="BATCH",
                        help="capture exact decode batch sizes at startup, e.g. 1 2 4")
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--batch-tokens", type=int, default=4096)
    parser.add_argument("--page-size", type=int, default=16)
    parser.add_argument("--step-tokens", type=int)
    parser.add_argument("--preempt", action="store_true")
    add_targets(parser)
    parser.add_argument("--admission-control", choices=("off", "shadow", "enforce"), default="off",
                        help="estimate first-token deadline and KV pressure before SLO enqueue")
    parser.add_argument("--admission-kv-waves", type=float, default=2.0,
                        help="limit outstanding page demand in multiples of the KV pool")
    parser.add_argument("--admission-min-success", type=float, default=.8,
                        help="historical error quantile for the TTFT safety margin")
    parser.add_argument("--schedule-policy", choices=("fifo", "lpm", "slo", "workload", "cache-workload"), default="fifo")
    parser.add_argument("--simulate-batches", action="store_true",
                        help="preview calibrated decode and prefill iterations for admission")
    parser.add_argument("--calibrate-scheduler", action="store_true",
                        help="time local prefill, decode and enabled KV tiers before serving")
    parser.add_argument("--prefix-cache", action="store_true")
    parser.add_argument("--async-kv", action="store_true", help="pipeline CPU KV transfers")
    parser.add_argument("--offload-policy", choices=("always", "reuse", "adaptive"), default="always",
                        help="CPU KV policy: always, repeated prefixes, or measured costs and reuse")
    parser.add_argument("--min-spill-tokens", type=int, default=0,
                        help="recompute shorter preempted histories instead of copying them")
    parser.add_argument("--persist-kv", action="store_true",
                        help="reuse base-model prefixes between runs in a private --disk-kv-dir")
    parser.add_argument("--async-disk", action="store_true", help="queue SSD transfers on a worker")
    parser.add_argument("--kv-prefetch", action="store_true", help="read the next queued prefix into CPU KV")
    parser.add_argument("--disk-kv-tokens", type=int, default=0,
                        help="worker-local disk capacity in tokens behind CPU KV")
    parser.add_argument("--disk-kv-dir", help="existing directory for disk KV storage")
    parser.add_argument("--cpu-kv-tokens", type=int, default=0,
                        help="host KV capacity in tokens for prefix reuse and preemption")
    parser.add_argument("--max-tokens", type=int, default=512)
    parser.add_argument("--adaptive-min-rows", type=int, metavar="N",
                        help="enable adaptive concurrency with slo, workload or cache-workload and a running batch floor of N")
    parser.add_argument("--slots", type=int, default=8)
    parser.add_argument("--queue", type=int, default=32)
    parser.add_argument("--timeout", type=float, default=120)
    args = parser.parse_args(argv)
    if args.device == "auto" and not args.echo:
        args.device = str(resolve_device("auto"))
    if args.attention == "auto":
        args.attention = "sdpa" if args.device.startswith("cuda") else "torch"
    if args.profile_dir is not None and (args.echo or not args.profile_dir.strip()):
        parser.error("--profile-dir requires a native model and a nonempty directory")
    if min(args.profile_steps, args.profile_every) < 1 or args.profile_skip < 0:
        parser.error("positive profile steps and stride and nonnegative skip required")
    if not args.profile_dir and (args.profile_steps, args.profile_skip, args.profile_every) != (8, 0, 1):
        parser.error("profile options require --profile-dir")
    if args.lora_root is not None and (not args.lora_root.strip() or args.echo or args.awq_scales):
        parser.error("--lora-root requires a directory and a native model without AWQ folding")
    if args.lora_modules and (args.echo or args.awq_scales):
        parser.error("--lora-modules requires a native model without AWQ folding")
    args.adapters = {}
    for item in args.lora_modules:
        alias, _, path = item.partition("=")
        if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]*", alias) or not path.strip():
            parser.error("expected --lora-modules NAME=DIR")
        if alias in args.adapters or alias == args.served_model_name:
            parser.error(f"duplicate served model name {alias!r}")
        args.adapters[alias] = path
    if args.sliding_window is not None and (args.echo or args.sliding_window < 1):
        parser.error("--sliding-window requires a positive size and a native decoder")
    if (args.metal_mlp or args.autotune_mlp is not None) and (
            args.echo or args.device != "mps" or args.precision not in ("fp16", "int4")):
        parser.error("--metal-mlp or --autotune-mlp requires a native FP16 or INT4 model on MPS")
    if args.execution_plan is not None:
        if (args.echo or args.device != "mps" or args.precision not in ("fp16", "int4")
                or not os.path.isfile(args.execution_plan)):
            parser.error("--execution-plan requires a plan file and a native FP16 or INT4 model on MPS")
        if (args.step_tokens is not None or args.page_size != 16 or args.attention != "torch"
                or args.preempt):
            parser.error("the execution plan controls attention, page size and prefill chunking")
        args.fuse_projections = True
    if args.fuse_projections and args.echo:
        parser.error("--fuse-projections requires a native decoder model")
    if args.echo and args.kv_cache_dtype != "auto":
        parser.error("INT8 KV cache requires a model")
    if args.awq_scales and (args.echo or args.precision != "int4"):
        parser.error("--awq-scales requires a model and --precision int4")
    if args.autotune_triton is not None and (
            args.attention != "triton" or not args.autotune_triton.strip()):
        parser.error("--autotune-triton requires --attention triton and a cache directory")
    if args.cuda_graphs:
        if (args.echo or not args.device.startswith("cuda") or args.attention not in ("sdpa", "triton")
                or args.profile_dir):
            parser.error("--cuda-graphs requires CUDA SDPA or Triton without layer profiling")
        if (len(set(args.cuda_graphs)) != len(args.cuda_graphs) or min(args.cuda_graphs) < 1
                or max(args.cuda_graphs) > min(args.batch_size, args.step_tokens or args.batch_size)):
            parser.error("graph batches must be unique positive sizes within the batch and step limits")
    if args.attention == "triton" and (args.echo or not args.device.startswith("cuda")):
        parser.error("Triton requires a native decoder on NVIDIA CUDA")
    if args.attention.startswith("metal") and args.device != "mps":
        parser.error("Metal attention requires MPS")
    try:
        args.slo_targets = targets(args)
    except ValueError as exc:
        parser.error(str(exc))
    if args.simulate_batches and (not args.calibrate_scheduler or args.admission_control == "off"
                                  or args.preempt or (not args.step_tokens and not args.execution_plan)):
        parser.error("--simulate-batches requires calibration, admission and chunking without preemption")
    if args.calibrate_scheduler and args.schedule_policy != "cache-workload":
        parser.error("--calibrate-scheduler requires --schedule-policy cache-workload")
    deadline_policy = args.schedule_policy in ("slo", "workload", "cache-workload")
    if args.adaptive_min_rows is not None:
        if not deadline_policy or not 1 <= args.adaptive_min_rows <= min(
                args.batch_size, args.step_tokens or args.batch_size, args.slots):
            parser.error("--adaptive-min-rows requires slo, workload or cache-workload and a floor within batch, step and slot limits")
    if args.admission_control != "off" and not deadline_policy:
        parser.error("--admission-control requires --schedule-policy slo, workload or cache-workload")
    if (not isfinite(args.admission_kv_waves) or args.admission_kv_waves < 1
            or not 0 < args.admission_min_success <= 1):
        parser.error("admission KV waves must be >= 1 and min success in (0, 1]")
    if deadline_policy and args.echo:
        parser.error("SLO scheduling requires a native decoder")
    if args.schedule_policy in ("lpm", "cache-workload") and (args.echo or not args.prefix_cache):
        parser.error(f"{args.schedule_policy} scheduling requires a model and --prefix-cache")
    if args.preempt and not args.step_tokens:
        parser.error("--preempt requires --step-tokens")
    if args.page_size < 1 or args.batch_tokens < 1 or args.batch_tokens % args.page_size:
        parser.error("choose a positive batch token budget divisible by the page size")
    if (args.cpu_kv_tokens < 0 or args.cpu_kv_tokens % args.page_size
            or (args.cpu_kv_tokens and (args.echo or not (args.prefix_cache or args.preempt)))):
        parser.error("--cpu-kv-tokens requires a model, page alignment and --prefix-cache or --preempt")
    if (args.disk_kv_tokens < 0 or args.disk_kv_tokens % args.page_size
            or (args.disk_kv_tokens and not args.cpu_kv_tokens)
            or (args.disk_kv_dir is not None and (not args.disk_kv_tokens or not os.path.isdir(args.disk_kv_dir)))):
        parser.error("disk KV requires --cpu-kv-tokens, a page-aligned disk budget and a valid directory")
    if args.persist_kv and not (args.prefix_cache and args.disk_kv_dir and args.disk_kv_tokens):
        parser.error("--persist-kv requires --prefix-cache, --disk-kv-dir and --disk-kv-tokens")
    if args.async_disk and not args.disk_kv_tokens:
        parser.error("--async-disk requires --disk-kv-tokens")
    if args.kv_prefetch and not (args.async_disk and args.prefix_cache):
        parser.error("--kv-prefetch requires --async-disk and --prefix-cache")
    if (args.async_kv or args.offload_policy != "always" or args.min_spill_tokens) and not args.cpu_kv_tokens:
        parser.error("transfer settings require --cpu-kv-tokens")
    if args.offload_policy == "reuse" and not args.prefix_cache:
        parser.error("reuse requires --prefix-cache")
    if args.min_spill_tokens < 0 or (args.min_spill_tokens and not args.preempt):
        parser.error("--min-spill-tokens requires --preempt and a nonnegative threshold")
    return args


def build_engine(args):
    tokenizer = None
    if args.echo:
        from inference_engine.providers.echo import EchoProvider

        provider = EchoProvider()
    else:
        from inference_engine.providers.continuous import ContinuousBatchProvider
        from inference_engine.torch_runner import TorchRunner

        runner = TorchRunner.load(
            args.model, scratch=True, preallocate=True, device=args.device,
            awq_scales=args.awq_scales, kv_cache_dtype=args.kv_cache_dtype,
            precision=args.precision, fuse_projections=args.fuse_projections, metal_mlp=args.metal_mlp,
            autotune_mlp=args.autotune_mlp,
            sliding_window=args.sliding_window, local_files_only=args.offline,
            lora_adapters=args.adapters,
        )
        tokenizer = runner.tokenizer
        options = dict(max_batch_size=args.batch_size, max_batch_tokens=args.batch_tokens,
                       page_size=args.page_size, max_step_tokens=args.step_tokens, attention=args.attention)
        if args.execution_plan is not None:
            from inference_engine.execution_plan import apply, identity, load_plan

            key = identity(runner, args.precision, args.batch_tokens, args.batch_size, args.awq_scales)
            plan, choices = load_plan(args.execution_plan, key)
            apply(runner, plan, choices)
            options = plan.options(args.batch_tokens)
        if args.adaptive_min_rows is not None:
            options["max_batch_size"] = min(options["max_batch_size"], args.slots)
        if args.simulate_batches and not options["max_step_tokens"]:
            raise ValueError("batch simulation requires a chunked execution plan")
        if args.autotune_triton:
            from inference_engine.triton_tuning import tune_model

            limit = min(options["max_batch_size"], args.step_tokens or args.batch_size)
            choices, hit = tune_model(runner, args.autotune_triton, args.page_size,
                                      args.batch_tokens, limit, args.cuda_graphs)
            options["triton_tuning"] = choices
            selected = sum((c.tile, c.warps, c.splits) != (32, 4, bucket)
                           for (_, bucket), c in choices.items())
            source = "cache hit" if hit else "measured"
            print(f"Triton tuning ({source}) selected alternatives for {selected}/{len(choices)} shapes")
        if args.calibrate_scheduler:
            from inference_engine.calibration import calibrate

            options["scheduling_cost"] = calibrate(
                runner, capacity=args.batch_tokens, page=options["page_size"],
                batch=options["max_batch_size"], step=options["max_step_tokens"],
                attention=options["attention"], cpu=bool(args.cpu_kv_tokens),
                disk=bool(args.disk_kv_tokens), directory=args.disk_kv_dir, cuda_graphs=args.cuda_graphs,
                triton_tuning=options.get("triton_tuning"))
        provider = ContinuousBatchProvider(
            runner, **options, preempt=args.preempt, simulate_batches=args.simulate_batches,
            cuda_graphs=args.cuda_graphs,
            prefix_cache=args.prefix_cache, schedule_policy=args.schedule_policy,
            adaptive_min_rows=args.adaptive_min_rows,
            slo_targets=args.slo_targets, admission_control=args.admission_control,
            admission_kv_waves=args.admission_kv_waves, admission_min_success=args.admission_min_success,
            async_disk=args.async_disk, kv_prefetch=args.kv_prefetch, persist_kv=args.persist_kv,
            disk_kv_tokens=args.disk_kv_tokens, disk_kv_dir=args.disk_kv_dir,
            cpu_kv_tokens=args.cpu_kv_tokens, async_kv=args.async_kv,
            offload_policy=args.offload_policy, min_spill_tokens=args.min_spill_tokens,
        )
    model = ModelSpec(args.served_model_name, "local", "echo" if args.echo else args.model,
                      args.max_tokens)
    registry = ModelRegistry([model])
    runtime = None
    if args.lora_root:
        from inference_engine.lora_runtime import LoRARuntime

        runtime = LoRARuntime(runner, registry, model, args.lora_root)
    else:
        for name in args.adapters:
            registry.register(ModelSpec(name, "local", args.model, args.max_tokens, adapter=name))
    metrics = None
    if args.enable_metrics:
        from inference_engine.metrics import ServingMetrics

        metrics = ServingMetrics(provider)
    engine = InferenceEngine(
        registry, {"local": provider}, max_concurrency=args.slots,
        max_queue_size=args.queue, timeout_seconds=args.timeout, metrics=metrics, lora_runtime=runtime,
    )
    return engine, model, tokenizer


def main():
    args = arguments()
    admin_key = os.getenv("INFERENCE_LORA_ADMIN_KEY")
    if args.lora_root and not admin_key:
        raise SystemExit("Set INFERENCE_LORA_ADMIN_KEY to enable runtime LoRA")
    engine, model, tokenizer = build_engine(args)
    app = create_app(engine, model, tokenizer=tokenizer, api_key=os.getenv("INFERENCE_API_KEY"),
                     admin_key=admin_key)
    if args.cpu_kv_tokens or args.profile_dir:
        async def close_cache(app):
            provider = engine._providers[model.provider]
            try:
                if provider._worker:
                    await provider._worker
            finally:
                if provider.pool.host:
                    provider.pool.host.close()

        app.on_cleanup.append(close_cache)
    options = dict(host="127.0.0.1", port=args.port, handler_cancellation=True, access_log=None)
    if not args.profile_dir:
        web.run_app(app, **options)
        return

    from inference_engine.layer_profiler import LayerProfiler
    from inference_engine.profile_report import export

    decoder = engine._providers[model.provider].runner.model
    with LayerProfiler(decoder, steps=args.profile_steps, skip=args.profile_skip,
                       every=args.profile_every) as capture:
        web.run_app(app, **options)
    print("Layer profile saved in", export(capture.report, args.profile_dir))


if __name__ == "__main__":
    main()
