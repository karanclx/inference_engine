"""Stream raw prompt completions from a resident PyTorch model."""

import argparse
import asyncio
import sys

from inference_engine import InferenceEngine, InferenceRequest, ModelRegistry, ModelSpec
from inference_engine.devices import device_name, resolve_device
from inference_engine.precision import PRECISIONS
from inference_engine.providers.pytorch import PyTorchProvider
from inference_engine.torch_runner import TorchRunner


async def main(args):
    runner = await asyncio.to_thread(
        TorchRunner.load, args.model, device=args.device,
        use_cache=not args.no_cache, preallocate=args.preallocate,
        awq_scales=args.awq_scales, kv_cache_dtype=args.kv_cache_dtype,
        precision=args.precision, fuse_projections=args.fuse_projections, metal_mlp=args.metal_mlp,
        autotune_mlp=args.autotune_mlp,
        sliding_window=args.sliding_window, local_files_only=args.offline, scratch=args.scratch,
    )
    device = runner.device
    if args.autotune_mlp is not None:
        report = runner.mlp_tuning
        source = "cache hit" if report["cache_hit"] else "calibrated"
        choices = " ".join(f"{shape}={row['choice']}" for shape, row in report["records"].items())
        print(f"MLP {source} | {choices}", file=sys.stderr)
    if args.speculative_tokens:
        from inference_engine.speculative import SpeculativeRunner

        runner = await asyncio.to_thread(
            SpeculativeRunner.from_target, runner, args.speculative_tokens,
            draft_model=args.draft_model, precision=args.precision, local_files_only=args.offline,
        )
    registry = ModelRegistry([ModelSpec("local", "torch", args.model, args.max_tokens)])
    engine = InferenceEngine(
        registry, {"torch": PyTorchProvider(runner)}, max_concurrency=1,
        max_queue_size=4, timeout_seconds=120,
    )
    request = InferenceRequest("local", args.prompt, temperature=args.temperature)
    async with engine.stream(request) as events:
        async for event in events:
            print(event.delta, end="", flush=True)
            if event.done:
                print(flush=True)
                print(
                    f"{device} | cache={not args.no_cache} | {event.finish_reason} | "
                    f"{dict(event.usage)} | total {event.elapsed_ms:.1f} ms",
                    file=sys.stderr,
                )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("prompt")
    parser.add_argument("--model", default="HuggingFaceTB/SmolLM2-135M")
    parser.add_argument("--speculative-tokens", type=int, help="verify up to K draft tokens")
    parser.add_argument("--draft-model", help="optional compatible scratch model instead of n-grams")
    parser.add_argument("--awq-scales", help="calibrated scale file for the INT4 target")
    parser.add_argument("--kv-cache-dtype", choices=("auto", "int8"), default="auto")
    parser.add_argument("--sliding-window", type=int,
                        help="override all attention layers with a local window including self")
    mlp = parser.add_mutually_exclusive_group()
    mlp.add_argument("--autotune-mlp", metavar="DIR",
                     help="calibrate packed and fused MPS kernels at startup and cache results in DIR")
    mlp.add_argument("--metal-mlp", action="store_true", help="enable packed FP16 or INT4 Metal MLP kernels")
    parser.add_argument("--fuse-projections", action="store_true",
                        help="pack QKV and gate/up once in the native decoder")
    parser.add_argument("--precision", choices=PRECISIONS, default="fp32")
    parser.add_argument("--device", type=device_name, metavar="auto|cpu|mps|cuda[:N]", default="cpu")
    parser.add_argument("--max-tokens", type=int, default=32)
    parser.add_argument("--temperature", type=float, default=0)
    parser.add_argument("--offline", action="store_true", help="only use local files")
    parser.add_argument("--scratch", action="store_true", help="use the in-repo Llama, Mistral or Qwen decoder")
    parser.add_argument("--preallocate", action="store_true", help="reserve scratch KV storage once")
    parser.add_argument("--no-cache", action="store_true", help="recompute each prefix")
    args = parser.parse_args()
    if args.device == "auto":
        args.device = str(resolve_device(args.device))
    if args.sliding_window is not None and (not args.scratch or args.sliding_window < 1):
        parser.error("--sliding-window requires a positive size and a native decoder")
    if (args.metal_mlp or args.autotune_mlp is not None) and (
            not args.scratch or args.device != "mps" or args.precision not in ("fp16", "int4")):
        parser.error("--metal-mlp or --autotune-mlp requires --scratch --precision {fp16,int4} --device mps")
    if args.fuse_projections and not args.scratch:
        parser.error("--fuse-projections requires a native decoder model")
    if args.draft_model and not args.speculative_tokens:
        parser.error("--draft-model requires --speculative-tokens")
    if args.speculative_tokens is not None and (
        args.speculative_tokens < 1 or not args.preallocate or not args.scratch
    ):
        parser.error("positive --speculative-tokens requires --scratch --preallocate")
    if args.precision != "fp32" and not args.scratch:
        parser.error("fp16, int8 and int4 require --scratch")
    if args.kv_cache_dtype == "int8" and not args.preallocate:
        parser.error("INT8 KV cache requires --scratch --preallocate")
    if args.preallocate and (not args.scratch or args.no_cache):
        parser.error("--preallocate requires --scratch and caching")
    asyncio.run(main(args))
