"""See short requests finish during a longer generation, then verify every output."""

import argparse
import asyncio
from time import perf_counter

from inference_engine import InferenceEngine, InferenceRequest, ModelRegistry, ModelSpec
from inference_engine.precision import PRECISIONS
from inference_engine.providers.continuous import ContinuousBatchProvider
from inference_engine.providers.pytorch import PyTorchProvider
from inference_engine.torch_runner import TorchRunner


async def main(args):
    runner = TorchRunner.load(
        args.model, device=args.device, scratch=True, preallocate=True,
        awq_scales=args.awq_scales, kv_cache_dtype=args.kv_cache_dtype,
        precision=args.precision, local_files_only=args.offline,
    )
    registry = ModelRegistry([ModelSpec("chat", "local", args.model, 48)])
    provider = ContinuousBatchProvider(
        runner, max_batch_size=2, wait_ms=10, page_size=args.page_size, attention=args.attention,
        max_batch_tokens=args.batch_tokens, max_step_tokens=args.step_tokens,
    )
    engine = InferenceEngine(registry, {"local": provider}, max_concurrency=4)
    requests = [
        InferenceRequest("chat", text, max_tokens=limit, request_id=name, temperature=0)
        for name, text, limit in [
            ("long", "List the first twenty prime numbers in order.", 40),
            ("short", "One", 5),
            ("late A", "The capital of France is", 9),
            ("late B", "The sequence of prime numbers begins with 2, 3, 5,", 12),
        ]
    ]
    started = perf_counter()
    first = asyncio.Event()

    async def consume(index):
        request = requests[index]
        if index >= 2:
            await first.wait()
        text = []
        async with engine.stream(request) as events:
            async for event in events:
                if index == 0:
                    first.set()
                text.append(event.delta)
                if event.done:
                    print(f"{(perf_counter()-started)*1000:7.1f} ms  {event.request_id:<7}"
                          f" {event.usage['completion_tokens']} tokens")
                    return "".join(text), event.usage, event.finish_reason, event.request_id

    results = await asyncio.gather(*(consume(i) for i in range(len(requests))))
    print("Rows admitted during decoding:", provider.refilled_rows)
    baseline = InferenceEngine(registry, {"local": PyTorchProvider(runner)})
    for request, result in zip(requests, results, strict=True):
        expected = await baseline.infer(request)
        if result != (expected.output, expected.usage, expected.finish_reason, expected.request_id):
            raise AssertionError(f"output mismatch for {request.request_id}")
    print("All four results matched independent decoding.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default="HuggingFaceTB/SmolLM2-135M")
    parser.add_argument("--awq-scales", help="calibrated scale file for the INT4 target")
    parser.add_argument("--kv-cache-dtype", choices=("auto", "int8"), default="auto")
    parser.add_argument("--precision", choices=PRECISIONS, default="fp32")
    parser.add_argument("--device", choices=("cpu", "mps", "cuda"), default="cpu")
    parser.add_argument("--offline", action="store_true")
    parser.add_argument("--attention", choices=("torch", "metal", "metal-decode"), default="torch")
    parser.add_argument("--page-size", type=int)
    parser.add_argument("--batch-tokens", type=int)
    parser.add_argument("--step-tokens", type=int, help="requires --page-size")
    args = parser.parse_args()
    if args.attention != "torch" and (args.device != "mps" or not args.page_size):
        parser.error("Metal attention requires --device mps and --page-size")
    if args.step_tokens is not None and (args.step_tokens < 1 or args.page_size is None):
        parser.error("--step-tokens must be positive and requires --page-size")
    asyncio.run(main(args))
