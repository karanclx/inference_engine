"""Submit different prompts concurrently and check them against single-row decoding."""

import argparse
import asyncio

from inference_engine import InferenceEngine, InferenceRequest, ModelRegistry, ModelSpec
from inference_engine.providers.batched import DynamicBatchProvider
from inference_engine.providers.pytorch import PyTorchProvider
from inference_engine.torch_runner import TorchRunner


async def main(args):
    runner = await asyncio.to_thread(
        TorchRunner.load, args.model, scratch=True, preallocate=True,
        device=args.device, local_files_only=args.offline,
    )
    registry = ModelRegistry([ModelSpec("demo", "local", args.model, 32)])
    provider = DynamicBatchProvider(runner, max_batch_size=4, wait_ms=10)
    engine = InferenceEngine(registry, {"local": provider}, max_concurrency=4)
    requests = [
        InferenceRequest("demo", prompt, max_tokens=count, temperature=0)
        for prompt, count in [
            ("The prime numbers are", 16),
            ("The capital of France is", 9),
            ("One", 4),
            ("The most important principle of machine learning is", 12),
        ]
    ]
    outputs = await asyncio.gather(*(engine.infer(r) for r in requests))
    print("Batch size counts:", dict(provider.batch_sizes))
    baseline = InferenceEngine(registry, {"local": PyTorchProvider(runner)})
    for request, result in zip(requests, outputs, strict=True):
        expected = await baseline.infer(request)
        if (result.output, result.usage, result.finish_reason, result.request_id) != (
            expected.output, expected.usage, expected.finish_reason, expected.request_id
        ):
            raise AssertionError(f"mismatch for {request.prompt!r}")
        print(f"{request.prompt!r} -> {result.output!r} | {dict(result.usage)}")
    print("All results matched the single-row provider.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default="HuggingFaceTB/SmolLM2-135M")
    parser.add_argument("--offline", action="store_true")
    parser.add_argument("--device", choices=("cpu", "mps", "cuda"), default="cpu")
    asyncio.run(main(parser.parse_args()))
