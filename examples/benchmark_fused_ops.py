"""Compare eager and fused FP16 layers on identical paged, teacher-forced inputs."""

import argparse
import json
from statistics import median

import torch

from benchmark_kv_int8 import trial
from benchmark_precision import TEXTS
from inference_engine.llama_layers import GroupedAttention, RMSNorm, SwiGLU
from inference_engine.metal_decoder import kernels
from inference_engine.paged_cache import PagePool
from inference_engine.torch_runner import TorchRunner


@torch.inference_mode()
def main(args):
    if kernels() is None:
        raise RuntimeError("FP16 Metal kernels unavailable")
    runner = TorchRunner.load(args.model, precision="fp16", scratch=True, preallocate=True,
                              device="mps", local_files_only=args.offline)
    layers = [m for m in runner.model.modules() if isinstance(m, (GroupedAttention, RMSNorm, SwiGLU))]
    if not layers:
        raise RuntimeError("expected a native decoder")
    tokens = runner.tokenizer.encode(" ".join(TEXTS))
    size = args.length + args.steps
    pool = PagePool(runner.model, 4 * ((size + 15) // 16) * 16, 16, attention="metal-decode")
    results = dict(config=vars(args), torch=torch.__version__)
    for batch in (1, 4):
        stream = tokens * (2 + size // len(tokens))
        ids = torch.tensor([stream[i:i + size] for i in range(batch)], device="mps")
        runs = {"eager": [], "fused": []}
        predictions = {}
        for i in range(args.repeats + 1):
            for mode in (runs if i % 2 == 0 else reversed(runs)):
                for layer in layers:
                    layer.fused_ops = mode == "fused"
                sample = trial(runner, pool, ids, args.length, args.steps)
                if i:
                    runs[mode].append(sample)
                elif batch == 1:
                    predictions[mode] = trial(runner, pool, ids, args.length, args.steps,
                                              quality=True).float().log_softmax(-1)
        if batch == 1:
            ref, test = predictions["eager"], predictions["fused"]
            results["quality"] = dict(
                positions=len(ref), top1_matches=int((ref.argmax(-1) == test.argmax(-1)).sum()),
                mean_kl_nats=torch.nn.functional.kl_div(
                    test, ref, log_target=True, reduction="batchmean").item())
        medians = {m: {k: median(r[k] for r in rows) for k in rows[0]} for m, rows in runs.items()}
        results[f"batch_{batch}"] = dict(medians=medians, samples=runs)
    print(json.dumps(results, indent=2, allow_nan=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default="Qwen/Qwen3-0.6B")
    parser.add_argument("--offline", action="store_true")
    parser.add_argument("--length", type=int, default=128)
    parser.add_argument("--steps", type=int, default=24)
    parser.add_argument("--repeats", type=int, default=6)
    args = parser.parse_args()
    if min(args.length, args.steps, args.repeats) < 1:
        parser.error("length, steps and repeats must be positive")
    main(args)
