"""A/B test native INT4 prompt kernels with one resident checkpoint on Apple Silicon."""

import argparse
import json
from statistics import median

import torch
from torch.nn import functional as F

from benchmark_kv_int8 import trial
from benchmark_precision import TEXTS
from inference_engine.int4 import Int4Linear
from inference_engine.int4_prefill import kernels, strategy
from inference_engine.paged_cache import PagePool
from inference_engine.torch_runner import TorchRunner


def select(layers, mode):
    for layer in layers:
        layer.use_metal_prefill = mode == "optimized"


@torch.inference_mode()
def compare(model, layers, ids):
    scores = []
    for mode in ("previous", "optimized"):
        select(layers, mode)
        scores.append(model(ids).logits.flatten(0, 1).cpu().float().log_softmax(-1))
    ref, actual = scores
    return dict(positions=len(ref), top1_agreement=(ref.argmax(-1) == actual.argmax(-1)).float().mean().item(),
                mean_kl_nats=F.kl_div(actual, ref, log_target=True, reduction="batchmean").item())


def main(args):
    runner = TorchRunner.load(args.model, device="mps", precision="int4", scratch=True,
                              preallocate=True, local_files_only=args.offline)
    layers = [m for m in runner.model.modules() if isinstance(m, Int4Linear)]
    if not layers or kernels() is None or not all(m.uses_metal() for m in layers):
        raise RuntimeError("benchmark requires packed ATen and native Metal kernels")
    tokens = runner.tokenizer.encode(" ".join(TEXTS))
    result = dict(config=vars(args), torch=torch.__version__, projections=len(layers))
    for batch, length in [(1, n) for n in args.lengths] + [(4, 64)]:
        rows = batch * length
        modes = [strategy(rows, m.in_features, m.out_features) for m in layers]
        if None in modes:
            raise ValueError("choose eligible prompt lengths and aligned projections")
        width = length + args.steps
        stream = tokens * (1 + (width + batch * 17) // len(tokens))
        ids = torch.tensor([stream[i * 17:i * 17 + width] for i in range(batch)], device="mps")
        capacity = batch * ((length + args.steps + 15) // 16) * 16
        pool = PagePool(runner.model, capacity, 16, attention="metal-decode")
        quality = compare(runner.model, layers, ids[:, :length])
        samples = {"previous": [], "optimized": []}
        for i in range(args.repeats + 1):
            for mode in (list(samples) if i % 2 == 0 else list(reversed(samples))):
                select(layers, mode)
                metrics = trial(runner, pool, ids, length, args.steps)
                if i:
                    samples[mode].append(metrics)
        medians = {mode: {k: median(r[k] for r in runs) for k in runs[0]}
                   for mode, runs in samples.items()}
        result[f"batch_{batch}_length_{length}"] = dict(
            tiled=modes.count("tiled"), unpack=modes.count("unpack"), quality=quality,
            speedup=medians["previous"]["prefill_ms"] / medians["optimized"]["prefill_ms"],
            medians=medians, samples=samples,
        )
    print(json.dumps(result, indent=2, allow_nan=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default="Qwen/Qwen3-0.6B")
    parser.add_argument("--offline", action="store_true")
    parser.add_argument("--lengths", nargs="+", type=int, default=[32, 64, 128, 256, 512])
    parser.add_argument("--steps", type=int, default=8)
    parser.add_argument("--repeats", type=int, default=4)
    args = parser.parse_args()
    if min(args.lengths) < 16 or min(args.steps, args.repeats) < 1:
        parser.error("lengths must be at least 16 and steps and repeats positive")
    main(args)
