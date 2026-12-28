"""Measure the cost and prediction impact of overriding a full-attention model."""

import argparse
import json
from statistics import median

import torch
from torch.nn import functional as F

from benchmark_kv_int8 import trial
from benchmark_precision import TEXTS
from inference_engine.paged_cache import PagePool
from inference_engine.torch_runner import TorchRunner


@torch.inference_mode()
def main(args):
    runner = TorchRunner.load(args.model, device=args.device, precision=args.precision,
                              local_files_only=args.offline, scratch=True, preallocate=True)
    model = runner.model
    if any(layer.self_attn.window for layer in model.layers):
        raise ValueError("the baseline must use full attention")
    backend = "metal-decode" if runner.device.type == "mps" else "torch"
    results = dict(config=vars(args), torch=torch.__version__, attention=backend)
    for length in args.lengths:
        # Vary the text so the suffix is not just a verbatim copy of the prefix.
        text = " ".join(f"Record {i}. {TEXTS[i % len(TEXTS)]}" for i in range((length + args.steps) // 8 + 8))
        tokens = runner.tokenizer.encode(text)
        size = length + args.steps
        if size > min(len(tokens), model.config.max_position_embeddings):
            raise ValueError("insufficient tokens or context")
        ids = torch.tensor([tokens[:size]], device=args.device)
        modes = {"full": None, "sliding": args.window}
        runs = {m: [] for m in modes}
        predictions, storage = {}, {}
        for i in range(args.repeats + 1):
            for mode in (modes if i % 2 == 0 else reversed(modes)):
                window = modes[mode]
                model.set_sliding_window(window)
                capacity = ((min(size, window or size) + 15) // 16) * 16
                pool = PagePool(model, capacity, 16, attention=backend)
                sample = trial(runner, pool, ids, length, args.steps)
                if i:
                    runs[mode].append(sample)
                else:
                    storage[mode] = dict(peak_pages=pool.peak_pages, kv_bytes=pool.reserved_bytes)
                    logits = trial(runner, pool, ids, length, args.steps, quality=True)
                    predictions[mode] = logits.double().log_softmax(-1)
                del pool
        ref, test = predictions.values()
        quality = dict(positions=len(ref), top1_matches=int((ref.argmax(-1) == test.argmax(-1)).sum()),
                       mean_kl_nats=F.kl_div(test, ref, log_target=True, reduction="batchmean").item())
        medians = {m: {k: median(r[k] for r in rows) for k in rows[0]} for m, rows in runs.items()}
        results[f"length_{length}"] = dict(medians=medians, storage=storage, quality=quality, samples=runs)
    print(json.dumps(results, indent=2, allow_nan=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default="Qwen/Qwen3-0.6B")
    parser.add_argument("--offline", action="store_true")
    parser.add_argument("--device", default="mps", choices=("mps", "cpu", "cuda"))
    parser.add_argument("--precision", default="fp16", choices=("fp32", "fp16", "int8", "int4"))
    parser.add_argument("--window", type=int, default=256)
    parser.add_argument("--lengths", nargs="+", type=int, default=[512, 2048])
    parser.add_argument("--steps", type=int, default=16)
    parser.add_argument("--repeats", type=int, default=4)
    args = parser.parse_args()
    if min(args.window, args.steps, args.repeats, *args.lengths) < 1:
        parser.error("window, lengths, steps and repeats must be positive")
    main(args)
