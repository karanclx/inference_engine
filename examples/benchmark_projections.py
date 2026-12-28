"""Compare the same native checkpoint with separate and packed projections."""

import argparse
import json
from statistics import median

import torch
from torch.nn import functional as F

from benchmark_kv_int8 import trial
from benchmark_precision import TEXTS
from inference_engine.paged_cache import PagePool, PagedKVCache
from inference_engine.torch_runner import TorchRunner


def scores(model, pool, ids, length):
    cache = PagedKVCache(pool, [length] * len(ids))
    try:
        chunks = [ids[:, :length], *ids[:, length:].split(1, dim=1)]
        rows = [model(x, past_key_values=cache, use_cache=True, logits_to_keep=1).logits
                for x in chunks]
        return torch.cat(rows, dim=1).flatten(0, 1).cpu().double().log_softmax(-1)
    finally:
        cache.close()


@torch.inference_mode()
def main(args):
    runners, pools = {}, {}
    result = dict(config=vars(args), torch=torch.__version__)
    capacity = 4 * ((args.length + args.steps + 15) // 16) * 16
    for mode in ("separate", "fused"):
        runner = TorchRunner.load(args.model, device="mps", precision=args.precision,
                                  scratch=True, preallocate=True, local_files_only=args.offline,
                                  fuse_projections=mode == "fused")
        runners[mode] = runner
        pools[mode] = PagePool(runner.model, capacity, 16, attention="metal-decode")
        if not all((block.self_attn.qkv_proj is not None) == (mode == "fused")
                   and (block.mlp.gate_up_proj is not None) == (mode == "fused")
                   for block in runner.model.layers):
            raise AssertionError("unexpected projection layout")
        result[f"{mode}_state_bytes"] = sum(t.nbytes for t in runner.model.state_dict().values())
    if result["separate_state_bytes"] != result["fused_state_bytes"]:
        raise AssertionError("weight storage changed")
    tokens = runners["separate"].tokenizer.encode(" ".join(TEXTS))
    width = args.length + args.steps
    stream = tokens * (1 + (width + 4 * 17) // len(tokens))
    for batch in (1, 4):
        ids = torch.tensor([stream[i * 17:i * 17 + width] for i in range(batch)], device="mps")
        ref, test = [scores(r.model, pools[m], ids, args.length) for m, r in runners.items()]
        quality = dict(positions=len(ref), top1_matches=int((ref.argmax(-1) == test.argmax(-1)).sum()),
                       mean_kl_nats=F.kl_div(test, ref, log_target=True, reduction="batchmean").item())
        del ref, test
        runs = {mode: [] for mode in runners}
        for i in range(args.repeats + 1):
            for mode in (runs if i % 2 == 0 else reversed(runs)):
                sample = trial(runners[mode], pools[mode], ids, args.length, args.steps)
                if i:
                    runs[mode].append(sample)
        medians = {m: {k: median(r[k] for r in rows) for k in rows[0]} for m, rows in runs.items()}
        result[f"batch_{batch}"] = dict(quality=quality, medians=medians, samples=runs)
    print(json.dumps(result, indent=2, allow_nan=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default="Qwen/Qwen3-0.6B")
    parser.add_argument("--precision", choices=("fp16", "int8", "int4"), default="fp16")
    parser.add_argument("--offline", action="store_true")
    parser.add_argument("--length", type=int, default=128)
    parser.add_argument("--steps", type=int, default=16)
    parser.add_argument("--repeats", type=int, default=6)
    args = parser.parse_args()
    if min(args.length, args.steps, args.repeats) < 1:
        parser.error("length, steps and repeats must be positive")
    main(args)
