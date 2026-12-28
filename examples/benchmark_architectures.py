"""Compare a shared checkpoint on CPU or two native model families on MPS."""

import argparse
import json
from statistics import median
from time import perf_counter

import torch
import transformers

from inference_engine.paged_cache import PagePool, PagedKVCache
from inference_engine.torch_runner import TorchRunner


@torch.inference_mode()
def measure(runner, ids, pool, steps):
    def sync():
        if ids.device.type == "mps":
            torch.mps.synchronize()

    cache = PagedKVCache(pool, [ids.shape[1]] * len(ids)) if pool is not None else None
    tokens = []
    try:
        sync()
        start = perf_counter()
        for i in range(steps + 1):
            result = runner.model(input_ids=ids, past_key_values=cache, use_cache=True, logits_to_keep=1)
            cache = result.past_key_values
            ids = result.logits[:, -1].argmax(-1, keepdim=True)
            tokens.append(ids)
            if not i:
                sync()
                prefill = perf_counter()
        sync()
        end = perf_counter()
        if not torch.isfinite(result.logits).all():
            raise AssertionError("non-finite logits")
        return torch.cat(tokens, dim=1).tolist(), dict(
            prefill_ms=(prefill - start) * 1000, decode_tokens_per_second=steps * len(ids) / (end - prefill)
        )
    finally:
        if pool is not None:
            cache.close()
            if pool.available != pool.count:
                raise AssertionError("leaked KV pages")


def main(args):
    cpu = args.device == "cpu"
    precision = "fp32" if cpu else "fp16"
    attention = "torch" if cpu else "metal-decode"
    names = {"hf": args.model} if cpu else {"baseline": args.baseline}
    names["native"] = args.model
    runners = {key: TorchRunner.load(
        name, device=args.device, precision=precision, local_files_only=args.offline,
        scratch=key != "hf", preallocate=key != "hf"
    ) for key, name in names.items()}
    results = {}
    for batch in (1, 4):
        capacity = batch * ((args.length + args.steps + 15) // 16) * 16
        inputs, pools = {}, {}
        for key, runner in runners.items():
            tokens = runner.tokenizer.encode("The first twenty prime numbers are ")
            prompt = (tokens * (args.length // len(tokens) + 1))[:args.length]
            inputs[key] = torch.tensor([prompt] * batch, device=args.device)
            pools[key] = None if key == "hf" else PagePool(runner.model, capacity, 16, attention=attention)
        samples = {key: [] for key in runners}
        expected = {}
        for i in range(args.repeats + 1):
            for key in (list(runners) if i % 2 == 0 else list(reversed(runners))):
                tokens, metrics = measure(runners[key], inputs[key], pools[key], args.steps)
                if expected.setdefault(names[key], tokens) != tokens:
                    raise AssertionError("greedy token mismatch on the same checkpoint")
                if i:
                    samples[key].append(metrics)
        results[batch] = dict(
            medians={k: {m: median(r[m] for r in rows) for m in rows[0]} for k, rows in samples.items()},
            samples=samples,
        )
    print(json.dumps(dict(config=vars(args), models=names,
                          precision=precision, native_attention=attention, results=results,
                          torch=torch.__version__, transformers=transformers.__version__), indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", choices=("cpu", "mps"), default="cpu")
    parser.add_argument("--model", default="Qwen/Qwen2.5-0.5B-Instruct")
    parser.add_argument("--baseline", default="HuggingFaceTB/SmolLM2-135M",
                        help="native comparison checkpoint for MPS runs")
    parser.add_argument("--offline", action="store_true")
    parser.add_argument("--length", type=int, default=64)
    parser.add_argument("--steps", type=int, default=16)
    parser.add_argument("--repeats", type=int, default=6)
    args = parser.parse_args()
    if min(args.length, args.steps, args.repeats) < 1:
        parser.error("length, steps and repeats must be positive")
    main(args)
