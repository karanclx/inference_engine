"""Measure resident LoRA overhead and mixed versus separate adapter batches."""

import argparse
import json
from pathlib import Path
from statistics import median
from tempfile import TemporaryDirectory
from time import perf_counter

import torch
from safetensors.torch import save_file

from benchmark_precision import TEXTS
from inference_engine.lora import LoRABatch, load_adapter
from inference_engine.paged_cache import PagePool, PagedKVCache
from inference_engine.torch_runner import TorchRunner


def synthetic(runner, rank):
    cfg = runner.model.config
    weights = {}
    for i in range(cfg.num_hidden_layers):
        for name, heads in (("q", cfg.num_attention_heads), ("v", cfg.num_key_value_heads)):
            key = f"base_model.model.model.layers.{i}.self_attn.{name}_proj.lora_"
            weights[key + "A.weight"] = torch.randn(rank, cfg.hidden_size) * .01
            weights[key + "B.weight"] = torch.randn(heads * cfg.head_dim, rank) * .01
    with TemporaryDirectory() as directory:
        root = Path(directory)
        (root / "adapter_config.json").write_text(json.dumps(dict(
            peft_type="LORA", r=rank, lora_alpha=rank, base_model_name_or_path=runner.name
        )))
        save_file(weights, root / "adapter_model.safetensors")
        return load_adapter(runner.model, root, base_name=runner.name)


def trial(runner, pool, ids, names, length, check=False):
    def sync():
        if ids.is_mps:
            torch.mps.synchronize()

    cache = PagedKVCache(pool, [length] * len(ids), adapters=names)
    try:
        sync()
        start = perf_counter()
        plan = LoRABatch(runner.adapters, names) if any(names) else None

        def forward(x):
            return runner.model(x, use_cache=True, past_key_values=cache,
                                logits_to_keep=1, lora=plan).logits[:, -1]

        logits = forward(ids[:, :length])
        sync()
        first = perf_counter()
        rows = [logits] if check else []
        for x in ids[:, length:].split(1, dim=1):
            logits = forward(x)
            if check:
                rows.append(logits)
        sync()
        end = perf_counter()
        if check:
            return torch.stack(rows, dim=1).float().cpu()
        if not torch.isfinite(logits).all():
            raise AssertionError("non-finite logits")
        return first - start, end - first
    finally:
        cache.close()
        if pool.available != pool.count:
            raise AssertionError("leaked KV pages")


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default="Qwen/Qwen3-0.6B")
    parser.add_argument("--device", choices=("mps", "cpu"), default="mps")
    parser.add_argument("--offline", action="store_true")
    parser.add_argument("--length", type=int, default=128)
    parser.add_argument("--steps", type=int, default=16)
    parser.add_argument("--repeats", type=int, default=5)
    args = parser.parse_args()
    if min(args.steps, args.length, args.repeats) < 1:
        parser.error("positive sizes required")
    torch.manual_seed(43)
    precision = "fp16" if args.device == "mps" else "fp32"
    runner = TorchRunner.load(args.model, scratch=True, preallocate=True, device=args.device,
                              precision=precision, fuse_projections=True, local_files_only=args.offline)
    runner.adapters = {name: synthetic(runner, 8) for name in ("a", "b")}
    width = args.length + args.steps
    tokens = [runner.tokenizer.encode(text) for text in TEXTS]
    ids = torch.tensor([(row * (width // len(row) + 1))[:width] for row in tokens], device=args.device)
    pool = PagePool(runner.model, 64 * ((width + 15) // 16), 16,
                    attention="metal-decode" if args.device == "mps" else "torch")
    mixed = (None, "a", "b", "a")
    cases = dict(base=[(ids, (None,) * 4)], single=[(ids, ("a",) * 4)],
                 mixed=[(ids, mixed)], separate=[(ids[:1], (None,)), (ids[[1, 3]], ("a", "a")),
                                                 (ids[2:3], ("b",))])

    def run(case, check=False):
        results = [trial(runner, pool, batch, names, args.length, check)
                   for batch, names in cases[case]]
        if check:
            return torch.cat(results)[[0, 1, 3, 2]] if case == "separate" else results[0]
        return tuple(map(sum, zip(*results)))

    samples = {k: [] for k in cases}
    for i in range(args.repeats + 1):
        for k in (cases if i % 2 == 0 else reversed(cases)):
            sample = run(k)
            if i:
                samples[k].append(sample)
    results = {}
    for k, times in samples.items():
        prefill, decode = map(median, zip(*times))
        results[k] = dict(prefill_ms=1000 * prefill, decode_tokens_per_second=4 * args.steps / decode,
                          samples_seconds=times)
    actual, expected = run("mixed", True), run("separate", True)
    if not torch.isfinite(actual).all() or not torch.isfinite(expected).all():
        raise AssertionError("non-finite verification logits")
    matches = actual.argmax(-1) == expected.argmax(-1)
    size = sum(u.a.nbytes + u.b.nbytes for items in runner.adapters["a"].values() for u in items)
    print(json.dumps(dict(**vars(args), torch=torch.__version__, precision=precision,
                          batch=4, synthetic_rank=8, targets=["q_proj", "v_proj"],
                          base_bytes=sum(t.nbytes for t in runner.model.state_dict().values()),
                          bytes_per_adapter=size, results=results,
                          mixed_vs_separate=dict(top1_matches=int(matches.sum()), total=matches.numel(),
                                                 max_logit_error=float((actual - expected).abs().max()))),
                     indent=2))


if __name__ == "__main__":
    main()
