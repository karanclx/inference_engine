"""Compare resident tensor bytes, full-model speed and teacher-forced predictions."""

import argparse
import json
from statistics import median
from time import perf_counter

import torch
from torch.nn import functional as F

from inference_engine.int4 import GROUP_SIZE, Int4Linear
from inference_engine.paged_cache import PagePool, PagedKVCache
from inference_engine.precision import PRECISIONS
from inference_engine.torch_runner import TorchRunner


# A small reproducible diagnostic, not a general language-model evaluation.
TEXTS = (
    "The observatory opened its dome just before sunset. A thin layer of cloud "
    "covered the western sky, but by midnight the stars were clearly visible.",
    "To compute a sample mean, add all observations and divide the sum by the "
    "number of observations. The variance measures their spread around the mean.",
    "def fibonacci(n):\n    a, b = 0, 1\n    for _ in range(n):\n"
    "        a, b = b, a + b\n    return a\n",
    "Question: What happens when water freezes?\nAnswer: Liquid water turns into "
    "ice as the temperature falls below its freezing point at normal pressure.",
)


@torch.inference_mode()
def quality(runners, tokenizer):
    predictions, labels = {name: [] for name in runners}, []
    for text in TEXTS:
        ids = torch.tensor(tokenizer.encode(text))
        labels.append(ids[1:])
        for name, runner in runners.items():
            logits = runner.model(ids[None, :-1].to(runner.device)).logits[0].cpu()
            if not torch.isfinite(logits).all():
                raise AssertionError(f"non-finite logits in {name}")
            predictions[name].append(logits)
    targets = torch.cat(labels)
    ref = torch.cat(predictions["fp32"]).log_softmax(-1)
    scores = {}
    for name, rows in predictions.items():
        logp = torch.cat(rows).log_softmax(-1)
        scores[name] = dict(
            positions=targets.numel(),
            top1_agreement=(ref.argmax(-1) == logp.argmax(-1)).float().mean().item(),
            mean_kl_nats=F.kl_div(logp, ref, log_target=True, reduction="batchmean").item(),
            mean_nll_nats=F.nll_loss(logp, targets).item(),
        )
    return scores


@torch.inference_mode()
def measure(runner, pool, ids, steps):
    cache = PagedKVCache(pool, [ids.size(1)] * ids.size(0))

    def forward(inputs):
        return runner.model(inputs, past_key_values=cache, use_cache=True, logits_to_keep=1).logits

    def sync():
        if runner.device.type == "mps":
            torch.mps.synchronize()

    try:
        sync()
        start = perf_counter()
        logits = forward(ids)
        sync()
        first = perf_counter()
        for _ in range(steps):
            logits = forward(logits[:, -1].argmax(-1, keepdim=True))
        sync()
        end = perf_counter()
        if not torch.isfinite(logits).all():
            raise AssertionError("non-finite decode logits")
        return dict(prefill_ms=1000 * (first - start),
                    decode_tokens_per_second=steps * ids.size(0) / (end - first))
    finally:
        cache.close()


def check_clip_pair(baseline, clipped):
    """Only attribute differences to clipping when both use identical scales."""
    from safetensors.torch import load_file

    plain, extra = load_file(baseline), load_file(clipped)
    vectors = {k: v for k, v in extra.items() if ".clip." not in k}
    choices = [v for k, v in extra.items() if ".clip." in k]
    if (not choices or plain.keys() != vectors.keys()
            or any(not torch.equal(v, vectors[k]) for k, v in plain.items())):
        raise ValueError("expected scale-only and clipped files with identical channel scales")
    return dict(searched=sum(v.numel() for v in choices),
                clipped=sum(int(v.count_nonzero()) for v in choices))


def main(args):
    modes = ("fp32", "int4", "awq") if args.awq_scales else PRECISIONS
    files = {"awq": args.awq_scales, "awq_clip": args.awq_clip}
    if args.awq_clip:
        stats = check_clip_pair(args.awq_scales, args.awq_clip)
        modes += ("awq_clip",)
    runners = {name: TorchRunner.load(
        args.model, device=args.device, scratch=True, preallocate=True,
        local_files_only=args.offline, precision="int4" if name in files else name,
        awq_scales=files.get(name),
    ) for name in modes}
    tokenizer = runners["fp32"].tokenizer
    results = dict(config=vars(args), torch=torch.__version__, quality=quality(runners, tokenizer))
    if args.awq_clip:
        results["clip_search"] = stats
    for name in ("int4", "awq", "awq_clip"):
        if name in runners:
            projections = [m for m in runners[name].model.modules() if isinstance(m, Int4Linear)]
            results[name] = dict(group_size=GROUP_SIZE, projections=len(projections),
                                 metal_projections=sum(m.uses_metal() for m in projections))
    results["model_bytes"] = {
        name: sum(t.numel() * t.element_size() for t in
                  (*runner.model.parameters(), *runner.model.buffers()))
        for name, runner in runners.items()
    }
    tokens = tokenizer.encode(TEXTS[0])
    prompt = (tokens * (1 + args.length // len(tokens)))[:args.length]
    for batch in (1, 4):
        ids = torch.tensor([prompt] * batch, device=args.device)
        capacity = batch * ((args.length + args.steps + 15) // 16) * 16
        pools = {name: PagePool(r.model, capacity, 16, attention=args.attention)
                 for name, r in runners.items()}
        runs = {name: [] for name in modes}
        for i in range(args.repeats + 1):
            offset = i % len(modes)
            for name in modes[offset:] + modes[:offset]:
                metrics = measure(runners[name], pools[name], ids, args.steps)
                if i:
                    runs[name].append(metrics)
        results[f"batch_{batch}"] = {
            "kv_bytes": {k: v.reserved_bytes for k, v in pools.items()},
            "medians": {k: {m: median(r[m] for r in rows) for m in rows[0]}
                        for k, rows in runs.items()},
            "samples": runs,
        }
    print(json.dumps(results, indent=2, allow_nan=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--awq-scales", help="compare calibrated and plain INT4 against FP32")
    parser.add_argument("--awq-clip", help="add matched clipped AWQ file to scale-only comparison")
    parser.add_argument("--model", default="HuggingFaceTB/SmolLM2-135M")
    parser.add_argument("--device", choices=("cpu", "mps"), default="cpu")
    parser.add_argument("--attention", choices=("torch", "metal", "metal-decode"), default="torch")
    parser.add_argument("--offline", action="store_true")
    parser.add_argument("--length", type=int, default=128)
    parser.add_argument("--steps", type=int, default=24)
    parser.add_argument("--repeats", type=int, default=6)
    args = parser.parse_args()
    if args.awq_clip and not args.awq_scales:
        parser.error("--awq-clip requires --awq-scales")
    if args.attention != "torch" and args.device != "mps":
        parser.error("Metal requires MPS")
    if min(args.length, args.steps, args.repeats) < 1:
        parser.error("length, steps and repeats must be positive")
    main(args)
