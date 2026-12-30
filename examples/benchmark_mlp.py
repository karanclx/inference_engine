"""Compare packed FP16 or INT4 MPS projections with the optional Metal MLP on identical weights."""

import argparse
import json
from statistics import median
from time import perf_counter

import torch

from benchmark_profiler import trial
from inference_engine import int4_mlp, metal_mlp
from inference_engine.layer_profiler import LayerProfiler
from inference_engine.paged_cache import PagePool, PagedKVCache
from inference_engine.profile_report import summarize
from inference_engine.torch_runner import TorchRunner


def compare(reference, candidate):
    a, b = reference.float(), candidate.float()
    if not torch.isfinite(a).all() or not torch.isfinite(b).all():
        raise AssertionError("nonfinite output")
    return dict(max_abs=(a-b).abs().max().item(),
                relative_l2=((a-b).norm()/a.norm().clamp_min(1e-12)).item())


def paired(measure, repeats):
    samples = {"packed": [], "metal": []}
    for i in range(repeats + 1):
        for name in (("packed", "metal") if i % 2 else ("metal", "packed")):
            stats = measure(name == "metal")
            if i:
                samples[name].append(stats)
    medians = {key: {field: median(row[field] for row in rows) for field in rows[0]}
               for key, rows in samples.items()}
    return dict(medians=medians, trials=samples)


def micro(mlp, args, rows):
    h = mlp.down_proj.out_features
    shape = (rows, 1, h) if args.precision == "int4" and rows <= 8 else (1, rows, h)
    x = torch.randn(shape, dtype=torch.float16).to("mps")
    residual = torch.randn_like(x)

    def baseline():
        return residual + mlp(x)

    def optimized():
        return metal_mlp.run(x, residual, mlp.gate_up_proj, mlp.down_proj)

    candidate = optimized()
    if candidate is None:
        raise AssertionError("unexpected Metal fallback")
    error = compare(baseline(), candidate)
    if error["relative_l2"] > .005:
        raise AssertionError(error)

    def measure(enabled):
        fn = optimized if enabled else baseline
        torch.mps.synchronize()
        start = perf_counter()
        for _ in range(args.inner):
            fn()
        torch.mps.synchronize()
        return dict(mlp_us=(perf_counter()-start)*1e6/args.inner)

    return dict(**paired(measure, args.repeats), error=error)


def generation(runner, args, batch, length):
    model = runner.model
    ids = runner.tokenizer.encode("Describe how a transformer processes a new token in detail. ")
    ids = (ids * (length // len(ids) + 1))[:length]
    prompt = torch.tensor([ids] * batch, device=runner.device)
    pool = PagePool(model, batch * ((length + args.decode + 15) // 16) * 16,
                    16, attention="metal-decode")
    predictions = {}

    def select(enabled):
        for layer in model.layers:
            layer.mlp.use_metal_mlp = enabled

    def measure(enabled):
        select(enabled)
        tokens, stats, _ = trial(model, pool, prompt, args.decode, "off")
        predictions[enabled] = tokens
        return {k: v for k, v in stats.items() if k != "resolve_ms"}

    results = paired(measure, args.repeats)
    # Compare logits on the same token history even if greedy trajectories diverge.
    reference = predictions[False]
    timings, logits = {}, []
    for enabled in (False, True):
        select(enabled)
        cache = PagedKVCache(pool, [length] * batch)
        try:
            with LayerProfiler(model, steps=3) as capture:
                values = []
                for x in [prompt] + [torch.tensor(token, device=runner.device)[:, None]
                                     for token in reference[:3]]:
                    values.append(model(x, use_cache=True, past_key_values=cache,
                                        logits_to_keep=1).logits.cpu())
                logits.append(torch.cat(values))
        finally:
            cache.close()
        summary = summarize(capture.report)
        timings["metal" if enabled else "packed"] = {
            phase: {name: ms for name, ms in clocks["device_ms"]["components"].items()
                    if name in ("residual_norm", "gate_up", "swiglu", "gate_swiglu", "down_residual")}
            for phase, clocks in summary.items()}
    if length * batch == 32 and "gate_swiglu" not in timings["metal"]["prefill"]:
        raise AssertionError("short prefill did not dispatch the fused kernel")
    if "gate_swiglu" not in timings["metal"]["decode"]:
        raise AssertionError("decode did not dispatch the fused kernel")
    error = compare(*logits)
    if error["relative_l2"] > .02:
        raise AssertionError(error)
    matches = sum(a == b for x, y in zip(reference, predictions[True], strict=True)
                  for a, b in zip(x, y, strict=True))
    return dict(**results, batch=batch, length=length, matched_tokens=matches,
                tokens=batch * len(reference), logit_error=error, profile_ms=timings)


@torch.inference_mode()
def main(args):
    torch.manual_seed(53)
    runner = TorchRunner.load(args.model, scratch=True, preallocate=True, local_files_only=args.offline,
                              device="mps", precision=args.precision, metal_mlp=True)
    backend = int4_mlp if args.precision == "int4" else metal_mlp
    if backend.kernels() is None:
        raise RuntimeError("Metal MLP requires Apple Silicon and MPS shader compilation")
    layer = runner.model.layers[len(runner.model.layers)//2].mlp
    rows = [1, 2, 4, 8, 32]
    if args.precision == "int4":
        rows.extend((64, 96))
    microbench = {r: micro(layer, args, r) for r in rows}
    runs = [generation(runner, args, b, n) for b, n in ((1, 128), (4, 128), (1, 32))]
    print(json.dumps(dict(config=vars(args), torch=str(torch.__version__),
                          width=layer.width, micro=microbench, generation=runs), indent=2, allow_nan=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default="Qwen/Qwen3-0.6B")
    parser.add_argument("--precision", choices=("fp16", "int4"), default="fp16")
    parser.add_argument("--offline", action="store_true")
    parser.add_argument("--repeats", type=int, default=8)
    parser.add_argument("--inner", type=int, default=32)
    parser.add_argument("--decode", type=int, default=16)
    args = parser.parse_args()
    if min(args.repeats, args.inner, args.decode) < 1:
        parser.error("positive trial, inner and decode counts required")
    main(args)
