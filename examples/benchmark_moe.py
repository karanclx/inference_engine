"""Compare sparse routing with matched dense decoders and all-expert evaluation."""

import argparse
import json
from statistics import median
from types import SimpleNamespace
from unittest.mock import patch

import torch

from benchmark_kv_int8 import trial
from inference_engine.architectures import parse_architecture
from inference_engine.llama import TransformerDecoder
from inference_engine.metal_moe import ExpertBank
from inference_engine.paged_cache import PagePool, PagedKVCache
from inference_engine.projections import fuse_projections, split_projection_state


class AllExperts(torch.nn.Module):
    """Same weights and routing, computing every expert before selecting outputs."""

    def __init__(self, mlp):
        super().__init__()
        self.mlp = mlp

    def forward(self, x):
        tokens = x.flatten(0, 1)
        weights, indices = self.mlp.route(tokens)
        values = torch.stack([expert(tokens) for expert in self.mlp.experts], dim=1)
        selected = values.gather(1, indices[..., None].expand(-1, -1, tokens.size(1)))
        return (selected.float() * weights[..., None]).sum(1).to(x.dtype).view_as(x)


def make_model(args, experts, width, *, metal=False):
    torch.manual_seed(args.seed)
    raw = dict(model_type="qwen3", vocab_size=4096, hidden_size=512, intermediate_size=width,
               num_hidden_layers=8, num_attention_heads=8, num_key_value_heads=2,
               head_dim=64, max_position_embeddings=4096)
    if experts:
        raw.update(model_type="qwen3_moe", num_experts=args.experts,
                   num_experts_per_tok=args.top_k, moe_intermediate_size=args.width,
                   norm_topk_prob=True)
    model = TransformerDecoder(parse_architecture(raw)).eval().requires_grad_(False)
    if args.device == "mps":
        for child in model.children():
            child.half()
    return fuse_projections(model, metal_experts=metal).to(args.device)


def cached_logits(model, pool, ids, length):
    cache = PagedKVCache(pool, [length] * len(ids))
    try:
        chunks = [ids[:, :length], *ids[:, length:].split(1, dim=1)]
        return torch.cat([model(x, past_key_values=cache, use_cache=True).logits.cpu()
                          for x in chunks], dim=1)
    finally:
        cache.close()


@torch.inference_mode()
def main(args):
    device = torch.device(args.device)
    active = args.top_k * args.width
    capacity = args.experts * args.width
    sparse = make_model(args, True, active)
    mlps = [layer.mlp for layer in sparse.layers]
    exhaustive = [AllExperts(m) for m in mlps]
    models = dict(dense_active=make_model(args, False, active),
                  dense_capacity=make_model(args, False, capacity),
                  all_experts=sparse, sparse=sparse)
    if args.device == "mps":
        models["indexed"] = make_model(args, True, active, metal=True)
        if not all(isinstance(layer.mlp.experts, ExpertBank) for layer in models["indexed"].layers):
            raise RuntimeError("indexed Metal experts unavailable")
        ref_state = split_projection_state(sparse)
        for name, weight in split_projection_state(models["indexed"]).items():
            if not torch.equal(weight, ref_state[name]):
                raise AssertionError(f"expert bank weights differ at {name}")
    backend = "metal-decode" if args.device == "mps" else "torch"
    size = args.length + args.steps
    results = dict(config=vars(args), torch=torch.__version__, attention=backend,
                   dtype=str(sparse.embed_tokens.weight.dtype), layers=8, hidden_size=512,
                   params={k: sum(p.numel() for p in model.parameters()) for k, model in models.items()})
    pools = {k: PagePool(m, 4 * ((size + 15) // 16) * 16, 16, attention=backend)
             for k, m in models.items()}
    for batch in (1, 4):
        ids = torch.randint(4096, (batch, size), generator=torch.Generator().manual_seed(args.seed)).to(device)
        runs = {k: [] for k in models}
        logits = {}
        indexed_calls = 0
        original = ExpertBank.decode

        def counted(*inputs):
            nonlocal indexed_calls
            out = original(*inputs)
            indexed_calls += int(out is not None)
            return out

        for i in range(args.repeats + 1):
            for mode in (runs if i % 2 == 0 else reversed(runs)):
                model = models[mode]
                if model is sparse:
                    blocks = mlps if mode == "sparse" else exhaustive
                    for layer, block in zip(model.layers, blocks, strict=True):
                        layer.mlp = block
                if not i and mode in ("all_experts", "sparse", "indexed"):
                    with patch.object(ExpertBank, "decode", counted):
                        logits[mode] = cached_logits(model, pools[mode], ids, args.length)
                    if mode == "indexed" and indexed_calls < args.steps * len(model.layers):
                        raise AssertionError("expected device-indexed expert decode")
                runner = SimpleNamespace(model=model, device=device)
                metrics = trial(runner, pools[mode], ids, args.length, args.steps)
                if i:
                    runs[mode].append(metrics)
        ref = logits.pop("all_experts")
        quality = {mode: dict(positions=batch * size,
                              top1_matches=int((ref.argmax(-1) == test.argmax(-1)).sum()),
                              max_abs_logit_error=(test - ref).abs().max().item())
                   for mode, test in logits.items()}
        medians = {m: {k: median(r[k] for r in rows) for k in rows[0]} for m, rows in runs.items()}
        results[f"batch_{batch}"] = dict(quality=quality, indexed_calls=indexed_calls,
                                        medians=medians, samples=runs)
    print(json.dumps(results, indent=2, allow_nan=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", choices=("cpu", "mps"), default="mps")
    parser.add_argument("--experts", type=int, default=8)
    parser.add_argument("--top-k", type=int, default=2)
    parser.add_argument("--width", type=int, default=512)
    parser.add_argument("--length", type=int, default=128)
    parser.add_argument("--steps", type=int, default=16)
    parser.add_argument("--repeats", type=int, default=6)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    if (not 1 <= args.top_k <= args.experts or min(args.steps, args.length, args.width, args.repeats) < 1
            or args.steps + args.length > 4096):
        parser.error("require positive dimensions, top-k <= experts and context <= 4096")
    if args.device == "mps" and args.width % 4:
        parser.error("indexed Metal experts require width divisible by four")
    main(args)
