"""Single-device top-k routing for independent SwiGLU experts."""

import torch
from torch import nn

from inference_engine.metal_moe import ExpertBank


def feed_forwards(mlp):
    """Yield checkpoint-relative paths and SwiGLUs, excluding the router."""
    if isinstance(mlp, SparseMoE):
        if isinstance(mlp.experts, ExpertBank):
            return
        for i, expert in enumerate(mlp.experts):
            yield f"mlp.experts.{i}", expert
    else:
        yield "mlp", mlp


class SparseMoE(nn.Module):
    # Limit each expanded [tokens * top_k, hidden] workspace independently
    # of prompt length. One FP32 workspace of this size takes 16 MiB.
    max_routed_elements = 4 * 1024 * 1024

    def __init__(self, cfg, experts):
        super().__init__()
        self.gate = nn.Linear(cfg.hidden_size, cfg.num_experts, bias=False)
        self.experts = nn.ModuleList(experts)
        self.top_k = cfg.num_experts_per_tok
        self.normalize = cfg.norm_topk_prob

    def route(self, tokens):
        probs = self.gate(tokens).softmax(dim=-1, dtype=torch.float32)
        weights, indices = probs.topk(self.top_k, dim=-1)
        if self.normalize:
            weights = weights / weights.sum(dim=-1, keepdim=True)
        return weights, indices

    def expert(self, index, tokens):
        if isinstance(self.experts, ExpertBank):
            return self.experts(index, tokens)
        return self.experts[index](tokens)

    def forward(self, x):
        tokens = x.reshape(-1, x.size(-1))
        rows = max(1, self.max_routed_elements // (self.top_k * x.size(-1)))
        if len(tokens) > rows:
            return torch.cat([self._dispatch(t) for t in tokens.split(rows)]).view_as(x)
        return self._dispatch(tokens).view_as(x)

    def _dispatch(self, tokens):
        weights, indices = self.route(tokens)
        if isinstance(self.experts, ExpertBank):
            result = self.experts.decode(tokens, weights, indices)
            if result is not None:
                return result
        if len(tokens) == 1:
            # One host transfer for the selected IDs, no sort for batch-one decode.
            outputs = torch.cat([self.expert(i, tokens) for i in indices[0].tolist()])
        else:
            # Flattened assignment a maps to token a // K. Sort the assignments
            # by expert so each active expert sees a single contiguous batch.
            flat = indices.flatten()
            counts = torch.bincount(flat.cpu(), minlength=len(self.experts)).tolist()
            order = flat.argsort()
            inputs = tokens.index_select(0, order // self.top_k)
            grouped = torch.empty_like(inputs)
            start = 0
            for i, count in enumerate(counts):
                if count:
                    end = start + count
                    grouped[start:end] = self.expert(i, inputs[start:end])
                    start = end
            # Each assignment has a unique destination, even for top-k > 1.
            outputs = torch.empty_like(grouped).index_copy_(0, order, grouped)
        routed = outputs.view(len(tokens), self.top_k, tokens.size(-1))
        return (routed.float() * weights.unsqueeze(-1)).sum(1).to(tokens.dtype)
