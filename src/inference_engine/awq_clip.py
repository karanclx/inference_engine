"""Offline AWQ clipping in the coordinates used by the native INT4 packer."""

import torch
from torch.nn import functional as F

from inference_engine.int4 import GROUP_SIZE, Int4Linear


SHRINK = tuple(range(0, 50, 5))


def _grouped(matrix):
    padded = F.pad(matrix, (0, -matrix.size(-1) % GROUP_SIZE))
    return padded.view(matrix.size(0), -1, GROUP_SIZE)


def _clamp(groups, peak, percent):
    limit = peak * (1 - percent / 100)
    return groups.clamp(-limit, limit)


@torch.no_grad()
def search_clip(weight, inputs):
    """Store one shrink percentage per output row and input group."""
    x = _grouped(inputs.reshape(-1, weight.size(1)).float()).transpose(0, 1)
    # ||X delta||² = delta.T (X.T X) delta. Reuse the small Gram matrix
    # across rows and candidates instead of allocating token-by-row outputs.
    gram = x.transpose(1, 2).bmm(x)
    results = []
    for rows in weight.float().split(256):
        groups = _grouped(rows)
        peak = groups.abs().amax(-1, keepdim=True)
        best = torch.full_like(peak[..., 0], torch.inf)
        choice = torch.zeros_like(best, dtype=torch.uint8)
        for percent in SHRINK:
            candidate = _clamp(groups, peak, peak.new_tensor(percent)).flatten(1)
            restored = Int4Linear(candidate).dequantize().float().view_as(groups)
            delta = (restored - groups).transpose(0, 1)
            error = (delta.bmm(gram) * delta).sum(-1).T
            choice[error < best] = percent
            best = torch.minimum(best, error)
        if not torch.isfinite(best).all():
            raise ValueError("non-finite AWQ clipping error")
        results.append(choice)
    return torch.cat(results)


def targets(layer):
    # Q and K interact through the softmax. Skip independent clipping there.
    return {"v": layer.self_attn.v_proj, "o": layer.self_attn.o_proj,
            "gate": layer.mlp.gate_proj, "up": layer.mlp.up_proj,
            "down": layer.mlp.down_proj}


def validate_clip(projection, choice):
    groups = (projection.in_features + GROUP_SIZE - 1) // GROUP_SIZE
    if (choice.dtype != torch.uint8 or choice.shape != (projection.out_features, groups)
            or (choice > SHRINK[-1]).any() or (choice % 5).any()):
        raise ValueError("invalid AWQ clipping percentages")


@torch.no_grad()
def apply_clip(weight, choice):
    groups = _grouped(weight)
    clipped = _clamp(groups, groups.abs().amax(-1, keepdim=True), choice.unsqueeze(-1).float())
    weight.copy_(clipped.flatten(1)[:, :weight.size(1)])
