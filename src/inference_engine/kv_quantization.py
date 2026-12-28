"""Symmetric per-token, per-head KV storage independent of weight precision."""

import torch


def cache_dtype(mode, activation_dtype):
    if mode == "auto":
        return activation_dtype
    if mode == "int8":
        return torch.int8
    raise ValueError("KV cache dtype must be auto or int8")


def quantize_kv(x):
    # The last dimension is one K or V head. No statistics cross token boundaries.
    values = x.float()
    scale = (values.abs().amax(dim=-1, keepdim=True) / 127).clamp_min_(1e-30)
    codes = (values / scale).round_().clamp_(-127, 127).to(torch.int8)
    return codes, scale


def dequantize_kv(codes, scales):
    return codes.float() * scales
