"""Inference-only FP16 and INT4 SwiGLU path for small Apple GPU matrices."""

from functools import lru_cache
from importlib.resources import files
import platform

import torch
from torch import nn

from . import int4_mlp
from .int4 import Int4Linear
from .metal_decoder import eligible


@lru_cache(maxsize=1)
def kernels():
    if (platform.machine() != "arm64" or not torch.backends.mps.is_available()
            or not hasattr(torch.mps, "compile_shader")):
        return None
    try:
        lib = torch.mps.compile_shader(files("inference_engine").joinpath("mlp.metal").read_text())
        pairs = {n: (getattr(lib, f"gate{n}"), getattr(lib, f"down{n}")) for n in range(1, 9)}
        pairs[32] = lib.gate_tile, None
        if all(op.thread_execution_width == 32 and op.max_threads_per_threadgroup >= 128
               for ops in pairs.values() for op in ops if op is not None):
            if lib.residual_rms.thread_execution_width == 32:
                return lib.residual_rms, pairs
    except (RuntimeError, SyntaxError, NotImplementedError):
        pass
    return None


def residual_norm(x, update, norm):
    """Keep the rounded residual for the skip path and normalize it in one pass."""
    if (not norm.fused_ops or x.shape != update.shape or x.size(-1) % 4
            or norm.weight.shape != (x.size(-1),) or not eligible(x, update, norm.weight)):
        return None
    ops = kernels()
    if ops is None:
        return None
    skip, hidden = torch.empty_like(x), torch.empty_like(x)
    normalize, _ = ops
    normalize(x, update, norm.weight, skip, hidden, x.size(-1), float(norm.eps),
              threads=x.numel() // x.size(-1) * 32, group_size=32)
    return skip, hidden


def run(x, residual, pair, down, trace=None):
    """Return the whole residual update, or None for the existing projection path."""
    if type(pair) is Int4Linear:
        return int4_mlp.run(x, residual, pair, down, trace)
    if (x.device.type != "mps" or torch.is_grad_enabled() or x.ndim < 2 or not x.size(-1)
            or type(pair) is not nn.Linear or type(down) is not nn.Linear
            or pair.bias is not None or down.bias is not None):
        return None
    h = x.size(-1)
    rows = x.numel() // h
    if not (1 <= rows <= 8 or rows == 32):
        return None
    w = down.in_features
    if (not w or h % 32 or w % 32 or residual.shape != x.shape
            or pair.weight.shape != (2*w, h) or down.weight.shape != (h, w)
            or any(t.device != x.device or t.dtype != torch.float16 or not t.is_contiguous()
                   or t.storage_offset() or t.numel() >= 2**32
                   for t in (x, residual, pair.weight, down.weight))):
        return None
    ops = kernels()
    if ops is None:
        return None
    _, pairs = ops
    gate, project = pairs[rows]
    if trace:
        trace.mark("gate_swiglu")
    mid = x.new_empty(*x.shape[:-1], w)
    if rows == 32:
        gate(x, pair.weight, mid, h, w, threads=(w*2, 1), group_size=(64, 1))
    else:
        gate(x, pair.weight, mid, h, w, threads=w*32, group_size=128)
    if trace:
        trace.mark("down_residual")
    if project is None:
        return residual + down(mid)
    out = torch.empty_like(x)
    project(mid, down.weight, residual, out, w, h, threads=h*32, group_size=128)
    return out
