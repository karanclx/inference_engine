"""Fuse SwiGLU and residual projections directly from the native group-32 W4A16 projection buffers."""

from functools import lru_cache
from importlib.resources import files
import platform

import torch

from . import int4_prefill
from .int4 import Int4Linear
from .metal_decoder import eligible


@lru_cache(maxsize=1)
def kernels():
    if (platform.machine() != "arm64" or not torch.backends.mps.is_available()
            or not hasattr(torch.mps, "compile_shader")):
        return None
    source = files("inference_engine").joinpath("int4_mlp.metal").read_text(encoding="utf-8")
    try:
        lib = torch.mps.compile_shader(source)
        ops = {r: (getattr(lib, f"gate{r}"), getattr(lib, f"down{r}")) for r in range(1, 9)}
        if all(op.thread_execution_width == 32 and op.max_threads_per_threadgroup >= 64
               for pair in ops.values() for op in pair):
            return ops
    except (RuntimeError, SyntaxError, NotImplementedError):
        pass
    return None


def _valid(layer, k, n, device):
    return (layer.bias is None
            and layer.in_features == k and layer.out_features == n and k * n < 2**32
            and layer.packed.dtype == torch.uint8 and layer.packed.shape == (n, k // 2)
            and layer.metadata.dtype == torch.float16 and layer.metadata.shape == (k // 32, n, 2)
            and all(t.device == device and t.is_contiguous() and not t.storage_offset()
                    for t in (layer.packed, layer.metadata)))


def run(x, residual, pair, down, trace=None):
    if (type(pair) is not Int4Linear or type(down) is not Int4Linear or x.ndim < 2 or not x.size(-1)
            or x.shape != residual.shape or not eligible(x, residual)):
        return None
    h, w = x.size(-1), down.in_features
    rows = x.numel() // h
    tiled = rows in (32, 64, 96)
    if (not (tiled or 1 <= rows <= 8) or not w or h % 32 or w % 32
            or not _valid(pair, h, 2 * w, x.device) or not _valid(down, w, h, x.device)):
        return None
    if tiled:
        if not pair.use_metal_prefill or not down.use_metal_prefill:
            return None
        lib = int4_prefill.kernels()
        if lib is None:
            return None
        gate, project = lib.tiled_gate, lib.tiled_down
        if any(op.thread_execution_width != 32 or op.max_threads_per_threadgroup < 128
               for op in (gate, project)):
            return None
        # A group of 128 threads produces 16 gated or 32 residual channels.
        gate_grid = (w // 16 * 128, rows // 32)
        down_grid = (h // 32 * 128, rows // 32)
        block = (128, 1)
    else:
        if not pair.use_metal_decode or not down.use_metal_decode:
            return None
        ops = kernels()
        if ops is None:
            return None
        gate, project = ops[rows]
        gate_grid, down_grid, block = w * 32, h * 16, 64
    if trace:
        trace.mark("gate_swiglu")
    mid = x.new_empty(*x.shape[:-1], w)
    gate(x, pair.packed, pair.metadata, mid, h, w, threads=gate_grid, group_size=block)
    if trace:
        trace.mark("down_residual")
    out = torch.empty_like(x)
    project(mid, down.packed, down.metadata, residual, out, w, h, threads=down_grid, group_size=block)
    return out
