"""Causal grouped-query prefill using Apple SIMD matrix operations."""

from functools import lru_cache
from importlib.resources import files
import platform

import torch


@lru_cache(maxsize=1)
def kernels():
    if (platform.machine() != "arm64" or not torch.backends.mps.is_available()
            or not hasattr(torch.mps, "compile_shader")):
        return None
    source = files("inference_engine").joinpath("flash_prefill.metal").read_text(encoding="utf-8")
    try:
        lib = torch.mps.compile_shader(source)
        ops = {64: lib.prefill64, 128: lib.prefill128}
        if all(op.thread_execution_width == 32 and op.max_threads_per_threadgroup >= 256
               for op in ops.values()):
            return ops
    except (RuntimeError, NotImplementedError, SyntaxError):
        return None
    return None


def prefill(q, k, v, padding_mask=None, window=None):
    """Read [B,H,T,D] tensors and return merged [B,T,H*D] or None."""
    batch, heads, length, dim = q.shape
    kv_heads, total = k.shape[1:3]
    if (q.device.type != "mps" or torch.is_grad_enabled() or dim not in (64, 128)
            or length < 2 or total < length or not kv_heads or heads % kv_heads
            or k.shape != (batch, kv_heads, total, dim) or v.shape != k.shape
            or any(t.device != q.device or t.dtype != torch.half or not 0 < t.numel() < 2**32
                   for t in (q, k, v))):
        return None
    if padding_mask is not None and (
            padding_mask.shape != (batch, 1, 1, total) or padding_mask.dtype != torch.bool
            or padding_mask.device != q.device or not padding_mask.is_contiguous()
            or padding_mask.storage_offset()):
        return None
    ops = kernels()
    if ops is None:
        return None

    def dense(t):
        t = t.contiguous()
        return t.clone() if t.storage_offset() else t

    q, k, v = dense(q), dense(k), dense(v)
    out = q.new_empty(batch, length, heads * dim)
    # The unmasked path never dereferences the placeholder buffer.
    mask = q if padding_mask is None else padding_mask
    ops[dim](q, k, v, mask, out, heads, kv_heads, length, total, int(padding_mask is not None),
             min(window, total) if window else total,
             threads=((length + 63) // 64 * 256, batch * heads), group_size=(256, 1))
    return out
