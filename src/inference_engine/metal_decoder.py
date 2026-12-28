"""Optional FP16 decoder kernels. None asks the caller to use eager PyTorch."""

from functools import lru_cache
from importlib.resources import files
import platform

import torch


@lru_cache(maxsize=1)
def kernels():
    if (platform.machine() != "arm64" or not torch.backends.mps.is_available()
            or not hasattr(torch.mps, "compile_shader")):
        return None
    source = files("inference_engine").joinpath("decoder.metal").read_text(encoding="utf-8")
    try:
        lib = torch.mps.compile_shader(source)
        if all(op.thread_execution_width == 32 for op in (lib.rms, lib.qk_rope, lib.swiglu)):
            return lib
    except (RuntimeError, NotImplementedError):
        return None
    return None


def eligible(x, *others):
    return (x.device.type == "mps" and not torch.is_grad_enabled()
            and all(t.dtype == torch.float16 and t.device == x.device
                    and t.is_contiguous() and not t.storage_offset()
                    and 0 < t.numel() < 2**32 for t in (x, *others)))


def rms(x, weight, eps):
    if not eligible(x, weight) or weight.shape != (x.size(-1),) or x.size(-1) % 4:
        return None
    lib = kernels()
    if lib is None:
        return None
    y = torch.empty_like(x)
    width = x.size(-1)
    lib.rms(x, weight, y, width, float(eps), threads=x.numel() // width * 32, group_size=32)
    return y


def swiglu(gate, up):
    if not eligible(gate, up) or gate.shape != up.shape or gate.numel() % 4:
        return None
    lib = kernels()
    if lib is None:
        return None
    y = torch.empty_like(gate)
    lib.swiglu(gate, up, y, threads=gate.numel() // 4)
    return y


def packed_swiglu(pair):
    width = pair.size(-1) // 2
    if not eligible(pair) or pair.size(-1) % 8:
        return None
    lib = kernels()
    if lib is None:
        return None
    y = pair.new_empty(*pair.shape[:-1], width)
    lib.packed_swiglu(pair, y, width // 4, threads=y.numel() // 4)
    return y


def qk_rope(q, k, tables, q_norm, k_norm, *, packed=None):
    """Accept head-major views of contiguous token-major linear outputs."""
    q, k = q.transpose(1, 2), k.transpose(1, 2)
    batch, length, nq, dim = q.shape
    cos, sin = tables
    shared = cos.shape == (length, dim // 2)
    if (dim not in (64, 128) or k.shape != (batch, length, k.size(2), dim)
            or sin.shape != cos.shape
            or not (shared or cos.shape == (batch, 1, length, dim // 2))):
        return None
    if packed is not None:
        # Q and K are strided views. Bind their common base buffer so Metal
        # can advance directly to each token without materializing the views.
        if packed.shape != (batch, length, (nq + 2 * k.size(2)) * dim):
            return None
        source_q = source_k = packed
    else:
        source_q, source_k = q, k
    # Unused gain slots still need valid buffers for the rotation-only path.
    gq, gk, eps = source_q, source_k, 0.0
    if q_norm is not None:
        gq, gk, eps = q_norm.weight, k_norm.weight, q_norm.eps
        if gq.shape != (dim,) or gk.shape != (dim,) or eps != k_norm.eps:
            return None
    if not eligible(source_q, source_k, cos, sin, gq, gk):
        return None
    lib = kernels()
    if lib is None:
        return None
    nk = k.size(2)
    qo = q.new_empty(batch, nq, length, dim)
    ko = k.new_empty(batch, nk, length, dim)
    lib.qk_rope(source_q, source_k, cos, sin, gq, gk, qo, ko, nq, nk, length, dim,
                int(shared), int(q_norm is not None), float(eps), int(packed is not None),
                threads=batch * length * (nq + nk) * 32, group_size=32)
    return qo, ko
