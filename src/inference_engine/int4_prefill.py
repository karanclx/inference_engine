"""Apple Silicon prefill for native low-nibble-first W4A16 projections."""

import platform
from functools import lru_cache
from importlib.resources import files

import torch
from torch.nn import functional as F


MAX_WEIGHT_BYTES = 16 * 1024 * 1024
# Qwen2.5-0.5B's combined gate/up needs 16.625 MiB for the FP16 temporary.
FUSED_WEIGHT_BYTES = 17 * 1024 * 1024


@lru_cache(maxsize=1)
def kernels():
    """Older MPS builds can continue using the existing packed operator."""
    if (platform.machine() != "arm64" or not torch.backends.mps.is_available()
            or not hasattr(torch.mps, "compile_shader")):
        return None
    source = files("inference_engine").joinpath("int4_prefill.metal").read_text(encoding="utf-8")
    try:
        lib = torch.mps.compile_shader(source)
        if (lib.tiled_int4.thread_execution_width == 32
                and lib.tiled_int4.max_threads_per_threadgroup >= 128):
            return lib
    except (RuntimeError, NotImplementedError, SyntaxError):
        return None
    return None


def strategy(rows, width, outputs, *, fused=False):
    # Both kernels read whole 32-channel groups. Keep index products in uint32.
    if (rows < 16 or width % 32 or outputs % 32
            or max(width * outputs, (rows + 31) * max(width, outputs)) >= 2**32):
        return None
    limit = FUSED_WEIGHT_BYTES if fused else MAX_WEIGHT_BYTES
    if rows >= 128 and width * outputs * 2 <= limit:
        return "unpack"
    return "tiled"


def prefill(x, packed, metadata, *, fused=False):
    """Return None for unsupported inputs. Bias is applied once by the caller."""
    k, n = x.size(-1), packed.size(0)
    rows = x.numel() // k
    mode = strategy(rows, k, n, fused=fused)
    if (mode is None or (x.ndim >= 3 and x.size(-2) == 1)
            or x.device.type != "mps" or x.dtype != torch.float16
            or packed.device != x.device or metadata.device != x.device
            or packed.dtype != torch.uint8 or metadata.dtype != torch.float16
            or packed.shape != (n, k // 2) or metadata.shape != (k // 32, n, 2)
            or not packed.is_contiguous() or not metadata.is_contiguous()
            or packed.storage_offset() or metadata.storage_offset()
            or (torch.is_grad_enabled() and x.requires_grad)):
        return None
    lib = kernels()
    if lib is None:
        return None
    if mode == "unpack":
        weight = x.new_empty(n, k)
        lib.unpack_int4(packed, metadata, weight, threads=(k // 8, n))
        return F.linear(x, weight)

    inputs = x.reshape(rows, k).contiguous()
    if rows % 32:
        inputs = F.pad(inputs, (0, 0, 0, -rows % 32))
    elif inputs.storage_offset():
        inputs = inputs.clone()
    output = x.new_empty(inputs.size(0), n)
    lib.tiled_int4(inputs, packed, metadata, output, k,
                   threads=(n // 32 * 128, inputs.size(0) // 32), group_size=(128, 1))
    return output[:rows].view(*x.shape[:-1], n)
