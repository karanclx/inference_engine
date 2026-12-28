"""Small-batch packed W4A16 projection on Apple Silicon."""

from functools import lru_cache
from importlib.resources import files
import platform

import torch


@lru_cache(maxsize=1)
def kernels():
    if (platform.machine() != "arm64" or not torch.backends.mps.is_available()
            or not hasattr(torch.mps, "compile_shader")):
        return None
    source = files("inference_engine").joinpath("int4_decode.metal").read_text(encoding="utf-8")
    try:
        lib = torch.mps.compile_shader(source)
        ops = tuple(getattr(lib, f"decode{rows}") for rows in range(2, 9))
        if all(op.thread_execution_width == 32 and op.max_threads_per_threadgroup >= 64 for op in ops):
            return ops
    except (RuntimeError, NotImplementedError, SyntaxError):
        return None
    return None


def decode(x, packed, metadata):
    """Return None for layouts requiring ATen or portable projection."""
    width, outputs = x.size(-1), packed.size(0)
    if (not width or not outputs or width % 32 or outputs % 4
            or width * outputs >= 2**32 or x.device.type != "mps"
            or x.dtype != torch.float16 or torch.is_grad_enabled()
            or packed.dtype != torch.uint8 or packed.shape != (outputs, width // 2)
            or metadata.dtype != torch.float16 or metadata.shape != (width // 32, outputs, 2)
            or any(t.device != x.device or not t.is_contiguous() or t.storage_offset()
                   for t in (x, packed, metadata))):
        return None
    rows = x.numel() // width
    if not 2 <= rows <= 8:
        return None
    ops = kernels()
    if ops is None:
        return None
    y = x.new_empty(*x.shape[:-1], outputs)
    ops[rows - 2](x, packed, metadata, y, width, outputs,
                  threads=outputs * 16, group_size=64)
    return y
