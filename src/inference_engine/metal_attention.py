"""Runtime-compiled Apple GPU attention for the paged decoder."""

from functools import lru_cache
from importlib.resources import files
import platform

import torch


@lru_cache(maxsize=4)
def shaders(dtype=torch.float32, dim=64):
    if (platform.machine() != "arm64" or not torch.backends.mps.is_available()
            or not hasattr(torch.mps, "compile_shader")):
        raise RuntimeError("Metal attention requires Apple Silicon and torch.mps.compile_shader")
    source = files("inference_engine").joinpath("attention.metal").read_text(encoding="utf-8")
    if dtype not in (torch.float16, torch.float32):
        raise ValueError("Metal attention requires FP16 or FP32")
    if dim not in (64, 128):
        raise ValueError("Metal attention supports head dimensions 64 and 128")
    if dim == 128:
        source = "#define WIDE_HEAD 1\n" + source
    if dtype == torch.float16:
        source = "#define HALF_STORAGE 1\n" + source
    lib = torch.mps.compile_shader(source)
    for kernel, size in ((lib.causal_prefill, 32), (lib.paged_decode, 256)):
        if kernel.thread_execution_width != 32 or kernel.max_threads_per_threadgroup < size:
            raise RuntimeError("unsupported Metal threadgroup configuration")
    return lib


class MetalPlan:
    """Validate host indices and upload the block table once for all layers."""

    def __init__(self, pool, tables, ends, sizes, width, decode):
        heads = pool.model.config.num_attention_heads
        pages, size, _, kv_heads, dim = pool.layers[0].shape
        stride = max(map(len, tables)) + 2
        data = [heads, kv_heads, size, width, stride]
        if (dim not in (64, 128) or heads < 1 or heads % kv_heads or width < 1
                or (decode and width != 1)):
            raise ValueError("invalid Metal attention layout")
        for table, end, count in zip(tables, ends, sizes, strict=True):
            if (not 1 <= count <= min(end, width) or end > len(table) * size
                    or any(p < 0 or p >= pages for p in table)):
                raise ValueError("invalid Metal page table")
            data.extend([end, count, *table, *([0] * (stride - len(table) - 2))])
        self.device = pool.layers[0].device
        self.meta = torch.tensor(data, device=self.device, dtype=torch.int32)
        self.shape = (len(tables), heads, width, dim)
        self.storage_shape = (pages, size, 2, kv_heads, dim)
        self.dtype = pool.layers[0].dtype
        library = shaders(self.dtype, dim)
        self.kernel = library.paged_decode if decode else library.causal_prefill
        self.group = 256 if decode else 32

    def __call__(self, q, storage):
        if (q.shape != self.shape or storage.shape != self.storage_shape
                or q.device != self.device or storage.device != self.device
                or q.dtype != self.dtype or storage.dtype != self.dtype
                or not storage.is_contiguous() or storage.storage_offset()):
            raise ValueError("incompatible Metal attention buffers")
        batch, heads, width, dim = self.shape
        output = q.new_empty((batch, width, heads * dim))
        query = q.contiguous()
        if query.storage_offset():
            query = query.clone()
        self.kernel(query, storage, self.meta, output,
                    threads=batch * heads * width * self.group, group_size=self.group)
        return output
