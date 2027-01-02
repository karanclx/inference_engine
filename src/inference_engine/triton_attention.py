"""Host-side planning for the optional NVIDIA Triton decode backend."""

from contextlib import nullcontext
import os
from typing import NamedTuple

import torch


def check_backend(weight, dim):
    if weight.device.type != "cuda" or torch.version.cuda is None:
        raise ValueError("Triton paged decode requires NVIDIA CUDA")
    if torch.cuda.get_device_capability(weight.device)[0] < 8:
        raise ValueError("Triton paged decode requires SM80 or newer")
    if weight.dtype not in (torch.float16, torch.bfloat16, torch.float32) or dim not in (32, 64, 128, 256):
        raise ValueError("Triton requires floating activations and head dimension 32, 64, 128 or 256")
    try:
        from inference_engine import triton_kernels  # noqa: F401
    except ImportError as exc:
        raise ValueError("install Triton matching your CUDA PyTorch build") from exc


def split_count(length):
    """Use the same bounded launch geometry for eager and captured decode."""
    return min(8, 1 << ((length - 1) // 512).bit_length())


class Launch(NamedTuple):
    tile: int
    warps: int
    splits: int


def candidates(bucket, dim):
    """Baseline first. Limit live K/V elements for wide heads."""
    yield Launch(32, 4, bucket)
    yield Launch(16, 2, bucket)
    yield Launch(32, 8, bucket)
    if dim <= 128:
        yield Launch(64, 4, bucket)
    if bucket > 1:
        yield Launch(32, 4, bucket // 2)
    if bucket < 8:
        yield Launch(32, 4, bucket * 2)


class TritonPlan:
    """Pack [visible tokens, first offset, physical pages...] once per window."""

    def __init__(self, tables, lengths, size, device, window=None, *, tuning=None):
        rows = []
        longest = 0
        self.last_page = -1
        for table, length in zip(tables, lengths, strict=True):
            start = max(0, length - window) if window else 0
            first, skip = divmod(start, size)
            stop = (length + size - 1) // size
            if length <= start or stop > len(table):
                raise ValueError("incomplete decode page table")
            pages = table[first:stop]
            if min(pages) < 0:
                raise ValueError("negative physical page")
            self.last_page = max(self.last_page, max(pages))
            rows.append([length - start, skip, *pages])
            longest = max(longest, length - start)
        width = max(map(len, rows))
        self.rows = torch.tensor([r + [0] * (width - len(r)) for r in rows],
                                 device=device, dtype=torch.int32)
        self.size = size
        # Bound workspace and keep the reduction vector a power of two.
        self.configure(split_count(longest), tuning)

    def configure(self, bucket, tuning):
        # Graph dispatch uses the original length bucket. The winning number
        # of partitions may coincide across buckets with different tile sizes.
        self.bucket = bucket
        default = Launch(32, 4, bucket)
        self.launch = tuning.get((self.rows.size(0), bucket), default) if tuning else default

    @property
    def splits(self):
        return self.launch.splits

    def __call__(self, q, storage, scales):
        batch, heads, length, dim = q.shape
        kv = storage.size(3)
        if (self.last_page >= storage.size(0) or length != 1 or heads % kv or dim not in (32, 64, 128, 256)
                or storage.shape[1:] != (self.size, 2, kv, dim) or not storage.is_contiguous()
                or self.rows.size(0) != batch or q.device != self.rows.device or storage.device != q.device
                or (storage.dtype == torch.int8) != (scales is not None)):
            raise ValueError("invalid Triton decode layout")
        if scales is not None and (scales.shape != (*storage.shape[:-1], 1)
                                   or scales.device != q.device or not scales.is_contiguous()):
            raise ValueError("invalid Triton KV scales")
        if not q.is_cuda and not (q.device.type == "cpu" and os.getenv("TRITON_INTERPRET") == "1"):
            raise ValueError("Triton decode requires CUDA")
        from inference_engine.triton_kernels import decode_pages, merge_pages

        splits = self.splits
        out = torch.empty(q.shape, device=q.device, dtype=q.dtype)
        partial = (torch.empty((batch * heads, splits, dim + 2), device=q.device, dtype=torch.float32)
                   if splits > 1 else None)
        with torch.cuda.device(q.device) if q.is_cuda else nullcontext():
            decode_pages[(batch * heads, splits)](
                q, storage, scales, self.rows, out, partial, self.rows.stride(0),
                q.stride(0), q.stride(1), q.stride(3),
                HEADS=heads, KV=kv, DIM=dim, PAGE=self.size, SPLITS=splits, TILE=self.launch.tile,
                QUANT=scales is not None, SCALE=dim ** -0.5, num_warps=self.launch.warps,
            )
            if splits > 1:
                merge_pages[(batch * heads,)](partial, out, DIM=dim, SPLITS=splits, num_warps=4)
        return out.reshape(batch, 1, heads * dim)
