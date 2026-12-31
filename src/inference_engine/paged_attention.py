"""Single-token grouped-query PagedAttention in inference-only PyTorch."""

import torch

from inference_engine.kv_quantization import dequantize_kv
from inference_engine.sdpa import attend


def read_tiles(tables, lengths, size, device, window=None):
    """Build device indices and tail masks once per decode step across layers."""
    if window:
        # Mixed models keep full tables. Skip whole expired pages, then mask
        # the expired part of the oldest surviving page.
        drops = [max(0, n - window) // size for n in lengths]
        tables = [t[d:] for t, d in zip(tables, drops, strict=True)]
        lengths = [n - d * size for n, d in zip(lengths, drops, strict=True)]
    width = max(map(len, tables))
    # Use each row's own first page for masked placeholders.
    padded = [row + [row[0]] * (width - len(row)) for row in tables]
    ids = torch.tensor(padded, device=device)
    ends = torch.tensor(lengths, device=device)[:, None]
    stride = max(1, 128 // size)
    for start in range(0, width, stride):
        pages = ids[:, start:start + stride]
        n = pages.size(1) * size
        positions = torch.arange(n, device=device) + start * size
        invalid = positions >= ends
        if window:
            invalid |= positions < ends - window
        yield pages.flatten(), invalid


def paged_attention(q, storage, tiles, scales=None, *, use_sdpa=False):
    """Read bounded groups of physical pages and merge softmax statistics."""
    batch, heads, _, dim = q.shape
    kv_heads = storage.size(-2)
    single = use_sdpa and len(tiles) == 1
    if not single:
        queries = q.float().reshape(batch, kv_heads, heads // kv_heads, dim)
    maximum = None
    for ids, invalid in tiles:
        # index_select returns a private tile. Clear stale values too, since
        # zero softmax mass times a recycled NaN would still result in NaN.
        tile = storage.index_select(0, ids).view(batch, -1, 2, kv_heads, dim)
        if scales is not None:
            scale = scales.index_select(0, ids).view(batch, -1, 2, kv_heads, 1)
            tile = dequantize_kv(tile, scale)
        tile.masked_fill_(invalid[:, :, None, None, None], 0)
        if single:
            k, v = tile.transpose(1, 3).unbind(2)
            return attend(q, k, v, visible=~invalid[:, None, None, :])
        k, v = tile.float().transpose(1, 3).unbind(2)
        scores = (queries @ k.transpose(-2, -1)) * (dim ** -0.5)
        scores.masked_fill_(invalid[:, None, None, :], -torch.inf)
        if len(tiles) == 1:
            return (scores.softmax(-1) @ v).reshape_as(q).to(q.dtype)

        # Every row has a real first token. Later tiles may be fully masked
        # for shorter rows, so always exponentiate relative to the joint max.
        peak = scores.amax(-1, keepdim=True)
        if maximum is None:
            maximum = peak
            weights = (scores - maximum).exp()
            numerator = weights @ v
            denominator = weights.sum(-1, keepdim=True)
        else:
            updated = torch.maximum(maximum, peak)
            scale = (maximum - updated).exp()
            weights = (scores - updated).exp()
            numerator = numerator * scale + weights @ v
            denominator = denominator * scale + weights.sum(-1, keepdim=True)
            maximum = updated
    return (numerator / denominator).reshape_as(q).to(q.dtype)
