"""Direct page-table decode and split-KV reduction. Imported only on demand."""

import triton
import triton.language as tl


@triton.jit
def decode_pages(Q, Cache, Scales, Rows, Out, Partial,
                 row_stride, q_batch, q_head, q_dim,
                 HEADS: tl.constexpr, KV: tl.constexpr, DIM: tl.constexpr,
                 PAGE: tl.constexpr, SPLITS: tl.constexpr, TILE: tl.constexpr,
                 QUANT: tl.constexpr, SCALE: tl.constexpr):
    # One program handles one query head and a contiguous range of KV tiles.
    index = tl.program_id(0)
    split = tl.program_id(1)
    row = index // HEADS
    head = index % HEADS
    kv_head = head // (HEADS // KV)
    meta = Rows + row * row_stride
    length = tl.load(meta)
    skip = tl.load(meta + 1)
    tiles = tl.cdiv(length, TILE)
    start = (tiles * split // SPLITS) * TILE
    end = tl.minimum(length, (tiles * (split + 1) // SPLITS) * TILE)
    d = tl.arange(0, DIM)
    q = tl.load(Q + row * q_batch + head * q_head + d * q_dim).to(tl.float32)
    peak = -float("inf")
    mass = 0.0
    acc = tl.zeros((DIM,), tl.float32)
    for base in range(start, end, TILE):
        pos = base + tl.arange(0, TILE)
        valid = pos < end
        logical = pos + skip
        page = tl.load(meta + 2 + logical // PAGE, mask=valid, other=0)
        # Promote before multiplying. Large pools can exceed 2^31 elements.
        slot = page.to(tl.int64) * PAGE + logical % PAGE
        pair = slot * (2 * KV) + kv_head
        offsets = pair[:, None] * DIM + d[None, :]
        k = tl.load(Cache + offsets, mask=valid[:, None], other=0).to(tl.float32)
        v = tl.load(Cache + offsets + KV * DIM, mask=valid[:, None], other=0).to(tl.float32)
        if QUANT:
            k *= tl.load(Scales + pair, mask=valid, other=0)[:, None]
            v *= tl.load(Scales + pair + KV, mask=valid, other=0)[:, None]
        scores = tl.sum(k * q[None, :], 1) * SCALE
        scores = tl.where(valid, scores, -float("inf"))
        updated = tl.maximum(peak, tl.max(scores, 0))
        keep = tl.exp(peak - updated)
        weights = tl.exp(scores - updated)
        acc = acc * keep + tl.sum(weights[:, None] * v, 0)
        mass = mass * keep + tl.sum(weights, 0)
        peak = updated

    if SPLITS == 1:
        tl.store(Out + index * DIM + d, acc / mass)
    else:
        # Empty partitions of short rows have (-inf, 0, 0).
        dst = Partial + (index * SPLITS + split) * (DIM + 2)
        tl.store(dst + d, acc)
        tl.store(dst + DIM, peak)
        tl.store(dst + DIM + 1, mass)


@triton.jit
def merge_pages(Partial, Out, DIM: tl.constexpr, SPLITS: tl.constexpr):
    index = tl.program_id(0)
    d = tl.arange(0, DIM)
    part = tl.arange(0, SPLITS)
    src = Partial + (index * SPLITS + part) * (DIM + 2)
    peaks = tl.load(src + DIM)
    masses = tl.load(src + DIM + 1)
    numerators = tl.load(src[:, None] + d[None, :])
    # Every live row has at least one key, so the joint peak is finite.
    factors = tl.exp(peaks - tl.max(peaks, 0))
    total = tl.sum(masses * factors, 0)
    result = tl.sum(numerators * factors[:, None], 0) / total
    tl.store(Out + index * DIM + d, result)
