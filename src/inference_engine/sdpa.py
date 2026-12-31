"""PyTorch SDPA dispatch for native paged inference."""

import torch
from torch.nn.functional import scaled_dot_product_attention


def attend(q, k, v, *, visible=None, causal=False):
    # INT8 page reads produce FP32. SDPA requires all three dtypes to agree.
    k, v = k.to(q.dtype), v.to(q.dtype)
    grouped = q.size(1) != k.size(1)
    if grouped and not q.is_cuda:
        # Native GQA support varies by accelerator and PyTorch version.
        repeats = q.size(1) // k.size(1)
        k, v = k.repeat_interleave(repeats, 1), v.repeat_interleave(repeats, 1)
        grouped = False
    return scaled_dot_product_attention(
        q, k, v, attn_mask=visible, is_causal=causal, enable_gqa=grouped,
    )


def _flash_eligible(q, k, v):
    if not q.is_cuda or q.dtype != k.dtype or q.dtype != v.dtype:
        return False
    params = torch.backends.cuda.SDPAParams(q, k, v, None, 0.0, True, q.size(1) != k.size(1))
    with torch.cuda.device(q.device):
        return torch.backends.cuda.can_use_flash_attention(params)


def prefill(q, k, v, padding, window):
    """Right-align queries with cached KV. True in an SDPA mask means visible."""
    length, width = q.size(2), k.size(2)
    offset = width - length
    square = not offset and padding is None and (window is None or width <= window)
    # A math fallback can allocate the full score matrix. For long square
    # prompts only submit the entire sequence when CUDA Flash is eligible.
    if square and (length <= 1024 or _flash_eligible(q, k, v)):
        # Leave kernel selection to PyTorch, including CUDA FlashAttention.
        return attend(q, k, v, causal=True)

    # is_causal aligns a rectangular mask to the upper left, which would
    # hide the newest tokens after a prefix hit. Bound explicit mask sizes.
    chunks = []
    positions = torch.arange(width, device=q.device)
    for start in range(0, length, 128):
        first = offset + start
        end = min(first + 128, width)
        left = max(0, first + 1 - window) if window else 0
        queries = positions[first:end, None]
        keys = positions[None, left:end]
        visible = keys <= queries
        if window:
            visible &= keys > queries - window
        if padding is not None:
            # Discarded left-pad queries need a finite row on every backend.
            visible = visible & (~padding[..., left:end] | (keys == queries))
        chunks.append(attend(q[:, :, start:start + 128], k[:, :, left:end],
                             v[:, :, left:end], visible=visible))
    return chunks[0] if len(chunks) == 1 else torch.cat(chunks, dim=2)
