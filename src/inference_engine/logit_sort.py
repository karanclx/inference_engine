"""Stable descending sort for CPU float32 vocabulary rows."""

import numpy as np
import torch


def stable_descending(scores):
    """Keep original FP32 values and use compact keys only for lossless rows."""
    if (scores.ndim != 1 or scores.numel() < 4096 or scores.device.type != "cpu"
            or scores.dtype != torch.float32 or scores.requires_grad or scores.is_neg()):
        return scores.sort(descending=True, stable=True)

    values = scores.numpy()
    # Every binary16 value widened to binary32 has 13 trailing zero bits.
    # Reject most full-precision rows before allocating a conversion buffer.
    words = values.view(np.uint32)
    if np.bitwise_or.reduce(words) & 0x1FFF:
        return scores.sort(descending=True, stable=True)

    with np.errstate(over="ignore", under="ignore", invalid="ignore"):
        half = values.astype(np.float16)
        # Exponent range and subnormals still matter. NaNs also fall back.
        restored = half.astype(np.float32).view(np.uint32)
        if not np.array_equal(restored, words) or np.isnan(values).any():
            return scores.sort(descending=True, stable=True)

    bits = half.view(np.uint16)
    sign = np.uint16(0x8000)
    # Negative encodings already increase as values decrease. Reverse the
    # positive side around the sign bit. Both signed zeros map to 0x8000.
    keys = np.where(bits >= sign, bits, sign - bits)
    order = keys.argsort(kind="stable")
    return torch.from_numpy(values[order]), torch.from_numpy(order.astype(np.int64, copy=False))
