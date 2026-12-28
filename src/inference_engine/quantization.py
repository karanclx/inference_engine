"""Weight-only INT8 and INT4 projections with FP16 activations."""

import torch
from torch import nn
from torch.nn import functional as F

from inference_engine.int4 import Int4Linear
from inference_engine.moe import feed_forwards


class Int8Linear(nn.Module):
    """Weight-only INT8 projection with an optional FP16 output bias."""

    def __init__(self, weight, bias=None):
        super().__init__()
        w = weight.detach().float()
        peak = w.abs().amax(dim=1)
        if not torch.isfinite(peak).all() or peak.max() > torch.finfo(torch.float16).max:
            raise ValueError("weights must be finite and fit FP16")
        # Avoid dividing a zero channel by zero. Use the scale as actually stored.
        scale = (peak / 127).clamp_min(2 ** -24).half()
        scale[peak == 0] = 1
        codes = (w / scale.float()[:, None]).round().clamp_(-127, 127).to(torch.int8)
        self.register_buffer("codes", codes.contiguous())
        self.register_buffer("scale", scale)
        if bias is not None:
            bias = bias.detach().half()
            if bias.shape != peak.shape or not torch.isfinite(bias).all():
                raise ValueError("expected one finite FP16 bias per output channel")
        self.register_buffer("bias", bias)

    def forward(self, x):
        out_features, in_features = self.codes.shape
        if x.dtype != torch.float16 or x.size(-1) != in_features:
            raise ValueError("INT8 projection expects matching FP16 input")
        # The ATen packed matmul is optional and has backend alignment constraints.
        op = getattr(torch, "_weight_int8pack_mm", None)
        if (op is not None and x.device.type in ("mps", "cpu")
                and in_features % 32 == 0 and out_features % 32 == 0):
            try:
                y = op(x.reshape(-1, in_features).contiguous(), self.codes, self.scale)
                y = y.view(*x.shape[:-1], out_features)
                return y if self.bias is None else y + self.bias
            except NotImplementedError:
                pass
        return F.linear(x, self.codes.to(x.dtype) * self.scale[:, None], self.bias)


def quantize_block(block, precision):
    linear = {"int8": Int8Linear, "int4": Int4Linear}[precision]
    for name, projection in block.named_children():
        if isinstance(projection, nn.Linear):
            setattr(block, name, linear(projection.weight, projection.bias))


def quantize_projections(layers, precision="int8"):
    """Quantize attention and SwiGLU projections. Keep router weights floating point."""
    for layer in layers:
        quantize_block(layer.self_attn, precision)
        for _, block in feed_forwards(layer.mlp):
            quantize_block(block, precision)
