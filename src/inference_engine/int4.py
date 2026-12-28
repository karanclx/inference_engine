"""Groupwise W4A16 projections with a portable, low-nibble-first layout."""

from functools import lru_cache

import torch
from torch import nn
from torch.nn import functional as F

from inference_engine.int4_decode import decode
from inference_engine.int4_prefill import prefill


GROUP_SIZE = 32


@lru_cache(maxsize=None)
def _metal_layout(outputs, width):
    """Only reinterpret bytes when this PyTorch build uses our exact layout."""
    convert = getattr(torch, "_convert_weight_to_int4pack", None)
    if convert is None or not hasattr(torch, "_weight_int4pack_mm"):
        return False
    try:
        # ATen's converter takes even weights in the high nibble. Probe once
        # per matrix shape because its private output format can change.
        raw = torch.randint(256, (outputs, width // 2), dtype=torch.uint8,
                            generator=torch.Generator().manual_seed(42))
        packed = convert(raw.to("mps"), 2)
        return (packed.dtype == torch.int32 and packed.is_contiguous()
                and packed.shape == (outputs // 8, width // 32, 32, 1)
                and torch.equal(packed.cpu().view(torch.uint8).reshape_as(raw),
                                (raw << 4) | (raw >> 4)))
    except (RuntimeError, NotImplementedError):
        return False


class Int4Linear(nn.Module):
    """Each output row has an independent affine range per 32 input channels."""

    use_metal_prefill = True
    use_metal_decode = True
    fused_projection = False

    @classmethod
    def checkpoint_shell(cls, linear):
        """Describe packed buffers on meta for strict assignment without quantization."""
        layer = cls.__new__(cls)
        nn.Module.__init__(layer)
        layer.out_features, layer.in_features = linear.weight.shape
        groups = (layer.in_features + GROUP_SIZE - 1) // GROUP_SIZE
        with torch.device("meta"):
            layer.register_buffer("packed", torch.empty(
                layer.out_features, groups * (GROUP_SIZE // 2), dtype=torch.uint8
            ))
            layer.register_buffer("metadata", torch.empty(
                groups, layer.out_features, 2, dtype=torch.float16
            ))
            bias = None if linear.bias is None else torch.empty(layer.out_features, dtype=torch.float16)
            layer.register_buffer("bias", bias)
        return layer

    def __init__(self, weight, bias=None):
        super().__init__()
        self.out_features, self.in_features = weight.shape
        w = weight.detach().float()
        if not torch.isfinite(w).all() or w.abs().max() > torch.finfo(torch.float16).max:
            raise ValueError("weights must be finite and fit FP16")
        w = F.pad(w, (0, -self.in_features % GROUP_SIZE)).view(
            self.out_features, -1, GROUP_SIZE
        )
        lo, hi = torch.aminmax(w, dim=-1)
        # ATen uses (code - 8) * scale + center. Round metadata before coding.
        scale = ((hi - lo) / 15).clamp_min(2 ** -24).half()
        center = (lo + 8 * scale.float()).clamp(-65504, 65504).half()
        center[lo == hi] = lo[lo == hi].half()
        codes = ((w - center.float().unsqueeze(-1)) / scale.float().unsqueeze(-1))
        codes = (codes.round().clamp_(-8, 7) + 8).byte().flatten(1)
        self.register_buffer("packed", codes[:, ::2] | (codes[:, 1::2] << 4))
        self.register_buffer("metadata", torch.stack((scale.T, center.T), dim=-1))
        if bias is not None:
            bias = bias.detach().half()
            if bias.shape != (self.out_features,) or not torch.isfinite(bias).all():
                raise ValueError("expected one finite FP16 bias per output channel")
        self.register_buffer("bias", bias)

    def dequantize(self):
        pairs = torch.stack((self.packed & 15, self.packed >> 4), dim=-1)
        codes = pairs.view(self.out_features, -1, GROUP_SIZE).float() - 8
        scale, center = self.metadata.transpose(0, 1).float().unbind(-1)
        w = codes * scale.unsqueeze(-1) + center.unsqueeze(-1)
        return w.flatten(1)[:, :self.in_features].clamp(-65504, 65504).half()

    def uses_metal(self):
        return (self.packed.device.type == "mps" and self.in_features % GROUP_SIZE == 0
                and self.out_features % 8 == 0
                and _metal_layout(self.out_features, self.in_features))

    def forward(self, x):
        if x.dtype != torch.float16 or x.size(-1) != self.in_features:
            raise ValueError("INT4 projection expects matching FP16 input")
        # Reuse packed weights across active requests. Keep short prompts and
        # single-row decode on the original operator.
        if (self.use_metal_decode and x.is_mps and x.ndim == 3 and x.size(1) == 1
                and 2 <= x.size(0) <= 8 and self.in_features * self.out_features >= 512 * 1024):
            y = decode(x, self.packed, self.metadata)
            if y is not None:
                return y if self.bias is None else y + self.bias
        if x.numel() and self.uses_metal():
            if self.use_metal_prefill and x.numel() >= 16 * self.in_features:
                y = prefill(x, self.packed, self.metadata, fused=self.fused_projection)
                if y is not None:
                    return y if self.bias is None else y + self.bias
            packed = self.packed.view(torch.int32).view(
                self.out_features // 8, self.in_features // 32, 32, 1
            )
            try:
                y = torch._weight_int4pack_mm(
                    x.reshape(-1, self.in_features).contiguous(), packed, GROUP_SIZE,
                    self.metadata,
                ).view(*x.shape[:-1], self.out_features)
                return y if self.bias is None else y + self.bias
            except NotImplementedError:
                pass
        return F.linear(x, self.dequantize(), self.bias)
