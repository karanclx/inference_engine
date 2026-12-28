"""FP16 indexed expert execution for small Apple GPU batches."""

from functools import lru_cache
from importlib.resources import files
import platform

import torch
from torch import nn
from torch.nn import functional as F

from inference_engine import metal_decoder


@lru_cache(maxsize=1)
def kernels():
    if (platform.machine() != "arm64" or not torch.backends.mps.is_available()
            or not hasattr(torch.mps, "compile_shader")):
        return None
    source = files("inference_engine").joinpath("moe.metal").read_text(encoding="utf-8")
    try:
        lib = torch.mps.compile_shader(source)
        if all(op.thread_execution_width == 32 for op in (lib.expert_gate_up, lib.expert_down)):
            return lib
    except (RuntimeError, NotImplementedError, SyntaxError):
        return None
    return None


class ExpertBank(nn.Module):
    """Stack fused weights once, keeping an expert axis for device indexing."""

    def __init__(self, experts):
        super().__init__()
        self.gate_up = nn.Parameter(torch.stack([m.gate_up_proj.weight for m in experts]),
                                    requires_grad=False)
        self.down = nn.Parameter(torch.stack([m.down_proj.weight for m in experts]),
                                 requires_grad=False)

    def __len__(self):
        return self.down.size(0)

    def forward(self, index, x):
        # Prefill groups rows on the host and uses the vendor's dense GEMM.
        pair = F.linear(x, self.gate_up[index])
        hidden = metal_decoder.packed_swiglu(pair)
        if hidden is None:
            gate, up = pair.chunk(2, dim=-1)
            hidden = F.silu(gate) * up
        return F.linear(hidden, self.down[index])

    def decode(self, tokens, weights, ids):
        # ids come directly from topk on this bank's router.
        rows, h = tokens.shape
        width, k = self.down.size(-1), ids.size(1)
        if (not 1 <= rows <= 8 or width % 4 or h % 4
                or h != self.down.size(1) or ids.shape != (rows, k) or weights.shape != ids.shape
                or not 1 <= k <= len(self)
                or not metal_decoder.eligible(tokens, self.gate_up, self.down)
                or ids.dtype != torch.long or weights.dtype != torch.float32
                or any(t.device != tokens.device or not t.is_contiguous() or t.storage_offset()
                       for t in (weights, ids))):
            return None
        lib = kernels()
        if lib is None:
            return None
        hidden = tokens.new_empty(rows * k, width)
        out = torch.empty_like(tokens)
        lib.expert_gate_up(tokens, ids, self.gate_up, hidden, h, width, k,
                           threads=(width * 32, rows * k), group_size=(32, 1))
        lib.expert_down(hidden, ids, weights, self.down, out, h, width, k,
                        threads=(h * 32, rows), group_size=(32, 1))
        return out
