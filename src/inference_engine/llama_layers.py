"""Mixed-precision Llama and Qwen operations for unpadded or left-padded sequences, with optional Metal fusion."""

from operator import call

import torch
from torch import nn
from torch.nn import functional as F

from inference_engine import flash_prefill, metal_decoder, metal_mlp, sdpa
from inference_engine.kv_cache import LayerBuffer
from inference_engine.moe import SparseMoE
from inference_engine.paged_attention import paged_attention
from inference_engine.paged_cache import PagedLayer


class RMSNorm(nn.Module):
    fused_ops = True

    def __init__(self, width: int, eps: float):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(width))
        self.eps = eps

    def forward(self, x):
        if self.fused_ops and x.is_mps:
            result = metal_decoder.rms(x, self.weight, self.eps)
            if result is not None:
                return result
        values = x.float()
        mean_square = values.square().mean(dim=-1, keepdim=True)
        normalized = values * torch.rsqrt(mean_square + self.eps)
        return normalized.to(x.dtype) * self.weight


def rotary_tables(positions, inv_freq):
    """Share a single set of angles across all heads and layers."""
    angles = positions.float().unsqueeze(-1) * inv_freq
    return angles.cos(), angles.sin()


def rotate(x, tables):
    # The checkpoint pairs channel i with i + head_dim/2.
    real, imag = x.chunk(2, dim=-1)
    cos, sin = tables
    return torch.cat((real * cos - imag * sin, imag * cos + real * sin), dim=-1)


class GroupedAttention(nn.Module):
    fused_ops = True
    use_flash_prefill = True

    def __init__(self, cfg, index=0):
        super().__init__()
        self.window = cfg.window_for(index)
        self.dim = cfg.head_dim
        self.groups = cfg.num_attention_heads // cfg.num_key_value_heads
        q_width = cfg.num_attention_heads * self.dim
        kv_width = cfg.num_key_value_heads * self.dim
        self.qkv_sizes = (q_width, kv_width, kv_width)
        self.qkv_proj = None
        self.q_proj = nn.Linear(cfg.hidden_size, q_width, bias=cfg.qkv_bias)
        self.k_proj = nn.Linear(cfg.hidden_size, kv_width, bias=cfg.qkv_bias)
        self.v_proj = nn.Linear(cfg.hidden_size, kv_width, bias=cfg.qkv_bias)
        self.o_proj = nn.Linear(q_width, cfg.hidden_size, bias=False)
        self.q_norm = RMSNorm(self.dim, cfg.rms_norm_eps) if cfg.qk_norm else None
        self.k_norm = RMSNorm(self.dim, cfg.rms_norm_eps) if cfg.qk_norm else None

    def forward(self, x, tables, past, offset=0, padding_mask=None, project=call, trace=None):
        if trace:
            trace.mark("qkv_rope")
        batch, length, _ = x.shape

        def heads(values):
            return values.view(batch, length, -1, self.dim).transpose(1, 2)

        packed = None
        if self.qkv_proj is None:
            q, k = heads(project(self.q_proj, x)), heads(project(self.k_proj, x))
        else:
            packed = project(self.qkv_proj, x)
            q, k, v = map(heads, packed.split(self.qkv_sizes, dim=-1))
        rotated = None
        if self.fused_ops and q.is_mps:
            rotated = metal_decoder.qk_rope(q, k, tables, self.q_norm, self.k_norm, packed=packed)
        if rotated is None:
            if self.q_norm is not None:
                q, k = self.q_norm(q), self.k_norm(k)
            q, k = rotate(q, tables), rotate(k, tables)
        else:
            q, k = rotated
        if packed is None:
            v = heads(project(self.v_proj, x))
        if trace and past is not None:
            trace.mark("kv_update")
        if isinstance(past, PagedLayer):
            if past.ring_prefill:
                k, v = past.append_window(k, v)
            else:
                past.write(k, v)
        elif isinstance(past, LayerBuffer):
            k, v = past.append(offset, k, v)
        elif past is not None:
            k = torch.cat((past[0], k), dim=2)
            v = torch.cat((past[1], v), dim=2)

        if trace:
            trace.mark("attention")
        if isinstance(past, PagedLayer):
            direct = past.triton or past.metal
            if direct is not None:
                return project(self.o_proj, direct(q, past.storage, past.scales)), None
            if past.tiles:
                context = paged_attention(q, past.storage, past.tiles, past.scales,
                                          use_sdpa=past.use_sdpa)
                return project(self.o_proj, context.reshape(batch, 1, -1)), None
            if past.context_slots is not None and not past.ring_prefill:
                k, v = past.context()

        present = (k, v)
        if self.window is not None:
            # Keep W-1 preceding keys for the first query plus the current chunk.
            span = self.window - 1 + length
            k, v = k[:, :, -span:], v[:, :, -span:]
            if padding_mask is not None:
                padding_mask = padding_mask[..., -span:]

        if isinstance(past, PagedLayer) and past.use_sdpa:
            context = sdpa.prefill(q, k, v, padding_mask, self.window)
            merged = context.transpose(1, 2).reshape(batch, length, -1)
            return project(self.o_proj, merged), present

        if (self.use_flash_prefill and length >= 16 and q.is_mps
                and (not isinstance(past, PagedLayer) or past.allow_flash_prefill)):
            merged = flash_prefill.prefill(q, k, v, padding_mask, self.window)
            if merged is not None:
                return project(self.o_proj, merged), present

        # Fold each group of Q heads into rows so no KV heads are duplicated.
        # Only materialize scores for a bounded number of query positions.
        # Preserve FP32 dot products and softmax without widening stored KV.
        q, k, v = q.float(), k.float(), v.float()
        offset = k.size(2) - length
        chunks = []
        for start in range(0, length, 128):
            queries = q[:, :, start:start + 128]
            size = queries.size(2)
            end = offset + start + size
            rows = queries.reshape(batch, k.size(1), self.groups * size, self.dim)
            left = max(0, end - size + 1 - self.window) if self.window else 0
            scores = rows @ k[:, :, left:end].transpose(-2, -1)
            scores = scores * (self.dim ** -0.5)
            if size > 1:
                # Query i sees all cached keys plus the current chunk through i.
                width = end - left
                mask = torch.ones(size, width, dtype=torch.bool, device=x.device)
                invalid = mask.triu(diagonal=width - size + 1)
                if self.window and width > self.window:
                    invalid |= mask.tril(diagonal=width - size - self.window)
                scores.view(batch, -1, size, width).masked_fill_(invalid, -torch.inf)
            if padding_mask is not None:
                # Padded queries see no valid causal key. A finite minimum
                # keeps their discarded states finite in subsequent layers.
                scores.masked_fill_(padding_mask[..., left:end], torch.finfo(scores.dtype).min)
            context = torch.softmax(scores, dim=-1) @ v[:, :, left:end]
            chunks.append(context.reshape(batch, -1, size, self.dim))
        context = chunks[0] if len(chunks) == 1 else torch.cat(chunks, dim=2)
        merged = context.transpose(1, 2).reshape(batch, length, -1)
        return project(self.o_proj, merged.to(x.dtype)), present


class SwiGLU(nn.Module):
    fused_ops = True
    use_metal_mlp = False
    mlp_plan = None

    def __init__(self, cfg, width=None):
        super().__init__()
        width = cfg.intermediate_size if width is None else width
        self.width = width
        self.gate_up_proj = None
        self.gate_proj = nn.Linear(cfg.hidden_size, width, bias=False)
        self.up_proj = nn.Linear(cfg.hidden_size, width, bias=False)
        self.down_proj = nn.Linear(width, cfg.hidden_size, bias=False)

    def forward(self, x, project=call, trace=None):
        if trace:
            trace.mark("gate_up")
        if self.gate_up_proj is None:
            gate, up = project(self.gate_proj, x), project(self.up_proj, x)
            if trace:
                trace.mark("swiglu")
            fused = metal_decoder.swiglu(gate, up) if self.fused_ops and gate.is_mps else None
        else:
            pair = project(self.gate_up_proj, x)
            if trace:
                trace.mark("swiglu")
            fused = metal_decoder.packed_swiglu(pair) if self.fused_ops and pair.is_mps else None
            if fused is None:
                gate, up = pair.chunk(2, dim=-1)
        if fused is None:
            fused = F.silu(gate) * up
        if trace:
            trace.mark("down_residual")
        return project(self.down_proj, fused)


class DecoderBlock(nn.Module):
    def __init__(self, cfg, index=0):
        super().__init__()
        self.input_layernorm = RMSNorm(cfg.hidden_size, cfg.rms_norm_eps)
        self.self_attn = GroupedAttention(cfg, index)
        self.post_attention_layernorm = RMSNorm(cfg.hidden_size, cfg.rms_norm_eps)
        if cfg.uses_experts(index):
            self.mlp = SparseMoE(cfg, (SwiGLU(cfg, cfg.moe_intermediate_size)
                                       for _ in range(cfg.num_experts)))
        else:
            self.mlp = SwiGLU(cfg)

    def forward(self, x, tables, past, offset=0, padding_mask=None, project=call, trace=None):
        update, kv = self.self_attn(
            self.input_layernorm(x), tables, past, offset, padding_mask, project, trace
        )
        if trace:
            trace.mark("residual_norm")
        mode = "packed"
        if isinstance(self.mlp, SwiGLU) and self.mlp.fused_ops and project is call:
            if self.mlp.mlp_plan is not None:
                mode = self.mlp.mlp_plan.get((x.size(0), x.size(1)), "packed")
            elif self.mlp.use_metal_mlp:
                mode = "fused"
        return self.feed_forward(x, update, mode, project, trace), kv

    def feed_forward(self, x, update, mode, project=call, trace=None, *, probe=False):
        """Run the same block for calibration and inference. Probes reject silent fallback."""
        normed = None
        if mode != "packed":
            normed = metal_mlp.residual_norm(x, update, self.post_attention_layernorm)
            if probe and normed is None:
                return None
        if normed is None:
            x = x + update
            hidden = self.post_attention_layernorm(x)
        else:
            x, hidden = normed
        if isinstance(self.mlp, SparseMoE):
            if trace:
                trace.mark("mlp_residual")
            return x + self.mlp(hidden)
        if mode == "fused":
            result = metal_mlp.run(hidden, x, self.mlp.gate_up_proj, self.mlp.down_proj, trace)
            if probe or result is not None:
                return result
        return x + self.mlp(hidden, project, trace)
