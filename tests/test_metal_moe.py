"""Validate device-side expert indexing, including the grouped prefill fallback."""

import platform
import unittest
from importlib.util import find_spec

if find_spec("torch") is None:
    raise unittest.SkipTest("install PyTorch for Metal expert tests")

import torch

from inference_engine.architectures import parse_architecture
from inference_engine.llama import TransformerDecoder
from inference_engine.metal_moe import ExpertBank
from inference_engine.projections import fuse_projections, split_projection_state


@unittest.skipUnless(platform.machine() == "arm64" and torch.backends.mps.is_available()
                     and hasattr(torch.mps, "compile_shader"), "requires Apple GPU shaders")
class MetalMoETests(unittest.TestCase):
    @torch.inference_mode()
    def test_decode_and_grouped_prefill(self):
        torch.manual_seed(42)
        cfg = parse_architecture(dict(
            model_type="qwen3_moe", hidden_size=128, intermediate_size=256, vocab_size=97,
            num_hidden_layers=1, num_attention_heads=4, num_key_value_heads=2, head_dim=64,
            max_position_embeddings=128, moe_intermediate_size=160, num_experts=5,
            num_experts_per_tok=3, norm_topk_prob=True,
        ))
        model = TransformerDecoder(cfg).half().eval().requires_grad_(False)
        state = model.state_dict()
        fuse_projections(model, metal_experts=True)
        torch.testing.assert_close(split_projection_state(model), state, atol=0, rtol=0)
        mlp = model.to("mps").layers[0].mlp
        bank = mlp.experts
        self.assertIsInstance(bank, ExpertBank)
        for rows in (1, 2, 8, 9, 33):
            tokens = torch.randn(rows, 128, device="mps", dtype=torch.half)
            weights, ids = mlp.route(tokens)
            all_values = torch.stack([bank(i, tokens) for i in range(5)], 1)
            selected = all_values.gather(1, ids[..., None].expand(-1, -1, 128))
            ref = (selected.float() * weights[..., None]).sum(1).half()
            actual = bank.decode(tokens, weights, ids)
            if rows <= 8:
                self.assertIsNotNone(actual)
                torch.testing.assert_close(actual, ref, atol=.001, rtol=.005)
            else:
                self.assertIsNone(actual)
            torch.testing.assert_close(mlp(tokens), ref, atol=.001, rtol=.005)
