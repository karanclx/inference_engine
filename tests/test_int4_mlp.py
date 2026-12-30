"""Validate native INT4 MLP fusion against the portable and packed paths."""

import platform
import unittest
from importlib.util import find_spec
from unittest.mock import patch

if find_spec("torch") is None:
    raise unittest.SkipTest("install PyTorch for INT4 MLP tests")

import torch
from torch.nn import functional as F

from inference_engine import int4_mlp, metal_mlp
from inference_engine.architectures import LlamaSpec
from inference_engine.int4 import Int4Linear
from inference_engine.llama import TransformerDecoder
from inference_engine.projections import fuse_projections, merge
from inference_engine.quantization import quantize_projections


def layers():
    # Non-power-of-two widths exercise partially populated SIMD groups.
    torch.manual_seed(54)
    gate = Int4Linear(torch.randn(352, 288) * .04)
    up = Int4Linear(torch.randn(352, 288) * .03 + .01)
    return merge((gate, up)), Int4Linear(torch.randn(288, 352) * .04)


class FallbackTests(unittest.TestCase):
    @torch.inference_mode()
    def test_cpu_uses_portable_path(self):
        pair, down = layers()
        x = torch.randn(1, 1, 288).half()
        with patch.object(int4_mlp, "kernels", side_effect=AssertionError):
            self.assertIsNone(metal_mlp.run(x, x, pair, down))
            self.assertIsNone(metal_mlp.run(x, x, pair, torch.nn.Identity()))


@unittest.skipUnless(platform.machine() == "arm64" and torch.backends.mps.is_available()
                     and hasattr(torch.mps, "compile_shader"), "requires Apple GPU shaders")
class MetalInt4MLPTests(unittest.TestCase):
    @torch.inference_mode()
    def test_every_specialization_against_dequantized_reference(self):
        pair, down = layers()
        weights = pair.dequantize().float(), down.dequantize().float()
        pair.to("mps")
        down.to("mps")
        with patch.object(Int4Linear, "dequantize", side_effect=AssertionError), \
                patch.object(Int4Linear, "forward", side_effect=AssertionError):
            for rows in (*range(1, 9), 32, 64, 96):
                with self.subTest(rows=rows):
                    shape = (rows, 1, 288) if rows <= 8 else (rows // 32, 32, 288)
                    x = torch.randn(shape).half()
                    skip = torch.randn_like(x)
                    gate, up = F.linear(x.float(), weights[0]).half().chunk(2, -1)
                    mid = F.silu(gate.float()).half() * up
                    expected = skip + F.linear(mid.float(), weights[1]).half()
                    actual = metal_mlp.run(x.to("mps"), skip.to("mps"), pair, down)
                    torch.testing.assert_close(actual.cpu(), expected, atol=.005, rtol=.004)

    def test_fallback_layout_policy_and_shader_availability(self):
        pair, down = (layer.to("mps") for layer in layers())
        x = torch.randn(4, 1, 288, device="mps", dtype=torch.half)
        self.assertIsNone(metal_mlp.run(x, x, pair, down))
        with torch.inference_mode():
            for value in (x[1:], x[::2], x.float(), x.repeat(3, 1, 1), x[:, :, :-1]):
                self.assertIsNone(metal_mlp.run(value, value, pair, down))
            self.assertIsNone(metal_mlp.run(x, x[:1], pair, down))
            for attr, value in (("use_metal_decode", False), ("bias", x[0, 0]),
                                ("metadata", pair.metadata.float()), ("packed", pair.packed[:-1])):
                with patch.object(pair, attr, value):
                    self.assertIsNone(metal_mlp.run(x, x, pair, down))
            with patch.object(int4_mlp, "kernels", return_value=None):
                self.assertIsNone(metal_mlp.run(x, x, pair, down))
            prompt = x.repeat(8, 1, 1)
            with patch.object(down, "use_metal_prefill", False):
                self.assertIsNone(metal_mlp.run(prompt, prompt, pair, down))
            with patch.object(int4_mlp.int4_prefill, "kernels", return_value=None):
                self.assertIsNone(metal_mlp.run(prompt, prompt, pair, down))

    @torch.inference_mode()
    def test_packed_decoder_with_cached_decode_and_longer_fallback(self):
        torch.manual_seed(54)
        model = TransformerDecoder(LlamaSpec(97, 128, 192, 2, 4, 2, 128, 32, 1e-6,
                                             10000, False, 2)).eval().half()
        quantize_projections(model.layers, "int4")
        fuse_projections(model)
        model.to("mps")
        ids = torch.randint(97, (2, 17), device="mps")

        def run():
            first = model(ids[:, :-1], use_cache=True)
            last = model(ids[:, -1:], past_key_values=first.past_key_values, use_cache=True)
            return first.logits, last.logits, model(ids).logits

        expected = run()
        for layer in model.layers:
            layer.mlp.use_metal_mlp = True
        calls = []

        def dispatch(*args):
            result = int4_mlp.run(*args)
            calls.append(result is not None)
            return result

        with patch.object(metal_mlp, "run", side_effect=dispatch):
            torch.testing.assert_close(run(), expected, atol=.008, rtol=.008)
        self.assertEqual(calls, [True] * 4 + [False] * 2)
