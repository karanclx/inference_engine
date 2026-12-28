"""Dispatch boundaries and numerical checks for packed Metal prompt GEMMs."""

import platform
import unittest
from importlib.util import find_spec
from unittest.mock import patch

if find_spec("torch") is None:
    raise unittest.SkipTest("install PyTorch for INT4 prefill tests")

import torch
from torch.nn import functional as F

from inference_engine.int4 import Int4Linear
from inference_engine.int4_prefill import kernels, prefill, strategy


class DispatchTests(unittest.TestCase):
    def test_strategy_and_workspace_limit(self):
        self.assertIsNone(strategy(15, 896, 4864))
        self.assertIsNone(strategy(64, 65, 64))
        self.assertIsNone(strategy(256, 64, 40))
        self.assertIsNone(strategy(2**24, 1024, 1024))
        self.assertEqual(strategy(16, 64, 128), "tiled")
        self.assertEqual(strategy(127, 1024, 2048), "tiled")
        self.assertEqual(strategy(128, 1024, 2048), "unpack")
        self.assertEqual(strategy(512, 4096, 4096), "tiled")

    def test_cpu_never_compiles_shaders(self):
        layer = Int4Linear(torch.eye(64))
        x = torch.ones(128, 64).half()
        with patch("inference_engine.int4_prefill.kernels", side_effect=AssertionError):
            self.assertIsNone(prefill(x, layer.packed, layer.metadata))
            torch.testing.assert_close(layer(x), x)


@unittest.skipUnless(platform.machine() == "arm64" and torch.backends.mps.is_available()
                     and hasattr(torch.mps, "compile_shader"), "requires Apple GPU shaders")
class MetalPrefillTests(unittest.TestCase):
    @torch.inference_mode()
    def test_group_order_and_all_nibbles(self):
        # Identity inputs expose any swapped nibble, transposed group or bad stride.
        row = torch.arange(-8, 8).float().repeat(2)
        weights = torch.cat([row, row * 2 + 1, row / 4 - 3, row + 4]).repeat(64, 1)
        weights[::2] *= -1
        weights[1].zero_()
        layer = Int4Linear(weights)
        expected = layer.dequantize().T
        layer.to("mps")
        self.assertIsNotNone(kernels())
        for rows in (32, 128):
            ids = torch.eye(128, dtype=torch.float16, device="mps")[:rows]
            out = prefill(ids, layer.packed, layer.metadata)
            torch.testing.assert_close(out.cpu(), expected[:rows], rtol=0, atol=0)

    @torch.inference_mode()
    def test_projection_tails_views_and_bias(self):
        g = torch.Generator().manual_seed(35)
        for k, n in [(32, 32), (96, 128), (576, 192), (896, 128)]:
            layer = Int4Linear(torch.randn(n, k, generator=g) * .025,
                               torch.randn(n, generator=g) * .05)
            weight, bias = layer.dequantize(), layer.bias
            layer.to("mps")
            if not layer.uses_metal():
                self.skipTest("ATen packed path unavailable")
            for rows in (16, 31, 32, 33, 65, 127, 128, 129):
                with self.subTest(k=k, n=n, rows=rows):
                    x = torch.randn(2, rows + 1, k, generator=g).half().to("mps")
                    x = x[:1, 1:] if rows % 2 == 0 else x[:, 1:].transpose(0, 1)
                    ref = F.linear(x.cpu().float(), weight.float()).half() + bias
                    with patch.object(torch, "_weight_int4pack_mm", side_effect=AssertionError), \
                            patch.object(layer, "dequantize", side_effect=AssertionError):
                        actual = layer(x)
                    self.assertEqual(actual.dtype, torch.float16)
                    torch.testing.assert_close(actual.cpu(), ref, atol=.004, rtol=.003)
            self.assertEqual(set(layer.state_dict()), {"packed", "metadata", "bias"})

    @torch.inference_mode()
    def test_decode_and_unavailable_shader_keep_previous_operator(self):
        layer = Int4Linear(torch.eye(64)).to("mps")
        for shape in ((1, 64), (15, 64), (32, 1, 64), (1, 128, 64)):
            x = torch.randn(*shape, dtype=torch.float16, device="mps")
            layer.use_metal_prefill = False
            ref = layer(x)
            layer.use_metal_prefill = True
            with patch("inference_engine.int4_prefill.kernels", return_value=None) as compile_shader:
                torch.testing.assert_close(layer(x), ref, atol=0, rtol=0)
                if shape[-2] < 16:
                    compile_shader.assert_not_called()
