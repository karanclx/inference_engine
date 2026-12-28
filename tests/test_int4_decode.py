"""Check packed decode against an independent FP32 projection and the old path."""

import platform
import unittest
from importlib.util import find_spec
from unittest.mock import patch

if find_spec("torch") is None:
    raise unittest.SkipTest("install PyTorch for INT4 decode tests")

import torch
from torch.nn import functional as F

from inference_engine.int4 import Int4Linear
from inference_engine.int4_decode import decode, kernels


class DispatchTests(unittest.TestCase):
    def test_cpu_never_compiles(self):
        layer = Int4Linear(torch.eye(64))
        x = torch.ones(4, 1, 64).half()
        with patch("inference_engine.int4_decode.kernels", side_effect=AssertionError):
            self.assertIsNone(decode(x, layer.packed, layer.metadata))
            torch.testing.assert_close(layer(x), x)


@unittest.skipUnless(platform.machine() == "arm64" and torch.backends.mps.is_available()
                     and hasattr(torch.mps, "compile_shader"), "requires Apple GPU shaders")
class MetalDecodeTests(unittest.TestCase):
    @torch.inference_mode()
    def test_all_codes_and_partial_simd_group(self):
        # Nine groups require a second pass with just four active lanes.
        codes = torch.arange(-8, 8).float().repeat(18)
        weight = codes * torch.arange(1, 10).repeat_interleave(32)
        weight = weight + torch.arange(12)[:, None]
        layer = Int4Linear(weight).to("mps")
        for start in range(0, 288, 8):
            x = torch.eye(288, dtype=torch.half)[start:start + 8].clone().to("mps")
            y = decode(x, layer.packed, layer.metadata)
            torch.testing.assert_close(y.cpu(), weight[:, start:start + 8].T.half(), rtol=0, atol=0)

    @torch.inference_mode()
    def test_batch_specializations_bias_and_state(self):
        torch.manual_seed(38)
        layer = Int4Linear(torch.randn(1024, 512) * 0.03, torch.randn(1024))
        # Build the FP32 reference directly from the on-disk affine parameters.
        codes = torch.stack((layer.packed & 15, layer.packed >> 4), dim=-1)
        scale, center = layer.metadata.transpose(0, 1).float().unbind(-1)
        values = codes.view(1024, -1, 32).float() - 8
        weight = (values * scale[..., None] + center[..., None]).flatten(1)
        layer.to("mps")
        self.assertIsNotNone(kernels())
        with patch.object(torch, "_weight_int4pack_mm", side_effect=AssertionError, create=True), \
                patch.object(layer, "dequantize", side_effect=AssertionError):
            for batch in range(2, 9):
                x = torch.randn(batch, 1, 512).half()
                expected = F.linear(x.float(), weight).half() + layer.bias.cpu()
                actual = layer(x.to("mps")).cpu()
                torch.testing.assert_close(actual, expected, atol=0.002, rtol=0.001)
        self.assertEqual(set(layer.state_dict()), {"packed", "metadata", "bias"})

    @torch.inference_mode()
    def test_dispatch_and_unavailable_shader(self):
        layer = Int4Linear(torch.randn(1024, 512) * 0.03).to("mps")
        with patch("inference_engine.int4.decode", side_effect=AssertionError):
            for shape in ((1, 1, 512), (9, 1, 512), (2, 2, 512), (4, 512)):
                layer(torch.ones(shape, dtype=torch.half, device="mps"))
            Int4Linear(torch.eye(64)).to("mps")(torch.ones(2, 1, 64, dtype=torch.half, device="mps"))
        x = torch.randn(4, 1, 512, device="mps", dtype=torch.half)
        layer.use_metal_decode = False
        ref = layer(x)
        layer.use_metal_decode = True
        with patch("inference_engine.int4_decode.kernels", return_value=None):
            torch.testing.assert_close(layer(x), ref, rtol=0, atol=0)

    def test_unsupported_buffers(self):
        layer = Int4Linear(torch.eye(64)).to("mps")
        x = torch.ones(4, 64, dtype=torch.half, device="mps")
        p, m = layer.packed, layer.metadata
        self.assertIsNone(decode(x, p, m))
        with torch.inference_mode():
            for bad in (x[1:], x[:1], x.float(), x[:, ::2], x.expand(3, -1, -1)):
                self.assertIsNone(decode(bad, p, m))
            self.assertIsNone(decode(x, p[:, :-1], m))
            self.assertIsNone(decode(x, p, m.float()))
