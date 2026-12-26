"""Check INT4 storage, quantization error and backend parity."""

import unittest
from importlib.util import find_spec
from unittest.mock import patch

if find_spec("torch") is None:
    raise unittest.SkipTest("install the pytorch extra for INT4 tests")

import torch

from inference_engine.int4 import Int4Linear


class Int4Tests(unittest.TestCase):
    def test_layout_and_storage(self):
        row = torch.arange(-8, 8).repeat(2).float()
        w = torch.cat((row, row * 2 + 3))[None, :]
        layer = Int4Linear(w)
        self.assertFalse(list(layer.parameters()))
        self.assertEqual(layer.packed.dtype, torch.uint8)
        self.assertEqual(layer.packed[0, :3].tolist(), [0x10, 0x32, 0x54])
        self.assertEqual(layer.metadata[:, 0].tolist(), [[1, 0], [2, 3]])
        self.assertEqual(sum(t.nbytes for t in layer.buffers()), 40)
        torch.testing.assert_close(layer.dequantize(), w.half())

    def test_odd_width_constants_and_bias(self):
        w = torch.randn(5, 67, generator=torch.Generator().manual_seed(88))
        w[0].zero_()
        w[1, :32] = -3
        bias = torch.arange(5).half()
        layer = Int4Linear(w, bias)
        restored = layer.dequantize()
        self.assertEqual(restored[0].count_nonzero(), 0)
        self.assertTrue((restored[1, :32] == -3).all())
        scales = layer.metadata[..., 0].T.float().repeat_interleave(32, 1)[:, :67]
        self.assertTrue(((w - restored).abs() <= .501 * scales + .002).all())
        x = torch.ones(3, 2, 67).half().transpose(0, 1)
        torch.testing.assert_close(layer(x), torch.nn.functional.linear(x, restored, bias))
        for bad in (x.float(), x[..., :-1]):
            with self.assertRaises(ValueError):
                layer(bad)

    def test_invalid_checkpoint(self):
        for value in [float("nan"), float("inf"), 70000.]:
            with self.assertRaises(ValueError):
                Int4Linear(torch.tensor([[value]]))
            with self.assertRaises(ValueError):
                Int4Linear(torch.eye(1), torch.tensor([value]))
        with self.assertRaises(ValueError):
            Int4Linear(torch.eye(2), torch.zeros(1))

    @unittest.skipUnless(torch.backends.mps.is_available(), "requires Metal")
    def test_metal_and_fallback(self):
        g = torch.Generator().manual_seed(21)
        layer = Int4Linear(torch.randn(64, 96, generator=g) / 10, torch.arange(64) / 64)
        x = torch.randn(4, 16, 96, generator=g).half().transpose(0, 1)
        expected = layer(x)
        layer.to("mps")
        x = x.to("mps")
        if layer.uses_metal():
            for inputs, ref in [(x, expected), (x[2, 0], expected[2, 0])]:
                with patch.object(layer, "dequantize", side_effect=AssertionError):
                    torch.testing.assert_close(layer(inputs).cpu(), ref, atol=.005, rtol=.003)
        with patch("inference_engine.int4._metal_layout", return_value=False):
            torch.testing.assert_close(layer(x).cpu(), expected, atol=.005, rtol=.003)
