"""Check FP16 fused projections against the existing packed decoder."""
import unittest
from importlib.util import find_spec
from unittest.mock import patch

if find_spec("torch") is None:
    raise unittest.SkipTest("install PyTorch for Metal MLP tests")

import torch
from torch import nn

from inference_engine import metal_decoder, metal_mlp
from inference_engine.architectures import LlamaSpec
from inference_engine.llama import TransformerDecoder
from inference_engine.llama_layers import RMSNorm
from inference_engine.paged_cache import PagePool
from inference_engine.persistent_kv import cache_identity
from inference_engine.projections import fuse_projections


def decoder():
    torch.manual_seed(53)
    model = TransformerDecoder(LlamaSpec(97, 128, 192, 2, 4, 2, 128, 32, 1e-6,
                                         10000, False, 2)).eval()
    fuse_projections(model)
    return model


class DispatchTests(unittest.TestCase):
    @torch.inference_mode()
    def test_cpu_fallback_and_cache_identity(self):
        model = decoder()
        pool = PagePool(model, 32, 16)
        namespace = cache_identity(pool, 32)
        ids = torch.randint(97, (1, 4))
        expected = model(ids).logits
        for layer in model.layers:
            layer.mlp.use_metal_mlp = True
        self.assertNotEqual(namespace, cache_identity(pool, 32))
        with patch.object(metal_mlp, "kernels", side_effect=AssertionError):
            torch.testing.assert_close(model(ids).logits, expected, atol=0, rtol=0)

    @unittest.skipUnless(find_spec("transformers"), "requires transformers")
    def test_invalid_loader_options_before_checkpoint_access(self):
        from inference_engine.torch_runner import TorchRunner

        for options in (dict(scratch=True, precision="fp16"),
                        dict(device="mps", precision="fp16"), dict(device="mps", scratch=True)):
            with self.assertRaisesRegex(ValueError, "Metal MLP"):
                TorchRunner.load("unused", metal_mlp=True, **options)


@unittest.skipUnless(torch.backends.mps.is_available() and hasattr(torch.mps, "compile_shader"),
                     "requires MPS shader compilation")
class MetalTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(53)
        self.pair = nn.Linear(128, 384, bias=False).half().to("mps")
        self.down = nn.Linear(192, 128, bias=False).half().to("mps")

    @torch.inference_mode()
    def test_all_row_specializations(self):
        norm = RMSNorm(128, 1e-6).half().to("mps")
        norm.weight.uniform_(0.5, 1.5)
        for rows in (*range(1, 9), 32):
            with self.subTest(rows=rows):
                x = torch.randn(1, rows, 128, device="mps", dtype=torch.half)
                delta = torch.randn_like(x)
                skip, hidden = metal_mlp.residual_norm(x, delta, norm)
                torch.testing.assert_close(skip, x + delta, atol=0, rtol=0)
                torch.testing.assert_close(hidden, norm(skip), atol=.004, rtol=.004)
                expected = skip + self.down(metal_decoder.packed_swiglu(self.pair(hidden)))
                actual = metal_mlp.run(hidden, skip, self.pair, self.down)
                torch.testing.assert_close(actual, expected, atol=.004, rtol=.004)

    def test_guards(self):
        x = torch.randn(10, 128, device="mps", dtype=torch.half)
        self.assertIsNone(metal_mlp.run(x[:1], x[:1], self.pair, self.down))
        with torch.inference_mode():
            for value in (x, x[1:2], x[:4:2], x[:1].float(), x[:1, :96]):
                self.assertIsNone(metal_mlp.run(value, value, self.pair, self.down))
            with patch.object(metal_mlp, "kernels", return_value=None):
                self.assertIsNone(metal_mlp.run(x[:1], x[:1], self.pair, self.down))
            self.pair.bias = nn.Parameter(torch.zeros(384, device="mps", dtype=torch.half))
            self.assertIsNone(metal_mlp.run(x[:1], x[:1], self.pair, self.down))

    @torch.inference_mode()
    def test_cached_logits_and_adapter_bypass(self):
        model = decoder().half().to("mps")
        ids = torch.randint(97, (2, 17), device="mps")

        def run():
            prompt = model(ids[:, :-1], use_cache=True)
            step = model(ids[:, -1:], past_key_values=prompt.past_key_values, use_cache=True)
            return prompt.logits, step.logits

        expected = run()
        for layer in model.layers:
            layer.mlp.use_metal_mlp = True
        with patch.object(metal_mlp, "run", wraps=metal_mlp.run) as dispatch:
            torch.testing.assert_close(run(), expected, atol=.008, rtol=.008)
            self.assertEqual(dispatch.call_count, 4)

        class Adapter:
            names = ("test", "test")

            def __call__(self, module, value):
                return module(value)

        with patch.object(metal_mlp, "kernels", side_effect=AssertionError):
            model(ids, lora=Adapter())
