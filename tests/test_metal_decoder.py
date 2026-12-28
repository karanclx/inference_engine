import unittest
from importlib.util import find_spec

if find_spec("torch") is None:
    raise unittest.SkipTest("install PyTorch for decoder tests")

import torch

from inference_engine import metal_decoder as ops
from inference_engine.architectures import Qwen3Spec
from inference_engine.llama import TransformerDecoder
from inference_engine.paged_cache import PagePool, PagedKVCache
from inference_engine.llama_layers import RMSNorm, rotate, rotary_tables


class DecoderTests(unittest.TestCase):
    def test_cpu_fallback_and_gradients(self):
        x = torch.randn(3, 64, requires_grad=True)
        norm = RMSNorm(64, 1e-5)
        self.assertIsNone(ops.rms(x, norm.weight, norm.eps))
        norm(x).sum().backward()
        self.assertIsNotNone(x.grad)


@unittest.skipUnless(torch.backends.mps.is_available() and hasattr(torch.mps, "compile_shader"),
                     "requires Metal shaders")
class MetalDecoderTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(37)

    @torch.inference_mode()
    def test_rms_and_gate(self):
        for width in (64, 896, 1024, 3072):
            x, up = torch.randn(2, 3, width, device="mps", dtype=torch.half).unbind()
            up = up.clone()
            x[0] = 0
            x[1] *= 512
            norm = RMSNorm(width, 1e-5).half().to("mps")
            norm.weight.uniform_(0.5, 1.5)
            norm.fused_ops = False
            torch.testing.assert_close(ops.rms(x, norm.weight, norm.eps), norm(x),
                                       rtol=0.002, atol=0.001)
            torch.testing.assert_close(ops.swiglu(x, up), torch.nn.functional.silu(x) * up,
                                       rtol=0.002, atol=0.001)

    @torch.inference_mode()
    def test_grouped_rotation(self):
        for dim in (64, 128):
            for length in (1, 5):
                for shared in (True, False):
                    positions = torch.arange(length, device="mps")
                    if not shared:
                        positions = torch.stack((positions, positions + 29))[:, None]
                    tables = tuple(t.half() for t in rotary_tables(
                        positions, torch.rand(dim // 2, device="mps")))
                    q, k = [torch.randn(2, length, h, dim, device="mps",
                                        dtype=torch.half).transpose(1, 2) for h in (6, 2)]
                    for normalize in (True, False):
                        norms = [RMSNorm(dim, 1e-6).half().to("mps") for _ in range(2)]
                        for norm in norms:
                            norm.weight.uniform_(0.5, 1.5)
                            norm.fused_ops = False
                        actual = ops.qk_rope(q, k, tables, *(norms if normalize else (None, None)))
                        for result, x, norm in zip(actual, (q, k), norms):
                            ref = rotate(norm(x) if normalize else x, tables)
                            torch.testing.assert_close(result, ref, atol=0.004, rtol=0.002)

    @torch.inference_mode()
    def test_ragged_paged_decoder(self):
        cfg = Qwen3Spec(128, 128, 256, 2, 2, 1, 128, 128, 1e-6, 10000, False, 2)
        model = TransformerDecoder(cfg).half().to("mps")
        pool = PagePool(model, 64, 16, attention="metal-decode")
        ids = torch.randint(128, (2, 18), device="mps")

        def run(enabled):
            for module in model.modules():
                if hasattr(module, "fused_ops"):
                    module.fused_ops = enabled
            cache = PagedKVCache(pool, [16, 9])
            try:
                return torch.cat([
                    model(chunk, past_key_values=cache, use_cache=True, logits_to_keep=1).logits
                    for chunk in (ids[:, :16], ids[:, 16:17], ids[:, 17:])
                ], dim=1)
            finally:
                cache.close()

        torch.testing.assert_close(run(True), run(False), atol=0.005, rtol=0.005)

    def test_ineligible_inputs(self):
        x = torch.ones(3, 64, device="mps", dtype=torch.half)
        self.assertIsNone(ops.swiglu(x, x))
        with torch.inference_mode():
            for y in (x.float(), x.t(), x[1:], x[:0]):
                self.assertIsNone(ops.swiglu(y, y))
