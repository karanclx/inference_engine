"""Numerical and dispatch tests for tiled, suffix-aligned causal prefill."""

import platform
import unittest
from importlib.util import find_spec
from unittest.mock import patch

if find_spec("torch") is None:
    raise unittest.SkipTest("install PyTorch for attention tests")

import torch
from torch.nn import functional as F

from inference_engine import flash_prefill
from inference_engine.architectures import Qwen3Spec
from inference_engine.llama import TransformerDecoder
from inference_engine.paged_cache import PagePool, PagedKVCache


class DispatchTests(unittest.TestCase):
    def test_cpu_fallback(self):
        x = torch.randn(1, 2, 16, 64).half()
        with patch.object(flash_prefill, "kernels", side_effect=AssertionError):
            self.assertIsNone(flash_prefill.prefill(x, x, x))


@unittest.skipUnless(platform.machine() == "arm64" and torch.backends.mps.is_available()
                     and hasattr(torch.mps, "compile_shader"), "requires Apple GPU shaders")
class FlashTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(39)

    @torch.inference_mode()
    def test_causal_gqa_against_cpu(self):
        for dim in (64, 128):
            for length, total in ((16, 16), (33, 67), (129, 129), (23, 257)):
                # Cache capacity exceeds live length, and V is token-major.
                q = torch.randn(2, 6, length, dim).half()
                k = torch.randn(2, 2, total + 7, dim).half()
                v = torch.randn(2, total, 2, dim).half()
                mask = torch.arange(total) < torch.tensor([0, total - 5])[:, None, None, None]
                actual = flash_prefill.prefill(q.to("mps"), k.to("mps")[:, :, :total],
                                               v.to("mps").transpose(1, 2), mask.to("mps"))
                causal = torch.arange(total) <= torch.arange(total - length, total)[:, None]
                ref = F.scaled_dot_product_attention(
                    q.float(), k[:, :, :total].float().repeat_interleave(3, 1),
                    v.transpose(1, 2).float().repeat_interleave(3, 1), attn_mask=causal & ~mask)
                expected = ref.transpose(1, 2).reshape(2, length, -1)
                torch.testing.assert_close(actual.cpu().float(), expected, atol=0.002, rtol=0.002)

    @torch.inference_mode()
    def test_late_maximum_and_future_isolation(self):
        q = torch.ones(1, 1, 65, 64, device="mps", dtype=torch.half)
        k, v = -q, q.clone()
        k[:, :, -1] = 100
        v[:, :, -1] = -2
        actual = flash_prefill.prefill(q, k, v)
        torch.testing.assert_close(actual, v.squeeze(1), atol=0, rtol=0)

    @torch.inference_mode()
    def test_ragged_prefill_and_cached_decode(self):
        cfg = Qwen3Spec(128, 128, 256, 2, 2, 1, 128, 64, 1e-6, 10000, False, 2)
        model = TransformerDecoder(cfg).half().to("mps")
        ids = torch.randint(128, (2, 42), device="mps")
        pool = PagePool(model, 128, 16, attention="metal-decode")

        def run(enabled):
            for layer in model.layers:
                layer.self_attn.use_flash_prefill = enabled
            cache = PagedKVCache(pool, [41, 7])
            try:
                return torch.cat([
                    model(chunk, past_key_values=cache, use_cache=True, logits_to_keep=1).logits
                    for chunk in (ids[:, :41], ids[:, 41:])
                ], dim=1)
            finally:
                cache.close()

        with patch.object(flash_prefill, "prefill", wraps=flash_prefill.prefill) as call:
            torch.testing.assert_close(run(True), run(False), atol=0.005, rtol=0.005)
            self.assertEqual(call.call_count, len(model.layers))
        self.assertEqual(pool.available, pool.count)

    @torch.inference_mode()
    def test_chunked_suffix_and_explicit_torch_backend(self):
        cfg = Qwen3Spec(128, 128, 256, 2, 2, 1, 128, 64, 1e-6, 10000, False, 2)
        model = TransformerDecoder(cfg).half().to("mps")
        ids = torch.randint(128, (1, 75), device="mps")

        def run(backend):
            pool = PagePool(model, 96, 16, attention=backend)
            cache = PagedKVCache(pool, [75], chunked=True)
            try:
                return torch.cat([
                    model(chunk, past_key_values=cache, use_cache=True).logits
                    for chunk in (ids[:, :37], ids[:, 37:])
                ], dim=1)
            finally:
                cache.close()

        with patch.object(flash_prefill, "prefill", wraps=flash_prefill.prefill) as call:
            ref = run("torch")
            call.assert_not_called()
            torch.testing.assert_close(run("metal-decode"), ref, atol=0.005, rtol=0.005)
            self.assertEqual(call.call_count, 2 * len(model.layers))

    def test_unsupported_inputs(self):
        x = torch.ones(1, 2, 16, 64, dtype=torch.half, device="mps")
        self.assertIsNone(flash_prefill.prefill(x, x, x))
        with torch.inference_mode():
            for y in (x.float(), x[..., :32], x[:, :, :1]):
                self.assertIsNone(flash_prefill.prefill(y, y, y))
            self.assertIsNone(flash_prefill.prefill(x, x, x, x))
            with patch.object(flash_prefill, "kernels", return_value=None):
                self.assertIsNone(flash_prefill.prefill(x, x, x))
