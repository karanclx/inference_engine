"""Exercise real GPU shaders when supported and guard explicit opt-in everywhere."""

import platform
import unittest
from importlib.util import find_spec

if find_spec("torch") is None:
    raise unittest.SkipTest("install PyTorch for attention tests")

import torch

from inference_engine.llama import LlamaDecoder, LlamaSpec
from inference_engine.metal_attention import MetalPlan
from inference_engine.paged_cache import PagePool, PagedKVCache


def decoder(dim=64):
    spec = LlamaSpec(
        vocab_size=41, hidden_size=4 * dim, intermediate_size=96, num_hidden_layers=2,
        num_attention_heads=4, num_key_value_heads=2, max_position_embeddings=512,
        head_dim=dim, rms_norm_eps=1e-6, rope_theta=10000, tie_word_embeddings=True,
        eos_token_id=1,
    )
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(32)
        return LlamaDecoder(spec).requires_grad_(False).eval()


class BackendTests(unittest.TestCase):
    def test_reject_unsupported_backend(self):
        model = decoder()
        for name in ("metal", "metal-decode", "unknown"):
            with self.assertRaises(ValueError):
                PagePool(model, 32, 4, attention=name)
        self.assertEqual(PagePool(model, 32, 4).attention, "torch")


@unittest.skipUnless(platform.machine() == "arm64" and torch.backends.mps.is_available()
                     and hasattr(torch.mps, "compile_shader"), "requires Apple GPU shader support")
class MetalTests(unittest.TestCase):
    def setUp(self):
        self.model = decoder().to("mps")

    def test_fragmented_pages_and_empty_partitions(self):
        pool = PagePool(self.model, 180, 5, attention="metal")
        storage = pool.layers[0]
        generator = torch.Generator().manual_seed(12)
        for width in (1, 17):
            tables = [list(range(29, 0, -1)), [0]]
            lengths = [143, 1]
            sizes = [width, 1]
            kv = torch.randn(storage.shape, generator=generator)
            kv[0, 1:] = torch.nan
            kv[1, 3:] = torch.nan
            storage.copy_(kv)
            q = torch.randn(2, 4, width, 64, generator=generator) * 12
            plan = MetalPlan(pool, tables, lengths, sizes, width, width == 1)
            result = plan(q.to("mps"), storage).cpu().view(2, width, 4, 64)
            for i, length in enumerate(lengths):
                pairs = kv[tables[i]].flatten(0, 1)[:length]
                k, v = pairs.repeat_interleave(2, dim=2).unbind(1)
                for j in range(width - sizes[i], width):
                    end = length - width + j + 1
                    scores = (q[i, :, j] * k[:end]).sum(-1) / 8
                    expected = (scores.softmax(0).unsqueeze(-1) * v[:end]).sum(0)
                    torch.testing.assert_close(result[i, j], expected, atol=2e-5, rtol=1e-4)
            self.assertEqual(result[1, :-1].count_nonzero().item(), 0)

    @torch.inference_mode()
    def test_wide_heads_with_partial_pages(self):
        for dtype in (torch.float32, torch.float16):
            model = decoder(128)
            for child in model.children():
                child.to(dtype=dtype)
            model.to("mps")
            ids = torch.arange(38, device="mps")[None, :]
            reference = model(ids).logits
            for mode in ("metal", "metal-decode"):
                pool = PagePool(model, 48, 8, attention=mode)
                cache = PagedKVCache(pool, [37])
                for part in (ids[:, :-1], ids[:, -1:]):
                    out = model(part, past_key_values=cache, use_cache=True)
                    target = reference[:, :37] if part.size(1) > 1 else reference[:, -1:]
                    tol = .08 if dtype == torch.float16 else .0003
                    torch.testing.assert_close(out.logits, target, rtol=.001, atol=tol)
                cache.close()

    def test_mixed_prefix_hits_and_decode(self):
        ids = torch.arange(38).remainder(41).tolist()
        rows = [ids, [3, 4, 5], ids[:24] + [8, 7]]
        for backend in ("metal", "metal-decode"):
            pool = PagePool(self.model, 128, 8, prefix_cache=True, attention=backend)
            seed = PagedKVCache(pool, [32])
            seed.match([ids[:32]])
            self.model(torch.tensor([ids[:32]], device="mps"), past_key_values=seed, use_cache=True)
            seed.close()
            cache = PagedKVCache(pool, list(map(len, rows)))
            suffixes = cache.match(rows)
            self.assertEqual(cache.starts, [32, 0, 24])
            width = max(map(len, suffixes))
            inputs = [[0] * (width - len(s)) + s for s in suffixes]
            for step in range(5):
                logits = self.model(torch.tensor(inputs, device="mps"), past_key_values=cache,
                                    use_cache=True).logits[:, -1]
                for i, row in enumerate(rows):
                    full = torch.tensor([row + [7] * step], device="mps")
                    expected = self.model(full).logits[0, -1]
                    torch.testing.assert_close(logits[i], expected, atol=1e-4, rtol=1e-4)
                inputs = [[7]] * len(rows)
            cache.close()

    def test_chunked_causal_positions(self):
        ids = torch.arange(149, device="mps").remainder(41)[None, :]
        pool = PagePool(self.model, 160, 16, attention="metal")
        cache = PagedKVCache(pool, [149], chunked=True)
        reference = self.model(ids).logits
        start = 0
        for end in (1, 13, 144, 149):
            out = self.model(ids[:, start:end], past_key_values=cache, use_cache=True)
            torch.testing.assert_close(out.logits, reference[:, start:end], atol=2e-4, rtol=1e-4)
            start = end
        cache.close()

    def test_layout_checks_before_dispatch(self):
        with self.assertRaises(ValueError):
            PagePool(decoder(8).to("mps"), 16, 4, attention="metal")
        pool = PagePool(self.model, 16, 4, attention="metal")
        for table in ([-1], [4], []):
            with self.assertRaises(ValueError):
                MetalPlan(pool, [table], [1], [1], 1, True)
        plan = MetalPlan(pool, [[0]], [1], [1], 1, True)
        with self.assertRaises(ValueError):
            plan(torch.zeros(1, 4, 1, 32, device="mps"), pool.layers[0])

    def test_half_pages_and_int8_projections(self):
        from inference_engine.quantization import quantize_projections

        for quantized in (False, True):
            model = decoder()
            if quantized:
                quantize_projections(model.layers)
            for child in model.children():
                child.half()
            model.to("mps")
            ids = torch.arange(133, device="mps").remainder(41)[None, :]
            reference = model(ids).logits
            for mode in ("metal", "metal-decode"):
                pool = PagePool(model, 144, 16, attention=mode)
                self.assertEqual(pool.layers[0].dtype, torch.float16)
                cache = PagedKVCache(pool, [132], chunked=True)
                start = 0
                for end in (7, 132, 133):
                    result = model(ids[:, start:end], use_cache=True, past_key_values=cache)
                    self.assertTrue(result.logits.isfinite().all())
                    torch.testing.assert_close(result.logits, reference[:, start:end],
                                               rtol=0.005, atol=0.08)
                    start = end
                cache.close()
