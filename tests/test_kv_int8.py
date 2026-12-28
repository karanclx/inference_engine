"""INT8 KV codes and scales must follow the same logical token for its lifetime."""

import unittest
from importlib.util import find_spec

if find_spec("torch") is None:
    raise unittest.SkipTest("install torch for INT8 cache tests")

import torch

from inference_engine.kv_cache import StaticKVCache
from inference_engine.kv_quantization import dequantize_kv, quantize_kv
from inference_engine.llama import LlamaDecoder, LlamaSpec
from inference_engine.paged_cache import PagePool, PagedKVCache


def decoder(dim=16):
    spec = LlamaSpec(
        vocab_size=43, hidden_size=4 * dim, intermediate_size=96, num_hidden_layers=2,
        num_attention_heads=4, num_key_value_heads=2, max_position_embeddings=512,
        head_dim=dim, rms_norm_eps=1e-6, rope_theta=10000, tie_word_embeddings=False,
        eos_token_id=1,
    )
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(32)
        return LlamaDecoder(spec).requires_grad_(False).eval()


class KVInt8Tests(unittest.TestCase):
    def test_independent_scales_and_rounding_bound(self):
        x = torch.randn(7, 2, 4, 128, generator=torch.Generator().manual_seed(42))
        x[0].zero_()
        x[:, 1] *= 100
        x[1, 0, 2] *= 1e-7
        codes, scales = quantize_kv(x)
        self.assertEqual(codes.dtype, torch.int8)
        self.assertEqual(scales.shape, (7, 2, 4, 1))
        self.assertEqual(scales.dtype, torch.float32)
        self.assertTrue((scales > 0).all())
        self.assertFalse(codes[0].any())
        self.assertTrue(((dequantize_kv(codes, scales) - x).abs() <= .5001 * scales).all())

    def test_accounting_and_errors(self):
        model = decoder(64).half()
        static = StaticKVCache(model, 32, 2, kv_cache_dtype="int8")
        pool = PagePool(model, 64, 8, kv_cache_dtype="int8")
        expected = 64 * 2 * 2 * 2 * (64 + 4)
        self.assertEqual(static.reserved_bytes, expected)
        self.assertEqual(pool.reserved_bytes, expected)
        self.assertEqual(pool.layers[0].dtype, torch.int8)
        self.assertEqual(pool.scales[0].dtype, torch.float32)
        self.assertEqual(PagePool(model, 64, 8).reserved_bytes, 64 * 2 * 2 * 2 * 128)
        with self.assertRaises(ValueError):
            PagePool(model, 64, 8, kv_cache_dtype="bad")
        model.float()
        with self.assertRaises(ValueError):
            static.prepare(model, 2, 1)
        with self.assertRaises(ValueError):
            PagedKVCache(pool, [1]).prepare(model, 1, 1)
        static.close()
        self.assertEqual(static.reserved_bytes, 0)

    @torch.inference_mode()
    def test_static_rollback_and_repack(self):
        model = decoder()
        a = StaticKVCache(model, 16, kv_cache_dtype="int8")
        b = StaticKVCache(model, 16, kv_cache_dtype="int8")
        model(torch.tensor([[1, 2, 3, 4, 5]]), past_key_values=a, use_cache=True)
        a.truncate(3)
        model(torch.tensor([[6]]), past_key_values=b, use_cache=True)
        packed = StaticKVCache.repack(model, [(b, 0, 1), (a, 0, 3)], 2)
        self.assertEqual(packed.used_bytes, 3 * packed.bytes_per_token)
        for dst, src in zip(packed._layers, b._layers):
            for out, old in zip(dst.buffers, src.buffers):
                self.assertTrue(torch.equal(out[0, :, 2], old[0, :, 0]))
                self.assertFalse(out[0, :, :2].any())
        ref = torch.cat([model(torch.tensor([[7]]), past_key_values=c, use_cache=True).logits
                         for c in (b, a)])
        result = model(torch.tensor([[7], [7]]), past_key_values=packed, use_cache=True,
                       left_padding=torch.tensor([2, 0]))
        torch.testing.assert_close(result.logits, ref, rtol=.001, atol=.001)
        a.reset()
        self.assertEqual(a.used_bytes, 0)

    @torch.inference_mode()
    def test_chunked_prefix_reuse_move_and_stale_tail(self):
        model = decoder()
        pool = PagePool(model, 192, 8, prefix_cache=True, kv_cache_dtype="int8")
        for scale in pool.scales:
            scale.fill_(torch.nan)
        ids = torch.arange(143).remainder(43)[None, :]
        seed = PagedKVCache(pool, [136], chunked=True)
        seed.match([ids[0, :136].tolist()])
        for chunk in (ids[:, :19], ids[:, 19:136]):
            model(chunk, past_key_values=seed, use_cache=True)
        seed.close()
        live = PagedKVCache(pool, [142, 2])
        suffixes = live.match([ids[0, :142].tolist(), [3, 4]])
        self.assertEqual(live.starts, [136, 0])
        model(torch.tensor([suffixes[0], [0] * 4 + suffixes[1]]), past_key_values=live, use_cache=True)
        moved = PagedKVCache.move([(live, 1), (live, 0)])
        live.close()
        result = model(torch.tensor([[5], [ids[0, -1].item()]]), past_key_values=moved, use_cache=True)
        for i, row in enumerate((torch.tensor([[3, 4, 5]]), ids)):
            cache = StaticKVCache(model, row.size(1), kv_cache_dtype="int8")
            ref = model(row, past_key_values=cache, use_cache=True)
            torch.testing.assert_close(result.logits[i, -1], ref.logits[0, -1], rtol=.002, atol=.002)
        moved.close()
        self.assertEqual(pool.available, pool.count)

    @unittest.skipUnless(torch.backends.mps.is_available() and hasattr(torch.mps, "compile_shader"),
                         "requires Apple GPU shaders")
    @torch.inference_mode()
    def test_metal_against_quantized_torch(self):
        for dim in (64, 128):
            for dtype in (torch.float16, torch.float32):
                model = decoder(dim)
                for child in model.children():
                    child.to(dtype)
                model.to("mps")
                ids = torch.arange(38, device="mps").view(2, 19)
                reference = None
                for mode in ("torch", "metal", "metal-decode"):
                    pool = PagePool(model, 40, 4, kv_cache_dtype="int8", attention=mode)
                    cache = PagedKVCache(pool, [18, 3])
                    out = [model(part, past_key_values=cache, use_cache=True).logits[:, -1].cpu()
                           for part in (ids[:, :-1], ids[:, -1:])]
                    if reference is None:
                        reference = out
                    else:
                        torch.testing.assert_close(out, reference, atol=.008, rtol=.005)
                    cache.close()
