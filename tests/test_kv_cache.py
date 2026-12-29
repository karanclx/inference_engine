"""Static storage, sequence isolation and incremental decoder parity."""

import random
import unittest
from importlib.util import find_spec
from unittest.mock import patch

if find_spec("torch") is None or find_spec("transformers") is None:
    raise unittest.SkipTest("install the pytorch extra for KV tests")

import torch

from inference_engine.kv_cache import StaticKVCache
from inference_engine.paged_cache import PagePool, PagedKVCache
from inference_engine.llama import LlamaDecoder, LlamaSpec
from inference_engine.torch_runner import TorchRunner


def decoder():
    spec = LlamaSpec(
        vocab_size=37, hidden_size=32, intermediate_size=64, num_hidden_layers=3,
        num_attention_heads=4, num_key_value_heads=2, max_position_embeddings=256,
        head_dim=8, rms_norm_eps=1e-6, rope_theta=10000, tie_word_embeddings=True,
        eos_token_id=1,
    )
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(9)
        return LlamaDecoder(spec).requires_grad_(False).eval()


class CacheTests(unittest.TestCase):
    def setUp(self):
        self.model = decoder()

    def advance(self, cache, ids):
        result = self.model(ids, use_cache=True, past_key_values=cache)
        self.assertIs(result.past_key_values, cache)
        return result.logits

    def test_storage_and_accounting(self):
        cache = StaticKVCache(self.model, 8, batch_size=2)
        layers = cache.prepare(self.model, 2, 1)
        addresses = [(layer.key.data_ptr(), layer.value.data_ptr()) for layer in layers]
        self.assertEqual(cache.used_bytes, 0)
        self.assertEqual(cache.reserved_bytes, 3 * 2 * 2 * 2 * 8 * 8 * 4)
        self.advance(cache, torch.tensor([[4, 5], [6, 7]]))
        saved = layers[0].key[:, :, :2].clone()
        self.advance(cache, torch.tensor([[8], [9]]))
        self.assertEqual(cache.length, 3)
        self.assertEqual(cache.used_bytes, 3 * cache.bytes_per_token)
        torch.testing.assert_close(layers[0].key[:, :, :2], saved)
        self.assertEqual(addresses, [(x.key.data_ptr(), x.value.data_ptr()) for x in layers])

    def test_cached_chunks_match_concat_and_full_prefix(self):
        ids = torch.arange(2 * 143).view(2, -1) % 37
        cache = StaticKVCache(self.model, 143, batch_size=2)
        full = self.model(ids).logits
        past = None
        for start, end in [(0, 10), (10, 142), (142, 143)]:
            chunk = ids[:, start:end]
            actual = self.advance(cache, chunk)
            baseline = self.model(chunk, use_cache=True, past_key_values=past)
            past = baseline.past_key_values
            torch.testing.assert_close(actual, baseline.logits)
            torch.testing.assert_close(actual, full[:, start:end], rtol=1e-4, atol=1e-5)

    def test_capacity_and_ownership(self):
        for size in (0, -1, 257, True, 2.5):
            with self.assertRaises(ValueError):
                StaticKVCache(self.model, size)
        cache = StaticKVCache(self.model, 2)
        ids = torch.tensor([[2, 3]])
        with self.assertRaises(ValueError):
            decoder()(ids, use_cache=True, past_key_values=cache)
        with self.assertRaises(ValueError):
            self.model(ids, use_cache=False, past_key_values=cache)
        with self.assertRaises(ValueError):
            self.advance(cache, ids.repeat(2, 1))
        self.advance(cache, ids)
        with self.assertRaises(ValueError):
            self.advance(cache, ids[:, :1])
        self.assertEqual(cache.length, 2)

    def test_failed_step_is_not_committed(self):
        cache = StaticKVCache(self.model, 8)
        self.advance(cache, torch.tensor([[3, 4]]))
        with patch.object(self.model.layers[1], "forward", side_effect=RuntimeError("abort")):
            with self.assertRaisesRegex(RuntimeError, "abort"):
                self.advance(cache, torch.tensor([[5, 6]]))
        self.assertEqual(cache.length, 2)
        actual = self.advance(cache, torch.tensor([[7]]))
        expected = self.model(torch.tensor([[3, 4, 7]])).logits[:, -1:]
        torch.testing.assert_close(actual, expected)

    def test_reset_close_and_isolation(self):
        first, second = (StaticKVCache(self.model, 6) for _ in range(2))
        self.advance(first, torch.tensor([[3, 4, 5]]))
        self.advance(second, torch.tensor([[6]]))
        first.reset()
        self.assertEqual(first.used_bytes, 0)
        self.assertGreater(first.reserved_bytes, 0)
        ids = torch.tensor([[9]])
        torch.testing.assert_close(self.advance(first, ids), self.model(ids).logits)
        first.close()
        first.close()
        self.assertEqual(first.reserved_bytes, 0)
        with self.assertRaises(ValueError):
            self.advance(first, ids)
        torch.testing.assert_close(
            self.advance(second, ids), self.model(torch.tensor([[6, 9]])).logits[:, -1:]
        )

    def test_runner_releases_on_early_close_and_exhaustion(self):
        from tokenizers import Tokenizer, models
        from transformers import PreTrainedTokenizerFast

        vocab = {"<unk>": 0, "a": 1, "hello": 2}
        tokenizer = PreTrainedTokenizerFast(
            tokenizer_object=Tokenizer(models.WordLevel(vocab, unk_token="<unk>")),
            unk_token="<unk>",
        )
        with self.assertRaises(ValueError):
            TorchRunner("local", self.model, tokenizer, kv_cache_dtype="int8")
        for mode in ("auto", "int8"):
            runner = TorchRunner("local", self.model, tokenizer, preallocate=True, kv_cache_dtype=mode)
            for consume_all in (False, True):
                cache = StaticKVCache(self.model, 4, kv_cache_dtype=mode)
                with patch("inference_engine.torch_runner.StaticKVCache", return_value=cache) as alloc:
                    with patch("inference_engine.torch_runner.select_token", return_value=2):
                        steps = runner.tokens("hello", 4)
                        if consume_all:
                            self.assertEqual(len(list(steps)), 4)
                        else:
                            next(steps)
                            self.assertEqual(cache.length, 1)
                            steps.close()
                    alloc.assert_called_once_with(self.model, 4, kv_cache_dtype=mode)
                self.assertEqual(cache.reserved_bytes, 0)

    @torch.inference_mode()
    def test_repack_right_aligns_reordered_rows_for_decode(self):
        source = StaticKVCache(self.model, 12, batch_size=2)
        self.model(
            torch.tensor([[9, 8, 7], [0, 0, 4]]), use_cache=True,
            past_key_values=source, left_padding=torch.tensor([0, 2]),
        )
        incoming = StaticKVCache(self.model, 8)
        self.advance(incoming, torch.tensor([[5, 6]]))
        combined = StaticKVCache.repack(
            self.model, [(source, 1, 1), (incoming, 0, 2), (source, 0, 3)], remaining=2
        )
        self.assertEqual((combined.length, combined.capacity), (3, 5))
        source.close()
        incoming.close()
        actual = self.model(
            torch.tensor([[3], [2], [1]]), use_cache=True, past_key_values=combined,
            left_padding=torch.tensor([2, 1, 0]),
        ).logits
        for row, ids in enumerate(([4, 3], [5, 6, 2], [9, 8, 7, 1])):
            expected = self.model(torch.tensor([ids])).logits[0, -1]
            torch.testing.assert_close(actual[row, -1], expected, atol=1e-5, rtol=1e-4)

    def test_repack_rejects_uncommitted_or_closed_rows(self):
        cache = StaticKVCache(self.model, 8)
        self.advance(cache, torch.tensor([[1, 2]]))
        for row, length in [(0, 3), (0, 0), (1, 2)]:
            with self.assertRaises(ValueError):
                StaticKVCache.repack(self.model, [(cache, row, length)], remaining=1)
        cache.close()
        with self.assertRaises(ValueError):
            StaticKVCache.repack(self.model, [(cache, 0, 2)], remaining=1)


class PagedCacheTests(unittest.TestCase):
    def setUp(self):
        self.model = decoder()

    def advance(self, cache, ids):
        return self.model(ids, use_cache=True, past_key_values=cache).logits[:, -1]

    def test_noncontiguous_pages_and_masked_tiles(self):
        pool = PagePool(self.model, 160, 8)
        for storage in pool.layers:
            storage.fill_(torch.nan)
        cache = PagedKVCache(pool, [128, 1])
        ids = torch.arange(256).reshape(2, 128) % 37
        for step in range(4):
            logits = self.advance(cache, ids if not step else ids[:, -1:])
            for row, start in enumerate([0, 127]):
                expected = self.model(ids[row:row+1, start:]).logits[0, -1]
                torch.testing.assert_close(logits[row], expected, rtol=1e-4, atol=1e-5)
            ids = torch.cat((ids, torch.tensor([[2], [5]])), 1)
        self.assertEqual(cache.tables[0][-2:], [15, 17])
        self.assertEqual(cache.tables[1], [16])
        self.assertEqual(pool.peak_pages, 18)
        self.assertEqual(pool.reserved_bytes, 160 * 3 * 2 * 2 * 8 * 4)

    def test_transfer_reuse_and_exhaustion(self):
        pool = PagePool(self.model, 6, 2)
        cache = PagedKVCache(pool, [2, 2])
        self.advance(cache, torch.tensor([[1, 2], [3, 4]]))
        with self.assertRaisesRegex(ValueError, "exhausted"):
            self.advance(cache, torch.tensor([[5], [6]]))
        self.assertEqual(pool.free, [2])
        self.assertEqual(cache.lengths, [2, 2])
        with self.assertRaises(ValueError):
            PagedKVCache.move([(cache, 0), (cache, 0)])
        table = cache.tables[1]
        moved = PagedKVCache.move([(cache, 1)])
        cache.close()
        cache.close()
        self.assertIs(moved.tables[0], table)
        result = self.advance(moved, torch.tensor([[5]]))
        self.assertEqual(moved.tables, [[1, 0]])
        torch.testing.assert_close(result, self.model(torch.tensor([[3, 4, 5]])).logits[:, -1])
        moved.close()
        self.assertEqual(sorted(pool.free), [0, 1, 2])

    def test_failed_forward_retry(self):
        pool = PagePool(self.model, 4, 2)
        cache = PagedKVCache(pool, [2])
        self.advance(cache, torch.tensor([[1, 2]]))
        with patch.object(self.model.norm, "forward", side_effect=RuntimeError("fail")):
            with self.assertRaises(RuntimeError):
                self.advance(cache, torch.tensor([[3]]))
        self.assertEqual(cache.lengths, [2])
        logits = self.advance(cache, torch.tensor([[4]]))
        torch.testing.assert_close(logits, self.model(torch.tensor([[1, 2, 4]])).logits[:, -1])
        with self.assertRaises(ValueError):
            self.advance(cache, torch.tensor([[1, 2]]))
        for size in (0, -1, True, 3):
            with self.assertRaises(ValueError):
                PagePool(self.model, 4, size)


class PrefixTests(unittest.TestCase):
    def setUp(self):
        self.model = decoder()
        self.pool = PagePool(self.model, 512, 4, prefix_cache=True)

    def prefill(self, rows):
        cache = PagedKVCache(self.pool, list(map(len, rows)))
        self.addCleanup(cache.close)
        suffixes = cache.match(rows)
        width = max(map(len, suffixes))
        ids = torch.tensor([[0] * (width - len(s)) + s for s in suffixes])
        result = self.model(ids, use_cache=True, past_key_values=cache)
        for i, (row, suffix) in enumerate(zip(rows, suffixes, strict=True)):
            expected = self.model(torch.tensor([row])).logits
            torch.testing.assert_close(result.logits[i, -len(suffix):], expected[0, -len(suffix):],
                                       atol=1e-5, rtol=1e-4)
        return cache

    def test_mixed_lengths_and_context_sensitive_match(self):
        base = [1, 2, 3, 4] + [5, 6, 7, 8] * 33
        self.prefill([base]).close()
        rows = [base + [3], [9] + base[1:] + [3], base[:4] + [2, 3], [1]]
        batch = self.prefill(rows)
        self.assertEqual(batch.starts, [136, 0, 4, 0])
        self.assertEqual(self.pool.prefix.reused_tokens, 140)
        output = self.model(torch.tensor([[7]] * 4), use_cache=True, past_key_values=batch)
        for i, row in enumerate(rows):
            expected = self.model(torch.tensor([row + [7]])).logits
            torch.testing.assert_close(output.logits[i, -1], expected[0, -1],
                                       atol=1e-5, rtol=1e-4)

    def test_aligned_hit_and_private_writable_tails(self):
        base = list(range(8))
        first = self.prefill([base, base])
        self.assertEqual(first.tables[0], first.tables[1])
        self.assertEqual(self.pool.prefix.hits, 0)
        other = self.prefill([base, base + [9], base + [10]])
        self.assertEqual(other.starts, [4, 8, 8])
        self.assertEqual(other.tables[0], first.tables[0])
        self.assertNotEqual(other.tables[1][-1], other.tables[2][-1])
        first.close()
        self.assertEqual(self.pool.prefix.refs[other.tables[0][0]], 3)
        other.close()
        self.assertEqual(len(self.pool.prefix.idle), 2)

    def test_pressure_protects_live_paths_and_reuses_ids(self):
        self.pool = PagePool(self.model, 12, 4, prefix_cache=True)
        base = list(range(8))
        self.prefill([base]).close()
        live = self.prefill([base[:4] + [9]])
        self.prefill([[11] * 4]).close()
        self.assertEqual(self.pool.prefix.evictions, 1)
        live.close()
        self.assertEqual(self.prefill([base + [6]]).starts, [4])
        self.assertEqual(self.pool.prefix.evictions, 2)

    def test_failed_prefill_never_publishes(self):
        base = list(range(8))
        self.prefill([base[:4]]).close()
        cache = PagedKVCache(self.pool, [8])
        ids = torch.tensor(cache.match([base]))
        with patch.object(self.model.norm, "forward", side_effect=RuntimeError("fail")):
            with self.assertRaises(RuntimeError):
                self.model(ids, use_cache=True, past_key_values=cache)
        cache.close()
        self.assertEqual(len(self.pool.prefix.idle), 1)
        self.assertEqual(self.prefill([base + [1]]).starts, [4])

    def test_branching_eviction_stress(self):
        rng = random.Random(803)
        self.pool = PagePool(self.model, 32, 4, prefix_cache=True)
        index = self.pool.prefix
        live = []
        for _ in range(80):
            if len(live) == 2 or (live and rng.random() < 0.3):
                live.pop(rng.randrange(len(live))).close()
            row = [1, 2, 3, 4] + [rng.randrange(5, 8)] * 4 + [rng.randrange(9, 15)] * 4
            live.append(self.prefill([row[:rng.randrange(5, 13)]]))
            for page, (parent, tokens) in index.keys.items():
                self.assertEqual(index.edges[parent, tokens], page)
                if parent is not None:
                    self.assertIn(parent, index.keys)
                    self.assertGreaterEqual(index.refs[parent], index.refs[page])
        for batch in live:
            batch.close()
        self.assertGreater(index.evictions, 0)
        self.assertEqual(sorted(self.pool.free + list(index.idle)), list(range(self.pool.count)))


class ChunkedCacheTests(unittest.TestCase):
    def test_irregular_chunks_with_reused_prefix_match_full_logits(self):
        model = decoder()
        pool = PagePool(model, 192, 8, prefix_cache=True)
        ids = torch.arange(157).remainder(37)[None, :]
        reference = model(ids).logits
        seed = PagedKVCache(pool, [16])
        seed.match(ids[:, :16].tolist())
        model(ids[:, :16], use_cache=True, past_key_values=seed)
        seed.close()
        cache = PagedKVCache(pool, [156], chunked=True)
        cache.match(ids[:, :156].tolist())
        start = 16
        for end in (17, 26, 155, 156, 157):
            result = model(ids[:, start:end], use_cache=True, past_key_values=cache)
            torch.testing.assert_close(result.logits, reference[:, start:end], atol=1e-5, rtol=1e-4)
            self.assertEqual(cache.length, end)
            if end < 156:
                self.assertEqual(len(pool.prefix.edges), 2)
                with self.assertRaises(ValueError):
                    PagedKVCache.move([(cache, 0)])
            start = end
        cache.close()
        self.assertEqual(len(pool.prefix.idle), 19)


class HostCacheTests(unittest.TestCase):
    def setUp(self):
        self.model = decoder()

    def prefill(self, pool, ids, *, chunks=False):
        cache = PagedKVCache(pool, [len(ids)], chunked=chunks)
        try:
            tail, = cache.match([ids])
            width = 3 if chunks else len(tail)
            for start in range(0, len(tail), width):
                x = torch.tensor([tail[start:start + width]])
                y = self.model(x, use_cache=True, past_key_values=cache).logits
            return cache.starts[0], y[:, -1]
        finally:
            cache.close()

    def test_cpu_capacity_and_int8_roundtrip(self):
        for bad in (-4, True, 2, 1.0):
            with self.assertRaises(ValueError):
                PagePool(self.model, 12, 4, prefix_cache=True, cpu_kv_tokens=bad)
        for dtype in ("auto", "int8"):
            pool = PagePool(self.model, 12, 4, prefix_cache=True, cpu_kv_tokens=24,
                            kv_cache_dtype=dtype)
            host = pool.host
            self.assertEqual(host.reserved_bytes, 2 * pool.reserved_bytes)
            self.assertTrue(all(x.device.type == "cpu" for x in host.storage))
            a = list(range(12))
            self.prefill(pool, a)
            self.prefill(pool, [18] * 12)
            self.assertEqual(pool.prefix.match_tokens(a), 8)
            self.assertEqual(pool.prefix.match_tokens(a, "different#2"), 0)
            self.assertEqual((host.hits, host.restored), (0, 0))
            start, logits = self.prefill(pool, a, chunks=True)
            self.assertEqual(start, 8)  # An aligned prompt still needs its last page.
            ref = PagePool(self.model, 12, 4, prefix_cache=True, kv_cache_dtype=dtype)
            _, expected = self.prefill(ref, a)
            torch.testing.assert_close(logits, expected, atol=1e-5, rtol=1e-4)
            self.assertEqual((host.hits, host.restored), (1, 2))
            self.assertEqual(pool.available, pool.count)
            self.assertEqual(host.available, host.count)

    def test_partial_promotion_and_branching_under_pressure(self):
        pool = PagePool(self.model, 16, 4, prefix_cache=True, cpu_kv_tokens=32)
        a = list(range(12))
        self.prefill(pool, a)
        self.prefill(pool, [9] * 8)
        self.assertEqual(len(list(pool.prefix._matches(a + [1]))), 2)
        start, _ = self.prefill(pool, a + [1])
        self.assertEqual((start, pool.host.restored), (12, 1))
        rng = random.Random(46)
        for i in range(50):
            row = [rng.randrange(3)] * 4 + [rng.randrange(4)] * 4 + [rng.randrange(6)] * 5
            _, logits = self.prefill(pool, row, chunks=bool(i % 2))
            expected = self.model(torch.tensor([row])).logits[:, -1]
            torch.testing.assert_close(logits, expected, atol=1e-5, rtol=1e-4)
            for tier in (pool, pool.host):
                self.assertEqual(sorted(tier.free + list(tier.prefix.idle)), list(range(tier.count)))
        self.assertGreater(pool.host.prefix.evictions, 0)

    def test_failed_transfers_release_reservations(self):
        pool = PagePool(self.model, 12, 4, prefix_cache=True, cpu_kv_tokens=24)
        host = pool.host
        ids = list(range(9))
        with patch.object(host, "_transfer", side_effect=RuntimeError("copy")):
            with self.assertRaises(RuntimeError):
                self.prefill(pool, ids)
            self.assertFalse(host.prefix.edges)
            with self.assertRaises(RuntimeError):
                host.spill([0, 1])
        self.prefill(pool, ids)
        self.prefill(pool, [19] * 12)
        with patch.object(host, "_transfer", side_effect=RuntimeError("copy")):
            with self.assertRaises(RuntimeError):
                self.prefill(pool, ids)
        self.assertEqual(pool.available, pool.count)
        self.assertEqual(host.available, host.count)
        self.assertEqual(self.prefill(pool, ids)[0], 8)

    def test_noncontiguous_int8_data_and_scale_copies(self):
        pool = PagePool(self.model, 16, 4, prefix_cache=True, cpu_kv_tokens=8, kv_cache_dtype="int8")
        host = pool.host
        for layer in host.device:
            layer[3].fill_(7)
            layer[1].fill_(5)
        slots = host.spill([3, 1])
        self.assertIsNone(host.spill([0]))
        self.assertEqual(host.available, 0)
        host.resume([0, 2], slots)
        for layer in host.device:
            self.assertTrue((layer[0] == 7).all())
            self.assertTrue((layer[2] == 5).all())
        self.assertFalse(host.prefix.edges)

    @unittest.skipUnless(torch.backends.mps.is_available(), "requires Metal")
    @torch.inference_mode()
    def test_mps_snapshot_exact_codes_and_scales(self):
        pool = PagePool(self.model.half().to("mps"), 16, 4, cpu_kv_tokens=12,
                        kv_cache_dtype="int8")
        host = pool.host
        saved = []
        for tensor in host.device:
            source = torch.randint(-127, 128, tensor.shape, dtype=torch.int8)
            if tensor.dtype == torch.float32:
                source = source.float().abs() / 47
            tensor.copy_(source)
            saved.append(source[[2, 3, 0]])
        slots = host.spill([2, 3, 0])
        for tensor in host.device:
            tensor.zero_()
        host.resume([1, 0, 3], slots)
        for tensor, original in zip(host.device, saved, strict=True):
            self.assertTrue(torch.equal(tensor.cpu()[[1, 0, 3]], original))
