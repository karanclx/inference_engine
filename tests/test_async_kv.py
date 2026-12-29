"""Deterministic fences, rollback and policy decisions with tiny paged decoders."""

from concurrent.futures import ThreadPoolExecutor
from importlib.util import find_spec
from threading import Event
import unittest
from unittest.mock import patch

if find_spec("torch") is None or find_spec("transformers") is None:
    raise unittest.SkipTest("install the pytorch extra")

import torch

from inference_engine.kv_policy import OffloadPolicy
from inference_engine.llama import LlamaDecoder, LlamaSpec
from inference_engine.lora import LoRABatch
from inference_engine.paged_cache import PagePool, PagedKVCache


class TransferTests(unittest.TestCase):
    def setUp(self):
        cfg = LlamaSpec(37, 32, 64, 3, 4, 2, 256, 8, 1e-6, 10000, True, 1)
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(47)
            self.model = LlamaDecoder(cfg).eval().requires_grad_(False)
        self.ids = list(range(9))

    def pool(self, capacity=12, **options):
        pool = PagePool(self.model, capacity, 4, prefix_cache=True,
                        cpu_kv_tokens=48, async_kv=True, **options)
        self.addCleanup(pool.host.close)
        return pool

    def prefill(self, pool, ids, adapter=None):
        cache = PagedKVCache(pool, [len(ids)], adapters=[adapter])
        plan = LoRABatch({adapter: {}}, [adapter]) if adapter else None
        try:
            suffix = cache.match([ids])
            x = torch.tensor(suffix, device=self.model.embed_tokens.weight.device)
            out = self.model(x, use_cache=True, past_key_values=cache, lora=plan)
            return cache.starts[0], out.logits[0, -1].cpu()
        finally:
            cache.close()

    def test_adaptive_bypass_and_recovery(self):
        pool = self.pool(offload_policy="adaptive")
        host = pool.host
        _, expected = self.prefill(pool, self.ids)
        host.drain()
        for token, cost, hit in ((22, 1e6, 0), (23, 1e-9, 8)):
            self.prefill(pool, [token] * 12)
            host.drain()
            host.feedback.read_ms = cost
            self.assertEqual(pool.prefix.match_tokens(self.ids, None), hit)
            start, actual = self.prefill(pool, self.ids)
            host.drain()
            self.assertEqual(start, hit)
            torch.testing.assert_close(actual, expected)
        self.assertEqual(host.feedback.bypassed, 1)
        self.assertEqual(host.hits, 1)

    def test_reuse_admits_only_repeated_path_and_isolates_generations(self):
        pool = self.pool(offload_policy="reuse")
        host = pool.host
        self.prefill(pool, self.ids, "a#1")
        self.prefill(pool, self.ids, "a#2")
        self.assertEqual(host.transfers.submitted, 0)
        self.prefill(pool, self.ids[:4] + [20] * 5, "a#1")
        host.drain()
        self.assertEqual(host.prefix.match_tokens(self.ids, "a#1"), 4)
        self.assertEqual(host.prefix.match_tokens(self.ids, "a#2"), 0)
        self.assertEqual(host.policy.skipped_pages, 5)
        for i in range(500):
            host.policy.admit([i] * 8, None, 2)
        self.assertLessEqual(len(host.policy.recent), host.count * 4)

    def test_snapshot_threshold_uses_valid_tokens(self):
        p = OffloadPolicy("always", 4, 16, 80)
        self.assertFalse(p.snapshot(79))
        self.assertTrue(p.snapshot(80))
        self.assertEqual(p.skipped_snapshots, 1)

    def test_backup_returns_before_copy_and_blocks_source_reuse(self):
        pool = self.pool()
        host = pool.host
        entered, release, recycling = Event(), Event(), Event()
        original = host._transfer
        poll = host.transfers.poll

        def delayed(*args, **kwargs):
            entered.set()
            if not release.wait(5):
                raise TimeoutError
            original(*args, **kwargs)

        def watch(reuse=(), **kwargs):
            if reuse:
                recycling.set()
            poll(reuse, **kwargs)

        with patch.object(host, "_transfer", delayed), ThreadPoolExecutor(1) as executor:
            try:
                _, expected = self.prefill(pool, self.ids)
                self.assertTrue(entered.wait(2))
                self.assertFalse(host.prefix.edges)
                self.assertEqual(host.transfers.pending_pages, 2)
                with patch.object(host.transfers, "poll", watch):
                    task = executor.submit(self.prefill, pool, [22] * 12)
                    self.assertTrue(recycling.wait(2))
                    self.assertFalse(task.done())
                    release.set()
                    task.result(timeout=5)
            finally:
                release.set()
        host.drain()
        start, actual = self.prefill(pool, self.ids)
        self.assertEqual(start, 8)
        torch.testing.assert_close(expected, actual)

    def test_bound_and_failed_backups(self):
        pool = self.pool(32)
        host = pool.host
        release = Event()

        def failed(*args):
            release.wait(5)
            raise RuntimeError("copy failure")

        with patch.object(host, "_transfer", failed):
            try:
                for i in range(5):
                    self.prefill(pool, [i] * 4)
                self.assertEqual(host.transfers.dropped, 1)
            finally:
                release.set()
            host.drain()
        self.assertEqual(host.transfers.failed, 4)
        self.assertFalse(host.prefix.edges)
        self.assertEqual(host.available, host.count)

    def test_layer_overlap_and_failure_cleanup(self):
        pool = self.pool()
        host = pool.host
        self.prefill(pool, self.ids)
        self.prefill(pool, [22] * 12)
        host.drain()
        first = Event()
        original = host._transfer

        def fail_later(*args, **kwargs):
            if kwargs.get("layer") == 1:
                if not first.wait(3):
                    raise TimeoutError("layer zero never ran")
                raise RuntimeError("failed second layer")
            original(*args, **kwargs)

        hook = self.model.layers[0].register_forward_hook(lambda *_: first.set())
        self.addCleanup(hook.remove)
        with patch.object(host, "_transfer", fail_later):
            with self.assertRaisesRegex(RuntimeError, "failed second"):
                self.prefill(pool, self.ids)
        self.assertTrue(first.is_set())
        self.assertEqual(pool.available, pool.count)
        self.assertEqual(host.available, host.count)
        self.assertFalse(list(pool.prefix._matches(self.ids)))
        self.assertEqual(self.prefill(pool, self.ids)[0], 8)

    def test_int8_duplicate_restore(self):
        pool = self.pool(24, kv_cache_dtype="int8")
        _, expected = self.prefill(pool, self.ids)
        self.prefill(pool, [30] * 24)
        pool.host.drain()
        cache = PagedKVCache(pool, [9, 9])
        try:
            suffix = cache.match([self.ids, self.ids])
            self.assertEqual(cache.starts, [8, 8])
            y = self.model(torch.tensor(suffix), use_cache=True, past_key_values=cache)
            torch.testing.assert_close(y.logits[:, -1], expected.expand(2, -1), atol=1e-5, rtol=1e-4)
            self.assertEqual(cache.tables[0][:2], cache.tables[1][:2])
        finally:
            cache.close()
        pool.host.drain()
        self.assertEqual(pool.available, pool.count)
        self.assertEqual(pool.host.available, pool.host.count)

    @unittest.skipUnless(torch.backends.mps.is_available(), "requires Metal")
    @torch.inference_mode()
    def test_mps_quantized_restore_and_chunked_continuation(self):
        self.model.half().to("mps")
        pool = self.pool(16, kv_cache_dtype="int8")
        host = pool.host
        self.prefill(pool, self.ids)
        host.drain()
        self.prefill(pool, [20] * 16)
        host.drain()
        original = [x[:2].cpu().clone() for x in host.storage]
        ids = self.ids + [2, 3, 4]
        cache = PagedKVCache(pool, [len(ids)], chunked=True)
        try:
            tail, = cache.match([ids])
            self.assertEqual(len(tail), 4)
            for chunk in (tail[:2], tail[2:]):
                self.model(torch.tensor([chunk], device="mps"), use_cache=True, past_key_values=cache)
            for tensor, expected in zip(host.device, original, strict=True):
                self.assertTrue(torch.equal(tensor.cpu()[cache.tables[0][:2]], expected))
        finally:
            cache.close()
        host.drain()
        self.assertEqual(host.restored, 2)
        self.assertEqual(host.available, host.count)

    def test_close_before_forward_unpins_host(self):
        pool = self.pool()
        self.prefill(pool, self.ids)
        pool.host.drain()
        self.prefill(pool, [20] * 12)
        pool.host.drain()
        cache = PagedKVCache(pool, [9])
        self.assertEqual(cache.match([self.ids]), [[8]])
        self.assertEqual(pool.host.available, pool.host.count - 2)
        cache.close()
        cache.close()
        self.assertEqual(pool.host.available, pool.host.count)
        self.assertEqual(pool.available, pool.count)
