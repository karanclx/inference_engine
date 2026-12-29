"""Exercise actual file I/O, trie isolation and rollback with a tiny CPU model."""

from importlib.util import find_spec
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

if not find_spec("torch") or not find_spec("transformers"):
    raise unittest.SkipTest("install the pytorch extra")

import torch

from inference_engine.llama import LlamaDecoder, LlamaSpec
from inference_engine.paged_cache import PagePool, PagedKVCache


class DiskTests(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.directory = Path(tmp.name)
        cfg = LlamaSpec(37, 32, 64, 3, 4, 2, 256, 8, 1e-6, 10000, True, 1)
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(49)
            self.model = LlamaDecoder(cfg).eval().requires_grad_(False)

    def pool(self, **options):
        pool = PagePool(self.model, 12, 4, cpu_kv_tokens=8, disk_kv_tokens=16,
                        disk_kv_dir=self.directory, prefix_cache=True, **options)
        self.addCleanup(pool.host.close)
        return pool

    def run_prompt(self, pool, token, generation=None):
        ids = [token] * 9
        cache = PagedKVCache(pool, [9], adapters=[generation])
        try:
            suffix = cache.match([ids])
            logits = self.model(torch.tensor(suffix), past_key_values=cache, use_cache=True).logits
            return cache.starts[0], logits[0, -1]
        finally:
            cache.close()
            pool.host.drain()

    def test_promote_exact_prefix_and_scales(self):
        for dtype, asynchronous in (("auto", False), ("int8", True)):
            pool = self.pool(kv_cache_dtype=dtype, async_kv=asynchronous)
            disk = pool.host.disk
            _, expected = self.run_prompt(pool, 1)
            self.run_prompt(pool, 2)
            self.assertEqual(pool.prefix.match_tokens([1] * 9), 8)
            self.assertEqual(disk.read, 0)
            start, actual = self.run_prompt(pool, 1)
            self.assertEqual(start, 8)
            torch.testing.assert_close(actual, expected)
            self.assertEqual((disk.read, disk.hits, disk.written), (2, 1, 4))
            self.run_prompt(pool, 3)
            self.assertEqual(disk.prefix.match_tokens([2] * 9), 0)
            self.assertEqual(disk.available, disk.count)
            self.assertLessEqual(disk.file.seek(0, 2), disk.count * disk.page_bytes)
            pool.host.close()
            self.assertTrue(disk.file.closed)
            self.assertFalse(list(self.directory.iterdir()))

    def test_adaptive_bypass_prevents_disk_io(self):
        pool = self.pool(offload_policy="adaptive", async_kv=True)
        self.run_prompt(pool, 1)
        self.run_prompt(pool, 2)
        host = pool.host
        host.feedback.read_ms = 1e6
        self.assertEqual(pool.prefix.match_tokens([1] * 9), 0)
        self.assertEqual(self.run_prompt(pool, 1)[0], 0)
        self.assertEqual(host.disk.read, 0)
        self.assertEqual(host.feedback.bypassed, 1)

    def test_partial_cpu_hit_only_reads_missing_disk_suffix(self):
        pool = self.pool()
        host = pool.host
        _, expected = self.run_prompt(pool, 1)
        host.free.append(host.prefix.evict())
        while pool.prefix.idle:
            pool.free.append(pool.prefix.evict())
        start, actual = self.run_prompt(pool, 1)
        self.assertEqual((start, host.disk.read), (8, 1))
        torch.testing.assert_close(actual, expected)

    def test_invalid_disk_budgets(self):
        for options in (dict(disk_kv_tokens=16), dict(cpu_kv_tokens=8, disk_kv_tokens=3),
                        dict(cpu_kv_tokens=8, disk_kv_dir=self.directory)):
            with self.assertRaises(ValueError):
                PagePool(self.model, 12, 4, prefix_cache=True, **options)

    def test_generation_and_worker_isolation(self):
        pool = self.pool()
        disk = pool.host.disk
        for layer in pool.layers:
            layer.zero_()
        pool.host.backup([4] * 8, "adapter#1", [0, 1])
        self.assertEqual(disk.prefix.match_tokens([4] * 9, "adapter#1"), 8)
        self.assertEqual(pool.prefix.match_tokens([4] * 9, "adapter#2"), 0)
        self.assertEqual(self.pool().prefix.match_tokens([4] * 9, "adapter#1"), 0)

    def test_corruption_falls_back_before_publishing_any_page(self):
        for truncate in (True, False):
            pool = self.pool()
            disk = pool.host.disk
            _, expected = self.run_prompt(pool, 1)
            self.run_prompt(pool, 2)
            disk.file.seek(disk.page_bytes)
            if truncate:
                disk.file.truncate()
            else:
                disk.file.write(b"broken")
            start, actual = self.run_prompt(pool, 1)
            self.assertEqual(start, 0)
            torch.testing.assert_close(actual, expected)
            self.assertEqual((disk.errors, disk.hits, disk.read), (1, 0, 1))
            self.assertEqual(disk.available, disk.count)
            self.assertEqual(pool.host.available, pool.host.count)

    def test_private_slots_survive_eviction_and_release_on_cancel(self):
        pool = self.pool()
        host = pool.host
        disk = host.disk
        for layer in pool.layers:
            layer.fill_(1)
        saved = host.spill([0, 1, 2], 9)
        self.assertEqual(disk.available, 1)
        self.assertIsNone(host.spill([0, 1, 2], 9))
        disk._read(saved.slots[-1])
        self.assertEqual(disk.stage[0][0, 1:].count_nonzero(), 0)
        self.run_prompt(pool, 2)
        self.run_prompt(pool, 3)
        self.assertEqual(disk.available, 1)
        self.assertTrue(disk.resume(host, [0, 1, 2], saved))
        self.assertTrue(torch.all(pool.layers[0][0] == 1))
        host.discard(saved)
        self.assertEqual(disk.available, disk.count)

    def test_failed_writes_never_publish(self):
        pool = self.pool(async_kv=True)
        disk = pool.host.disk
        with patch.object(disk, "_write", side_effect=OSError("full")):
            self.run_prompt(pool, 2)
            self.assertIsNone(pool.host.spill([0, 1, 2], 10))
        self.assertEqual(disk.errors, 2)
        self.assertFalse(disk.prefix.edges)
        self.assertEqual(len(disk.free), disk.count)
        self.assertEqual(pool.host.prefix.match_tokens([2] * 9), 8)
