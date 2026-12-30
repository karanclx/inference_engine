"""Exercise actual file I/O, trie isolation and rollback with a tiny CPU model."""

from importlib.util import find_spec
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Event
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

    def test_persistent_reopen_restores_exact_logits_and_scales(self):
        for dtype in ("auto", "int8"):
            options = dict(persist_kv=True, kv_cache_dtype=dtype, async_kv=True,
                           async_disk=True, kv_prefetch=True)
            cold = self.pool(**options)
            _, expected = self.run_prompt(cold, 1)
            path = cold.host.disk.persistent.path
            cold.host.close()
            self.assertEqual(path.stat().st_mode & 0o777, 0o600)
            warm = self.pool(**options)
            disk = warm.host.disk
            self.assertEqual(disk.persistent.recovered, 2)
            self.assertEqual(disk.read, 0)
            self.assertEqual(warm.prefix.match_tokens([1] * 8), 4)
            self.assertTrue(warm.prefetch([1] * 9))
            start, actual = self.run_prompt(warm, 1)
            self.assertEqual((start, disk.read, disk.written), (8, 2, 0))
            torch.testing.assert_close(actual, expected)
            warm.host.close()

    def test_persistent_namespace_is_exclusive_and_weight_bound(self):
        cold = self.pool(persist_kv=True)
        self.run_prompt(cold, 1)
        with self.assertRaisesRegex(RuntimeError, "already in use"):
            self.pool(persist_kv=True)
        old = cold.host.disk.persistent.path
        cold.host.close()
        self.model.embed_tokens.weight[1, 0].add_(1)
        changed = self.pool(persist_kv=True)
        self.assertNotEqual(old, changed.host.disk.persistent.path)
        self.assertEqual(changed.prefix.match_tokens([1] * 9), 0)
        changed.host.close()
        self.model.set_sliding_window(4)
        window = self.pool(persist_kv=True)
        self.assertNotEqual(changed.host.disk.persistent.path, window.host.disk.persistent.path)

    def test_private_and_adapter_pages_do_not_survive(self):
        pool = self.pool(persist_kv=True, async_disk=True)
        for layer in pool.layers:
            layer.fill_(1)
        host = pool.host
        host.backup([4] * 8, "adapter#1", [0, 1])
        host.drain()
        self.assertEqual(host.disk.prefix.match_tokens([4] * 9, "adapter#1"), 8)
        saved = host.spill([0, 1, 2], 9)
        self.assertIsNotNone(saved)
        host.discard(saved)
        host.close()
        self.assertEqual(host.disk.persistent.path.stat().st_size, 0)
        warm = self.pool(persist_kv=True)
        self.assertFalse(warm.host.disk.prefix.edges)
        self.assertEqual(warm.host.disk.available, warm.host.disk.count)

    def test_persistent_truncation_keeps_valid_leading_pages(self):
        pool = self.pool(persist_kv=True)
        _, expected = self.run_prompt(pool, 1)
        store = pool.host.disk.persistent
        pool.host.close()
        with store.path.open("r+b") as file:
            file.truncate(store.base + store.page_bytes + 1)
        warm = self.pool(persist_kv=True)
        self.assertEqual(warm.host.disk.persistent.rejected, 1)
        start, actual = self.run_prompt(warm, 1)
        self.assertEqual(start, 4)
        torch.testing.assert_close(actual, expected)

    def test_persistent_file_refuses_public_permissions_and_symlinks(self):
        pool = self.pool(persist_kv=True)
        path = pool.host.disk.persistent.path
        pool.host.close()
        path.chmod(0o644)
        with self.assertRaises(PermissionError):
            self.pool(persist_kv=True)
        target = path.rename(self.directory / "original")
        path.symlink_to(target)
        with self.assertRaises(OSError):
            self.pool(persist_kv=True)

    def test_failed_persistent_write_retains_cpu_copy(self):
        pool = self.pool(persist_kv=True, async_disk=True)
        disk = pool.host.disk
        with patch.object(disk.persistent, "write", side_effect=OSError("disk full")):
            self.run_prompt(pool, 1)
        self.assertEqual((disk.errors, disk.queue.failed), (1, 1))
        self.assertFalse(disk.prefix.edges)
        self.assertEqual(pool.host.prefix.match_tokens([1] * 9), 8)
        pool.host.close()
        warm = self.pool(persist_kv=True)
        self.assertEqual(warm.host.disk.persistent.recovered, 0)

    def test_torn_header_discards_orphan_and_rebuilds(self):
        cold = self.pool(persist_kv=True)
        _, expected = self.run_prompt(cold, 1)
        self.run_prompt(cold, 2)
        path = cold.host.disk.persistent.path
        cold.host.close()
        with path.open("r+b") as file:
            file.write(b"damaged")
        warm = self.pool(persist_kv=True)
        disk = warm.host.disk
        self.assertEqual((disk.persistent.rejected, disk.persistent.recovered), (2, 2))
        self.assertEqual(warm.prefix.match_tokens([2] * 9), 8)
        start, actual = self.run_prompt(warm, 1)
        self.assertEqual(start, 0)
        torch.testing.assert_close(actual, expected)
        self.assertEqual(disk.available, disk.count)

    def test_corrupt_persistent_payload_replays_and_repairs(self):
        cold = self.pool(persist_kv=True)
        _, expected = self.run_prompt(cold, 1)
        store = cold.host.disk.persistent
        cold.host.close()
        with store.path.open("r+b") as file:
            file.seek(store.base + store.page_bytes)
            file.write(b"bad")
        warm = self.pool(persist_kv=True)
        start, actual = self.run_prompt(warm, 1)
        self.assertEqual(start, 0)
        self.assertEqual(warm.host.disk.errors, 1)
        torch.testing.assert_close(actual, expected)
        warm.host.close()
        repaired = self.pool(persist_kv=True)
        self.assertEqual(self.run_prompt(repaired, 1)[0], 8)

    def test_restart_preserves_eviction_invariant(self):
        pool = self.pool(persist_kv=True)
        for token in (1, 2):
            self.run_prompt(pool, token)
        pool.host.close()
        for token in (3, 4, 5):
            pool = self.pool(persist_kv=True)
            disk = pool.host.disk
            self.assertEqual(disk.persistent.recovered, 4)
            self.run_prompt(pool, token)
            self.assertEqual(disk.prefix.evictions, 2)
            self.assertEqual(len(disk.prefix.edges), disk.count)
            self.assertLessEqual(disk.persistent.path.stat().st_size,
                                 disk.persistent.base + disk.count * disk.page_bytes)
            pool.host.close()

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

    def test_queued_write_holds_cpu_source_until_publication(self):
        pool = self.pool(async_disk=True)
        host = pool.host
        disk = host.disk
        entered, release = Event(), Event()
        write = disk._write

        def slow(slot):
            entered.set()
            if not release.wait(5):
                raise TimeoutError()
            write(slot)

        for x in pool.layers:
            x.fill_(1)
        with patch.object(disk, "_write", side_effect=slow):
            try:
                host.backup([1] * 8, None, [0, 1])
                self.assertTrue(entered.wait(2))
                self.assertFalse(disk.prefix.edges)
                self.assertEqual(host.available, 0)
                host.backup([2] * 8, None, [1, 2])
                self.assertEqual(host.io.pending_pages, 2)
            finally:
                release.set()
                host.drain()
        self.assertEqual(host.available, host.count)
        self.assertEqual(disk.prefix.match_tokens([1] * 9), 8)
        self.assertEqual(host.io.submitted, 1)

    def test_prefetch_is_private_until_verified_and_deduplicated(self):
        pool = self.pool(async_disk=True, kv_prefetch=True, async_kv=True, kv_cache_dtype="int8")
        host = pool.host
        disk = host.disk
        _, expected = self.run_prompt(pool, 1)
        self.run_prompt(pool, 2)
        ids = [1] * 9
        entered, release = Event(), Event()
        read = disk._read

        def slow(slot):
            entered.set()
            if not release.wait(5):
                raise TimeoutError()
            read(slot)

        with patch.object(disk, "_read", side_effect=slow):
            try:
                self.assertFalse(pool.prefetch(ids, "another"))
                self.assertTrue(pool.prefetch(ids))
                self.assertTrue(entered.wait(2))
                self.assertFalse(pool.prefetch(ids))
                self.assertFalse(host.prefix.edges)
                self.assertEqual(host.available, 0)
                self.assertEqual(host.io.pending_pages, 2)
                host.io.poll(demand=(ids, "different"))
                self.assertEqual(host.io.waits, 0)
            finally:
                release.set()
            start, actual = self.run_prompt(pool, 1)
        self.assertEqual((start, disk.read, disk.hits), (8, 2, 0))
        self.assertEqual((host.io.prefetches, host.io.completed), (1, 1))
        torch.testing.assert_close(actual, expected)
        self.assertFalse(pool.prefetch(ids))

    def test_abandoned_prefetch_and_close_release_reservations(self):
        pool = self.pool(async_disk=True, kv_prefetch=True)
        host = pool.host
        self.run_prompt(pool, 1)
        self.run_prompt(pool, 2)
        self.assertTrue(pool.prefetch([1] * 9))
        host.io.pending[0][0].result(timeout=3)
        host.io.poll()
        self.assertEqual(host.available, 0)
        host.close()
        self.assertEqual(host.available, host.count)
        self.assertEqual(host.disk.available, host.disk.count)
        self.assertIsNone(host.io.ready)
        self.assertTrue(host.disk.file.closed)

    def test_submit_failure_rolls_back_pins(self):
        pool = self.pool(async_disk=True, kv_prefetch=True)
        host = pool.host
        self.run_prompt(pool, 1)
        self.run_prompt(pool, 2)
        with patch.object(host.io.executor, "submit", side_effect=RuntimeError("stopped")):
            with self.assertRaisesRegex(RuntimeError, "stopped"):
                pool.prefetch([1] * 9)
        self.assertEqual(host.available, host.count)
        self.assertEqual(host.disk.available, host.disk.count)
        self.assertFalse(host.io.pending)

    def test_failed_prefetch_releases_both_paths_and_recomputes(self):
        pool = self.pool(async_disk=True, kv_prefetch=True)
        host = pool.host
        _, expected = self.run_prompt(pool, 1)
        self.run_prompt(pool, 2)
        with patch.object(host.disk, "_read", side_effect=OSError("unavailable")):
            self.assertTrue(pool.prefetch([1] * 9))
            host.drain()
        self.assertEqual(host.io.failed, 1)
        self.assertEqual(host.io.pending_pages, 0)
        self.assertEqual(host.available, host.count)
        self.assertEqual(host.disk.available, host.disk.count)
        start, actual = self.run_prompt(pool, 1)
        self.assertEqual(start, 0)
        torch.testing.assert_close(actual, expected)

    def test_speculative_write_pressure_and_failure(self):
        pool = self.pool(async_disk=True)
        host = pool.host
        host.io.limit = 0
        self.run_prompt(pool, 1)
        self.assertEqual(host.io.dropped, 1)
        host.io.limit = 1
        with patch.object(host.disk, "_write", side_effect=OSError("full")):
            self.run_prompt(pool, 2)
        self.assertEqual((host.io.failed, host.disk.errors), (1, 1))
        self.assertEqual(len(host.disk.free), host.disk.count)
        self.assertEqual(host.available, host.count)

    def test_adaptive_bypass_prevents_disk_io(self):
        pool = self.pool(offload_policy="adaptive", async_kv=True, async_disk=True, kv_prefetch=True)
        self.run_prompt(pool, 1)
        self.run_prompt(pool, 2)
        host = pool.host
        host.feedback.read_ms = 1e6
        self.assertFalse(pool.prefetch([1] * 9))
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
                        dict(cpu_kv_tokens=8, async_disk=True),
                        dict(cpu_kv_tokens=8, disk_kv_tokens=16, kv_prefetch=True),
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
