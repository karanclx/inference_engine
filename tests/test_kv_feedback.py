"""Policy invariants with controlled observations, independent of accelerator speed."""

import unittest
from types import SimpleNamespace
from unittest.mock import patch

from inference_engine.kv_feedback import KVFeedback
from inference_engine.kv_policy import OffloadPolicy
from inference_engine.prefix_cache import PrefixCache


class FeedbackTests(unittest.TestCase):
    def setUp(self):
        self.policy = OffloadPolicy("adaptive", 8, 4, 0)
        self.feedback = self.policy.feedback

    def test_cost_collection_requires_completed_events(self):
        f = self.feedback
        complete = False
        end = SimpleNamespace(query=lambda: complete)
        start = SimpleNamespace(elapsed_time=lambda other: 12)
        with patch.object(f, "_stamp", side_effect=[start, end]):
            f.finish(f.begin(SimpleNamespace(type="mps"), 8))
        f.collect()
        self.assertEqual(f.prefill_ms, 0)
        complete = True
        f.collect()
        self.assertEqual(f.prefill_ms, 6)
        for invalid in (0, -1, float("inf"), float("nan")):
            f.observe("prefill", invalid)
        f.observe("prefill", 10)
        self.assertEqual(f.prefill_ms, 7)
        f.copied(True, 2, .004)
        f.copied(False, 4, .004)
        f.collect()
        self.assertEqual((f.read_ms, f.write_ms), (2, 1))

    def test_traffic_change_and_generation_isolation(self):
        p = self.policy
        def admit(i, **kwargs):
            return p.admit([i] * 8, "a#1", 2, **kwargs)

        self.assertEqual([admit(i) for i in range(4)], [2, 2, 0, 0])
        self.assertEqual(p.admit([3] * 8, "a#2", 2), 0)
        self.assertEqual(admit(3, device_hit=2), 0)
        self.assertEqual(p.feedback.demand, 0)
        self.assertEqual(admit(3), 2)
        self.assertEqual(admit(4, free=0), 0)
        self.assertEqual(admit(4, busy=True), 0)
        self.assertEqual(admit(5), 2)
        for i in range(6, 100):
            admit(i)
        self.assertLess(p.feedback.demand, .01)
        self.assertEqual(admit(100), 0)
        self.assertEqual(len(p.recent), p.limit)

    def test_expensive_backups_and_eviction_penalty(self):
        p = self.policy
        f = self.feedback
        f.observe("prefill", 10)
        f.observe("read", 2)
        f.observe("write", 4)
        for _ in range(2):
            p.admit([1] * 4, None, 1)
        self.assertEqual(p.admit([1] * 4, None, 1, free=1), 1)
        self.assertEqual(p.admit([1] * 4, None, 1, free=0), 0)
        f.observe("write", 80)
        self.assertEqual(p.admit([1] * 4, None, 1, free=1), 0)

    def test_expensive_restore_probes_and_recovers(self):
        f = self.feedback
        f.observe("prefill", 5)
        f.observe("read", 6)
        host = PrefixCache(4)
        host.publish([1] * 4, [0], 0, [])
        device = PrefixCache(4, host, allow_secondary=f.prefer_read)
        self.assertEqual(device.match_tokens([1] * 5), 0)
        self.assertEqual(f.bypassed, 0)
        self.assertEqual([f.restore() for _ in range(8)], [False] * 7 + [True])
        self.assertEqual(f.probes, 1)
        f.observe("read", .5)
        self.assertTrue(f.restore())
        self.assertEqual(device.match_tokens([1] * 5), 4)

    def test_partial_page_spill_and_hard_minimum(self):
        p = OffloadPolicy("adaptive", 8, 4, 3)
        self.assertFalse(p.snapshot(2))
        self.assertTrue(p.snapshot(3))
        p.feedback.observe("prefill", 10)
        p.feedback.observe("read", 4)
        p.feedback.observe("write", 4)
        self.assertFalse(p.snapshot(5, pages=2))
        self.assertTrue(p.snapshot(8, pages=2))
        self.assertFalse(p.snapshot(8, busy=True))
        p.feedback.demand = 1
        self.assertFalse(p.snapshot(8, free=0))
        self.assertEqual(p.skipped_snapshots, 4)
