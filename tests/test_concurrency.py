"""Deterministic decode-window feedback, without a GPU or wall clock."""

import unittest

from inference_engine.providers.concurrency import AdaptiveConcurrency


class ConcurrencyTests(unittest.TestCase):
    def setUp(self):
        self.control = AdaptiveConcurrency(8, 2, 40)

    def feed(self, count=8, **options):
        for _ in range(count):
            sample = dict(gap=25, width=self.control.limit, queued=True,
                          available=40, pages=100, preemptions=0)
            self.control.observe(**(sample | options))

    def test_sustained_pressure_then_bounded_recovery(self):
        self.feed(1, gap=50)
        self.feed(7)
        self.assertEqual(self.control.limit, 8)
        self.feed(2, gap=41)
        self.feed(6)
        self.assertEqual(self.control.limit, 8)
        self.feed(2, gap=41)
        self.feed(6)
        self.assertEqual(self.control.limit, 6)
        self.feed(8, width=8, gap=100)
        self.assertEqual(self.control.windows, 3)
        self.feed(8, queued=False)
        self.feed(8, gap=33)
        self.feed(8, available=19)
        self.assertEqual(self.control.limit, 6)
        self.feed(24)
        self.assertEqual(self.control.limit, 8)
        self.assertEqual(self.control.changes, {"gap": 1, "recovery": 2})

    def test_kv_floor_and_headroom(self):
        self.feed(80, available=10)
        self.assertEqual(self.control.lowest, 2)
        self.assertEqual(self.control.limit, 2)
        self.assertEqual(self.control.changes["kv_pressure"], 4)
        self.feed(8, available=20)
        self.assertEqual(self.control.limit, 3)

    def test_preemption_delta_consumed_once(self):
        self.feed(8, preemptions=2, gap=55, available=0)
        self.feed(8, preemptions=2)
        self.assertEqual(self.control.changes, {"preemption": 1, "recovery": 1})

    def test_idle_and_prefill_cannot_change_limit(self):
        self.feed(16, gap=0, available=0)
        self.feed(16, width=1, queued=False, gap=80)
        self.assertEqual(self.control.windows, 0)

    def test_invalid_floor(self):
        for floor in (0, -1, 5, True, 2.5):
            with self.assertRaises(ValueError):
                AdaptiveConcurrency(4, floor, 100)
