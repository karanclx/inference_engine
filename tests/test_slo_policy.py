"""Deterministic deadline, fairness, reservation and feedback checks."""

from collections import deque
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from inference_engine.providers.prefix_policy import MAX_BYPASSES
from inference_engine.providers.slo_policy import SLOPolicy
from inference_engine.slo import Targets


class Job:
    def __init__(self, length, start=10, cost=1):
        self.row = SimpleNamespace(ids=[1]*length, limit=1, cost=cost)
        self.started = start
        self.last_token = None
        self.active = True
        self.bypasses = 0


class DeadlineTests(unittest.TestCase):
    def setUp(self):
        self.policy = SLOPolicy(Targets(4, 500, 2000, 100), 64)

    def admit(self, queue, slots=1, available=10, now=10.1):
        with patch("inference_engine.providers.slo_policy.perf_counter", return_value=now):
            self.policy.admit(queue, slots, available, lambda row: row.cost)

    def test_exact_cutoff_and_stable_ties(self):
        bulk, short, tie = Job(4), Job(3), Job(2)
        queue = deque([bulk, short, tie])
        self.admit(queue, slots=2)
        self.assertEqual(list(queue), [short, tie, bulk])
        self.assertEqual(bulk.bypasses, 2)
        self.assertEqual(self.policy.promotions, 2)

    def test_old_bulk_can_be_more_urgent(self):
        bulk, short = Job(5, start=8.2), Job(1)
        queue = deque([bulk, short])
        self.admit(queue)
        self.assertIs(queue[0], bulk)

    def test_starvation_barrier_and_expired_job(self):
        bulk = Job(8)
        queue = deque([bulk] + [Job(1) for _ in range(10)])
        self.admit(queue, slots=10)
        self.assertIs(queue[MAX_BYPASSES], bulk)
        old = Job(9, start=7)
        queue = deque([old, Job(1)])
        self.admit(queue)
        self.assertIs(queue[0], old)

    def test_never_exceeds_kv_budget(self):
        bulk, short = Job(5, cost=4), Job(1, cost=2)
        queue = deque([bulk, short])
        self.admit(queue, available=1)
        self.assertIs(queue[0], bulk)
        self.admit(queue, available=2)
        self.assertIs(queue[0], short)

    def test_feedback_halves_and_recovers_within_bounds(self):
        job = Job(1)
        with patch("inference_engine.providers.slo_policy.perf_counter",
                   side_effect=[11, 11.2, 11.21, 11.22]):
            self.policy.observe([job], [object()])
            self.assertEqual(self.policy.first_misses, 1)
            self.policy.observe([job], [object()])
            self.assertEqual(self.policy.budget, 32)
            self.policy.observe([job], [object()])
            self.assertEqual(self.policy.budget, 36)
            job.active = False
            self.policy.observe([job], [object()])
        self.assertEqual((self.policy.gaps, self.policy.gap_misses), (2, 1))

    def test_sustained_overload_does_not_collapse_prefill(self):
        for step, expected in ((1, 1), (8, 4), (64, 32), (256, 32)):
            policy = SLOPolicy(Targets(), step)
            job = Job(1)
            with patch("inference_engine.providers.slo_policy.perf_counter", side_effect=range(10, 30)):
                for _ in range(20):
                    policy.observe([job], [object()])
            self.assertEqual(policy.budget, expected)

    def test_invalid_targets(self):
        for value in (-1, 0, float("inf"), float("nan")):
            with self.assertRaises(ValueError):
                Targets(gap_ms=value)
        with self.assertRaises(ValueError):
            Targets(first_ms=1000, bulk_ms=500)
