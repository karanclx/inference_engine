"""Deterministic scheduling timelines with known millisecond costs."""

from collections import deque
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from inference_engine.prefix_cache import PrefixCache
from inference_engine.providers.admission import Admission
from inference_engine.providers.cache_workload import CacheWorkloadPolicy
from inference_engine.scheduling_cost import SchedulingCost
from inference_engine.slo import Targets


class Job:
    def __init__(self, length=4, limit=4, base=0, adapter=None):
        self.row = SimpleNamespace(ids=range(base, base + length), limit=limit, adapter=adapter)
        self.started = 10
        self.active = True
        self.last_token = None
        self.bypasses = 0


class SimulationTests(unittest.TestCase):
    def setUp(self):
        self.enterContext(patch("inference_engine.providers.admission.perf_counter", return_value=10))
        self.enterContext(patch("inference_engine.providers.simulation.perf_counter", return_value=10))
        costs = SchedulingCost(4, 8, {1: {1: 1, 8: 8}, 2: {1: 1.5, 8: 12}},
                               {1: {1: 2}, 2: {1: 3}})
        self.pool = SimpleNamespace(prefix=PrefixCache(4), host=None, count=16, size=4,
                                    pages=lambda length: (length + 3) // 4)
        self.policy = CacheWorkloadPolicy(Targets(), 8, self.pool, costs)
        self.gate = Admission("shadow", self.pool, 2, 8, Targets(), costs=costs, simulate=True)

    def preview(self, first, second):
        queue = deque([first])
        self.gate.consider(first, (), self.policy)
        result = self.gate.simulator.predict(self.gate, second, queue, self.policy)
        self.assertEqual(list(queue), [first])
        self.assertEqual((first.bypasses, self.policy.promotions), (0, 0))
        return result

    def test_padded_forward_costs_once(self):
        result = self.preview(Job(3), Job(4))
        self.assertEqual((result.wait_ms, result.first_ms, result.packed), (0, 6, 1))

    def test_partial_prompt_interleaves_decode(self):
        result = self.preview(Job(7), Job(10, base=40))
        # 7 prompt, 2 decode, 7 prompt, 2 decode, 3 prompt.
        self.assertEqual((result.wait_ms, result.first_ms, result.rounds), (9, 21, 3))

    def test_prefix_becomes_available_after_an_earlier_forward(self):
        result = self.preview(Job(9), Job(9))
        self.assertEqual((result.first_ms, result.reused), (12, 8))
        self.assertFalse(self.pool.prefix.edges)
        self.assertEqual(self.pool.prefix.requests, 0)

    def test_prefix_is_adapter_specific(self):
        result = self.preview(Job(9), Job(9, adapter="new"))
        self.assertEqual((result.first_ms, result.reused), (22, 0))

    def test_release_required_even_with_a_spare_row(self):
        self.pool.count = 3
        result = self.preview(Job(), Job(base=20))
        # Both need two pages. First job has three decode steps.
        self.assertEqual((result.wait_ms, result.first_ms), (10, 14))

    def test_active_decode_and_partial_are_snapshots(self):
        first = Job(10)
        self.gate.consider(first, (), self.policy)
        work = self.gate.live[first]
        work.prompt, work.spent_ms = 2, 8
        result = self.gate.simulator.predict(self.gate, Job(base=20), (), self.policy)
        self.assertEqual(result.first_ms, 8)
        self.assertEqual(work.prompt, 2)
        first.last_token = 10
        work.prompt, work.decode = 0, 2
        result = self.gate.simulator.predict(self.gate, Job(base=20), (), self.policy)
        self.assertEqual(result.first_ms, 6)
        self.assertEqual(work.decode, 2)

    def test_paired_shadow_scores_one_observation(self):
        first, second = Job(), Job(base=30)
        self.gate.consider(first, (), self.policy)
        self.gate.consider(second, [first], self.policy)
        work = self.gate.live[second]
        self.assertEqual((work.estimate, work.baseline), (6, 8))
        with patch("inference_engine.providers.admission.perf_counter", return_value=10.006):
            self.gate.observe([second], [SimpleNamespace(completion_tokens=1, finish_reason=None)])
        self.assertAlmostEqual(self.gate.absolute_error_ms, 0)
        self.assertAlmostEqual(self.gate.simulator.baseline_error_ms, 2)

    def test_simulated_deadline_rejects_before_reserving(self):
        from inference_engine.errors import AdmissionRejected

        self.gate.mode = "enforce"
        self.gate.batch = 1
        self.pool.count = 128
        first, second = Job(limit=300), Job(base=20)
        self.gate.consider(first, (), self.policy)
        with self.assertRaises(AdmissionRejected) as error:
            self.gate.consider(second, (), self.policy)
        self.assertEqual(error.exception.reason, "deadline")
        self.assertNotIn(second, self.gate.live)
        self.assertIsNone(self.gate.live[first].baseline)

    def test_same_forward_cannot_share_new_prefix(self):
        self.gate.step = 16
        result = self.preview(Job(5), Job(5))
        self.assertEqual((result.packed, result.reused), (1, 0))

    def test_virtual_promotion_does_not_consume_live_bypasses(self):
        first, second = Job(length=12), Job(length=2, base=20)
        self.gate.batch = 1
        result = self.preview(first, second)
        self.assertEqual((result.wait_ms, result.first_ms), (0, 2))
        first.bypasses = 4
        result = self.gate.simulator.predict(self.gate, second, [first], self.policy)
        self.assertEqual(result.wait_ms, 18)
        self.assertEqual(first.bypasses, 4)

    def test_oversized_snapshot_uses_calibrated_estimate(self):
        sim = self.gate.simulator
        sim.max_tokens = 4
        self.gate.consider(Job(5), (), self.policy)
        self.assertEqual((sim.fallbacks, self.gate.last_ttft_ms), (1, 5))
        sim.max_tokens = 128
        sim.max_rows = 1
        self.gate.consider(Job(4), (), self.policy)
        self.assertEqual(sim.fallbacks, 2)

    def test_bounded_fallback_and_length_learning(self):
        sim = self.gate.simulator
        sim.max_rounds = 1
        self.gate.consider(Job(12), (), self.policy)
        self.assertEqual((sim.calls, sim.fallbacks), (1, 1))
        self.assertEqual(self.gate.last_ttft_ms, 12)
        for _ in range(7):
            sim.finish("decode", 4, 16)
        self.assertEqual(sim.remaining("decode", 16, 1), 15)
        sim.finish("decode", 4, 16)
        self.assertEqual(sim.remaining("decode", 16, 1), 3)
        self.assertEqual(sim.remaining("decode", 16, 8), 1)
        self.assertEqual(sim.remaining("bulk", 16, 1), 15)
