"""Synthetic timing surfaces for deterministic admission and scheduling tests."""

from types import SimpleNamespace
import unittest
from unittest.mock import patch

from inference_engine.prefix_cache import PrefixCache
from inference_engine.providers.admission import Admission, Work
from inference_engine.providers.cache_workload import CacheWorkloadPolicy
from inference_engine.scheduling_cost import SchedulingCost, interpolate
from inference_engine.slo import Targets


class Job:
    def __init__(self):
        self.row = SimpleNamespace(ids=range(24), limit=4, adapter=None)
        self.started = 10
        self.active = True
        self.last_token = None


class CostTests(unittest.TestCase):
    def setUp(self):
        self.costs = SchedulingCost(
            8, 32, {1: {8: 4, 16: 8, 32: 16}, 2: {8: 7, 16: 14, 32: 28}},
            {1: {8: 2, 32: 5}, 2: {8: 4, 32: 10}}, context_ms=.125, lookup_ms=.1,
            host_ms=2, disk_ms=3)
        self.pool = SimpleNamespace(prefix=PrefixCache(8), host=None, count=16,
                                    pages=lambda t: (t + 7) // 8)
        self.policy = CacheWorkloadPolicy(Targets(), 32, self.pool, self.costs)

    def test_grid_interpolation_and_extrapolation(self):
        self.assertEqual(interpolate({8: 2, 16: 8}, 12), 5)
        self.assertEqual(interpolate({8: 2, 16: 8}, 1), 2)
        self.assertEqual(interpolate({8: 2, 16: 8}, 32), 16)
        self.assertEqual(self.costs.forward(self.costs.decode, 1.5, 16), 4.5)

    def test_chunked_and_restored_prefix(self):
        self.assertEqual(self.costs.prompt(0), 0)
        self.assertAlmostEqual(self.costs.prompt(40), 16 + 4 + 4 + .1)
        self.assertAlmostEqual(self.costs.prompt(8, 16, 8, 8, 8), 4 + 2 + 4 + 6 + .1)
        self.assertEqual(self.costs.budget(32, 2, 8, 14, 2), 16)
        self.assertEqual(self.costs.budget(3, 2, 8, 1, 2), 3)
        self.assertEqual(self.costs.budget(32, 2, 8, 30, 2), 32)

    def test_cache_and_admission_use_same_time_without_page_discount(self):
        self.pool.prefix.publish(range(16), [0, 1], 0, [])
        self.pool.prefix.release([0, 1], [])
        gate = Admission("shadow", self.pool, 2, 32, Targets(), costs=self.costs)
        job = Job()
        with patch("inference_engine.providers.admission.perf_counter", return_value=10):
            gate.consider(job, policy=self.policy)
            self.assertEqual(gate.live[job].pages, 4)
            self.assertEqual(gate.live[job].prompt, 8)
            self.assertAlmostEqual(gate.last_ttft_ms, 6.1)
            self.assertEqual(self.policy.prompt_work(job.row), 13)
            gate.observe([job], [SimpleNamespace(completion_tokens=1)])
            self.assertEqual(gate.class_counts["interactive"], 1)
            self.assertAlmostEqual(gate.class_errors["interactive"], 6.1)

    def test_live_correction_is_clipped_and_local_to_cache_state(self):
        gate = Admission("shadow", self.pool, 2, 32, Targets(), costs=self.costs)
        job = Job()
        with patch("inference_engine.providers.admission.perf_counter", return_value=10):
            gate.consider(job, policy=self.policy)
            gate.record([job], 5000, prefill_tokens=24)
            gate.observe([job], [SimpleNamespace(completion_tokens=1)])
            gate.release(job)
            self.assertEqual(gate.prefill_scale, {True: 1.0, False: 1.25})
            gate.consider(Job(), policy=self.policy)
            self.assertAlmostEqual(gate.last_ttft_ms, 1.25 * self.costs.prompt(24))
        other = Admission("shadow", self.pool, 2, 32, Targets(), costs=self.costs)
        self.assertEqual(other.prefill_scale[False], 1.0)

    def test_forecast_prices_each_release_at_current_width(self):
        gate = Admission("shadow", self.pool, 2, 32, Targets(), costs=self.costs)
        # Both decode to context 8 together, then one continues to 16.
        work = [Work(8, 0, 2, 0, 500, None, 6), Work(8, 0, 10, 0, 500, None, 6)]
        self.assertEqual(gate.forecast(9, work), 2 * 4 + 8 * 3)

    def test_expensive_host_hit_loses_discount(self):
        cpu = PrefixCache(8)
        cpu.publish(range(16), [0, 1], 0, [])
        self.pool.host = SimpleNamespace(prefix=cpu, disk=None)
        self.costs.host_ms = 20
        self.assertEqual(self.policy.prompt_work(Job().row), 24)
        self.assertGreater(self.policy.estimate(Job().row)[1], self.costs.prompt(24))
