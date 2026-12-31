"""Cache scheduling on real prefix tries, without allocating model weights."""

from collections import deque
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from inference_engine.prefix_cache import PrefixCache
from inference_engine.providers.admission import Admission
from inference_engine.providers.cache_workload import CacheWorkloadPolicy
from inference_engine.providers.workload import WorkloadPolicy
from inference_engine.slo import Targets


class Job:
    def __init__(self, length=81, base=0, adapter=None):
        self.row = SimpleNamespace(ids=range(base, base + length), adapter=adapter, limit=8)
        self.started = 10
        self.bypasses = 0


def prime(prefix, length):
    pages = list(range(length // prefix.size))
    prefix.publish(range(length), pages, 0, [])
    prefix.release(pages, [])


class CacheWorkloadTests(unittest.TestCase):
    def setUp(self):
        self.disk = PrefixCache(16)
        self.cpu = PrefixCache(16, self.disk)
        self.device = PrefixCache(16, self.cpu)
        self.host = SimpleNamespace(prefix=self.cpu, disk=SimpleNamespace(prefix=self.disk), available=8)
        self.pool = SimpleNamespace(prefix=self.device, host=self.host, count=16,
                                    pages=lambda tokens: (tokens + 15) // 16)
        self.policy = CacheWorkloadPolicy(Targets(), 64, self.pool)
        self.enterContext(patch("inference_engine.providers.slo_policy.perf_counter", return_value=10.01))

    def test_tier_costs_are_incremental_and_read_only(self):
        job = Job()
        prime(self.device, 32)
        prime(self.cpu, 64)
        prime(self.disk, 80)
        tiers = [self.device, self.cpu, self.disk]

        def snapshot():
            return [(dict(t.refs), list(t.idle), t.hits, t.requests, t.reused_tokens) for t in tiers]

        before = snapshot()
        # 1 uncached + 32/16 device + 32/2 host + 16*7/8 disk.
        self.assertEqual(self.policy.prompt_work(job.row), 33)
        self.assertEqual(snapshot(), before)
        self.host.available = 4  # all four CPU slots are in the matching path
        self.assertEqual(self.policy.prompt_work(job.row), 35)
        self.device.allow_secondary = lambda: False
        self.assertEqual(self.policy.prompt_work(job.row), 51)
        self.assertEqual(snapshot(), before)

    def test_adapter_isolation_final_token_and_eviction(self):
        prime(self.device, 80)
        self.assertEqual(self.policy.prompt_work(Job(adapter="other").row), 81)
        self.assertEqual(self.policy.prompt_work(Job(80).row), 20)
        self.assertEqual(self.policy.prompt_work(Job().row), 6)
        self.device.evict()
        self.assertEqual(self.policy.prompt_work(Job().row), 21)

    def test_larger_hit_must_leave_room_for_head(self):
        prime(self.device, 80)
        for available, expected in [(9, False), (10, True)]:
            cold, hit = Job(49, 100), Job()
            pending = deque([cold, hit])
            self.policy.admit(pending, 1, available, lambda r: self.pool.pages(len(r.ids) + r.limit - 1))
            self.assertEqual(pending[0] is hit, expected)

    def test_cold_parity_urgent_and_starvation_guards(self):
        job = Job()
        baseline = WorkloadPolicy(Targets(), 64)
        self.assertEqual(self.policy.priority(job, 10), baseline.priority(job, 10))
        prime(self.device, 80)
        self.assertEqual(self.policy.priority(job, 10.45), self.policy.deadline(job))
        head = Job(base=100)
        head.bypasses = 4
        queue = deque([head, job])
        self.policy.admit(queue, 1, 16, lambda row: 6)
        self.assertIs(queue[0], head)

    def test_forecast_discounts_work_only(self):
        prime(self.device, 80)
        gate = Admission("shadow", self.pool, 1, 64, Targets())
        cold, hit = Job(base=100), Job()
        with patch("inference_engine.providers.admission.perf_counter", return_value=10):
            gate.consider(cold, (), self.policy)
            gate.consider(hit, [cold], self.policy)
        self.assertEqual(gate.live[hit].prompt, 6)
        self.assertEqual(gate.live[hit].pages, 6)
        self.assertEqual(gate.last_wait_ms, 0)
        self.assertEqual(gate.last_ttft_ms, 9)
        self.assertEqual((self.policy.promotions, self.policy.discounts, cold.bypasses), (0, 0, 0))
