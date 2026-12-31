"""Pure scheduling checks for bounded shape preferences."""

from collections import deque
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from inference_engine.providers.admission import Admission
from inference_engine.providers.prefix_policy import LOOKAHEAD, MAX_BYPASSES
from inference_engine.providers.slo_policy import SLOPolicy
from inference_engine.providers.workload import WorkloadPolicy
from inference_engine.slo import Targets


class Job:
    def __init__(self, prompt=16, output=8, start=10):
        self.started = start
        self.row = SimpleNamespace(ids=range(prompt), limit=output)
        self.bypasses = 0
        self.active = True
        self.last_token = None


class WorkloadTests(unittest.TestCase):
    def setUp(self):
        self.policy = WorkloadPolicy(Targets(), 64)
        self.clock = self.enterContext(patch("inference_engine.providers.slo_policy.perf_counter",
                                             return_value=10.01))

    def select(self, *jobs, slots=1, available=1024):
        queue = deque(jobs)
        self.policy.admit(queue, slots, available, lambda row: len(row.ids) + row.limit - 1)
        return list(queue)

    def test_class_boundaries(self):
        for prompt, limit, expected in [(64, 32, "interactive"), (65, 32, "prefill"),
                                        (64, 33, "decode"), (65, 33, "bulk")]:
            self.assertEqual(self.policy.classify(Job(prompt, limit).row), expected)
        self.assertEqual(WorkloadPolicy(Targets(), 16).prompt_cutoff, 16)
        self.assertEqual(WorkloadPolicy(Targets(), None).prompt_cutoff, 64)

    def test_same_deadline_tier_differs_from_slo(self):
        long, short = Job(output=48), Job(start=10.005)
        fifo = deque([long, short])
        SLOPolicy(Targets(), 64).admit(fifo, 1, 100, lambda row: 1)
        self.assertIs(fifo[0], long)
        self.assertEqual(self.select(long, short), [short, long])
        self.assertEqual(self.policy.deadline(long), 10.5)

    def test_urgency_and_age_win(self):
        for start in (9.9, 9.6, 9.4):
            older = Job(output=48, start=start)
            self.assertIs(self.select(older, Job())[0], older)
        urgent = Job(200, 48, 8.1)
        self.assertEqual(self.policy.priority(urgent, 10.01), self.policy.deadline(urgent))

    def test_page_cost_and_stable_ties(self):
        head, more = Job(1, 33), Job(64, 30)
        self.assertEqual(self.select(head, more), [head, more])
        a, b = Job(), Job()
        self.assertEqual(self.select(a, b), [a, b])
        self.assertEqual(self.select(head, a, available=1), [head, a])

    def test_four_overtakes_then_protected(self):
        head = Job(90, 8)
        others = [Job() for _ in range(8)]
        ordered = self.select(head, *others, slots=9)
        self.assertEqual(ordered.index(head), MAX_BYPASSES)
        self.assertEqual(head.bypasses, MAX_BYPASSES)
        self.assertEqual(self.policy.promotions, MAX_BYPASSES)

    def test_lookahead_and_preview(self):
        jobs = [Job(output=48) for _ in range(LOOKAHEAD)] + [Job()]
        self.assertEqual(self.select(*jobs), jobs)
        pool = SimpleNamespace(count=1024, pages=lambda length: length)
        gate = Admission("shadow", pool, 2, 64, Targets())
        with patch("inference_engine.providers.admission.perf_counter", return_value=10):
            gate.consider(jobs[0])
        self.assertEqual(gate.ahead(jobs[-1], jobs[:1], self.policy), [])
        self.assertEqual((jobs[0].bypasses, self.policy.promotions), (0, 0))
        self.assertFalse(self.policy.started_by_class)

    def test_actual_first_token_only(self):
        jobs = [Job(), Job(16, 48, 9), Job(80), Job(80, 48)]
        jobs[2].active = False
        for _ in range(2):
            self.policy.observe(jobs, [1, 1, 1, RuntimeError()])
        self.assertEqual(self.policy.started_by_class, {"interactive": 1, "decode": 1})
        self.assertEqual(self.policy.missed_by_class["decode"], 1)
        self.assertEqual(self.policy.first_misses, 1)
