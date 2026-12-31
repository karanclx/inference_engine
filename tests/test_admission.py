"""Deterministic admission tests without a tokenizer, GPU or server."""

from types import SimpleNamespace
import unittest
from unittest.mock import patch

from inference_engine.errors import AdmissionRejected
from inference_engine.providers.admission import Admission
from inference_engine.slo import Targets


class Job:
    def __init__(self, prompt=8, limit=5, start=10):
        self.row = SimpleNamespace(ids=range(prompt), limit=limit)
        self.started = start
        self.bypasses = 0
        self.active = True
        self.last_token = None


class AdmissionTests(unittest.TestCase):
    def setUp(self):
        self.pool = SimpleNamespace(count=4, pages=lambda tokens: (tokens + 3) // 4)
        self.clock = self.enterContext(patch("inference_engine.providers.admission.perf_counter", return_value=10))
        self.gate = Admission("enforce", self.pool, 2, 8, Targets())

    def test_preview_preserves_scheduler_state(self):
        from inference_engine.providers.slo_policy import SLOPolicy

        policy = SLOPolicy(Targets(4, 500, 2000, 100), 8)
        bulk, short = Job(), Job(1, 2)
        self.gate.consider(bulk)
        with patch("inference_engine.providers.slo_policy.perf_counter", return_value=10):
            self.assertEqual(self.gate.ahead(short, [bulk], policy), [])
        self.assertEqual((bulk.bypasses, policy.promotions), (0, 0))

    def test_virtual_clock_reuses_slots_and_pages(self):
        first, second = Job(2, 3), Job(2, 7)
        self.gate.consider(first)
        self.gate.consider(second)
        # Two prefills take 7 ms each. One free slot requires two decode ticks.
        self.assertEqual(self.gate.forecast(1), 34)
        # Three requested pages require both jobs to finish.
        self.assertEqual(self.gate.forecast(3), 74)
        self.gate.release(first)
        self.assertEqual(self.gate.forecast(1), 7)
        self.gate.release(second)
        self.assertEqual(self.gate.pages, 0)

    def test_page_limit_excludes_rejected_work_and_recovers(self):
        first, second = Job(), Job()
        self.gate.consider(first)
        self.gate.consider(second)
        with self.assertRaises(AdmissionRejected) as error:
            self.gate.consider(Job())
        self.assertEqual(error.exception.reason, "kv_pressure")
        self.assertEqual(self.gate.pages, 6)
        self.gate.release(first)
        self.gate.release(first)
        self.gate.consider(Job())
        self.assertEqual(self.gate.pages, 6)

    def test_wait_and_safety_margin_count_against_deadline(self):
        self.gate.consider(Job())
        with self.assertRaises(AdmissionRejected) as error:
            self.gate.consider(Job(start=9.55))
        self.assertEqual(error.exception.reason, "deadline")
        self.gate.residuals["short"].extend([490] * 8)
        with self.assertRaises(AdmissionRejected):
            self.gate.consider(Job(start=9.58))
        self.assertEqual(self.gate.last_margin_ms, 125)

    def test_expired_and_idle_probe(self):
        with self.assertRaises(AdmissionRejected) as error:
            self.gate.consider(Job(start=9))
        self.assertEqual(error.exception.reason, "expired")
        self.gate.residuals["short"].extend([800] * 8)
        self.gate.consider(Job())
        self.assertEqual(len(self.gate.live), 1)

    def test_shadow_accepts_and_measures_false_positive(self):
        gate = Admission("shadow", self.pool, 1, None, Targets(), kv_waves=1)
        first, second = Job(), Job()
        gate.consider(first)
        gate.consider(second)
        self.assertEqual(gate.decisions["shadow", "kv_pressure"], 1)
        self.clock.return_value = 10.1
        gate.observe([second], [SimpleNamespace(completion_tokens=1)])
        self.assertEqual(gate.shadow_hits, 1)
        self.assertEqual(gate.live[second].prompt, 0)
        second.last_token = 10.1
        gate.observe([second], [SimpleNamespace(completion_tokens=3)])
        self.assertEqual(gate.live[second].decode, 2)
        self.assertEqual(gate.predictions, 1)

    def test_progress_and_outlier_clipping(self):
        job = Job()
        self.gate.consider(job)
        self.gate.record([job], 12, prefill_tokens=4)
        self.assertEqual(self.gate.live[job].prompt, 4)
        self.assertAlmostEqual(self.gate.prefill_ms, .7)
        self.gate.record([job], 10000)
        self.assertEqual(self.gate.decode_ms, 16)
        job.active = False
        self.gate.observe([job], [SimpleNamespace(completion_tokens=1)])
        self.assertEqual(self.gate.predictions, 0)

    def test_invalid_options(self):
        for options in (dict(kv_waves=.5), dict(kv_waves=float("nan")),
                        dict(min_success=0), dict(min_success=1.1)):
            with self.assertRaises(ValueError):
                Admission("shadow", self.pool, 2, 8, Targets(), **options)
