"""Exercise the execution policy without requiring a GPU or model downloads."""

from importlib.util import find_spec
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

if find_spec("torch") is None or find_spec("transformers") is None:
    raise unittest.SkipTest("install PyTorch for execution tuning")

from inference_engine.execution_plan import Plan, SHAPES, export_plan, kernels, load_plan, schedules
from inference_engine.execution_tuning import cost, p95, tune


class PlanTests(unittest.TestCase):
    def test_grid_preserves_limits(self):
        self.assertEqual(len(kernels(4)), 9)
        self.assertEqual(len(schedules(Plan(), 4096)), 12)
        for plan in schedules(Plan(batch=3), 80):
            self.assertIn(plan.batch, (1, 3))
            self.assertEqual(plan.page, 16)
            self.assertIn(plan.step, (None, 64))
            self.assertEqual(plan.options(80)["max_batch_tokens"], 80)

    def test_export_reject_stale_or_malformed(self):
        key = dict(capacity=256, batch=4, gpu="M4")
        plan = Plan("metal", "auto", 2, 32, 64)
        choices = dict.fromkeys(SHAPES, "norm")
        with TemporaryDirectory() as folder:
            path = Path(folder) / "plan.json"
            valid = export_plan(key, plan, choices)
            path.write_text(json.dumps(valid))
            self.assertEqual(load_plan(path, key), (plan, choices))
            with self.assertRaisesRegex(ValueError, "mismatch"):
                load_plan(path, dict(key, gpu="M3"))
            for field, value in (("page", 7), ("batch", 16), ("step", 3),
                                 ("mlp", "missing"), ("attention", "cuda")):
                path.write_text(json.dumps(dict(valid, plan=dict(valid["plan"], **{field: value}))))
                with self.assertRaises(ValueError):
                    load_plan(path, key)
            for bad in ({}, dict(valid, choices={}), dict(valid, choices={"1x1": "unsafe"})):
                path.write_text(json.dumps(bad))
                with self.assertRaises(ValueError):
                    load_plan(path, key)

    def test_metrics_and_tradeoff(self):
        self.assertEqual(p95(list(range(1, 21))), 19)
        self.assertEqual(p95([]), 0)
        base = dict(tokens_s=100, ttft_ms=40, itl_ms=5)
        fast = dict(tokens_s=200, ttft_ms=160, itl_ms=10)
        self.assertLess(cost(fast, base, "throughput"), 1)
        self.assertGreater(cost(fast, base, "balanced"), 1)


class SweepTests(unittest.IsolatedAsyncioTestCase):
    async def test_reject_divergence_and_combine_kernel_and_scheduler(self):
        async def run(runner, plan, *args):
            score = {"metal": 500, "metal-decode": 150, "torch": 100}[plan.attention]
            score += 10 * (plan.mlp == "auto") + 20 * (plan.step == 64)
            score += 5 * (plan.page == 16) + 5 * (plan.batch == 4)
            return plan.attention != "metal", dict(tokens_s=score, ttft_ms=30, itl_ms=5)

        with patch("inference_engine.execution_tuning.replay", run):
            winner, report = await tune(None, {}, 256, 4, ["a"], 3, 3, "balanced")
        self.assertEqual(winner, Plan("metal-decode", "auto", 4, 16, 64))
        self.assertEqual(len(report["rejected"]), 3)
        self.assertTrue(all(len(item["trials"]) == 3 for item in report["candidates"]))

    async def test_noise_keeps_original_policy(self):
        async def run(runner, plan, *args):
            return "same", dict(tokens_s=100 + (plan.mlp == "packed"), ttft_ms=4, itl_ms=1)

        with patch("inference_engine.execution_tuning.replay", run):
            winner, _ = await tune(None, {}, 256, 4, ["a"], 3, 3, "throughput", "mlp")
        self.assertEqual(winner, Plan("metal-decode", "auto"))
