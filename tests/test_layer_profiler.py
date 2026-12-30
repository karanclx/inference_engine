"""Model-local capture, phase attribution and numerical parity on a tiny decoder."""

from importlib.util import find_spec
import json
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

if not find_spec("torch") or not find_spec("transformers"):
    raise unittest.SkipTest("install the pytorch extra")

import torch

from inference_engine.kv_cache import StaticKVCache
from inference_engine.layer_profiler import LayerProfiler
from inference_engine.llama import LlamaDecoder, LlamaSpec
from inference_engine.paged_cache import PagePool, PagedKVCache
from inference_engine.profile_report import export, host_trace, summarize


class ProfilerTests(unittest.TestCase):
    def setUp(self):
        spec = LlamaSpec(37, 32, 64, 3, 4, 2, 256, 8, 1e-6, 10000, True, 1)
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(52)
            self.model = LlamaDecoder(spec).eval().requires_grad_(False)

    def run_static(self):
        cache = StaticKVCache(self.model, 8)
        return [self.model(torch.tensor([ids]), use_cache=True, past_key_values=cache).logits
                for ids in ([1, 2, 3], [4], [5], [6], [7])]

    def test_parity_and_accounting(self):
        baseline = self.run_static()
        with LayerProfiler(self.model) as capture:
            actual = self.run_static()
        for a, b in zip(actual, baseline, strict=True):
            torch.testing.assert_close(a, b, rtol=0, atol=0)
        report = capture.report
        self.assertEqual(report["seen"], {"prefill": 1, "decode": 4})
        self.assertEqual([s["max_context_before"] for s in report["samples"]], [0, 3, 4, 5, 6])
        for phase, clocks in summarize(report).items():
            self.assertEqual(set(clocks), {"host_ms"})
            stat = clocks["host_ms"]
            self.assertEqual(len(stat["layers"]), 3)
            self.assertEqual(stat["count"], 1 if phase == "prefill" else 4)
            self.assertAlmostEqual(sum(stat["components"].values()), stat["mean"])
            for row in stat["layers"]:
                self.assertEqual(set(row), {"input_norm", "qkv_rope", "attention",
                                            "kv_update", "residual_norm", "gate_up",
                                            "swiglu", "down_residual"})
                self.assertTrue(all(v >= 0 for v in row.values()))
        self.assertFalse(capture.completed)
        self.assertIsNone(self.model._profiler)

    def test_budget_and_stride_per_phase(self):
        with LayerProfiler(self.model, steps=2, skip=1, every=2) as p:
            for _ in range(5):
                self.run_static()
        self.assertEqual(p.report["seen"], {"prefill": 5, "decode": 20})
        for phase in p.report["seen"]:
            self.assertEqual([s["index"] for s in p.report["samples"] if s["phase"] == phase], [1, 3])

    def test_single_token_prefill_and_final_chunk(self):
        pool = PagePool(self.model, 16, 4, kv_cache_dtype="int8")
        cache = PagedKVCache(pool, [4], chunked=True)
        with LayerProfiler(self.model) as p:
            for ids in ([1, 2, 3], [4], [5]):
                self.model(torch.tensor([ids]), use_cache=True, past_key_values=cache)
        self.assertEqual([s["phase"] for s in p.report["samples"]], ["prefill", "prefill", "decode"])
        self.assertEqual(p.report["samples"][0]["kv_reserved_bytes"], pool.reserved_bytes)
        cache.close()

    def test_mixed_prefix_hits_count_real_tokens(self):
        pool = PagePool(self.model, 24, 4, prefix_cache=True)
        ids = [1, 2, 3, 4, 5]
        with LayerProfiler(self.model) as p:
            for rows in ([ids], [ids, [2, 3, 4]]):
                cache = PagedKVCache(pool, list(map(len, rows)))
                suffixes = cache.match(rows)
                width = max(map(len, suffixes))
                x = torch.tensor([[0] * (width - len(row)) + row for row in suffixes])
                self.model(x, use_cache=True, past_key_values=cache)
                cache.close()
        step = p.report["samples"][-1]
        self.assertEqual((step["batch"], step["width"], step["tokens"]), (2, 3, 4))

    def test_no_partial_forward_and_scope_cleanup(self):
        for options in (dict(steps=0), dict(skip=-1), dict(every=False)):
            with self.assertRaises(ValueError):
                LayerProfiler(self.model, **options)
        with self.assertRaisesRegex(RuntimeError, "abort"):
            with LayerProfiler(self.model) as p:
                with self.assertRaises(RuntimeError):
                    with LayerProfiler(self.model):
                        pass
                with patch.object(self.model.layers[1], "forward", side_effect=RuntimeError("abort")):
                    self.model(torch.tensor([[1]]))
        self.assertEqual(p.report["samples"], [])
        self.assertIsNone(self.model._profiler)
        with patch("inference_engine.layer_profiler._event", side_effect=AssertionError):
            self.run_static()

    def test_export_and_trace(self):
        with LayerProfiler(self.model) as p:
            first = self.model(torch.tensor([[2]]), use_cache=True)
            self.model(torch.tensor([[3]]), use_cache=True, past_key_values=first.past_key_values)
        with TemporaryDirectory() as d:
            path = export(p.report, d)
            self.assertNotEqual(path, export(p.report, d))
            self.assertIn("Transformer blocks", (path / "index.html").read_text())
            self.assertEqual(json.loads((path / "profile.json").read_text()), p.report)
            events = json.loads((path / "trace.json").read_text())["traceEvents"]
            self.assertEqual(events, list(host_trace(p.report)))
            self.assertTrue(all(e["dur"] >= 0 for e in events))
            self.assertEqual({e["cat"] for e in events}, {"prefill", "decode"})
            self.assertNotIn("input_ids", json.dumps(p.report))

    def test_gpu_timing_resolved_only_on_exit(self):
        calls = []

        case = self

        class Event:
            def synchronize(self):
                calls.append("sync")

            def elapsed_time(self, other):
                case.assertTrue(calls)
                return .125

        with patch("inference_engine.layer_profiler._event", side_effect=lambda device: Event()):
            with LayerProfiler(self.model, steps=1) as p:
                self.run_static()
                self.assertEqual(calls, [])
        self.assertEqual(calls, ["sync", "sync"])
        self.assertEqual(summarize(p.report)["decode"]["device_ms"]["components"]["attention"], .375)
