"""Offline checks for engine lifecycle accounting and the Prometheus endpoint."""

import asyncio
import unittest
from importlib.util import find_spec
from types import SimpleNamespace

if not find_spec("prometheus_client") or not find_spec("aiohttp"):
    raise unittest.SkipTest("install the server extra")

from aiohttp.test_utils import TestClient, TestServer
from prometheus_client.parser import text_string_to_metric_families

from inference_engine import InferenceEngine, InferenceRequest, ModelRegistry, ModelSpec
from inference_engine.errors import EngineBusyError, InferenceTimeoutError, PromptLimitError, ProviderError
from inference_engine.http_api import create_app
from inference_engine.metrics import ServingMetrics
from inference_engine.provider import ProviderResult
from inference_engine.server import arguments, build_engine


class Local:
    async def generate(self, request, model):
        if request.prompt == "block":
            await asyncio.Event().wait()
        if request.prompt == "invalid":
            raise PromptLimitError()
        return ProviderResult("answer", usage={"prompt_tokens": 3, "completion_tokens": 2})

    async def stream(self, request, model):
        yield ""
        yield "a"
        if request.prompt == "fail":
            raise RuntimeError("private detail")
        if request.prompt == "block":
            await asyncio.Event().wait()
        yield await self.generate(request, model)


class MetricsTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        self.metrics = ServingMetrics()
        self.model = ModelSpec("local", "native", "private-model", 32)
        self.engine = InferenceEngine(ModelRegistry([self.model]), {"native": Local()},
                                      max_concurrency=1, max_queue_size=1, metrics=self.metrics)

    def value(self, name, **labels):
        return self.metrics.registry.get_sample_value("inference_" + name, labels)

    async def test_scrape_and_stream_failure_after_headers(self):
        app = create_app(self.engine, self.model, api_key="secret")
        async with TestClient(TestServer(app), headers={"Authorization": "Bearer secret"}) as client:
            denied = await client.get("/metrics", headers={"Authorization": "Bearer bad"})
            self.assertEqual(denied.status, 401)
            for prompt, stream in [("private prompt", False), ("ok", True), ("fail", True)]:
                response = await client.post("/v1/completions", json=dict(
                    model="local", prompt=prompt, stream=stream))
                self.assertEqual(response.status, 200)
                await response.read()
            response = await client.get("/metrics")
            self.assertEqual(response.content_type, "text/plain")
            body = await response.text()
            for word in ("private", "secret", "answer", "cmpl-"):
                self.assertNotIn(word, body)
            self.assertTrue(list(text_string_to_metric_families(body)))
        self.assertEqual(self.value("requests_total", outcome="success"), 2)
        self.assertEqual(self.value("requests_total", outcome="error"), 1)
        self.assertEqual(self.value("prompt_tokens_total"), 6)
        self.assertEqual(self.value("generated_tokens_total"), 4)
        self.assertEqual(self.value("first_text_seconds_count"), 2)
        self.assertEqual(self.value("request_seconds_count"), 2)
        self.assertEqual(self.value("queue_seconds_count"), 3)

    async def test_cancel_waiting_and_active(self):
        request = InferenceRequest("local", "block")
        async with self.engine.stream(request) as events:
            await anext(events)
            waiting = asyncio.create_task(self.engine.infer(request))
            await asyncio.sleep(0)
            self.assertEqual(self.value("requests_active"), 1)
            self.assertEqual(self.value("requests_waiting"), 1)
            with self.assertRaises(EngineBusyError):
                await self.engine.infer(request)
            waiting.cancel()
            with self.assertRaises(asyncio.CancelledError):
                await waiting
        self.assertEqual(self.value("requests_active"), 0)
        self.assertEqual(self.value("requests_waiting"), 0)
        self.assertEqual(self.value("requests_total", outcome="cancelled"), 2)
        self.assertEqual(self.value("requests_total", outcome="busy"), 1)
        self.assertEqual(self.value("queue_seconds_count"), 1)

    async def test_timeout_and_invalid_budget(self):
        engine = InferenceEngine(ModelRegistry([self.model]), {"native": Local()},
                                 timeout_seconds=.02, metrics=self.metrics)
        with self.assertRaises(InferenceTimeoutError):
            await engine.infer(InferenceRequest("local", "block"))
        with self.assertRaises(ProviderError):
            await engine.infer(InferenceRequest("local", "invalid"))
        self.assertEqual(self.value("requests_total", outcome="timeout"), 1)
        self.assertEqual(self.value("requests_total", outcome="invalid"), 1)
        self.assertEqual(self.value("requests_active"), 0)
        self.assertEqual(self.value("request_seconds_count"), 0)

    async def test_cli_opt_in_and_isolated_registries(self):
        for flags, status in [([], 404), (["--enable-metrics"], 200)]:
            engine, model, _ = build_engine(arguments(["--echo", *flags]))
            async with TestClient(TestServer(create_app(engine, model))) as client:
                response = await client.get("/metrics")
                self.assertEqual(response.status, status)
                self.assertNotIn("inference_kv_pages", await response.text())

    def test_scrape_reads_live_scheduler_state(self):
        prefix = SimpleNamespace(requests=5, hits=3, reused_tokens=48, evictions=1)
        pool = SimpleNamespace(count=8, available=6, reserved_bytes=1024, prefix=prefix)
        provider = SimpleNamespace(pool=pool, preemptions=2, recomputed_tokens=9, prefix_promotions=4)
        self.metrics = ServingMetrics(provider)
        self.assertEqual(self.value("kv_available_pages"), 6)
        pool.available = 8
        self.assertEqual(self.value("kv_available_pages"), 8)
        self.assertEqual(self.value("prefix_hits_total"), 3)
        self.assertEqual(self.value("prefix_promotions_total"), 4)
        self.assertEqual(self.value("preemptions_total"), 2)

    def test_simulation_config_and_metrics(self):
        from contextlib import redirect_stderr
        import io
        from inference_engine.providers.admission import Admission
        from inference_engine.scheduling_cost import SchedulingCost

        flags = ["--schedule-policy", "cache-workload", "--prefix-cache", "--calibrate-scheduler",
                 "--step-tokens", "64", "--simulate-batches", "--admission-control", "shadow"]
        args = arguments(flags)
        self.assertTrue(args.simulate_batches)
        for invalid in (flags[:-2], flags + ["--preempt"], flags[:3] + flags[4:], flags[:4] + flags[6:]):
            with self.assertRaises(SystemExit), redirect_stderr(io.StringIO()):
                arguments(invalid)
        pool = SimpleNamespace(count=8, available=6, reserved_bytes=1024, prefix=None)
        gate = Admission("shadow", pool, 2, 64, args.slo_targets, costs=SchedulingCost(16, 64), simulate=True)
        gate.simulator.calls = 7
        gate.simulator.finish("bulk", 8, 16)
        self.metrics = ServingMetrics(SimpleNamespace(
            pool=pool, preemptions=0, recomputed_tokens=0, admission=gate))
        self.assertEqual(self.value("simulation_calls_total"), 7)
        self.assertEqual(self.value("simulation_output_fraction", workload="bulk"), .5)

    def test_scheduler_calibration_metrics_and_flags(self):
        from contextlib import redirect_stderr
        import io
        from inference_engine.scheduling_cost import SchedulingCost

        self.assertFalse(arguments([]).calibrate_scheduler)
        with self.assertRaises(SystemExit), redirect_stderr(io.StringIO()):
            arguments(["--calibrate-scheduler"])
        flags = ["--schedule-policy", "cache-workload", "--prefix-cache", "--calibrate-scheduler"]
        self.assertTrue(arguments(flags).calibrate_scheduler)
        costs = SchedulingCost(8, 32, {1: {16: 23}}, {1: {16: 9}}, startup_ms=250)
        pool = SimpleNamespace(count=8, available=6, reserved_bytes=1024, prefix=None)
        self.metrics = ServingMetrics(SimpleNamespace(
            pool=pool, preemptions=0, recomputed_tokens=0, scheduling_cost=costs))
        self.assertEqual(self.value("calibration_startup_ms"), 250)
        self.assertEqual(self.value("calibration_forward_ms", phase="decode", batch="1", tokens="16"), 9)

    def test_cache_workload_requires_prefix_and_reports_discounts(self):
        from contextlib import redirect_stderr
        import io
        from inference_engine.providers.cache_workload import CacheWorkloadPolicy

        flags = ["--schedule-policy", "cache-workload", "--admission-control", "shadow",
                 "--adaptive-min-rows", "1"]
        with self.assertRaises(SystemExit), redirect_stderr(io.StringIO()):
            arguments(flags)
        args = arguments(flags + ["--prefix-cache"])
        self.assertEqual(args.schedule_policy, "cache-workload")
        pool = SimpleNamespace(count=8, available=6, reserved_bytes=1024, prefix=None)
        policy = CacheWorkloadPolicy(args.slo_targets, 64, pool)
        policy.discounts = 3
        self.metrics = ServingMetrics(SimpleNamespace(
            pool=pool, preemptions=0, recomputed_tokens=0, slo=policy))
        self.assertEqual(self.value("cache_rank_discounts_total"), 3)

    def test_workload_flags_and_metrics(self):
        from contextlib import redirect_stderr
        import io
        from inference_engine.providers.workload import WorkloadPolicy

        flags = ["--schedule-policy", "workload", "--admission-control", "shadow",
                 "--adaptive-min-rows", "2"]
        args = arguments(flags)
        self.assertEqual(args.schedule_policy, "workload")
        with self.assertRaises(SystemExit), redirect_stderr(io.StringIO()):
            arguments(flags + ["--echo"])
        policy = WorkloadPolicy(args.slo_targets, 64)
        pool = SimpleNamespace(count=8, available=6, reserved_bytes=1024, prefix=None)
        self.metrics = ServingMetrics(SimpleNamespace(
            pool=pool, preemptions=0, recomputed_tokens=0, slo=policy))
        policy.first_token(SimpleNamespace(row=SimpleNamespace(ids=range(90), limit=8)), True)
        self.assertEqual(self.value("workload_first_total", workload="prefill"), 1)
        self.assertEqual(self.value("workload_first_misses_total", workload="prefill"), 1)
        self.assertEqual(self.value("workload_first_total", workload="interactive"), 0)

    def test_adaptive_limits_and_change_reasons(self):
        from contextlib import redirect_stderr
        import io
        from inference_engine.providers.concurrency import AdaptiveConcurrency

        self.assertIsNone(arguments([]).adaptive_min_rows)
        valid = ["--schedule-policy", "slo", "--adaptive-min-rows", "2"]
        self.assertEqual(arguments(valid).adaptive_min_rows, 2)
        for flags in (valid[2:], valid + ["--slots", "1"], valid + ["--step-tokens", "1"],
                      valid + ["--batch-size", "1"], valid[:-1] + ["0"]):
            with self.assertRaises(SystemExit), redirect_stderr(io.StringIO()):
                arguments(flags)
        control = AdaptiveConcurrency(4, 2, 100)
        pool = SimpleNamespace(count=8, available=6, reserved_bytes=1024, prefix=None)
        self.metrics = ServingMetrics(SimpleNamespace(
            pool=pool, preemptions=0, recomputed_tokens=0, concurrency=control))
        for _ in range(8):
            control.observe(gap=120, width=4, queued=True, available=6, pages=8, preemptions=0)
        self.assertEqual(self.value("concurrency_limit"), 3)
        self.assertEqual(self.value("concurrency_changes_total", reason="gap"), 1)

    def test_admission_metrics_and_arguments(self):
        from inference_engine.providers.admission import Admission
        from inference_engine.slo import Targets

        for flags in (["--admission-control", "enforce"], ["--admission-kv-waves", "nan"],
                      ["--admission-min-success", "0"]):
            with self.assertRaises(SystemExit):
                arguments(flags)
        pool = SimpleNamespace(count=8, available=6, reserved_bytes=1024, prefix=None)
        gate = Admission("enforce", pool, 2, 64, Targets())
        gate.decisions["reject", "expired"] = 1
        self.metrics = ServingMetrics(SimpleNamespace(
            pool=pool, preemptions=0, recomputed_tokens=0, admission=gate))
        self.assertEqual(self.value("admission_decisions_total", action="reject", reason="expired"), 1)
        self.assertEqual(self.value("admission_pages"), 0)

    def test_slo_metrics_and_arguments(self):
        from contextlib import redirect_stderr
        import io
        from inference_engine.providers.slo_policy import SLOPolicy

        args = arguments(["--schedule-policy", "slo", "--step-tokens", "32", "--slo-ttft-ms", "120"])
        policy = SLOPolicy(args.slo_targets, args.step_tokens)
        self.assertEqual(policy.targets.first_ms, 120)
        pool = SimpleNamespace(count=8, available=6, reserved_bytes=1024, prefix=None)
        provider = SimpleNamespace(pool=pool, preemptions=0, recomputed_tokens=0, slo=policy)
        self.metrics = ServingMetrics(provider)
        policy.promotions = 3
        self.assertEqual(self.value("slo_promotions_total"), 3)
        self.assertEqual(self.value("slo_prefill_budget"), 32)
        for flags in (["--echo"], ["--slo-ttft-ms", "nan"], ["--slo-gap-ms", "0"]):
            with self.assertRaises(SystemExit), redirect_stderr(io.StringIO()):
                arguments(["--schedule-policy", "slo", *flags])

    def test_cpu_tier_counters_and_cli(self):
        args = arguments(["--prefix-cache", "--cpu-kv-tokens", "128"])
        self.assertEqual(args.cpu_kv_tokens, 128)
        args = arguments(["--step-tokens", "8", "--preempt", "--cpu-kv-tokens", "16"])
        self.assertFalse(args.prefix_cache)
        host = SimpleNamespace(count=8, free=[0], reserved_bytes=4096, written=12, restored=4,
                               hits=2, snapshots=1, resumes=1, fallbacks=0,
                               prefix=SimpleNamespace(edges={1: 2, 2: 3}, evictions=5))
        pool = SimpleNamespace(count=4, available=2, reserved_bytes=2048, host=host, prefix=None)
        self.metrics = ServingMetrics(SimpleNamespace(pool=pool, preemptions=1, recomputed_tokens=0))
        host.disk = SimpleNamespace(count=16, available=14, private_pages=2, page_bytes=256, prefix=host.prefix,
                                    written=5, read=2, hits=1, snapshots=1, resumes=0, errors=3)
        self.assertEqual(self.value("disk_kv_private_pages"), 2)
        self.assertEqual(self.value("disk_kv_capacity_bytes"), 4096)
        self.assertEqual(self.value("disk_kv_errors_total"), 3)
        host.disk.persistent = SimpleNamespace(recovered=6, rejected=1)
        self.assertEqual(self.value("disk_kv_recovered_pages"), 6)
        self.assertEqual(self.value("disk_kv_rejected_pages"), 1)
        host.disk.queue = SimpleNamespace(pending_pages=2, submitted=5, dropped=1, failed=0,
                                          prefetches=3, completed=2, waits=1)
        self.assertEqual(self.value("disk_kv_pending_pages"), 2)
        self.assertEqual(self.value("disk_kv_io_prefetches_total"), 3)
        self.assertEqual(self.value("cpu_kv_private_pages"), 5)
        self.assertEqual(self.value("cpu_kv_prefix_pages"), 2)
        self.assertEqual(self.value("cpu_kv_pages_restored_total"), 4)
        self.assertEqual(self.value("cpu_kv_reserved_bytes"), 4096)

    def test_metal_mlp_requires_native_fp16_or_int4_mps(self):
        from contextlib import redirect_stderr
        import io

        base = ["--metal-mlp", "--device", "mps", "--precision", "fp16"]
        self.assertTrue(arguments(base).metal_mlp)
        self.assertTrue(arguments(base[:-1] + ["int4"]).metal_mlp)
        for flags in (base + ["--echo"], base[:3], base[:-1] + ["int8"],
                      ["--metal-mlp", "--precision", "fp16"]):
            with self.assertRaises(SystemExit), redirect_stderr(io.StringIO()):
                arguments(flags)

    def test_execution_plan_cli(self):
        from contextlib import redirect_stderr
        import io

        base = ["--execution-plan", __file__, "--device", "mps", "--precision", "int4"]
        self.assertTrue(arguments(base).fuse_projections)
        for flags in (base + ["--step-tokens", "32"], base + ["--metal-mlp"],
                      base + ["--echo"], base + ["--attention", "metal"], base[:2]):
            with self.assertRaises(SystemExit), redirect_stderr(io.StringIO()):
                arguments(flags)

    def test_autotune_cli(self):
        from contextlib import redirect_stderr
        import io

        base = ["--autotune-mlp", "cache", "--device", "mps", "--precision", "int4"]
        self.assertEqual(arguments(base).autotune_mlp, "cache")
        for flags in (base + ["--echo"], base + ["--metal-mlp"], base[:2], base[:-1] + ["int8"]):
            with self.assertRaises(SystemExit), redirect_stderr(io.StringIO()):
                arguments(flags)

    def test_profiler_cli_requires_native_decoder_and_bounded_schedule(self):
        from contextlib import redirect_stderr
        import io

        for flags in (["--echo", "--profile-dir", "."], ["--profile-every", "2"],
                      ["--profile-dir", ".", "--profile-steps", "0"],
                      ["--profile-dir", ".", "--profile-skip", "-1"]):
            with self.assertRaises(SystemExit), redirect_stderr(io.StringIO()):
                arguments(flags)
        args = arguments(["--profile-dir", ".", "--profile-skip", "2", "--profile-every", "4"])
        self.assertEqual((args.profile_steps, args.profile_skip, args.profile_every), (8, 2, 4))

    def test_disk_flags(self):
        from contextlib import redirect_stderr
        import io

        base = ["--prefix-cache", "--cpu-kv-tokens", "32"]
        for flags in (["--disk-kv-tokens", "32"], base + ["--disk-kv-tokens", "3"],
                      base + ["--disk-kv-dir", "."], base + ["--disk-kv-tokens", "-16"]):
            with self.assertRaises(SystemExit), redirect_stderr(io.StringIO()):
                arguments(flags)
        args = arguments(base + ["--disk-kv-tokens", "64", "--disk-kv-dir", "."])
        self.assertEqual(args.disk_kv_tokens, 64)
        for flags in (base, base + ["--disk-kv-tokens", "64"],
                      ["--preempt", "--step-tokens", "32", "--cpu-kv-tokens", "32",
                       "--disk-kv-tokens", "64", "--disk-kv-dir", "."]):
            with self.assertRaises(SystemExit), redirect_stderr(io.StringIO()):
                arguments(flags + ["--persist-kv"])
        self.assertTrue(arguments(base + ["--disk-kv-tokens", "64", "--disk-kv-dir", ".",
                                          "--persist-kv"]).persist_kv)
        for flags in (base + ["--async-disk"], base + ["--disk-kv-tokens", "64", "--kv-prefetch"],
                      ["--step-tokens", "16", "--preempt", "--cpu-kv-tokens", "32",
                       "--disk-kv-tokens", "64", "--async-disk", "--kv-prefetch"]):
            with self.assertRaises(SystemExit), redirect_stderr(io.StringIO()):
                arguments(flags)
        args = arguments(base + ["--disk-kv-tokens", "64", "--async-disk", "--kv-prefetch"])
        self.assertTrue(args.kv_prefetch and args.async_disk)

    def test_transfer_flags_and_metrics(self):
        from contextlib import redirect_stderr
        import io

        for flags in (["--async-kv"], ["--offload-policy", "reuse"],
                      ["--cpu-kv-tokens", "16", "--prefix-cache", "--min-spill-tokens", "8"]):
            with self.assertRaises(SystemExit), redirect_stderr(io.StringIO()):
                arguments(flags)
        args = arguments(["--cpu-kv-tokens", "32", "--prefix-cache", "--async-kv",
                          "--offload-policy", "reuse", "--step-tokens", "8", "--preempt",
                          "--min-spill-tokens", "128"])
        self.assertTrue(args.async_kv)
        queue = SimpleNamespace(pending_pages=3, submitted=2, failed=1, stalls=0, dropped=0)
        host = SimpleNamespace(count=8, free=[0], reserved_bytes=4096, written=12, restored=4,
                               hits=2, snapshots=1, resumes=1, fallbacks=0, transfers=queue,
                               policy=SimpleNamespace(skipped_pages=12, skipped_snapshots=3),
                               prefix=SimpleNamespace(edges={1: 2, 2: 3}, evictions=5))
        pool = SimpleNamespace(count=4, available=2, reserved_bytes=2048, host=host, prefix=None)
        self.metrics = ServingMetrics(SimpleNamespace(pool=pool, preemptions=1, recomputed_tokens=0))
        self.assertEqual(self.value("cpu_kv_private_pages"), 2)
        self.assertEqual(self.value("cpu_kv_pending_pages"), 3)
        self.assertEqual(self.value("cpu_kv_backup_failed_total"), 1)
        args = arguments(["--cpu-kv-tokens", "32", "--prefix-cache", "--offload-policy", "adaptive"])
        self.assertEqual(args.offload_policy, "adaptive")
        host.policy.feedback = SimpleNamespace(prefill_ms=2, write_ms=1, read_ms=.5,
                                               demand=.25, probes=4, bypassed=7)
        self.assertEqual(self.value("cpu_kv_adaptive_demand"), .25)
        self.assertEqual(self.value("cpu_kv_adaptive_bypassed_total"), 7)
        self.assertEqual(self.value("cpu_kv_skipped_pages_total"), 12)
