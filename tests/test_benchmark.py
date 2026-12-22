import asyncio
import unittest

from inference_engine import InferenceEngine, InferenceRequest, ModelRegistry, ModelSpec
from inference_engine.benchmark import Run, Sample, benchmark
from inference_engine.provider import ProviderResult
from inference_engine.providers.echo import EchoProvider


class MetricsTests(unittest.TestCase):
    def test_percentiles_and_wall_clock_rates(self):
        samples = tuple(Sample("ok", i, 1, completion_tokens=2) for i in range(1, 101))
        row = Run(4, 10, samples).summary(first_text_ms=1, latency_ms=90)
        self.assertEqual(row["latency_ms"], {"n": 100, "p50": 50, "p95": 95, "p99": 99})
        self.assertEqual(row["requests_per_second"], 10)
        self.assertEqual(row["goodput_per_second"], 9)
        self.assertEqual(row["output_tokens_per_second"], 20)

    def test_missing_fields_and_noncompletions(self):
        samples = (
            Sample("ok", 40, 10, completion_tokens=3),
            Sample("ok", 40, 11, completion_tokens=0),
            Sample("ok", 20),
            Sample("timeout", 999, 1),
            Sample("busy", 0),
        )
        row = Run(2, 2, samples).summary(first_text_ms=10, latency_ms=40)
        self.assertEqual(row["completed"], 3)
        self.assertEqual(row["met_targets"], 1)
        self.assertIsNone(row["output_tokens_per_second"])
        self.assertEqual(row["first_text_ms"]["n"], 2)
        self.assertEqual(row["latency_ms"]["p99"], 40)
        self.assertIsNone(row["tpot_ms"]["p50"])

    def test_targets(self):
        for bad in (0, -1, float("nan"), float("inf")):
            with self.assertRaises(ValueError):
                Run(1, 1, ()).summary(first_text_ms=bad, latency_ms=50)


class RunnerTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        self.request = InferenceRequest("chat", "hello")
        self.registry = ModelRegistry([ModelSpec("chat", "local", "test")])

    def engine(self, provider, **options):
        return InferenceEngine(self.registry, {"local": provider}, **options)

    async def test_workers_and_warmups(self):
        ids = set()
        active = peak = 0

        class Tracker(EchoProvider):
            async def stream(self, request, model):
                nonlocal active, peak
                ids.add(request.request_id)
                active += 1
                peak = max(peak, active)
                await asyncio.sleep(0)
                active -= 1
                yield "a"
                yield ProviderResult("b", usage={"completion_tokens": 2})

        run = await benchmark(
            self.engine(Tracker()), self.request, requests=7, concurrency=3, warmup=2
        )
        self.assertEqual((peak, len(ids), len(run.samples)), (3, 9, 7))
        row = run.summary(first_text_ms=500, latency_ms=3000)
        self.assertEqual(row["finish_reasons"], {"stop": 7})
        self.assertNotIn(self.request.request_id, ids)
        for sample in run.samples:
            self.assertEqual(sample.status, "ok")
            self.assertGreaterEqual(sample.latency_ms, sample.first_text_ms)
            self.assertEqual(sample.completion_tokens, 2)

    async def test_saturation(self):
        run = await benchmark(
            self.engine(EchoProvider(), max_concurrency=1, max_queue_size=0),
            self.request, requests=3, concurrency=3, warmup=0,
        )
        self.assertEqual(sorted(s.status for s in run.samples), ["busy", "busy", "ok"])

    async def test_partial_failure_and_failed_warmup(self):
        class Broken(EchoProvider):
            async def stream(self, request, model):
                yield "incomplete"
                raise RuntimeError("private")

        engine = self.engine(Broken())
        with self.assertRaisesRegex(RuntimeError, "warmup failed"):
            await benchmark(engine, self.request, requests=1, concurrency=1)
        run = await benchmark(engine, self.request, requests=2, concurrency=1, warmup=0)
        row = run.summary(first_text_ms=100, latency_ms=200)
        self.assertEqual(row["statuses"], {"provider_error": 2})
        self.assertEqual(row["goodput_per_second"], 0)
        self.assertIsNone(row["first_text_ms"]["p99"])

    async def test_timeout(self):
        class Slow(EchoProvider):
            async def stream(self, request, model):
                await asyncio.Event().wait()
                yield "late"

        run = await benchmark(
            self.engine(Slow(), timeout_seconds=0.02),
            self.request, requests=1, concurrency=1, warmup=0,
        )
        self.assertEqual(run.samples[0].status, "timeout")

    async def test_invalid_configuration(self):
        for requests, concurrency, warmup in [(0, 1, 1), (1, 0, 1), (1, 2, 0), (1, 1, -1)]:
            with self.assertRaises(ValueError):
                await benchmark(
                    self.engine(EchoProvider()), self.request, requests=requests,
                    concurrency=concurrency, warmup=warmup,
                )
