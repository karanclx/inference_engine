import asyncio
import unittest
from unittest.mock import AsyncMock

from inference_engine import InferenceEngine, InferenceRequest, ModelRegistry, ModelSpec
from inference_engine.errors import EngineBusyError, InferenceTimeoutError, ProviderError
from inference_engine.provider import ProviderResult


class EngineTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        self.spec = ModelSpec("chat", "local", "llama3", 8)
        self.registry = ModelRegistry([self.spec])
        self.request = InferenceRequest("chat", "hello")
        self.provider = AsyncMock()
        self.provider.generate.return_value = ProviderResult("hi", "stop", {"tokens": 1})

    def engine(self, **options):
        return InferenceEngine(self.registry, {"local": self.provider}, **options)

    def test_config(self):
        for options in (
            {"timeout_seconds": float("nan")}, {"timeout_seconds": float("inf")},
            {"timeout_seconds": 0}, {"max_concurrency": 0}, {"max_concurrency": 1.2},
            {"max_queue_size": -1}, {"max_queue_size": True},
        ):
            with self.subTest(options=options), self.assertRaises(ValueError):
                self.engine(**options)

    async def test_request_and_response(self):
        response = await self.engine().infer(self.request)
        sent, model = self.provider.generate.await_args.args
        self.assertIs(model, self.spec)
        self.assertEqual(sent.max_tokens, 8)
        self.assertIsNone(self.request.max_tokens)
        self.assertEqual(response.request_id, self.request.request_id)
        self.assertEqual((response.model, response.provider), ("chat", "local"))
        self.assertEqual(response.output, "hi")
        self.assertEqual(response.usage, {"tokens": 1})
        self.assertGreaterEqual(response.latency_ms, 0)

    async def test_preflight(self):
        with self.assertRaises(ValueError):
            await self.engine().infer(InferenceRequest("chat", "hi", max_tokens=9))
        with self.assertRaises(ProviderError):
            await InferenceEngine(self.registry, {}).infer(self.request)
        self.provider.generate.assert_not_awaited()

    async def test_provider_failure_and_recovery(self):
        engine = self.engine(max_concurrency=1, max_queue_size=0)
        for error in (RuntimeError("secret"), ProviderError("secret")):
            self.provider.generate.side_effect = error
            with self.assertRaises(ProviderError) as caught:
                await engine.infer(self.request)
            self.assertIs(caught.exception.__cause__, error)
            self.assertNotIn("secret", str(caught.exception))
        self.provider.generate.side_effect = None
        await engine.infer(self.request)

    async def test_bad_result(self):
        self.provider.generate.return_value = None
        with self.assertRaises(ProviderError):
            await self.engine().infer(self.request)
        with self.assertRaises(ValueError):
            ProviderResult("hi", usage={"count": -1})

    async def test_overload_and_cancellation(self):
        entered = asyncio.Event()
        release = asyncio.Event()

        async def generate(request, model):
            entered.set()
            await release.wait()
            return ProviderResult("done")

        self.provider.generate.side_effect = generate
        engine = self.engine(max_concurrency=1, max_queue_size=1)
        active = asyncio.create_task(engine.infer(self.request))
        await asyncio.wait_for(entered.wait(), 1)
        queued = asyncio.create_task(engine.infer(self.request))
        await asyncio.sleep(0)
        with self.assertRaises(EngineBusyError):
            await engine.infer(self.request)
        self.provider.generate.assert_awaited_once()
        for task in (queued, active):
            task.cancel()
            with self.assertRaises(asyncio.CancelledError):
                await task
        release.set()
        await engine.infer(self.request)

    async def test_deadline_includes_queue(self):
        engine = self.engine(max_concurrency=1, timeout_seconds=0.02)
        # Hold the permit independently so another request's timer cannot free it.
        async with engine._capacity:
            with self.assertRaises(InferenceTimeoutError):
                await asyncio.wait_for(engine.infer(self.request), 1)
        self.provider.generate.assert_not_awaited()
        await engine.infer(self.request)

    async def test_provider_timeout(self):
        async def blocked(request, model):
            await asyncio.Event().wait()

        self.provider.generate.side_effect = blocked
        with self.assertRaises(InferenceTimeoutError):
            await self.engine(timeout_seconds=0.02).infer(self.request)

    async def test_burst_drains_in_bounded_waves(self):
        active = peak = 0

        async def generate(request, model):
            nonlocal active, peak
            active += 1
            peak = max(peak, active)
            try:
                await asyncio.sleep(0)
                return ProviderResult(request.prompt)
            finally:
                active -= 1

        self.provider.generate.side_effect = generate
        engine = self.engine(max_concurrency=4, max_queue_size=12)
        for _ in range(3):
            results = await asyncio.gather(
                *(engine.infer(InferenceRequest("chat", str(i))) for i in range(100)),
                return_exceptions=True,
            )
            self.assertEqual(sum(isinstance(r, EngineBusyError) for r in results), 84)
            for i, response in enumerate(results[:16]):
                self.assertEqual(response.output, str(i))
                self.assertLessEqual(0, response.queue_ms)
                self.assertLessEqual(response.queue_ms, response.latency_ms)
            self.assertEqual((active, peak), (0, 4))
