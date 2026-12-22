import asyncio
import unittest

from inference_engine import InferenceEngine, InferenceRequest, ModelRegistry, ModelSpec
from inference_engine.errors import EngineBusyError, InferenceTimeoutError, ProviderError
from inference_engine.provider import ProviderResult
from inference_engine.providers.echo import EchoProvider


class PausedProvider(EchoProvider):
    def __init__(self):
        self.closed = asyncio.Event()

    async def stream(self, request, model):
        try:
            yield "partial"
            await asyncio.Event().wait()
        finally:
            self.closed.set()


class StreamTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        self.request = InferenceRequest("chat", "hello")
        self.registry = ModelRegistry([ModelSpec("chat", "local", "demo", 8)])

    def engine(self, provider, timeout=1, queue=0):
        return InferenceEngine(
            self.registry, {"local": provider}, timeout_seconds=timeout,
            max_concurrency=1, max_queue_size=queue,
        )

    async def test_echo_matches_buffered(self):
        engine = self.engine(EchoProvider())
        async with engine.stream(self.request) as stream:
            events = [event async for event in stream]
        response = await engine.infer(self.request)
        self.assertEqual("".join(e.delta for e in events), response.output)
        self.assertEqual([e.done for e in events], [False, False, True])
        for event in events:
            self.assertEqual(event.request_id, self.request.request_id)
            self.assertEqual(event.first_text_ms, events[0].elapsed_ms)
            self.assertLessEqual(event.queue_ms, event.first_text_ms)
        self.assertIsNone(events[0].chunk_gap_ms)
        self.assertGreaterEqual(events[1].chunk_gap_ms, 0)
        self.assertIsNone(events[-1].tpot_ms)

    async def test_shared_capacity_and_break(self):
        provider = PausedProvider()
        engine = self.engine(provider)
        async with engine.stream(self.request) as stream:
            async for event in stream:
                self.assertEqual(event.delta, "partial")
                with self.assertRaises(EngineBusyError):
                    await engine.infer(self.request)
                with self.assertRaises(EngineBusyError):
                    async with engine.stream(self.request) as other:
                        await anext(other)
                break
        self.assertTrue(provider.closed.is_set())
        await engine.infer(self.request)

    async def test_consumer_cancel(self):
        provider = PausedProvider()
        engine = self.engine(provider)
        entered = asyncio.Event()

        async def consume():
            async with engine.stream(self.request) as stream:
                await anext(stream)
                entered.set()
                await anext(stream)

        task = asyncio.create_task(consume())
        await asyncio.wait_for(entered.wait(), 1)
        task.cancel()
        with self.assertRaises(asyncio.CancelledError):
            await task
        self.assertTrue(provider.closed.is_set())
        await engine.infer(self.request)

    async def test_deadline_does_not_cancel_consumer(self):
        provider = PausedProvider()
        engine = self.engine(provider, timeout=0.03)
        async with engine.stream(self.request) as stream:
            await anext(stream)
            await asyncio.wait_for(provider.closed.wait(), 1)
            await engine.infer(self.request)
            with self.assertRaises(InferenceTimeoutError):
                await anext(stream)

    async def test_queue_deadline(self):
        engine = self.engine(EchoProvider(), timeout=0.03)
        async with engine._capacity:
            async with engine.stream(self.request) as stream:
                with self.assertRaises(InferenceTimeoutError):
                    await asyncio.wait_for(anext(stream), 1)
        await engine.infer(self.request)

    async def test_backpressure(self):
        seen = []

        class Fast(EchoProvider):
            async def stream(self, request, model):
                for i in range(100):
                    seen.append(i)
                    yield str(i)
                yield ProviderResult("")

        engine = self.engine(Fast())
        async with engine.stream(self.request):
            await asyncio.sleep(0)
            # One queued event and one blocked write.
            self.assertEqual(seen, [0, 1])
        await engine.infer(self.request)

    async def test_unsupported(self):
        class Buffered:
            async def generate(self, request, model):
                return ProviderResult("ok")

        engine = self.engine(Buffered())
        with self.assertRaisesRegex(ProviderError, "does not support"):
            async with engine.stream(self.request):
                self.fail()
        await engine.infer(self.request)

    async def test_empty_generation(self):
        class Empty(EchoProvider):
            async def stream(self, request, model):
                yield ""
                yield ProviderResult("", usage={"completion_tokens": 0})

        async with self.engine(Empty()).stream(self.request) as stream:
            events = [event async for event in stream]
        self.assertEqual(len(events), 1)
        self.assertTrue(events[0].done)
        self.assertIsNone(events[0].first_text_ms)
        self.assertIsNone(events[0].tpot_ms)

    async def test_incomplete_generation(self):
        class Broken(EchoProvider):
            async def stream(self, request, model):
                yield "partial"

        async with self.engine(Broken()).stream(self.request) as stream:
            await anext(stream)
            with self.assertRaisesRegex(ProviderError, "^provider request failed$"):
                await anext(stream)

    async def test_stalled_reader_releases_capacity_before_next_read(self):
        closed = asyncio.Event()

        class Fast(EchoProvider):
            async def stream(self, request, model):
                try:
                    yield "buffered"
                    yield "blocked"
                finally:
                    closed.set()

        engine = self.engine(Fast(), timeout=0.04)
        async with engine.stream(self.request) as stream:
            await asyncio.wait_for(closed.wait(), 1)
            await engine.infer(self.request)
            self.assertEqual((await anext(stream)).delta, "buffered")
            with self.assertRaises(InferenceTimeoutError):
                await anext(stream)
