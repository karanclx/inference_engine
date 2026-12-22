import asyncio
import json
import unittest
from importlib.util import find_spec

if find_spec("httpx") is None:
    raise unittest.SkipTest("install the ollama extra for adapter tests")

import httpx

from inference_engine import InferenceEngine, InferenceRequest, ModelRegistry, ModelSpec
from inference_engine.errors import InferenceTimeoutError, ProviderError
from inference_engine.providers.ollama import OllamaProvider


class OllamaTests(unittest.IsolatedAsyncioTestCase):
    async def infer(self, handler, **options):
        async with httpx.AsyncClient(
            base_url="http://local.test", transport=httpx.MockTransport(handler)
        ) as client:
            engine = InferenceEngine(
                ModelRegistry([ModelSpec("chat", "local", "llama3", 32)]),
                {"local": OllamaProvider(client)},
            )
            return await engine.infer(InferenceRequest("chat", "hello", **options))

    async def test_wire_format(self):
        seen = []

        def handle(request):
            seen.append((request.method, request.url.path, json.loads(request.content)))
            return httpx.Response(200, json={
                "response": "hi", "done": True, "done_reason": "length",
                "prompt_eval_count": 5, "eval_count": 1,
            })

        response = await self.infer(handle, max_tokens=1, temperature=0, metadata={"x": "y"})
        self.assertEqual(seen, [("POST", "/api/generate", {
            "model": "llama3", "prompt": "hello", "stream": False,
            "options": {"temperature": 0, "num_predict": 1},
        })])
        self.assertEqual(response.output, "hi")
        self.assertEqual(response.finish_reason, "length")
        self.assertEqual(response.usage, {"prompt_tokens": 5, "completion_tokens": 1})
        await self.infer(handle)
        self.assertEqual(seen[-1][2]["options"], {"num_predict": 32})

    async def test_invalid_responses(self):
        for response in (
            httpx.Response(500, text="private error"),
            httpx.Response(200, text="invalid JSON"),
            httpx.Response(200, json={"done": False, "response": "partial"}),
            httpx.Response(200, json={"done": True, "response": None}),
            httpx.Response(200, json={"done": True, "response": "", "eval_count": -1}),
        ):
            with self.subTest(response=response), self.assertRaisesRegex(
                ProviderError, "^provider request failed$"
            ):
                await self.infer(lambda request: response)

    async def test_client_timeout(self):
        def handle(request):
            raise httpx.ReadTimeout("private details")

        with self.assertRaises(InferenceTimeoutError):
            await self.infer(handle)


class Records(httpx.AsyncByteStream):
    def __init__(self, *parts):
        self.parts = parts
        self.closed = False

    async def __aiter__(self):
        for part in self.parts:
            if isinstance(part, Exception):
                raise part
            yield part

    async def aclose(self):
        self.closed = True


class OllamaStreamTests(unittest.IsolatedAsyncioTestCase):
    async def collect(self, records, status=200):
        self.events = []

        def handle(request):
            self.sent = json.loads(request.content)
            return httpx.Response(status, stream=records)

        async with httpx.AsyncClient(
            base_url="http://local.test", transport=httpx.MockTransport(handle)
        ) as client:
            engine = InferenceEngine(
                ModelRegistry([ModelSpec("chat", "local", "llama3", 32)]),
                {"local": OllamaProvider(client)},
            )
            async with engine.stream(InferenceRequest("chat", "hi", temperature=0)) as stream:
                async for event in stream:
                    self.events.append(event)

    async def test_split_utf8_and_terminal_text(self):
        records = Records(
            b'\n{"response":"caf\xc3',
            b'\xa9","done":false}\n{"response":"","done":false}\n',
            b'{"response":"!","done":true,"done_reason":"length",'
            b'"eval_count":4,"eval_duration":100000000,"prompt_eval_count":8}',
        )
        await self.collect(records)
        self.assertTrue(records.closed)
        self.assertEqual(self.sent, {
            "model": "llama3", "prompt": "hi", "stream": True,
            "options": {"num_predict": 32, "temperature": 0},
        })
        first, last = self.events
        self.assertEqual(first.delta + last.delta, "café!")
        self.assertEqual(last.finish_reason, "length")
        self.assertEqual(last.usage, {"completion_tokens": 4, "prompt_tokens": 8})
        self.assertEqual(last.decode_tokens_per_second, 40)
        self.assertEqual(last.tpot_ms, (last.elapsed_ms - first.elapsed_ms) / 3)

    async def test_bad_streams(self):
        for tail in (
            b'', b'{bad json}', b'{"error":"private"}',
            b'{"done":1,"response":"bad"}',
            b'{"done":true,"response":"","eval_duration":-1}',
        ):
            records = Records(b'{"response":"partial","done":false}\n', tail)
            with self.subTest(tail=tail), self.assertRaisesRegex(
                ProviderError, "^provider request failed$"
            ):
                await self.collect(records)
            self.assertTrue(records.closed)
            self.assertEqual([e.delta for e in self.events], ["partial"])

    async def test_read_timeout(self):
        records = Records(httpx.ReadTimeout("private"))
        with self.assertRaises(InferenceTimeoutError):
            await self.collect(records)
        self.assertTrue(records.closed)

    async def test_http_error(self):
        records = Records(b"private")
        with self.assertRaisesRegex(ProviderError, "^provider request failed$"):
            await self.collect(records, 503)
        self.assertTrue(records.closed)

    async def test_early_exit_closes_live_http_body(self):
        class OpenBody(Records):
            async def __aiter__(self):
                yield b'{"response":"first","done":false}\n'
                await asyncio.Event().wait()

        body = OpenBody()
        transport = httpx.MockTransport(lambda request: httpx.Response(200, stream=body))
        async with httpx.AsyncClient(base_url="http://local.test", transport=transport) as client:
            engine = InferenceEngine(
                ModelRegistry([ModelSpec("chat", "local", "llama3")]),
                {"local": OllamaProvider(client)},
            )
            async with engine.stream(InferenceRequest("chat", "hi")) as stream:
                first = await asyncio.wait_for(anext(stream), 1)
                self.assertEqual(first.delta, "first")
                self.assertFalse(body.closed)
            self.assertTrue(body.closed)
            self.assertFalse(client.is_closed)
