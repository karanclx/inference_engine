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
