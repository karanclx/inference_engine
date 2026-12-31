"""Exercise the API through loopback sockets without model downloads."""

import asyncio
import io
import json
import unittest
from importlib.util import find_spec
from unittest.mock import Mock

if find_spec("aiohttp") is None:
    raise unittest.SkipTest("install the server extra")

from aiohttp.test_utils import TestClient, TestServer

from inference_engine import InferenceEngine, ModelRegistry, ModelSpec
from inference_engine.errors import AdmissionRejected, ChoiceError, InvalidSchemaError, PromptLimitError
from inference_engine.http_api import create_app
from inference_engine.provider import ProviderResult
from inference_engine.server import arguments, build_engine
from inference_engine.text_generation import StopBuffer


class Local:
    def __init__(self):
        self.closed = asyncio.Event()
        self.waiting = asyncio.Event()

    async def generate(self, request, model):
        self.last_request = request
        if request.tool_plan:
            return ProviderResult('{"name":"lookup","arguments":{}}', "stop",
                                  {"prompt_tokens": 6, "completion_tokens": 8})
        if request.prompt == "shed":
            raise AdmissionRejected("deadline", 2)
        if request.prompt == "bad-choice":
            raise ChoiceError("private tokenizer details")
        if request.prompt == "limit":
            raise PromptLimitError("secret token count")
        return ProviderResult("hello 🪐", "length", {"prompt_tokens": 4, "completion_tokens": 2})

    async def stream(self, request, model):
        try:
            if request.tool_plan:
                yield '{"name":"look'
                if request.max_tokens == 1:
                    yield ProviderResult("", "length")
                else:
                    yield ProviderResult('up","arguments":{}}', "stop",
                                         {"prompt_tokens": 6, "completion_tokens": 8})
                return
            if request.prompt == "shed":
                raise AdmissionRejected("deadline", 2)
            if request.prompt == "bad-schema":
                raise InvalidSchemaError("private schema detail")
            if request.prompt == "fail":
                raise RuntimeError("secret")
            if request.prompt == "timeout":
                await asyncio.Event().wait()
            yield "hello"
            if request.prompt == "partial":
                raise RuntimeError("secret")
            if request.prompt == "block":
                self.waiting.set()
                await asyncio.Event().wait()
            yield ProviderResult(" 🪐", "length", {"prompt_tokens": 4, "completion_tokens": 2})
        finally:
            self.closed.set()


class ServerTests(unittest.IsolatedAsyncioTestCase):
    async def serve(self, *, key=None, timeout=5, tokenizer=None):
        self.provider = Local()
        model = ModelSpec("local", "native", "private-path", 32)
        engine = InferenceEngine(ModelRegistry([model]), {"native": self.provider},
                                 max_concurrency=1, max_queue_size=0, timeout_seconds=timeout)
        client = TestClient(TestServer(create_app(engine, model, api_key=key, tokenizer=tokenizer)))
        await client.start_server()
        self.addAsyncCleanup(client.close)
        return client

    def test_stop_across_chunks_and_unfinished_prefix(self):
        buf = StopBuffer(("STOP", "TOP", "END"))
        self.assertEqual(buf.push("abcST", None), ("abc", None))
        self.assertEqual(buf.push("OPmore", None), ("", "stop"))
        self.assertEqual(buf.push("text E", None), ("text ", None))
        self.assertEqual(buf.push("N", "length"), ("EN", "length"))
        self.assertEqual(buf.push("xENDSTOP", "length"), ("x", "stop"))

    async def test_retry_before_stream_headers(self):
        client = await self.serve()
        for stream in (False, True):
            response = await client.post("/v1/completions", json=dict(
                model="local", prompt="shed", stream=stream))
            self.assertEqual(response.status, 429)
            self.assertEqual(response.headers["Retry-After"], "2")
            self.assertEqual((await response.json())["error"]["code"], "admission_deadline")

    async def test_health_auth_and_models(self):
        client = await self.serve(key="abc")
        self.assertEqual((await client.get("/health")).status, 200)
        for headers in ({}, {"Authorization": "Bearer wrong"}):
            res = await client.get("/v1/models", headers=headers)
            self.assertEqual(res.status, 401)
            self.assertEqual((await res.json())["error"]["code"], "invalid_api_key")
        headers = {"Authorization": "Bearer abc"}
        listing = await (await client.get("/v1/models", headers=headers)).json()
        detail = await (await client.get("/v1/models/local", headers=headers)).json()
        self.assertEqual(listing["data"], [detail])
        self.assertEqual(detail["id"], "local")
        self.assertNotIn("private-path", str(detail))
        self.assertEqual((await client.get("/v1/models/no", headers=headers)).status, 404)

    async def test_stream_envelopes_and_final_text(self):
        client = await self.serve()
        for chat in (False, True):
            path = "/v1/chat/completions" if chat else "/v1/completions"
            fields = {"messages": [{"role": "user", "content": "hello"}]} if chat else {"prompt": "hi"}
            res = await client.post(path, json=dict(model="local", stream=True,
                                    stream_options={"include_usage": True}, **fields))
            self.assertEqual(res.content_type, "text/event-stream")
            frames = (await res.text()).strip().split("\n\n")
            self.assertEqual(frames.pop(), "data: [DONE]")
            chunks = [json.loads(s.removeprefix("data: ")) for s in frames]
            self.assertEqual({c["id"] for c in chunks}, {res.headers["X-Request-ID"]})
            self.assertEqual(chunks[-1]["choices"], [])
            self.assertEqual(chunks[-1]["usage"]["total_tokens"], 6)
            choices = [c["choices"][0] for c in chunks[:-1]]
            self.assertEqual(choices[-1]["finish_reason"], "length")
            if chat:
                self.assertEqual(choices[0]["delta"]["role"], "assistant")
                output = "".join(c["delta"].get("content", "") for c in choices)
            else:
                output = "".join(c["text"] for c in choices)
            self.assertEqual(output, "hello 🪐")

    async def test_bad_input(self):
        client = await self.serve()
        for change, status in [
            ({"prompt": []}, 400), ({"model": "missing"}, 404), ({"max_tokens": True}, 400),
            ({"temperature": -1}, 400), ({"max_tokens": 33}, 400), ({"stream": 1}, 400),
            ({"n": 2}, 400), ({"stream_options": {}}, 400), ({"tools": []}, 400),
            ({"prompt": "limit"}, 400),
        ]:
            body = {"model": "local", "prompt": "hi", **change}
            res = await client.post("/v1/completions", json=body)
            self.assertEqual(res.status, status)
            self.assertIn("error", await res.json())
            self.assertNotIn("secret", await res.text())
        for data, status in [(b"{", 400), (b"x" * 1_100_000, 413)]:
            res = await client.post("/v1/completions", data=io.BytesIO(data),
                                    headers={"Content-Type": "application/json"})
            self.assertEqual(res.status, status)
        for messages in ([], [{"role": "tool", "content": "abc"}], [{"role": "user"}]):
            res = await client.post("/v1/chat/completions", json=dict(model="local", messages=messages))
            self.assertEqual(res.status, 400)

    async def test_json_schema_formats_and_invalid_combinations(self):
        client = await self.serve(tokenizer=Mock(chat_template=None))
        schema = {"type": "object", "properties": {"ok": {"type": "boolean"}}}
        fmt = {"type": "json_schema", "json_schema": {
            "name": "result", "schema": schema, "strict": True,
        }}
        chat = dict(model="local", messages=[{"role": "user", "content": "hi"}])
        res = await client.post("/v1/chat/completions", json=dict(chat, response_format=fmt))
        self.assertEqual(res.status, 200)
        self.assertEqual(self.provider.last_request.json_schema, schema)
        body = dict(model="local", prompt="hi", structured_outputs={"json": schema})
        res = await client.post("/v1/completions", json=body)
        self.assertEqual(res.status, 200)
        self.assertEqual(self.provider.last_request.json_schema, schema)
        for change in ({"response_format": fmt}, {"stop": "}"},
                       {"structured_outputs": {"choice": ["a"], "json": schema}},
                       {"structured_outputs": {"json": None}},
                       {"structured_outputs": None, "response_format": {"type": "json_schema"}}):
            res = await client.post("/v1/completions", json={**body, **change})
            self.assertEqual(res.status, 400)
        res = await client.post("/v1/completions", json=dict(body, prompt="bad-schema", stream=True))
        self.assertEqual(res.status, 400)
        self.assertEqual((await res.json())["error"]["code"], "invalid_json_schema")
        self.assertNotIn("private", await res.text())

    async def test_choice_validation_and_errors(self):
        client = await self.serve(tokenizer=Mock(chat_template=None))
        body = dict(model="local", prompt="hi")
        for value in ({}, {"regex": "a"}, {"choice": []}, {"choice": [""]},
                      {"choice": ["a", "a"]}, {"choice": ["a", 1]}, {"choice": "a"},
                      {"choice": ["a" * 257]}, {"choice": list(map(str, range(65)))}):
            response = await client.post("/v1/completions", json=dict(body, structured_outputs=value))
            self.assertEqual(response.status, 400)
            self.assertEqual((await response.json())["error"]["param"], "structured_outputs")
        options = {"choice": ["yes", "no"]}
        for change in ({"stop": "s"}, {"prompt": "bad-choice"}):
            response = await client.post("/v1/completions", json={**body, **change,
                                                                "structured_outputs": options})
            self.assertEqual(response.status, 400)
            self.assertNotIn("private", await response.text())
        response = await client.post("/v1/chat/completions", json=dict(
            model="local", messages=[dict(role="user", content="hi")], structured_outputs=options))
        self.assertEqual(response.status, 200)
        self.assertEqual(self.provider.last_request.choices, ("yes", "no"))

    async def test_sampling_options_on_both_endpoints(self):
        client = await self.serve(tokenizer=Mock(chat_template=None))
        for path, inputs in (("completions", {"prompt": "hello"}),
                             ("chat/completions", {"messages": [{"role": "user", "content": "hi"}]})):
            body = dict(model="local", temperature=.8, seed=0, top_p=.9, top_k=50, **inputs)
            for key, value in (("top_k", False), ("seed", 2**63), ("top_p", 0)):
                response = await client.post("/v1/" + path, json={**body, key: value})
                self.assertEqual(response.status, 400)
                self.assertEqual((await response.json())["error"]["param"], key)
            response = await client.post("/v1/" + path, json=body)
            self.assertEqual(response.status, 200)
            req = self.provider.last_request
            self.assertEqual((req.temperature, req.seed, req.top_p, req.top_k), (.8, 0, .9, 50))

    async def test_template_and_output_limits(self):
        tokenizer = Mock(chat_template="available")
        tokenizer.apply_chat_template.return_value = "formatted"
        client = await self.serve(tokenizer=tokenizer)
        messages = [{"role": "user", "content": "hello"}]
        body = dict(model="local", messages=messages, max_completion_tokens=5)
        result = await (await client.post("/v1/chat/completions", json=body)).json()
        self.assertEqual(result["choices"][0]["message"]["content"], "hello 🪐")
        tokenizer.apply_chat_template.assert_called_once_with(
            messages, tokenize=False, add_generation_prompt=True
        )
        res = await client.post("/v1/chat/completions", json=dict(body, max_tokens=7))
        self.assertEqual(res.status, 400)

    async def test_errors_before_and_after_headers(self):
        client = await self.serve(timeout=0.1)
        for prompt, status in (("fail", 500), ("timeout", 504), ("partial", 200)):
            res = await client.post("/v1/completions", json=dict(model="local", prompt=prompt, stream=True))
            self.assertEqual(res.status, status)
            data = await res.text()
            self.assertNotIn("secret", data)
            self.assertIn('"error"', data)
            if status == 200:
                self.assertIn("hello", data)
                self.assertIn("[DONE]", data)

    async def test_disconnect_releases_capacity(self):
        client = await self.serve()
        body = dict(model="local", prompt="block", stream=True)
        active = await client.post("/v1/completions", json=body)
        await asyncio.wait_for(self.provider.waiting.wait(), 2)
        rejected = await client.post("/v1/completions", json=body)
        self.assertEqual(rejected.status, 429)
        active.close()
        await asyncio.wait_for(self.provider.closed.wait(), 2)
        res = await client.post("/v1/completions", json=dict(model="local", prompt="ok"))
        self.assertEqual(res.status, 200)

    async def test_echo_without_pytorch(self):
        engine, model, tokenizer = build_engine(arguments(["--echo"]))
        self.assertIsNone(tokenizer)
        async with TestClient(TestServer(create_app(engine, model))) as client:
            rejected = await client.post("/v1/completions", json={
                "model": "local", "prompt": "hello", "seed": 0,
            })
            self.assertEqual(rejected.status, 400)
            self.assertEqual((await rejected.json())["error"]["param"], "seed")
            res = await client.post("/v1/chat/completions", json={
                "model": "local", "messages": [{"role": "user", "content": "hi"}],
            })
            self.assertEqual((await res.json())["choices"][0]["message"]["content"],
                             "Echo: User: hi\nAssistant:")

    @unittest.skipUnless(find_spec("openai"), "install the client extra")
    async def test_official_sdk(self):
        from openai import AsyncOpenAI

        server = await self.serve(key="test")
        async with AsyncOpenAI(base_url=str(server.make_url("/v1")), api_key="test",
                               max_retries=0) as sdk:
            self.assertEqual((await sdk.models.list()).data[0].id, "local")
            answer = await sdk.completions.create(model="local", prompt="hi", max_tokens=3)
            self.assertEqual(answer.choices[0].text, "hello 🪐")
            messages = [{"role": "user", "content": "hello"}]
            answer = await sdk.chat.completions.create(model="local", messages=messages)
            self.assertEqual(answer.choices[0].message.role, "assistant")
            stream = await sdk.chat.completions.create(
                model="local", messages=messages, stream=True, stream_options={"include_usage": True}
            )
            chunks = [chunk async for chunk in stream]
            self.assertEqual(chunks[-1].usage.total_tokens, 6)
            self.assertEqual(chunks[-2].choices[0].finish_reason, "length")

    @unittest.skipUnless(find_spec("openai"), "install the client extra")
    async def test_sdk_buffered_and_streamed_tools(self):
        from openai import AsyncOpenAI

        server = await self.serve(tokenizer=Mock(chat_template=None))
        messages = [{"role": "user", "content": "Look up the result"}]
        params = dict(model="local", messages=messages, tool_choice="required",
                      tools=[{"type": "function", "function": {"name": "lookup"}}])
        async with AsyncOpenAI(base_url=str(server.make_url("/v1")), api_key="local",
                               max_retries=0) as sdk:
            chat = sdk.chat.completions.create
            result = await chat(**params)
            choice = result.choices[0]
            self.assertEqual(choice.finish_reason, "tool_calls")
            self.assertIsNone(choice.message.content)
            call = choice.message.tool_calls[0]
            self.assertEqual(call.function.arguments, "{}")
            self.assertTrue(call.id.startswith("call_"))
            stream = await chat(**params, stream=True, stream_options={"include_usage": True})
            chunks = [chunk async for chunk in stream]
            delta = chunks[1].choices[0].delta
            self.assertIsNone(delta.content)
            self.assertEqual(delta.tool_calls[0].index, 0)
            self.assertEqual(delta.tool_calls[0].function.name, "lookup")
            self.assertEqual(delta.tool_calls[0].function.arguments, "{}")
            self.assertEqual(chunks[-2].choices[0].finish_reason, "tool_calls")
            self.assertEqual(chunks[-1].usage.total_tokens, 14)
            short = await chat(**params, stream=True, max_tokens=1)
            chunks = [chunk async for chunk in short]
            self.assertEqual(chunks[-1].choices[0].finish_reason, "length")
            self.assertFalse(any(c.choices[0].delta.tool_calls or c.choices[0].delta.content
                                 for c in chunks))
            messages.extend([choice.message, dict(role="tool", tool_call_id=call.id, content="42")])
            await chat(model="local", messages=messages)
            self.assertIn("42", self.provider.last_request.prompt)
