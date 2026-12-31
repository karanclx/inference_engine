"""Verify open-loop traffic and HTTP stream accounting on loopback."""

import asyncio
from importlib.util import find_spec
import json
import unittest

if find_spec("aiohttp") is None:
    raise unittest.SkipTest("install the server extra")

from aiohttp import web
from aiohttp.test_utils import TestServer

from inference_engine.load_test import Arrival, run, workload
from inference_engine.slo import Targets


class TrafficTests(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        async def serve(http):
            body = await http.json()
            mode = body["prompt"]
            if mode == "reject":
                return web.Response(status=429)
            if mode == "slow":
                await asyncio.sleep(.1)
            messages = [
                {"choices": [{"text": "private", "finish_reason": None}]},
                {"choices": [{"text": " response", "finish_reason": "length"}]},
                {"choices": [], "usage": {"prompt_tokens": 1, "completion_tokens": 2}},
            ]
            data = "".join("data: " + json.dumps(item) + "\n\n" for item in messages)
            if mode == "error":
                data += 'data: {"error":{"message":"private"}}\n\n'
            if mode != "truncated":
                data += "data: [DONE]\n\n"
            return web.Response(text=data, content_type="text/event-stream")

        app = web.Application()
        app.router.add_post("/", serve)
        self.server = TestServer(app)
        await self.server.start_server()
        self.addAsyncCleanup(self.server.close)
        self.url = str(self.server.make_url("/"))

    def test_trace_generation(self):
        a = workload(20, 10, "poisson", 57, 5)
        self.assertEqual(a, workload(20, 10, "poisson", 57, 5))
        self.assertEqual(sum(x.cancel_ms is not None for x in a), 4)
        self.assertEqual(workload(13, 12, "burst", 1)[12].at_ms, 1000)
        for at in (float("nan"), -1):
            with self.assertRaises(ValueError):
                Arrival(at, "prompt", 1)

    async def test_failures_never_count_as_goodput(self):
        jobs = [Arrival(0, mode, 2) for mode in ("ok", "truncated", "reject", "error")]
        jobs.append(Arrival(0, "ok", 4))
        result = await run(self.url, "local", jobs, Targets(first_ms=2000))
        self.assertEqual([r["status"] for r in result["rows"]],
                         ["ok", "truncated", "http_429", "stream_error", "invalid_usage"])
        self.assertEqual(result["summary"]["good"], 1)
        self.assertNotIn("private", json.dumps(result))
        self.assertEqual(result["summary"]["output_tps"], result["summary"]["goodput_rps"] * 2)

    async def test_cancellation_timeout_and_shedding(self):
        jobs = [Arrival(0, "slow", 2, 5), Arrival(0, "slow", 2), Arrival(0, "ok", 2)]
        result = await run(self.url, "local", jobs, Targets(), concurrency=2, timeout=.03)
        self.assertEqual([r["status"] for r in result["rows"]], ["cancelled", "timeout", "client_shed"])
        self.assertEqual(result["summary"]["goodput_rps"], 0)

    async def test_target_miss_and_unsorted_arrivals(self):
        arrivals = [Arrival(0, "slow", 2)]
        result = await run(self.url, "local", arrivals, Targets(first_ms=.001))
        self.assertEqual(result["summary"]["good"], 0)
        with self.assertRaises(ValueError):
            await run(self.url, "local", [Arrival(10, "ok", 2), *arrivals], Targets())
