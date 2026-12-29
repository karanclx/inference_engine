"""Exercise both wire formats and benchmark comparison without model downloads."""

from copy import deepcopy
import json
import unittest

from inference_engine.public_benchmark import comparison, measure, payload, scenario, summarize


class Client:
    status = 200

    def __init__(self, frames):
        self.frames = frames
        self.count = 0

    def post(self, path, json):
        self.count += 1
        return self

    async def __aenter__(self):
        return self

    async def __aexit__(self, *args):
        pass

    @property
    async def content(self):
        for frame in self.frames:
            yield frame


def sse(text=" Hello", cached=0):
    usage = dict(prompt_tokens=128, completion_tokens=32,
                 prompt_tokens_details=dict(cached_tokens=cached))
    return [b"data: " + json.dumps({"choices": [{"text": text}]}).encode(), b"\n",
            b"data: " + json.dumps({"usage": usage}).encode(), b"data: [DONE]"]


class BenchmarkTests(unittest.IsolatedAsyncioTestCase):
    async def test_stream_formats_and_space(self):
        native = await measure(Client(sse()), "native", "test", 128, 32)
        ollama = await measure(Client([b'{"response":"Hello"}',
                                      b'{"done":true,"eval_count":32,"prompt_eval_count":128}']),
                               "ollama", "test", 128, 32)
        self.assertNotEqual(native["output_sha256"], ollama["output_sha256"])
        self.assertEqual(native["without_initial_space_sha256"], ollama["output_sha256"])
        self.assertTrue(payload("ollama", "test", 32)[1]["raw"])
        self.assertFalse(payload("llama", "test", 32)[1]["cache_prompt"])

    async def test_reject_unmatched_work(self):
        for frames in (sse()[:-1], sse(""), sse(cached=4), [b"data: [DONE]"]):
            with self.assertRaises(ValueError):
                await measure(Client(frames), "mlx", "x", 128, 32)
        with self.assertRaises(ValueError):
            await measure(Client(sse()), "native", "x", 128, 64)

    async def test_excludes_warmup(self):
        client = Client(sse())
        case = await scenario(client, "native", list("abcdef"), 128, 32, 2, 2)
        self.assertEqual(client.count, 6)
        self.assertEqual(case["summary"]["requests"], 4)

    def test_baseline_and_aggregate_rates(self):
        request = dict(first_text_ms=10, latency_ms=50, output_sha256="a",
                       without_initial_space_sha256="b")
        trials = [dict(seconds=1, requests=[request] * 2)]
        self.assertEqual(summarize(trials, 32)["output_tps"], 64)
        report = dict(schema=1, chip="M4", length=128, steps=32, prompts_sha256="same",
                      repeats=1, concurrency=[2], artifacts_sha256={"checkpoint": "weights"},
                      engines={"native": {"cases": {"2": {"trials": trials}}}})
        baseline = deepcopy(report)
        trials[0]["seconds"] = 2
        row, = comparison(report, baseline)
        self.assertEqual(row["change_pct"], -50)
        self.assertEqual(row["output_sha256"], 2)
        for invalid in (dict(steps=33), dict(prompts_sha256="other"), dict(artifacts_sha256={})):
            with self.assertRaises(ValueError):
                list(comparison(report, baseline | invalid))

    def test_checked_in_runs_are_paired_and_reproducible(self):
        from pathlib import Path

        folder = Path(__file__).resolve().parents[1] / "benchmarks"
        runs = [json.loads((folder / f"public_qwen3_m4{suffix}.json").read_text())
                for suffix in ("", "_forward")]
        for run in runs:
            self.assertEqual(set(run["engines"]), {"native", "mlx", "llama", "ollama"})
            for engine in run["engines"].values():
                for case in engine["cases"].values():
                    self.assertEqual(case["summary"], summarize(case["trials"], run["steps"]))
        self.assertEqual(len(list(comparison(*runs))), 8)
