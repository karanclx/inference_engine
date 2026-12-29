"""Offline PEFT fixtures through the real server, scheduler and paged cache."""

import asyncio
from contextlib import redirect_stderr
from importlib.util import find_spec
import io
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

if any(find_spec(pkg) is None for pkg in ("torch", "transformers", "aiohttp")):
    raise unittest.SkipTest("install the pytorch and server extras")

import torch
from aiohttp.test_utils import TestClient, TestServer
from safetensors.torch import save_file
from tokenizers import Tokenizer, models, pre_tokenizers
from transformers import PreTrainedTokenizerFast, Qwen2Config, Qwen2ForCausalLM

from inference_engine import InferenceRequest
from inference_engine.http_api import create_app
from inference_engine.server import arguments, build_engine


class AdapterServing(unittest.IsolatedAsyncioTestCase):
    def test_bad_aliases(self):
        for flags in [["local=x"], ["a=x", "a=y"], ["a"], ["a="], ["../a=x"], ["a=x", "--echo"]]:
            with self.assertRaises(SystemExit), redirect_stderr(io.StringIO()):
                arguments(["--lora-modules", *flags])

    def fixture(self, root):
        torch.manual_seed(43)
        cfg = Qwen2Config(vocab_size=97, hidden_size=64, intermediate_size=128,
                          num_hidden_layers=2, num_attention_heads=4, num_key_value_heads=2,
                          max_position_embeddings=128, eos_token_id=96, bos_token_id=1)
        Qwen2ForCausalLM(cfg).save_pretrained(root)
        vocab = {f"word{i}": i for i in range(97)}
        tokenizer = Tokenizer(models.WordLevel(vocab, unk_token="word0"))
        tokenizer.pre_tokenizer = pre_tokenizers.Whitespace()
        fast = PreTrainedTokenizerFast(tokenizer_object=tokenizer, unk_token="word0", eos_token="word96")
        fast.chat_template = "{{ messages[0]['content'] }}"
        fast.save_pretrained(root)
        for name in ("red", "blue"):
            path = root / name
            path.mkdir()
            (path / "adapter_config.json").write_text(json.dumps(dict(
                peft_type="LORA", r=4, lora_alpha=8, base_model_name_or_path=str(root))))
            key = "base_model.model.model.layers.0.self_attn.v_proj.lora_"
            save_file({key + "A.weight": torch.randn(4, 64) * .2,
                       key + "B.weight": torch.randn(32, 4) * .2}, path / "adapter_model.safetensors")
        return arguments(["--model", str(root), "--offline", "--fuse-projections",
                          "--page-size", "2", "--batch-tokens", "64", "--step-tokens", "4",
                          "--prefix-cache", "--schedule-policy", "lpm", "--preempt",
                          "--lora-modules", f"red={root}/red", f"blue={root}/blue"])

    async def test_replay_keeps_adapter(self):
        with TemporaryDirectory() as directory:
            args = self.fixture(Path(directory))
            args.batch_tokens, args.page_size, args.step_tokens = 16, 4, 3
            args.batch_size = 2
            engine, _, _ = build_engine(args)
            provider = engine._providers["local"]
            provider._wait = .1
            provider.runner.eos.clear()  # Force both rows to cross the same page boundary.
            requests = [InferenceRequest(name, "word1", max_tokens=14) for name in ("red", "blue")]
            results = await asyncio.gather(*(engine.infer(r) for r in requests))
            self.assertEqual((provider.preemptions, provider.resumptions), (1, 1))
            for request, result in zip(requests, results, strict=True):
                steps = provider.runner.tokens(request.prompt, 14, adapter=request.model)
                self.assertEqual(result.output, "".join(s.text for s in steps))

    async def test_concurrent_and_warm(self):
        with TemporaryDirectory() as directory:
            engine, model, tok = build_engine(self.fixture(Path(directory)))
            provider = engine._providers["local"]
            names = ("local", "red", "blue")
            prompt = "word1 word2 word3 word4 word5 word6 word7"
            reference = {name: "".join(s.text for s in provider.runner.tokens(
                prompt, 5, adapter=None if name == "local" else name)) for name in names}
            self.assertEqual(len(set(reference.values())), 3)
            async with TestClient(TestServer(create_app(engine, model, tokenizer=tok))) as client:
                listing = await (await client.get("/v1/models")).json()
                self.assertEqual([m["id"] for m in listing["data"]], list(names))
                self.assertEqual((await client.get("/v1/models/red")).status, 200)
                url = "/v1/completions"
                bad = await client.post(url, json=dict(model="missing", prompt=prompt))
                self.assertEqual(bad.status, 404)

                async def check(name):
                    response = await client.post(url, json=dict(model=name, prompt=prompt,
                                                                temperature=0, max_tokens=5))
                    body = await response.json()
                    self.assertEqual(response.status, 200, body)
                    self.assertEqual(body["model"], name)
                    self.assertEqual(body["choices"][0]["text"], reference[name])

                await asyncio.gather(*(check(n) for n in names))
                prefix = provider.pool.prefix
                self.assertEqual(prefix.hits, 0)
                await asyncio.gather(*(check(n) for n in reversed(names)))
                self.assertEqual(prefix.reused_tokens, 18)
                response = await client.post("/v1/chat/completions", json=dict(
                    model="blue", messages=[dict(role="user", content=prompt)], stream=True,
                    temperature=0, max_tokens=5))
                data = await response.text()
                self.assertEqual(response.status, 200, data)
                self.assertIn("[DONE]", data)
                events = [json.loads(line[6:]) for line in data.splitlines()
                          if line.startswith("data: {")]
                self.assertTrue(events and all(e["model"] == "blue" for e in events))
                self.assertEqual("".join(e["choices"][0]["delta"].get("content", "")
                                         for e in events), reference["blue"])

    async def test_runtime_http(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            args = self.fixture(root)
            args.lora_root = directory
            engine, model, tok = build_engine(args)
            for invalid in (None, "client"):
                with self.assertRaises(ValueError):
                    create_app(engine, model, api_key="client", admin_key=invalid)
            app = create_app(engine, model, tokenizer=tok, api_key="client", admin_key="admin")
            user = {"Authorization": "Bearer client"}
            admin = {"Authorization": "Bearer admin"}
            load, unload = "/v1/load_lora_adapter", "/v1/unload_lora_adapter"
            alias = dict(lora_name="math")
            payload = dict(**alias, lora_path="red")
            async with TestClient(TestServer(app)) as client:
                for headers in ({}, user):
                    self.assertEqual((await client.post(load, headers=headers, json=payload)).status, 401)
                async def change(url, body, status=200):
                    response = await client.post(url, headers=admin, json=body)
                    self.assertEqual(response.status, status, await response.text())

                await change(load, payload)
                await change(load, payload, 409)
                await change(unload, dict(lora_name="local"), 409)
                await change(load, dict(payload, load_inplace="true"), 400)
                listing = await (await client.get("/v1/models", headers=user)).json()
                self.assertIn("math", [item["id"] for item in listing["data"]])
                prompt = "word1 word2 word3 word4 word5 word6 word7"

                async def generate(status=200):
                    response = await client.post("/v1/completions", headers=user, json=dict(
                        model="math", prompt=prompt, max_tokens=5, temperature=0))
                    self.assertEqual(response.status, status)
                    if status == 200:
                        return (await response.json())["choices"][0]["text"]

                prefix = engine._providers["local"].pool.prefix
                first = await generate()
                await change(load, dict(payload, lora_path="missing", load_inplace=True), 400)
                self.assertEqual(await generate(), first)
                self.assertEqual(prefix.hits, 1)
                await change(load, dict(payload, lora_path="blue", load_inplace=True))
                self.assertNotEqual(await generate(), first)
                self.assertEqual(prefix.hits, 1)
                await change(unload, alias)
                await change(unload, alias, 404)
                await generate(404)
                self.assertEqual((await client.get("/v1/models/math", headers=user)).status, 404)
                await change(load, payload)
                self.assertEqual(await generate(), first)
                self.assertEqual(prefix.hits, 1)

    async def test_queued_snapshot_survives_unload_and_name_reuse(self):
        with TemporaryDirectory() as directory:
            args = self.fixture(Path(directory))
            args.lora_root = directory
            args.slots = 1
            engine, _, _ = build_engine(args)
            runtime = engine.lora_runtime
            prompt = "word1 word2 word3 word4 word5 word6 word7"
            request = InferenceRequest("red", prompt, max_tokens=5)
            expected = (await engine.infer(request)).output
            async with engine._capacity:
                queued = asyncio.create_task(engine.infer(request))
                await asyncio.sleep(0)
                self.assertEqual(engine._pending, 1)
                await runtime.unload("red")
                await runtime.load("red", "blue")
            self.assertEqual((await queued).output, expected)
            self.assertNotEqual((await engine.infer(request)).output, expected)

    async def test_stream_snapshot_after_unload(self):
        with TemporaryDirectory() as directory:
            args = self.fixture(Path(directory))
            args.lora_root = directory
            engine, _, _ = build_engine(args)
            request = InferenceRequest("red", "word1 word2", max_tokens=12)
            expected = (await engine.infer(request)).output
            async with engine.stream(request) as events:
                await engine.lora_runtime.unload("red")
                self.assertEqual("".join([item.delta async for item in events]), expected)
            self.assertNotIn("red", engine.lora_runtime.runner.adapters)

    async def test_runtime_paths_and_concurrent_writers(self):
        from inference_engine.lora_runtime import AdapterError

        with TemporaryDirectory() as directory:
            root = Path(directory)
            args = self.fixture(root)
            args.lora_root = str(root / "red")
            (root / "red" / "escape").symlink_to(root / "blue", target_is_directory=True)
            runtime = build_engine(args)[0].lora_runtime
            for path in ("../blue", "escape", str(root / "blue"), ""):
                with self.assertRaises(AdapterError):
                    await runtime.load("new", path)
            results = await asyncio.gather(runtime.load("new", "."), runtime.load("new", "."),
                                           return_exceptions=True)
            self.assertEqual(sum(isinstance(r, AdapterError) for r in results), 1)
            self.assertIn("new", runtime.runner.adapters)

    async def test_cancelled_replace_leaves_old_generation_live(self):
        import threading
        from unittest.mock import patch

        with TemporaryDirectory() as directory:
            args = self.fixture(Path(directory))
            args.lora_root = directory
            engine, _, _ = build_engine(args)
            runtime = engine.lora_runtime
            old = engine.find_model("red")
            read = runtime._read
            started = threading.Event()
            release = threading.Event()

            def delayed(path):
                started.set()
                if not release.wait(5):
                    raise TimeoutError
                return read(path)

            with patch.object(runtime, "_read", delayed):
                swap = asyncio.create_task(runtime.load("red", "blue", load_inplace=True))
                try:
                    self.assertTrue(await asyncio.to_thread(started.wait, 2))
                    await engine.infer(InferenceRequest("red", "word1", max_tokens=2))
                    swap.cancel()
                finally:
                    release.set()
                with self.assertRaises(asyncio.CancelledError):
                    await swap
            self.assertIs(engine.find_model("red"), old)

    async def test_same_path_reload_releases_old_factors(self):
        import gc
        import shutil
        import weakref

        with TemporaryDirectory() as directory:
            root = Path(directory)
            args = self.fixture(root)
            args.lora_root = directory
            engine, _, _ = build_engine(args)
            runtime = engine.lora_runtime
            tensor = weakref.ref(next(iter(runtime.runner.adapters["red"].values()))[0].a)
            request = InferenceRequest("red", "word1 word2 word3 word4 word5 word6 word7", max_tokens=5)
            expected = (await engine.infer(request)).output
            filename = "adapter_model.safetensors"
            shutil.copyfile(root / "blue" / filename, root / "red" / filename)
            self.assertEqual((await engine.infer(request)).output, expected)
            await runtime.load("red", "red", load_inplace=True)
            self.assertNotEqual((await engine.infer(request)).output, expected)
            gc.collect()
            self.assertIsNone(tensor())
