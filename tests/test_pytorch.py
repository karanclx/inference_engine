"""Run with the pytorch extra. A tiny local Llama needs no Hub access."""

import asyncio
import tempfile
import threading
import unittest
from importlib.util import find_spec
from unittest.mock import patch

if find_spec("torch") is None or find_spec("transformers") is None:
    raise unittest.SkipTest("install the pytorch extra for native inference tests")

import torch
from tokenizers import Tokenizer, models, pre_tokenizers
from transformers import LlamaConfig, LlamaForCausalLM, PreTrainedTokenizerFast

from inference_engine import InferenceEngine, InferenceRequest, ModelRegistry, ModelSpec
from inference_engine.errors import InferenceTimeoutError
from inference_engine.providers.pytorch import PyTorchProvider
from inference_engine.torch_runner import TokenStep, TorchRunner, select_token


def tiny_runner():
    tokenizer = Tokenizer(models.WordLevel(
        {"<unk>": 0, "<eos>": 1, "a": 2, "b": 3, "c": 4}, unk_token="<unk>"
    ))
    tokenizer.pre_tokenizer = pre_tokenizers.Whitespace()
    fast = PreTrainedTokenizerFast(
        tokenizer_object=tokenizer, unk_token="<unk>", eos_token="<eos>"
    )
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(42)
        model = LlamaForCausalLM(LlamaConfig(
            vocab_size=5, hidden_size=16, intermediate_size=32,
            num_hidden_layers=2, num_attention_heads=2, num_key_value_heads=1,
            max_position_embeddings=16, eos_token_id=1, bos_token_id=None,
        ))
    return TorchRunner("tiny", model, fast)


class RunnerTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.runner = tiny_runner()

    def test_cached_logits_match_full_prefix(self):
        ids = [2, 3]
        cache = None
        for token in (4, 3, 2, 2):
            logits, cache = self.runner.forward(ids if cache is None else ids[-1:], cache)
            self.assertIsNotNone(cache)
            with torch.inference_mode():
                expected = self.runner.model(torch.tensor([ids]), use_cache=False).logits[0, -1]
            torch.testing.assert_close(logits, expected, rtol=1e-4, atol=1e-6)
            self.assertFalse(logits.requires_grad)
            ids.append(token)

    def test_greedy_reference(self):
        inputs = torch.tensor([[2, 3]])
        reference = self.runner.model.generate(
            inputs, attention_mask=torch.ones_like(inputs), pad_token_id=1,
            max_new_tokens=6, do_sample=False, use_cache=False,
        )[0, 2:].tolist()
        steps = list(self.runner.tokens("a b", 6, 0))
        self.assertEqual([step.token_id for step in steps], reference)

    def test_offline_roundtrip_without_cache(self):
        with tempfile.TemporaryDirectory() as directory:
            self.runner.model.save_pretrained(directory, safe_serialization=True)
            self.runner.tokenizer.save_pretrained(directory)
            loaded = TorchRunner.load(directory, use_cache=False, local_files_only=True)
            self.assertEqual(list(loaded.tokens("b a", 4)), list(self.runner.tokens("b a", 4)))

    def test_scratch_runner_loads_without_reference_model(self):
        with tempfile.TemporaryDirectory() as directory:
            self.runner.model.save_pretrained(directory, safe_serialization=True)
            self.runner.tokenizer.save_pretrained(directory)
            with patch("transformers.AutoModelForCausalLM.from_pretrained") as reference:
                runner = TorchRunner.load(directory, scratch=True, local_files_only=True)
                reference.assert_not_called()
            self.assertEqual(list(runner.tokens("a b", 5)), list(self.runner.tokens("a b", 5)))

    def test_context_budget(self):
        with self.assertRaises(ValueError):
            list(self.runner.tokens("a b", 15))

    def test_eos_and_length(self):
        with patch("inference_engine.torch_runner.select_token", side_effect=[2, 3, 1]):
            steps = list(self.runner.tokens("a", 4))
        self.assertEqual("".join(s.text for s in steps), "a b")
        self.assertEqual(steps[-1], TokenStep(1, "", 1, 3, "stop"))
        with patch("inference_engine.torch_runner.select_token", return_value=2):
            self.assertEqual(list(self.runner.tokens("a", 1))[0].finish_reason, "length")

    def test_temperature(self):
        logits = torch.tensor([0., 2., 1.])
        self.assertEqual(select_token(logits, 0), 1)
        with patch("torch.multinomial", return_value=torch.tensor([2])) as draw:
            self.assertEqual(select_token(logits, 0.5), 2)
        torch.testing.assert_close(draw.call_args.args[0], torch.softmax(logits / 0.5, dim=0))


class ProviderTests(unittest.IsolatedAsyncioTestCase):
    def engine(self, provider, timeout=10):
        return InferenceEngine(
            ModelRegistry([ModelSpec("test", "torch", "tiny", max_tokens=5)]),
            {"torch": provider}, timeout_seconds=timeout,
        )

    async def test_concurrent_stream_and_buffered(self):
        engine = self.engine(PyTorchProvider(tiny_runner()))

        async def stream(request):
            async with engine.stream(request) as events:
                parts = [event async for event in events]
            return "".join(e.delta for e in parts), parts[-1].usage

        a, b = InferenceRequest("test", "a b"), InferenceRequest("test", "c")
        first, second = await asyncio.gather(stream(a), stream(b))
        for request, result in ((a, first), (b, second)):
            buffered = await engine.infer(request)
            self.assertEqual(result, (buffered.output, buffered.usage))
            self.assertEqual(result[1]["prompt_tokens"], len(request.prompt.split()))

    async def test_timeout_keeps_device_guard_until_worker_returns(self):
        entered, release = threading.Event(), threading.Event()
        calls = []

        class Slow:
            name = "tiny"

            def tokens(self, prompt, limit, temperature):
                calls.append(prompt)
                if prompt == "first":
                    entered.set()
                    release.wait(3)
                yield TokenStep(2, "a", 1, 1, "length")

        provider = PyTorchProvider(Slow())
        try:
            with self.assertRaises(InferenceTimeoutError):
                await self.engine(provider, 0.1).infer(InferenceRequest("test", "first"))
            self.assertTrue(entered.is_set())
            next_call = asyncio.create_task(
                self.engine(provider).infer(InferenceRequest("test", "second"))
            )
            await asyncio.sleep(0.02)
            self.assertEqual(calls, ["first"])
        finally:
            release.set()
        self.assertEqual((await next_call).output, "a")
