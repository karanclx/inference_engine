"""Offline grammar tests with a real byte tokenizer and a tiny random Llama."""

import asyncio
import json
import unittest
from importlib.util import find_spec
from unittest.mock import patch

if not find_spec("torch") or not find_spec("xgrammar"):
    raise unittest.SkipTest("install the pytorch extra")

import torch
from jsonschema import Draft202012Validator
from tokenizers import Tokenizer, decoders, models, pre_tokenizers
from transformers import PreTrainedTokenizerFast

from inference_engine import InferenceEngine, InferenceRequest, ModelRegistry, ModelSpec
from inference_engine.errors import InvalidSchemaError, ProviderError
from inference_engine.json_schema import SchemaCursor, checked_schema
from inference_engine.llama import LlamaDecoder, LlamaSpec
from inference_engine.providers.continuous import ContinuousBatchProvider
from inference_engine.text_generation import TextRequest
from inference_engine.torch_runner import TorchRunner


def make_runner():
    vocab = {s: i for i, s in enumerate(sorted(pre_tokenizers.ByteLevel.alphabet()))}
    vocab["<eos>"] = 256
    tokenizer = Tokenizer(models.BPE(vocab=vocab, merges=[]))
    tokenizer.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    tokenizer.decoder = decoders.ByteLevel()
    fast = PreTrainedTokenizerFast(tokenizer_object=tokenizer, eos_token="<eos>")
    config = LlamaSpec(257, 16, 32, 1, 4, 2, 256, 4, 1e-6, 10000, True, 256)
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(42)
        model = LlamaDecoder(config).requires_grad_(False)
    return TorchRunner("tiny", model, fast, preallocate=True)


SCHEMA = {"type": "object", "properties": {"flag": {"type": "boolean"}},
          "required": ["flag"], "additionalProperties": False}


class SchemaTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        self.runner = make_runner()
        self.registry = ModelRegistry([ModelSpec("local", "native", "tiny", 64)])
        self.provider = ContinuousBatchProvider(
            self.runner, page_size=4, max_batch_tokens=128, wait_ms=5, prefix_cache=True,
        )
        self.engine = InferenceEngine(self.registry, {"native": self.provider})

    def test_unsupported_or_invalid(self):
        for schema in ({"type": "string"}, {"type": "array"}, {"type": "object", "$ref": "x"},
                       dict(SCHEMA, required=["unknown"]), dict(SCHEMA, additionalProperties=True),
                       dict(SCHEMA, description="x" * 17000),
                       dict(SCHEMA, properties={"flag": {"type": "string", "pattern": "x"}}),
                       dict(SCHEMA, required=["flag", "flag"])):
            with self.assertRaises(InvalidSchemaError):
                checked_schema(schema)
        for option in ({"choices": ("ok",)}, {"stop": ("}",)}):
            with self.assertRaises(ValueError):
                TextRequest("local", "x", json_schema=SCHEMA, **option)

    async def test_numeric_and_unicode_tokens_follow_the_grammar(self):
        schema = {"type": "object", "properties": {
            "label": {"type": "string", "enum": ["café", "東京"]},
            "count": {"type": "integer"}, "score": {"type": "number"},
            "note": {"type": "string"}, "empty": {"type": "null"},
        }, "required": ["label", "count", "score", "note", "empty"]}
        text = '{"label":"東京","count":-2,"score":1.5,"note":"ok","empty":null}'
        cursor = await self.provider._schema_cursor(schema)
        tokens = self.runner.tokenizer.encode(text, add_special_tokens=False)
        for position, target in enumerate(tokens):
            logits = torch.zeros(257)
            logits[256] = 100  # EOS must never truncate the document.
            logits[target] = 10
            actual, complete = cursor.advance(logits, None)
            self.assertEqual(actual, target)
            self.assertEqual(complete, position == len(tokens) - 1)
        cursor.validate(text)

    async def test_cancelled_stream_does_not_poison_cached_grammar(self):
        request = TextRequest("local", "abcd", json_schema=SCHEMA)
        async with self.engine.stream(request) as events:
            self.assertEqual((await anext(events)).delta, "{")
        result = await self.engine.infer(request)
        Draft202012Validator(SCHEMA).validate(json.loads(result.output))
        await self.provider._worker
        self.assertEqual(self.provider.pool.available, self.provider.pool.count)

    async def test_mixed_batch_and_private_stream_state(self):
        nested = {"type": "array", "items": SCHEMA, "minItems": 2, "maxItems": 2}
        request = TextRequest("local", "abc", json_schema=nested, temperature=.8, seed=42, top_p=.9)

        async def stream():
            async with self.engine.stream(request) as events:
                chunks = [event async for event in events]
                self.assertEqual(chunks[-1].finish_reason, "stop")
                return "".join(c.delta for c in chunks)

        first, second, free = await asyncio.gather(
            stream(), self.engine.infer(request), self.engine.infer(InferenceRequest("local", "a", 3)))
        self.assertEqual(first, second.output)
        Draft202012Validator(nested).validate(json.loads(first))
        self.assertEqual(free.usage["completion_tokens"], 3)
        self.assertEqual(self.provider.pool.available, self.provider.pool.count)

    async def test_exhausted_budget_and_recovery(self):
        short = await self.engine.infer(TextRequest("local", "a", max_tokens=1, json_schema=SCHEMA))
        self.assertEqual(short.finish_reason, "length")
        self.assertEqual(short.output, "{")
        full = await self.engine.infer(TextRequest("local", "a", json_schema=SCHEMA))
        self.assertEqual(full.finish_reason, "stop")
        Draft202012Validator(SCHEMA).validate(json.loads(full.output))

    async def test_preemption_replays_kv_without_replaying_matcher(self):
        provider = ContinuousBatchProvider(self.runner, max_batch_tokens=16, page_size=4,
                                           max_step_tokens=3, max_batch_size=2, preempt=True, wait_ms=100)
        engine = InferenceEngine(self.registry, {"native": provider})
        requests = [TextRequest("local", p, json_schema=SCHEMA, max_tokens=16) for p in ("a", "b")]
        answers = await asyncio.gather(*(engine.infer(r) for r in requests))
        await provider._worker
        self.assertEqual(provider.resumptions, 1)
        for result in answers:
            Draft202012Validator(SCHEMA).validate(json.loads(result.output))
        self.assertEqual(provider.pool.available, provider.pool.count)

    async def test_matcher_failure_does_not_abort_peer(self):
        with patch.object(SchemaCursor, "advance", side_effect=RuntimeError("private")):
            failed, ok = await asyncio.gather(
                self.engine.infer(TextRequest("local", "a", json_schema=SCHEMA)),
                self.engine.infer(TextRequest("local", "a", choices=("abc",))),
                return_exceptions=True)
        self.assertIsInstance(failed, ProviderError)
        self.assertEqual(ok.output, "abc")

    async def test_invalid_final_text_is_not_reported_as_success(self):
        with patch.object(SchemaCursor, "advance", return_value=(self.runner.tokenizer.encode("x")[0], True)):
            with self.assertRaises(ProviderError):
                await self.engine.infer(TextRequest("local", "a", json_schema=SCHEMA))

    async def test_tool_arguments_follow_selected_branch(self):
        from inference_engine.tool_calling import parse_tools

        tools = [{"type": "function", "function": {
            "name": name, "parameters": {"type": "object", "properties": {
                "id": {"type": "string", "enum": [value]}}, "required": ["id"],
                "additionalProperties": False},
        }} for name, value in (("a", "x"), ("b", "y"))]
        required = parse_tools(dict(tools=tools, tool_choice="required"))
        forced = parse_tools(dict(tools=tools, tool_choice={"type": "function", "function": {"name": "b"}}))
        answers = await asyncio.gather(*(self.engine.infer(
            TextRequest("local", "a", tool_plan=plan, max_tokens=64, seed=0, temperature=.8)
        ) for plan in (required, forced)))
        for answer in answers:
            self.assertEqual(answer.finish_reason, "stop")
            value = json.loads(answer.output)
            self.assertEqual(value["arguments"], {"id": {"a": "x", "b": "y"}[value["name"]]})
        self.assertEqual(json.loads(answers[1].output)["name"], "b")

    async def test_auto_supports_plain_answer_and_no_argument_call(self):
        from inference_engine.tool_calling import parse_tools

        plan = parse_tools({"tools": [{"type": "function", "function": {"name": "ping"}}]})
        for doc in ('{"content":"hello"}', '{"name":"ping","arguments":{}}'):
            cursor = await self.provider._schema_cursor(plan)
            for target in self.runner.tokenizer.encode(doc, add_special_tokens=False):
                logits = torch.zeros(257)
                logits[target] = 10
                actual, complete = cursor.advance(logits, None)
                self.assertEqual(actual, target)
            self.assertTrue(complete)
            cursor.validate(doc)
