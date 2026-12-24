"""Offline scheduler, padding and streaming tests for the scratch model."""

import asyncio
import unittest
from importlib.util import find_spec
from unittest.mock import patch

if find_spec("torch") is None or find_spec("transformers") is None:
    raise unittest.SkipTest("install the pytorch extra for batching tests")

import torch
from tokenizers import Tokenizer, models, pre_tokenizers
from transformers import PreTrainedTokenizerFast

from inference_engine import InferenceEngine, InferenceRequest, ModelRegistry, ModelSpec
from inference_engine.batch_decoder import BatchDecoder
from inference_engine.errors import InferenceTimeoutError, ProviderError
from inference_engine.kv_cache import StaticKVCache
from inference_engine.llama import LlamaDecoder, LlamaSpec
from inference_engine.providers.batched import DynamicBatchProvider
from inference_engine.providers.continuous import ContinuousBatchProvider
from inference_engine.providers.pytorch import PyTorchProvider
from inference_engine.torch_runner import TorchRunner


def make_runner():
    tokenizer = Tokenizer(models.WordLevel(
        {"<unk>": 0, "a": 1, "b": 2, "c": 3, "<eos>": 4}, unk_token="<unk>"
    ))
    tokenizer.pre_tokenizer = pre_tokenizers.Whitespace()
    fast = PreTrainedTokenizerFast(
        tokenizer_object=tokenizer, unk_token="<unk>", eos_token="<eos>"
    )
    config = LlamaSpec(
        vocab_size=5, hidden_size=16, intermediate_size=32, num_hidden_layers=2,
        num_attention_heads=4, num_key_value_heads=2, max_position_embeddings=256,
        head_dim=4, rms_norm_eps=1e-6, rope_theta=10000, tie_word_embeddings=True,
        eos_token_id=4,
    )
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(42)
        model = LlamaDecoder(config).requires_grad_(False)
    return TorchRunner("tiny", model, fast, preallocate=True)


class BatchTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        self.runner = make_runner()
        self.registry = ModelRegistry([ModelSpec("chat", "local", "tiny", 8)])

    def engine(self, provider, timeout=5):
        return InferenceEngine(self.registry, {"local": provider}, timeout_seconds=timeout)

    @torch.inference_mode()
    def test_mask_across_chunks_and_decode(self):
        model = self.runner.model
        ids = torch.arange(134).view(1, -1).repeat(2, 1) % 5
        cache = StaticKVCache(model, 136, batch_size=2)
        padding = torch.tensor([0, 130])
        for start, end in [(0, 133), (133, 134)]:
            output = model(
                ids[:, start:end], use_cache=True, past_key_values=cache, left_padding=padding
            )
            self.assertTrue(torch.isfinite(output.logits).all())
            for index, n in enumerate(padding.tolist()):
                expected = model(ids[index:index+1, n:end]).logits
                torch.testing.assert_close(
                    output.logits[index, max(n - start, 0):],
                    expected[0, max(start - n, 0):], rtol=1e-4, atol=1e-5,
                )

    async def test_one_forward_per_step_and_mixed_delivery(self):
        provider = DynamicBatchProvider(self.runner, max_batch_size=2, wait_ms=200)
        batch = self.engine(provider)
        single = self.engine(PyTorchProvider(self.runner))
        a = InferenceRequest("chat", "a", max_tokens=2)
        b = InferenceRequest("chat", "a b c", max_tokens=5)
        expected_a, expected_b = await single.infer(a), await single.infer(b)

        async def collect():
            async with batch.stream(b) as events:
                return [e async for e in events]

        shapes = []

        def record(module, args):
            shapes.append(tuple(args[0].shape))

        handle = self.runner.model.register_forward_pre_hook(record)
        try:
            result, streamed = await asyncio.gather(batch.infer(a), collect())
        finally:
            handle.remove()
        self.assertEqual(shapes, [(2, 3)] + [(2, 1)] * 4)
        self.assertEqual(provider.batch_sizes, {2: 1})
        self.assertEqual((result.output, result.usage), (expected_a.output, expected_a.usage))
        self.assertEqual("".join(e.delta for e in streamed), expected_b.output)
        self.assertEqual(streamed[-1].usage, expected_b.usage)
        self.assertEqual(streamed[-1].request_id, b.request_id)
        self.assertEqual(streamed[-1].finish_reason, "length")

    async def test_eos_and_temperature_are_per_row(self):
        provider = DynamicBatchProvider(self.runner, max_batch_size=2, wait_ms=200)
        engine = self.engine(provider)
        with patch("inference_engine.batch_decoder.select_token", return_value=4) as sample:
            a, b = await asyncio.gather(
                engine.infer(InferenceRequest("chat", "a", temperature=0.7)),
                engine.infer(InferenceRequest("chat", "b", temperature=0, max_tokens=3)),
            )
        sample.assert_called_once()
        self.assertEqual((a.finish_reason, a.usage["completion_tokens"]), ("stop", 1))
        self.assertEqual((b.finish_reason, b.usage["completion_tokens"]), ("length", 3))

    async def test_padded_budget_splits_and_rejects(self):
        provider = DynamicBatchProvider(self.runner, max_batch_tokens=8, wait_ms=10)
        engine = self.engine(provider)
        await asyncio.gather(
            engine.infer(InferenceRequest("chat", "a b c d", max_tokens=1)),
            engine.infer(InferenceRequest("chat", "a", max_tokens=4)),
        )
        self.assertEqual(provider.batch_sizes, {1: 2})
        with self.assertRaises(ProviderError):
            await engine.infer(InferenceRequest("chat", "a b", max_tokens=8))

    async def test_deadline_removes_waiting_job(self):
        provider = DynamicBatchProvider(self.runner, wait_ms=500)
        with self.assertRaises(InferenceTimeoutError):
            await self.engine(provider, 0.04).infer(InferenceRequest("chat", "a"))
        self.assertFalse(provider._pending)
        self.assertFalse(provider.batch_sizes)

    async def test_one_consumer_stops_other_completes(self):
        provider = DynamicBatchProvider(self.runner, max_batch_size=2, wait_ms=200)
        engine = self.engine(provider)

        async def stop():
            async with engine.stream(InferenceRequest("chat", "a")) as stream:
                await anext(stream)

        _, response = await asyncio.gather(stop(), engine.infer(InferenceRequest("chat", "b")))
        self.assertEqual(response.usage["completion_tokens"], 8)
        self.assertEqual(provider.batch_sizes, {2: 1})

    async def test_batch_failure_then_recovery(self):
        provider = DynamicBatchProvider(self.runner, max_batch_size=2, wait_ms=10)
        engine = self.engine(provider)
        with patch.object(BatchDecoder, "step", side_effect=RuntimeError("private")):
            outputs = await asyncio.gather(
                *(engine.infer(InferenceRequest("chat", "a")) for _ in range(2)),
                return_exceptions=True,
            )
        self.assertTrue(all(isinstance(e, ProviderError) for e in outputs))
        self.assertTrue(all("private" not in str(e) for e in outputs))
        result = await engine.infer(InferenceRequest("chat", "b"))
        self.assertEqual(result.finish_reason, "length")

    async def test_size_cap_and_partial_last_batch(self):
        provider = DynamicBatchProvider(self.runner, max_batch_size=2, wait_ms=50)
        engine = self.engine(provider)
        requests = [InferenceRequest("chat", "a", max_tokens=2) for _ in range(5)]
        results = await asyncio.gather(*(engine.infer(r) for r in requests))
        self.assertEqual(provider.batch_sizes, {2: 2, 1: 1})
        self.assertEqual([r.request_id for r in results], [r.request_id for r in requests])

    async def test_slow_reader_does_not_hold_other_rows(self):
        provider = DynamicBatchProvider(self.runner, max_batch_size=2, wait_ms=200)
        engine = self.engine(provider)
        async with engine.stream(InferenceRequest("chat", "a")) as events:
            peer = asyncio.create_task(engine.infer(InferenceRequest("chat", "b")))
            result = await asyncio.wait_for(peer, 2)
            self.assertEqual(result.usage["completion_tokens"], 8)
            streamed = [event async for event in events]
        self.assertTrue(streamed[-1].done)
        self.assertEqual(provider.batch_sizes, {2: 1})

    def test_config(self):
        for options in ({"wait_ms": -1}, {"wait_ms": float("nan")},
                        {"max_batch_size": 0}, {"max_batch_tokens": 0}):
            with self.assertRaises(ValueError):
                DynamicBatchProvider(self.runner, **options)


class ContinuousTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        self.runner = make_runner()
        self.registry = ModelRegistry([ModelSpec("chat", "local", "tiny", 32)])
        self.provider = ContinuousBatchProvider(self.runner, max_batch_size=2, wait_ms=50)
        self.engine = InferenceEngine(self.registry, {"local": self.provider})

    async def test_refill_during_decode_and_exact_delivery(self):
        # Admit the replacement only after the first stream has produced text.
        long = InferenceRequest("chat", "a b c", max_tokens=24)
        short = InferenceRequest("chat", "a", max_tokens=2)
        late = InferenceRequest("chat", "b c a b c a b", max_tokens=4)
        order = []

        async def collect(request):
            async with self.engine.stream(request) as events:
                parts = []
                async for event in events:
                    self.assertEqual(event.request_id, request.request_id)
                    parts.append(event.delta)
                    if event.done:
                        order.append(request.request_id)
                        return "".join(parts), event.usage, event.finish_reason

        async with self.engine.stream(long) as events:
            first_task = asyncio.create_task(collect(short))
            parts = [(await anext(events)).delta]
            late_task = asyncio.create_task(collect(late))
            async for event in events:
                parts.append(event.delta)
                if event.done:
                    order.append(long.request_id)
                    result = ("".join(parts), event.usage, event.finish_reason)

        a, b = await asyncio.gather(first_task, late_task)
        self.assertGreaterEqual(self.provider.refilled_rows, 1)
        self.assertLess(order.index(late.request_id), order.index(long.request_id))
        old = InferenceEngine(self.registry, {"local": PyTorchProvider(self.runner)})
        for req, actual in [(short, a), (late, b), (long, result)]:
            baseline = await old.infer(req)
            self.assertEqual(actual, (baseline.output, baseline.usage, baseline.finish_reason))

    async def test_mixed_lengths_and_many_replacements(self):
        jobs = [InferenceRequest("chat", prompt, max_tokens=length) for prompt, length in (
            ("c", 24), ("a b c", 4), ("b a", 1), ("a", 3),
            ("b c b a", 4), ("c c", 1), ("a b a", 2), ("a", 5),
        )]
        results = await asyncio.gather(*(self.engine.infer(req) for req in jobs))
        self.assertGreater(self.provider.refilled_rows, 0)
        self.assertLessEqual(max(self.provider.forward_sizes), 2)
        self.assertEqual(sum(k*v for k, v in self.provider.batch_sizes.items()), len(jobs))
        for req, response in zip(jobs, results, strict=True):
            expected = list(self.runner.tokens(req.prompt, req.max_tokens))
            self.assertEqual(response.output, "".join(s.text for s in expected))
            self.assertEqual(response.request_id, req.request_id)
            self.assertEqual(response.usage["completion_tokens"], len(expected))

    async def test_cancellation_reclaims_slot(self):
        async with self.engine.stream(InferenceRequest("chat", "a", max_tokens=30)) as stream:
            peer = asyncio.create_task(self.engine.infer(InferenceRequest("chat", "b", max_tokens=24)))
            await anext(stream)
        replacement = await self.engine.infer(InferenceRequest("chat", "c", max_tokens=2))
        self.assertEqual(replacement.usage["completion_tokens"], 2)
        self.assertFalse(peer.done())
        self.assertEqual((await peer).usage["completion_tokens"], 24)
        self.assertEqual(self.provider.refilled_rows, 1)

    async def test_budget_defers_incompatible_replacement(self):
        provider = ContinuousBatchProvider(
            self.runner, max_batch_size=2, max_batch_tokens=16, wait_ms=25
        )
        engine = InferenceEngine(self.registry, {"local": provider})
        async with engine.stream(InferenceRequest("chat", "a", max_tokens=8)) as stream:
            await anext(stream)
            late = asyncio.create_task(engine.infer(
                InferenceRequest("chat", "a b c a b c a b c", max_tokens=2)
            ))
            async for _ in stream:
                pass
        self.assertEqual((await late).usage["completion_tokens"], 2)
        self.assertEqual(provider.refilled_rows, 0)
        self.assertEqual(provider.batch_sizes, {1: 2})

    async def test_refill_failure_releases_all_jobs_and_recovers(self):
        with patch.object(BatchDecoder, "merge", side_effect=RuntimeError("private")):
            async with self.engine.stream(InferenceRequest("chat", "a", max_tokens=30)) as stream:
                await anext(stream)
                peer = asyncio.create_task(self.engine.infer(
                    InferenceRequest("chat", "b", max_tokens=6)
                ))
                with self.assertRaisesRegex(ProviderError, "^provider request failed$"):
                    async for _ in stream:
                        pass
            with self.assertRaises(ProviderError):
                await peer
        output = await self.engine.infer(InferenceRequest("chat", "c", max_tokens=2))
        self.assertEqual(output.usage["completion_tokens"], 2)


class PagedContinuousTests(ContinuousTests):
    """Replay refill, failure, cancellation and mixed-length tests using pages."""

    def setUp(self):
        super().setUp()
        self.provider = ContinuousBatchProvider(
            self.runner, max_batch_size=2, wait_ms=50, page_size=4, max_batch_tokens=56
        )
        self.engine = InferenceEngine(self.registry, {"local": self.provider})

    async def asyncTearDown(self):
        if self.provider._worker is not None:
            await self.provider._worker
        pool = self.provider.pool
        self.assertEqual(sorted(pool.free), list(range(pool.count)))
        self.assertEqual(self.provider.repacked_tokens, 0)

    async def test_budget_defers_incompatible_replacement(self):
        # Two 5-token rows need four pages despite fitting in 12 unrounded slots.
        provider = ContinuousBatchProvider(
            self.runner, max_batch_size=2, max_batch_tokens=12, page_size=4, wait_ms=25
        )
        engine = InferenceEngine(self.registry, {"local": provider})
        await asyncio.gather(*(engine.infer(InferenceRequest("chat", p, max_tokens=5))
                               for p in ("a", "b")))
        self.assertEqual(provider.batch_sizes, {1: 2})
        self.assertEqual(provider.refilled_rows, 0)
        self.assertEqual(provider.pool.peak_pages, 2)
        with self.assertRaises(ProviderError):
            await engine.infer(InferenceRequest("chat", "a", max_tokens=13))

    async def test_full_pool_recycles_before_refill(self):
        provider = ContinuousBatchProvider(
            self.runner, max_batch_size=2, max_batch_tokens=12, page_size=4, wait_ms=50
        )
        engine = InferenceEngine(self.registry, {"local": provider})
        async with engine.stream(InferenceRequest("chat", "a b c a b", max_tokens=4)) as events:
            short = asyncio.create_task(engine.infer(InferenceRequest("chat", "b", max_tokens=2)))
            await anext(events)
            late = asyncio.create_task(engine.infer(InferenceRequest("chat", "c", max_tokens=4)))
            async for _ in events:
                pass
        await asyncio.gather(short, late)
        await provider._worker
        self.assertEqual(provider.refilled_rows, 1)
        self.assertEqual(provider.pool.peak_pages, 3)
        self.assertEqual(sorted(provider.pool.free), [0, 1, 2])


class PrefixBatchTests(ContinuousTests):
    """Also run the cancellation, refill and failure tests with page sharing."""

    def setUp(self):
        super().setUp()
        self.provider = ContinuousBatchProvider(
            self.runner, max_batch_size=2, wait_ms=25, page_size=2,
            max_batch_tokens=64, prefix_cache=True,
        )
        self.engine = InferenceEngine(self.registry, {"local": self.provider})

    async def asyncTearDown(self):
        if self.provider._worker is not None:
            await self.provider._worker
        pool = self.provider.pool
        self.assertFalse(any(pool.prefix.refs.values()))
        self.assertEqual(sorted(pool.free + list(pool.prefix.idle)), list(range(pool.count)))

    async def test_shared_prefix_during_live_refill(self):
        prompt = "a b c a b"
        first = InferenceRequest("chat", prompt, max_tokens=28)
        late = InferenceRequest("chat", "a b c a c", max_tokens=5)
        async with self.engine.stream(first) as stream:
            await anext(stream)
            response = await self.engine.infer(late)
            async for _ in stream:
                pass
        self.assertEqual(self.provider.refilled_rows, 1)
        self.assertEqual(self.provider.pool.prefix.reused_tokens, 4)
        self.assertEqual(response.usage["prompt_tokens"], 5)
        expected = list(self.runner.tokens(late.prompt, late.max_tokens))
        self.assertEqual(response.output, "".join(s.text for s in expected))

    async def test_repeated_prompt_only_projects_suffix(self):
        widths = []
        handle = self.runner.model.embed_tokens.register_forward_pre_hook(
            lambda module, args: widths.append(args[0].size(1))
        )
        self.addCleanup(handle.remove)
        for _ in range(2):
            await self.engine.infer(InferenceRequest("chat", "a b c a b", max_tokens=1))
        self.assertEqual(widths, [5, 1])
        with self.assertRaisesRegex(ValueError, "page size"):
            ContinuousBatchProvider(self.runner, prefix_cache=True)


class ChunkedTests(ContinuousTests):
    def setUp(self):
        super().setUp()
        self.provider = ContinuousBatchProvider(
            self.runner, max_batch_size=2, wait_ms=10, page_size=4,
            max_batch_tokens=128, max_step_tokens=5, prefix_cache=True,
        )
        self.engine = InferenceEngine(self.registry, {"local": self.provider})

    async def asyncTearDown(self):
        if self.provider._worker:
            await self.provider._worker
        pool = self.provider.pool
        self.assertFalse(any(pool.prefix.refs.values()))
        self.assertEqual(sorted(pool.free + list(pool.prefix.idle)), list(range(pool.count)))
        self.assertLessEqual(self.provider.peak_step_tokens, 5)

    async def test_decode_precedes_each_partial_prefill(self):
        widths = []
        hook = self.runner.model.embed_tokens.register_forward_pre_hook(
            lambda module, args: widths.append(tuple(args[0].shape))
        )
        self.addCleanup(hook.remove)
        long = InferenceRequest("chat", "a b c " * 6, max_tokens=3)
        async with self.engine.stream(InferenceRequest("chat", "a", max_tokens=30)) as events:
            await anext(events)
            response = await self.engine.infer(long)
            async for _ in events:
                pass
        self.assertEqual(self.provider.partial_prefills, 4)
        start = widths.index((1, 4))
        self.assertEqual(widths[start - 1:start + 9], [(1, 1), (1, 4)] * 4 + [(1, 1), (1, 2)])
        self.assertEqual(response.usage, {"prompt_tokens": 18, "completion_tokens": 3})
        expected = list(self.runner.tokens(long.prompt, long.max_tokens))
        self.assertEqual(response.output, "".join(t.text for t in expected))

    async def test_prefix_hit_charges_only_suffix_for_chunk(self):
        for _ in range(2):
            response = await self.engine.infer(
                InferenceRequest("chat", "a b c " * 5, max_tokens=1)
            )
            self.assertEqual(response.usage["prompt_tokens"], 15)
        self.assertEqual(self.provider.partial_prefills, 2)
        self.assertEqual(self.provider.pool.prefix.reused_tokens, 12)

    async def test_cancel_during_partial_prefill(self):
        loop = asyncio.get_running_loop()
        started = asyncio.Event()
        original = BatchDecoder.prompt_step

        def notify(batch, budget):
            result = original(batch, budget)
            loop.call_soon_threadsafe(started.set)
            return result

        with patch.object(BatchDecoder, "prompt_step", notify):
            task = asyncio.create_task(self.engine.infer(
                InferenceRequest("chat", "a b c " * 25, max_tokens=5)
            ))
            await asyncio.wait_for(started.wait(), 2)
            task.cancel()
            with self.assertRaises(asyncio.CancelledError):
                await task
            await self.provider._worker
        self.assertFalse(self.provider.pool.prefix.edges)
        self.assertEqual(len(self.provider.pool.free), self.provider.pool.count)

    async def test_failure_mid_prompt_and_recovery(self):
        calls = 0

        def fail_second(module, args):
            nonlocal calls
            calls += 1
            if calls == 2:
                raise RuntimeError("failed chunk")

        hook = self.runner.model.norm.register_forward_pre_hook(fail_second)
        try:
            with self.assertRaises(ProviderError):
                await self.engine.infer(InferenceRequest("chat", "a b c " * 6, max_tokens=1))
        finally:
            hook.remove()
        self.assertFalse(self.provider.pool.prefix.edges)
        result = await self.engine.infer(InferenceRequest("chat", "a", max_tokens=1))
        self.assertEqual(result.usage["completion_tokens"], 1)

    async def test_one_token_budget_and_config(self):
        for value in [0, -1, True, 1.5]:
            with self.assertRaises(ValueError):
                ContinuousBatchProvider(self.runner, page_size=4, max_step_tokens=value)
        with self.assertRaises(ValueError):
            ContinuousBatchProvider(self.runner, max_step_tokens=4)
        provider = ContinuousBatchProvider(self.runner, page_size=4, max_step_tokens=1, wait_ms=0)
        engine = InferenceEngine(self.registry, {"local": provider})
        results = await asyncio.gather(*(engine.infer(
            InferenceRequest("chat", "a b c", max_tokens=3)
        ) for _ in range(2)))
        self.assertEqual(provider.peak_step_tokens, 1)
        self.assertEqual(provider.partial_prefills, 4)
        self.assertEqual(results[0].output, results[1].output)
