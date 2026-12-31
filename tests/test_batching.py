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
from inference_engine.choices import ChoiceCursor
from inference_engine.errors import ChoiceError, InferenceTimeoutError, ProviderError
from inference_engine.kv_cache import StaticKVCache
from inference_engine.llama import LlamaDecoder, LlamaSpec
from inference_engine.providers.batched import DynamicBatchProvider
from inference_engine.providers.continuous import ContinuousBatchProvider
from inference_engine.providers.pytorch import PyTorchProvider
from inference_engine.text_generation import TextRequest
from inference_engine.torch_runner import TorchRunner


def make_runner(kv_cache_dtype="auto"):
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
    return TorchRunner("tiny", model, fast, preallocate=True, kv_cache_dtype=kv_cache_dtype)


class BatchTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        self.runner = make_runner()
        self.registry = ModelRegistry([ModelSpec("chat", "local", "tiny", 8)])

    async def test_isolated_calibration_and_paged_execution(self):
        from inference_engine.calibration import calibrate

        costs = await asyncio.to_thread(calibrate, self.runner, capacity=64, page=4, batch=2,
                                        step=8, attention="torch", cpu=True, disk=True)
        for value in (costs.startup_ms, costs.lookup_ms, costs.host_ms, costs.disk_ms,
                      costs.decode[2][8], costs.prefill[1][16]):
            self.assertGreater(value, 0)
        options = dict(page_size=4, max_step_tokens=8, max_batch_tokens=64, max_batch_size=2,
                       prefix_cache=True, schedule_policy="cache-workload", admission_control="shadow")
        provider = ContinuousBatchProvider(self.runner, scheduling_cost=costs, **options)
        self.assertFalse(provider.pool.prefix.edges)
        engine = self.engine(provider)
        req = InferenceRequest("chat", "a b c a b c a b c", 4)
        expected = "".join(t.text for t in self.runner.tokens(req.prompt, 4))
        for _ in range(2):
            result = await engine.infer(req)
            self.assertEqual(result.output, expected)
        await provider._worker
        self.assertEqual(provider.pool.prefix.hits, 1)
        self.assertEqual(provider.pool.available, provider.pool.count)
        self.assertFalse(provider.admission.live)
        self.assertEqual(sum(provider.admission.class_counts.values()), 2)
        with self.assertRaises(ValueError):
            ContinuousBatchProvider(self.runner, scheduling_cost=costs, **(options | {"page_size": 2}))
        with self.assertRaises(ValueError):
            calibrate(self.runner, capacity=64, page=0, batch=2, step=8, attention="torch")

    async def test_simulated_admission_preserves_tokens_and_releases_pages(self):
        from inference_engine.scheduling_cost import SchedulingCost

        costs = SchedulingCost(4, 8, {1: {8: 5}, 2: {8: 8}}, {1: {8: 2}, 2: {8: 3}})
        options = dict(page_size=4, max_step_tokens=8, max_batch_tokens=64, max_batch_size=2,
                       prefix_cache=True, schedule_policy="cache-workload", admission_control="shadow",
                       scheduling_cost=costs, simulate_batches=True)
        for invalid in (dict(preempt=True), dict(admission_control="off"), dict(scheduling_cost=None)):
            with self.assertRaises(ValueError):
                ContinuousBatchProvider(self.runner, **(options | invalid))
        provider = ContinuousBatchProvider(self.runner, **options)
        engine = self.engine(provider)
        prompts = ["a b", "c", "a b c a b c a b c a", "a b c a b c a b c b"] * 3
        async with asyncio.timeout(10):
            results = await asyncio.gather(*(engine.infer(InferenceRequest("chat", x, 5)) for x in prompts))
            await provider._worker
        for prompt, result in zip(prompts, results, strict=True):
            self.assertEqual(result.output, "".join(t.text for t in self.runner.tokens(prompt, 5)))
        self.assertEqual(provider.admission.simulator.calls, len(prompts))
        self.assertEqual(provider.admission.simulator.fallbacks, 0)
        self.assertEqual(provider.pool.available, provider.pool.count)
        self.assertFalse(provider.admission.live)

    async def test_plan_replay_observes_token_steps_and_releases_pages(self):
        from inference_engine.execution_plan import Plan
        from inference_engine.execution_tuning import replay
        from inference_engine.projections import fuse_projections

        fuse_projections(self.runner.model)
        self.runner.eos = set()
        workload = ["a b", "b c a", "a b"]
        original, stats = await replay(self.runner, Plan(), {}, 128, workload, 4)
        chunked, measured = await replay(self.runner, Plan(batch=2, step=2), {}, 128, workload, 4)
        self.assertEqual(original, chunked)
        self.assertEqual(stats["tokens"], 12)
        self.assertGreater(measured["chunks"], 0)
        self.assertGreater(stats["ttft_ms"], 0)
        self.assertGreater(stats["itl_ms"], 0)

    async def test_cache_workload_disk_estimate_and_restore(self):
        from types import SimpleNamespace

        provider = ContinuousBatchProvider(
            self.runner, page_size=4, max_batch_tokens=12, max_batch_size=1, wait_ms=0,
            prefix_cache=True, cpu_kv_tokens=8, disk_kv_tokens=24, schedule_policy="cache-workload")
        host = provider.pool.host
        self.addCleanup(host.close)
        engine = self.engine(provider)
        prompt = " ".join(["a"] * 9)
        request = InferenceRequest("chat", prompt, 2)
        row = SimpleNamespace(ids=self.runner.tokenizer.encode(prompt), adapter=None)
        first = await engine.infer(request)
        await provider._worker
        self.assertEqual(provider.slo.prompt_work(row), 2)
        await engine.infer(InferenceRequest("chat", " ".join(["b"] * 9), 2))
        await provider._worker
        self.assertEqual(provider.slo.prompt_work(row), 8)
        self.assertEqual(host.disk.hits, 0)
        restored = await engine.infer(request)
        await provider._worker
        self.assertEqual(restored.output, first.output)
        self.assertEqual(host.disk.hits, 1)
        self.assertEqual(provider.pool.available, provider.pool.count)

    async def test_waiting_job_prefetch_in_both_scheduler_loops(self):
        for step in (None, 3):
            provider = ContinuousBatchProvider(
                self.runner, page_size=4, max_batch_tokens=12, max_step_tokens=step,
                max_batch_size=1, wait_ms=0, prefix_cache=True, cpu_kv_tokens=8,
                disk_kv_tokens=24, async_disk=True, kv_prefetch=True, async_kv=True,
            )
            host = provider.pool.host
            self.addCleanup(host.close)
            engine = self.engine(provider)

            async def request(word):
                return await engine.infer(InferenceRequest("chat", " ".join([word] * 9), max_tokens=2))

            expected = await request("a")
            await request("b")
            _, actual = await asyncio.gather(request("c"), request("a"))
            await provider._worker
            self.assertEqual(actual.output, expected.output)
            self.assertEqual(host.io.completed, 1)
            self.assertEqual(host.disk.hits, 0)
            self.assertEqual(host.hits, 1)
            self.assertFalse(host.io.pending)
            self.assertEqual(host.available, host.count)
            self.assertEqual(host.disk.available, host.disk.count)

    async def test_window_admits_prompts_longer_than_the_page_pool(self):
        self.runner.model.set_sliding_window(5)
        provider = ContinuousBatchProvider(
            self.runner, page_size=4, max_batch_tokens=16, max_step_tokens=7,
            max_batch_size=2, preempt=True, wait_ms=1,
        )
        engine = self.engine(provider)
        prompts = ["a b " * 19, "b c " * 14]
        responses = await asyncio.gather(*[
            engine.infer(InferenceRequest("chat", prompt, max_tokens=8)) for prompt in prompts
        ])
        for response, prompt in zip(responses, prompts, strict=True):
            self.assertEqual(response.output, "".join(t.text for t in self.runner.tokens(prompt, 8)))
        self.assertLessEqual(provider.pool.peak_pages, 4)
        self.assertEqual(provider.pool.available, provider.pool.count)

    def test_overlapping_choices_allow_eos_only_at_terminal(self):
        for selection, expected in [(4, 4), (2, 2)]:
            cursor = ChoiceCursor(self.runner, ("a", "a b"), 2)
            logits = torch.zeros(5)
            logits[4] = 100
            self.assertEqual(cursor.advance(logits, None), (1, False))
            logits[selection] = 200
            self.assertEqual(cursor.advance(logits, None), (expected, True))

    def test_choice_rejects_lossy_text_special_tokens_and_truncation(self):
        for text in ("a   b", "<eos>", "a b c", "unknown"):
            with self.subTest(text=text), self.assertRaises(ChoiceError):
                ChoiceCursor(self.runner, (text,), 2)

    async def test_mixed_constrained_and_free_streams(self):
        engine = self.engine(DynamicBatchProvider(self.runner, max_batch_size=2, wait_ms=100))
        request = TextRequest("chat", "b", choices=("a b", "a c"), seed=0,
                              temperature=.8, top_k=2, top_p=.9)
        free = InferenceRequest("chat", "a", max_tokens=4)

        async def collect():
            async with engine.stream(request) as stream:
                return [e async for e in stream]

        events, normal = await asyncio.gather(collect(), engine.infer(free))
        label = "".join(event.delta for event in events)
        self.assertIn(label, request.choices)
        self.assertEqual(events[-1].finish_reason, "stop")
        self.assertEqual(events[-1].usage["completion_tokens"], 2)
        self.assertEqual(normal.output, "".join(t.text for t in self.runner.tokens("a", 4)))
        self.assertEqual((await engine.infer(request)).output, label)

    async def test_choice_reserves_only_longest_path(self):
        engine = self.engine(ContinuousBatchProvider(
            self.runner, page_size=2, max_batch_tokens=4, prefix_cache=True, wait_ms=0,
        ))
        request = TextRequest("chat", "a b c", max_tokens=8, choices=("b c",))
        self.assertEqual((await engine.infer(request)).output, "b c")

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

    async def test_stop_across_tokens_releases_pages_early(self):
        request = TextRequest("chat", "c", max_tokens=8, temperature=1, stop=("a b",))
        with patch("inference_engine.batch_decoder.select_token", side_effect=[1, 2]) as draw:
            result = await self.engine.infer(request)
        self.assertEqual(draw.call_count, 2)
        self.assertEqual(result.output, "")
        self.assertEqual(result.finish_reason, "stop")
        self.assertEqual(result.usage["completion_tokens"], 2)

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


class SLOTests(PagedContinuousTests):
    """Run the existing paged refill and cancellation checks with deadline admission."""

    def setUp(self):
        super().setUp()
        self.provider = ContinuousBatchProvider(
            self.runner, max_batch_size=2, wait_ms=25, page_size=2,
            max_batch_tokens=64, schedule_policy="slo",
        )
        self.engine = InferenceEngine(self.registry, {"local": self.provider})

    async def test_adaptive_drain_and_refill(self):
        from inference_engine.slo import Targets

        for step in (None, 8):
            provider = ContinuousBatchProvider(
                self.runner, max_batch_size=3, wait_ms=50, page_size=2, max_batch_tokens=96,
                max_step_tokens=step, schedule_policy="slo", admission_control="shadow",
                adaptive_min_rows=1, slo_targets=Targets(gap_ms=.0001))
            engine = InferenceEngine(self.registry, {"local": provider})
            jobs = [InferenceRequest("chat", "a", n) for n in (14, 17, 19, 3, 4, 5)]
            async with asyncio.timeout(10):
                results = await asyncio.gather(*(engine.infer(req) for req in jobs))
                await provider._worker
            self.assertLess(provider.row_limit, 3)
            self.assertEqual(provider.admission.batch, provider.row_limit)
            self.assertEqual(provider.pool.available, provider.pool.count)
            self.assertFalse(provider.admission.live)
            for request, result in zip(jobs, results, strict=True):
                expected = self.runner.tokens(request.prompt, request.max_tokens)
                self.assertEqual(result.output, "".join(t.text for t in expected))

    def test_adaptive_requires_slo_and_valid_step_floor(self):
        for options in ({}, dict(schedule_policy="slo", max_step_tokens=1)):
            with self.assertRaises(ValueError):
                ContinuousBatchProvider(self.runner, page_size=2, adaptive_min_rows=2, **options)

    async def test_rejection_and_cancellation_release_virtual_pages(self):
        from inference_engine.errors import AdmissionRejected

        provider = ContinuousBatchProvider(
            self.runner, max_batch_size=1, wait_ms=0, page_size=2, max_batch_tokens=8,
            schedule_policy="slo", admission_control="enforce", admission_kv_waves=1,
        )
        engine = InferenceEngine(self.registry, {"local": provider})
        provider._worker = asyncio.current_task()
        async with asyncio.timeout(5):
            task = asyncio.create_task(engine.infer(InferenceRequest("chat", "a b c", 5)))
            while not provider._pending:
                provider._changed.clear()
                await provider._changed.wait()
            request = InferenceRequest("chat", "b", 2)
            with self.assertRaises(AdmissionRejected) as error:
                await engine.infer(request)
            self.assertEqual(error.exception.reason, "kv_pressure")
            self.assertEqual(provider.pool.available, provider.pool.count)
            task.cancel()
            with self.assertRaises(asyncio.CancelledError):
                await task
            self.assertFalse(provider.admission.live)
            provider._worker = None
            await engine.infer(request)
            await provider._worker
            self.assertEqual(provider.admission.predictions, 1)
            self.assertFalse(provider.admission.live)

    async def test_workload_same_tier_with_admission_and_adaptive_rows(self):
        from inference_engine.slo import Targets

        for step in (None, 4):
            provider = ContinuousBatchProvider(
                self.runner, max_batch_size=2, wait_ms=0, page_size=2, max_batch_tokens=64,
                schedule_policy="workload", max_step_tokens=step, slo_targets=Targets(16, 2000, 5000, 500),
                admission_control="shadow", adaptive_min_rows=1)
            engine = InferenceEngine(self.registry, {"local": provider})
            provider._worker = asyncio.current_task()
            tasks = []
            async with asyncio.timeout(5):
                for limit in (10, 2, 3):
                    tasks.append(asyncio.create_task(engine.infer(InferenceRequest("chat", "a", limit))))
                    while len(provider._pending) < len(tasks):
                        provider._changed.clear()
                        await provider._changed.wait()
                # Model close arrivals even on slow CI machines.
                for job in provider._pending:
                    job.started = provider._pending[-1].started
                provider._worker = asyncio.create_task(provider._drain())
                responses = await asyncio.gather(*tasks)
                await provider._worker
            self.assertEqual(provider.slo.promotions, 2)
            self.assertEqual(provider.slo.started_by_class, {"decode": 1, "interactive": 2})
            self.assertFalse(provider.admission.live)
            self.assertEqual(provider.pool.available, provider.pool.count)
            for result, limit in zip(responses, (10, 2, 3), strict=True):
                self.assertEqual(result.output, "".join(t.text for t in self.runner.tokens("a", limit)))

    async def test_short_request_overtakes_queued_bulk(self):
        from inference_engine.slo import Targets

        for step in (None, 3):
            provider = ContinuousBatchProvider(
                self.runner, max_batch_size=1, wait_ms=0, page_size=2, max_batch_tokens=16,
                schedule_policy="slo", max_step_tokens=step, slo_targets=Targets(4, 1000, 5000, 100),
            )
            engine = InferenceEngine(self.registry, {"local": provider})
            provider._worker = asyncio.current_task()
            tasks = []
            async with asyncio.timeout(5):
                for prompt in ("a b c a b", "a"):
                    tasks.append(asyncio.create_task(engine.infer(InferenceRequest("chat", prompt, 2))))
                    while len(provider._pending) < len(tasks):
                        provider._changed.clear()
                        await provider._changed.wait()
                provider._worker = asyncio.create_task(provider._drain())
                bulk, short = await asyncio.gather(*tasks)
                await provider._worker
            self.assertEqual(provider.slo.promotions, 1)
            self.assertEqual(provider.slo.first, 2)
            self.assertEqual(short.usage["prompt_tokens"], 1)
            self.assertEqual(bulk.usage["prompt_tokens"], 5)
            self.assertEqual(provider.pool.available, provider.pool.count)


class LongestPrefixTests(PrefixBatchTests):
    """Run refill, cancellation, failure and cache checks with LPM enabled."""

    def setUp(self):
        super().setUp()
        self.provider = ContinuousBatchProvider(
            self.runner, max_batch_size=2, wait_ms=25, page_size=2, max_batch_tokens=64,
            prefix_cache=True, schedule_policy="lpm",
        )
        self.engine = InferenceEngine(self.registry, {"local": self.provider})

    def test_policy_requires_prefix_cache(self):
        with self.assertRaisesRegex(ValueError, "prefix caching"):
            ContinuousBatchProvider(self.runner, page_size=2, schedule_policy="lpm")
        with self.assertRaisesRegex(ValueError, "schedule_policy"):
            ContinuousBatchProvider(self.runner, schedule_policy="unknown")

    async def test_queued_hit_runs_before_miss(self):
        for policy in ("lpm", "cache-workload"):
            with self.subTest(policy=policy):
                await self.check_queued_hit(policy)

    async def check_queued_hit(self, policy):
        for budget, preempt in [(None, False), (3, False), (3, True)]:
            provider = ContinuousBatchProvider(
                self.runner, max_batch_size=1, wait_ms=0, page_size=2, max_batch_tokens=16,
                prefix_cache=True, schedule_policy=policy, max_step_tokens=budget, preempt=preempt,
                admission_control="shadow" if policy == "cache-workload" else "off",
            )
            engine = InferenceEngine(self.registry, {"local": provider})
            warm = InferenceRequest("chat", "a b c a b", max_tokens=2)
            cold = InferenceRequest("chat", "c c c a b", max_tokens=2)
            expected = await engine.infer(warm)
            # Hold the worker until both tokenizations complete in a known order.
            await provider._worker
            provider._worker = asyncio.current_task()
            tasks = []
            async with asyncio.timeout(3):
                for request in (cold, warm):
                    tasks.append(asyncio.create_task(engine.infer(request)))
                    while len(provider._pending) < len(tasks):
                        provider._changed.clear()
                        await provider._changed.wait()
                for job in provider._pending:
                    job.started = provider._pending[-1].started
                provider._worker = asyncio.create_task(provider._drain())
                miss, hit = await asyncio.gather(*tasks)
                await provider._worker
            if provider.slo:
                self.assertEqual(provider.slo.promotions, 1)
                self.assertGreater(provider.slo.discounts, 0)
                self.assertFalse(provider.admission.live)
            else:
                self.assertEqual(provider.prefix_promotions, 1)
            self.assertEqual(provider.pool.prefix.hits, 1)
            self.assertEqual(hit.output, expected.output)
            self.assertEqual(miss.request_id, cold.request_id)
            self.assertEqual(provider.pool.available, provider.pool.count)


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


class PreemptionTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        self.runner = make_runner()
        self.registry = ModelRegistry([ModelSpec("chat", "local", "tiny", 32)])

    def setup_engine(self, capacity=16, slots=2, step=4, prefix=False, host=0, **options):
        self.provider = ContinuousBatchProvider(
            self.runner, max_batch_size=slots, wait_ms=100, page_size=4,
            max_batch_tokens=capacity, max_step_tokens=step, prefix_cache=prefix, preempt=True,
            cpu_kv_tokens=host, **options,
        )
        return InferenceEngine(self.registry, {"local": self.provider}, timeout_seconds=5)

    async def asyncTearDown(self):
        if not hasattr(self, "provider"):
            return
        if self.provider._worker:
            await self.provider._worker
        pool = self.provider.pool
        idle = list(pool.prefix.idle) if pool.prefix else []
        self.assertEqual(sorted(pool.free + idle), list(range(pool.count)))
        self.assertLessEqual(self.provider.peak_step_tokens, self.provider.max_step_tokens)

    async def compare(self, engine, prompts, limit):
        requests = [InferenceRequest("chat", p, max_tokens=limit) for p in prompts]
        outputs = await asyncio.gather(*(engine.infer(r) for r in requests))
        for request, result in zip(requests, outputs, strict=True):
            expected = list(self.runner.tokens(request.prompt, limit))
            self.assertEqual(result.output, "".join(t.text for t in expected))
            self.assertEqual(result.request_id, request.request_id)
            self.assertEqual(result.finish_reason, expected[-1].finish_reason)
            self.assertEqual(result.usage, {"prompt_tokens": expected[-1].prompt_tokens,
                                           "completion_tokens": len(expected)})

    async def test_disk_snapshot_and_corrupt_replay(self):
        for asynchronous, fail in ((False, False), (False, True), (True, False), (True, True)):
            self.runner = make_runner("int8")
            engine = self.setup_engine(step=3, host=4, disk_kv_tokens=8, async_kv=True,
                                       async_disk=asynchronous)
            host = self.provider.pool.host
            self.addCleanup(host.close)
            disk = host.disk
            original = disk._read

            def read(slot, *args):
                if fail and disk.read:
                    raise OSError("second page unreadable")
                original(slot, *args)

            with patch.object(disk, "_read", side_effect=read):
                await self.compare(engine, ["a", "b"], 14)
                await self.provider._worker
            self.assertEqual(self.provider.recomputed_tokens, 8 if fail else 0)
            self.assertEqual((disk.snapshots, disk.resumes, disk.errors), (1, int(not fail), int(fail)))
            self.assertEqual(len(disk.free), disk.count)
            self.assertEqual(host.available, host.count)

    async def test_adaptive_replay_without_prefix_cache(self):
        engine = self.setup_engine(step=3, host=16, async_kv=True, offload_policy="adaptive")
        host = self.provider.pool.host
        self.addCleanup(host.close)
        host.feedback.write_ms = 1e6
        host.feedback.prefill_ms = 1
        await self.compare(engine, ["a", "b"], 14)
        await self.provider._worker
        self.assertEqual(self.provider.recomputed_tokens, 8)
        self.assertEqual(host.policy.skipped_snapshots, 1)
        self.assertEqual(host.available, host.count)

    async def test_async_int8_snapshot_and_small_history_policy(self):
        self.runner = make_runner("int8")
        for threshold in (8, 9):
            engine = self.setup_engine(step=3, prefix=True, host=16, async_kv=True,
                                       min_spill_tokens=threshold, offload_policy="reuse")
            host = self.provider.pool.host
            self.addCleanup(host.close)
            await self.compare(engine, ["a", "b"], 14)
            await self.provider._worker
            self.assertEqual(self.provider.recomputed_tokens, 8 if threshold == 9 else 0)
            self.assertEqual(host.resumes, int(threshold == 8))
            self.assertEqual(host.policy.skipped_snapshots, int(threshold == 9))
            self.assertEqual(host.available, host.count)
            self.assertFalse(host.transfers.pending)

    async def test_cpu_snapshot_and_recompute_fallback(self):
        for dtype in ("auto", "int8"):
            self.runner = make_runner(dtype)
            for host_tokens, prefix in ((4, True), (8, True), (8, False)):
                engine = self.setup_engine(step=3, prefix=prefix, host=host_tokens)
                await self.compare(engine, ["a", "b"], 14)
                await self.provider._worker
                host = self.provider.pool.host
                self.assertEqual(self.provider.preemptions, 1)
                self.assertEqual(host.available, host.count)
                if host_tokens == 4:
                    self.assertEqual((host.fallbacks, self.provider.recomputed_tokens), (1, 8))
                else:
                    self.assertEqual((host.snapshots, host.resumes), (1, 1))
                    self.assertEqual(self.provider.recomputed_tokens, 0)
                    self.assertFalse(host.prefix.edges)

    async def test_snapshot_cleanup_on_cancel_and_restore_failure(self):
        from inference_engine.providers.preemption import Preemption

        for cancel in (True, False):
            engine = self.setup_engine(prefix=True, host=16)
            host = self.provider.pool.host
            original = Preemption.protect_decode
            loop = asyncio.get_running_loop()
            tasks = {}

            def cancel_paused(policy, *args):
                partial = original(policy, *args)
                if policy.paused:
                    victim = next(iter(policy.paused))
                    loop.call_soon_threadsafe(tasks[victim.row.ids[0]].cancel)
                return partial

            hook = (patch.object(Preemption, "protect_decode", cancel_paused) if cancel else
                    patch.object(host, "resume", side_effect=RuntimeError("restore failed")))
            with hook:
                for i, prompt in enumerate(("a", "b"), 1):
                    tasks[i] = asyncio.create_task(engine.infer(
                        InferenceRequest("chat", prompt, max_tokens=15)))
                results = await asyncio.gather(*tasks.values(), return_exceptions=True)
                await self.provider._worker
            expected = asyncio.CancelledError if cancel else ProviderError
            self.assertTrue(any(isinstance(r, expected) for r in results))
            self.assertEqual(host.snapshots, 1)
            self.assertEqual(host.available, host.count)
            self.assertEqual(self.provider.pool.available, self.provider.pool.count)

    async def test_int8_preemption_matches_static_quantized_decode(self):
        self.runner = make_runner("int8")
        await self.compare(self.setup_engine(step=3), ["a", "b"], 14)
        self.assertEqual(self.provider.pool.layers[0].dtype, torch.int8)
        self.assertEqual(self.provider.preemptions, 1)
        self.assertEqual(self.provider.resumptions, 1)

    async def test_simultaneous_growth_and_chunked_replay(self):
        await self.compare(self.setup_engine(step=3), ["a", "b"], 14)
        self.assertEqual(self.provider.preemptions, 1)
        self.assertEqual(self.provider.resumptions, 1)
        self.assertEqual(self.provider.recomputed_tokens, 8)

    async def test_multiple_victims_keep_fifo_order(self):
        restored = []
        initial = []
        original = BatchDecoder.restore
        prefill = BatchDecoder._prefill

        def capture(batch):
            initial.extend(row.ids for row in batch.rows)
            prefill(batch)


        def record(batch, checkpoint):
            restored.append(batch.rows[0].ids)
            original(batch, checkpoint)

        engine = self.setup_engine(capacity=12, slots=3)
        with (patch.object(BatchDecoder, "restore", record),
              patch.object(BatchDecoder, "_prefill", capture)):
            await self.compare(engine, ["a", "b", "c"], 12)
        self.assertEqual(self.provider.preemptions, 2)
        self.assertEqual(self.provider.resumptions, 2)
        self.assertEqual(self.provider.recomputed_tokens, 8)
        self.assertEqual(restored, initial[1:])

    async def test_older_decode_can_displace_unfinished_prefill(self):
        engine = self.setup_engine(capacity=12, step=2)
        # One decoder crosses from page one to two while the eight-token
        # prompt is still advancing one token per tick.
        run = self.provider._run

        async def short_first(jobs):
            # The two tokenizer workers may finish in either order.
            jobs.sort(key=lambda job: len(job.row.ids))
            await run(jobs)

        with patch.object(self.provider, "_run", short_first):
            await self.compare(engine, ["a", "b c b c b c b c"], 5)
        self.assertEqual(self.provider.prefill_restarts, 1)
        self.assertEqual(self.provider.preemptions, 0)

    async def test_shared_pages_and_private_replay(self):
        engine = self.setup_engine(step=12, prefix=True)
        await self.compare(engine, ["a b c a b", "a b c a c"], 12)
        self.assertEqual(self.provider.preemptions, 1)
        self.assertEqual(self.provider.pool.prefix.requests, 2)
        self.assertTrue(all(parent is None for parent, _ in self.provider.pool.prefix.edges))

    async def test_seed_survives_preemption_and_mixed_greedy_rows(self):
        self.runner.eos = set()  # Force both rows to grow beyond the shared pool.
        engine = self.setup_engine()
        requests = [TextRequest("chat", prompt, max_tokens=15, temperature=.8,
                                seed=seed, top_k=4, top_p=.95)
                    for prompt, seed in (("a", 0), ("b", 41))]
        serial = [await engine.infer(request) for request in requests]
        mixed = await asyncio.gather(*(engine.infer(r) for r in reversed(requests)))
        self.assertEqual(self.provider.resumptions, 1)
        self.assertEqual([r.output for r in serial], [r.output for r in reversed(mixed)])
        greedy = TextRequest("chat", "c", max_tokens=3, temperature=0, seed=42, top_k=2)
        first, second = await asyncio.gather(engine.infer(requests[0]), engine.infer(greedy))
        self.assertEqual(first.output, serial[0].output)
        self.assertEqual(second.output, (await engine.infer(InferenceRequest(
            "chat", "c", max_tokens=3))).output)

    async def test_choice_cursor_survives_preemption(self):
        engine = self.setup_engine(step=3)
        labels = ("a b c " * 4 + "a b", "b c a " * 4 + "b c")
        requests = [TextRequest("chat", p, max_tokens=15, choices=(label,))
                    for p, label in zip(("a", "b"), labels, strict=True)]
        answers = await asyncio.gather(*(engine.infer(r) for r in requests))
        self.assertEqual(self.provider.resumptions, 1)
        self.assertEqual(tuple(a.output for a in answers), labels)
        self.assertTrue(all(a.finish_reason == "stop" for a in answers))

    async def test_sampling_never_repeated(self):
        engine = self.setup_engine()
        with patch("inference_engine.batch_decoder.select_token", side_effect=[1, 2, 3] * 10) as draw:
            results = await asyncio.gather(*(engine.infer(
                InferenceRequest("chat", p, max_tokens=15, temperature=0.7)
            ) for p in ("a", "b")))
        self.assertEqual(draw.call_count, 30)
        self.assertEqual(self.provider.resumptions, 1)
        self.assertTrue(all(r.usage["completion_tokens"] == 15 for r in results))

    async def test_cancel_paused_job(self):
        from inference_engine.providers.preemption import Preemption

        engine = self.setup_engine()
        original = Preemption.protect_decode
        tasks = {}

        def cancel_victim(policy, *args):
            partial = original(policy, *args)
            if policy.paused:
                victim = next(iter(policy.paused))
                tasks[victim.row.ids[0]].cancel()
            return partial

        with patch.object(Preemption, "protect_decode", cancel_victim):
            for i, prompt in enumerate(("a", "b"), 1):
                tasks[i] = asyncio.create_task(engine.infer(
                    InferenceRequest("chat", prompt, max_tokens=15)
                ))
            results = await asyncio.gather(*tasks.values(), return_exceptions=True)
        self.assertEqual(sum(isinstance(r, asyncio.CancelledError) for r in results), 1)
        self.assertEqual(self.provider.resumptions, 0)
        self.assertEqual(self.provider.preemptions, 1)

    async def test_replay_failure_and_worker_recovery(self):
        engine = self.setup_engine()
        original = BatchDecoder.prompt_step

        def fail_replay(batch, budget):
            if batch.replay_ids and batch.cache is not None:
                raise RuntimeError("second replay chunk")
            return original(batch, budget)

        with patch.object(BatchDecoder, "prompt_step", fail_replay):
            outputs = await asyncio.gather(*(engine.infer(
                InferenceRequest("chat", p, max_tokens=14)
            ) for p in ("a", "b")), return_exceptions=True)
        self.assertEqual(sum(isinstance(r, ProviderError) for r in outputs), 1)
        await self.compare(engine, ["c"], 3)

    async def test_oversized_request_and_invalid_options(self):
        with self.assertRaises(ValueError):
            ContinuousBatchProvider(self.runner, page_size=4, preempt=True)
        engine = self.setup_engine()
        with self.assertRaises(ProviderError):
            await engine.infer(InferenceRequest("chat", "a", max_tokens=17))

    async def test_repeated_refills_under_pressure(self):
        engine = self.setup_engine(capacity=24, slots=4, step=6, prefix=True)
        prompts = ["a", "b", "c", "a b", "a b c a b", "b c", "c a b", "a b c a c"] * 2
        await self.compare(engine, prompts, 17)
        self.assertGreater(self.provider.preemptions, 1)
        self.assertEqual(self.provider.preemptions, self.provider.resumptions)
        self.assertGreater(self.provider.refilled_rows, 0)
