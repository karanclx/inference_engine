"""Offline speculative verification, cache rollback and stream isolation."""

import asyncio
import unittest
from importlib.util import find_spec
from unittest.mock import patch

if find_spec("torch") is None or find_spec("transformers") is None:
    raise unittest.SkipTest("install the pytorch extra for speculative tests")

import torch
from tokenizers import Tokenizer, models, pre_tokenizers
from transformers import PreTrainedTokenizerFast

from inference_engine import InferenceEngine, InferenceRequest, ModelRegistry, ModelSpec
from inference_engine.kv_cache import StaticKVCache
from inference_engine.llama import LlamaDecoder, LlamaSpec
from inference_engine.providers.pytorch import PyTorchProvider
from inference_engine.speculative import NGramDraft, SpeculationStats, SpeculativeRunner, verify
from inference_engine.torch_runner import TorchRunner


def runner(seed=1, layers=2, kv_cache_dtype="auto"):
    tokenizer = Tokenizer(models.WordLevel(
        {"<unk>": 0, "a": 1, "b": 2, "c": 3, "d": 4, "e": 5}, unk_token="<unk>"
    ))
    tokenizer.pre_tokenizer = pre_tokenizers.Whitespace()
    fast = PreTrainedTokenizerFast(tokenizer_object=tokenizer, unk_token="<unk>")
    spec = LlamaSpec(
        vocab_size=6, hidden_size=32, intermediate_size=48, num_hidden_layers=layers,
        num_attention_heads=4, num_key_value_heads=2, max_position_embeddings=64,
        head_dim=8, rms_norm_eps=1e-6, rope_theta=10000, tie_word_embeddings=False,
        eos_token_id=[],
    )
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(seed)
        model = LlamaDecoder(spec).requires_grad_(False)
    return TorchRunner("tiny", model, fast, preallocate=True, kv_cache_dtype=kv_cache_dtype)


class SpeculativeTests(unittest.TestCase):
    def setUp(self):
        self.target = runner()

    def test_longest_match_overlap_and_incremental_index(self):
        lookup = NGramDraft()
        ids = [1, 2, 3, 4, 2, 3, 5, 1, 2, 3]
        self.assertEqual(lookup.propose(ids, 2), [4, 2])
        self.assertEqual(lookup.propose(ids + [9, 8], 3), [])
        self.assertEqual(NGramDraft().propose([1, 2, 1, 2], 5), [1, 2, 1, 2, 1])

    def test_acceptance_correction_bonus_and_eos(self):
        scores = torch.eye(4)
        for guesses, eos, expected in [
            ([3, 1, 2], set(), [0]), ([0, 3, 2], set(), [0, 1]),
            ([0, 1, 2], set(), [0, 1, 2, 3]), ([0, 1, 2], {1}, [0, 1]),
            ([0, 3, 2], {1}, [0, 1]),
        ]:
            self.assertEqual(verify(scores, guesses, [], 0, eos, SpeculationStats()), expected)

    def test_sampled_draft_correction_uses_positive_residual(self):
        scores = torch.tensor([[0.2, 0.3, 0.5], [0.2, 0.3, 0.5]]).log()
        draft = [torch.tensor([0.6, 0.1, 0.3])]
        with patch("torch.rand", return_value=torch.tensor(0.9)), \
                patch("torch.multinomial", return_value=torch.tensor([2])) as draw:
            self.assertEqual(verify(scores, [0], draft, 1, set(), SpeculationStats()), [2])
            torch.testing.assert_close(draw.call_args.args[0], torch.tensor([0., 0.2, 0.2]))
        with patch("torch.rand", return_value=torch.tensor(0.1)):
            self.assertEqual(verify(scores, [0], draft, 1, {0}, SpeculationStats()), [0])

    def test_identical_draft_advances_over_bonus(self):
        stats = SpeculationStats()
        spec = SpeculativeRunner(self.target, 3, runner())
        steps = list(spec.tokens("a b", 14, stats=stats))
        self.assertEqual(steps, list(self.target.tokens("a b", 14)))
        self.assertEqual(stats.target_forwards, 5)
        self.assertEqual(stats.accepted, stats.proposed)
        self.assertEqual(stats.bonus, 3)
        self.assertEqual(stats.draft_forwards, 9)

    def test_int8_rollback_matches_quantized_target(self):
        target = runner(kv_cache_dtype="int8")
        draft = runner(29, 1, kv_cache_dtype="int8")
        stats = SpeculationStats()
        steps = list(SpeculativeRunner(target, 5, draft).tokens("a c b", 40, stats=stats))
        self.assertGreater(stats.corrections, 0)
        self.assertEqual(steps, list(target.tokens("a c b", 40)))

    def test_smaller_draft_rollback_matches_full_stream(self):
        spec = SpeculativeRunner(self.target, 5, runner(29, 1))
        stats = SpeculationStats()
        actual = list(spec.tokens("a c b", 40, stats=stats))
        self.assertEqual(actual, list(self.target.tokens("a c b", 40)))
        self.assertGreater(stats.corrections, 0)
        self.assertEqual(len(actual), stats.target_forwards + stats.accepted)

    def test_sampling_with_both_proposers_and_budget_edges(self):
        for draft in (None, runner(33, 1)):
            spec = SpeculativeRunner(self.target, 8, draft)
            for limit in (1, 2, 3, 16):
                steps = list(spec.tokens("a b a b", limit, 0.7))
                self.assertEqual(len(steps), limit)
                self.assertEqual(steps[-1].finish_reason, "length")
                self.assertEqual([s.completion_tokens for s in steps], list(range(1, limit + 1)))
            with self.assertRaises(ValueError):
                list(spec.tokens("a b", 63))

    def test_eos_inside_accepted_block_stops_immediately(self):
        expected = list(self.target.tokens("a b", 8))
        stop = next(s for s in expected[1:] if s.token_id != expected[0].token_id)
        self.target.eos = {stop.token_id}
        stats = SpeculationStats()
        spec = SpeculativeRunner(self.target, 6, self.target)
        steps = list(spec.tokens("a b", 8, stats=stats))
        self.assertEqual(steps, list(self.target.tokens("a b", 8)))
        self.assertEqual(steps[-1].finish_reason, "stop")
        self.assertEqual(stats.target_forwards, 2)
        self.assertEqual(stats.bonus, 0)

    def test_full_context_never_verifies_past_budget(self):
        spec = SpeculativeRunner(self.target, 64, self.target)
        steps = list(spec.tokens("a b", 62))
        self.assertEqual(steps, list(self.target.tokens("a b", 62)))

    def test_stop_on_first_prediction_without_drafting(self):
        token = next(self.target.tokens("a", 1)).token_id
        self.target.eos = {token}
        stats = SpeculationStats()
        steps = list(SpeculativeRunner(self.target).tokens("a", 8, stats=stats))
        self.assertEqual([(s.text, s.finish_reason) for s in steps], [("", "stop")])
        self.assertEqual(stats.target_forwards, 1)

    def test_cache_cleanup_on_close_and_exception(self):
        closed = []
        original = StaticKVCache.close

        def close(cache):
            original(cache)
            closed.append(cache.reserved_bytes)

        with patch.object(StaticKVCache, "close", close):
            spec = SpeculativeRunner(self.target, 3, runner())
            steps = spec.tokens("a", 12)
            next(steps)
            next(steps)
            steps.close()
            self.assertEqual(closed, [0, 0])
            with patch("inference_engine.speculative.verify", side_effect=RuntimeError("failed")):
                with self.assertRaises(RuntimeError):
                    list(spec.tokens("a b", 6))
            self.assertEqual(closed, [0] * 4)

    def test_invalid_draft_and_rollback(self):
        draft = runner()
        draft.tokenizer.add_tokens(["extra"])
        with self.assertRaisesRegex(ValueError, "vocabulary"):
            SpeculativeRunner(self.target, 4, draft)
        with self.assertRaises(ValueError):
            SpeculativeRunner(self.target, 0)
        cache = StaticKVCache(self.target.model, 8)
        self.target.forward([2, 3], cache)
        cache.truncate(1)
        for length in (2, -1, True):
            with self.assertRaises(ValueError):
                cache.truncate(length)
        cache.close()
        with self.assertRaises(ValueError):
            cache.truncate(0)


class SpeculativeStreams(unittest.IsolatedAsyncioTestCase):
    async def test_concurrent_streams_keep_request_state_separate(self):
        target = runner()
        provider = PyTorchProvider(SpeculativeRunner(target, 4, runner(5, 1)))
        registry = ModelRegistry([ModelSpec("chat", "local", "tiny", 20)])
        engine = InferenceEngine(registry, {"local": provider}, max_concurrency=2)
        requests = [InferenceRequest("chat", p) for p in ("a b", "c a b")]
        results = await asyncio.gather(*(engine.infer(r) for r in requests))
        for req, result in zip(requests, results, strict=True):
            expected = list(target.tokens(req.prompt, 20))
            self.assertEqual(result.request_id, req.request_id)
            self.assertEqual(result.output, "".join(s.text for s in expected))
            self.assertEqual(result.usage["completion_tokens"], 20)
