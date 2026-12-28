"""Offline Qwen2 parity with nonzero QKV biases and a local tokenizer."""

import json
import tempfile
import unittest
from importlib.util import find_spec
from pathlib import Path
from unittest.mock import patch

if find_spec("torch") is None or find_spec("transformers") is None:
    raise unittest.SkipTest("install the pytorch extra")

import torch
from safetensors.torch import load_file, save_file
from tokenizers import Tokenizer, models
from transformers import PreTrainedTokenizerFast, Qwen2Config, Qwen2ForCausalLM

from inference_engine.architectures import Qwen2Spec, parse_architecture
from inference_engine.kv_cache import StaticKVCache
from inference_engine.llama_weights import load_decoder
from inference_engine.paged_cache import PagePool, PagedKVCache
from inference_engine.quantization import Int4Linear, Int8Linear
from inference_engine.torch_runner import TorchRunner


def export(path, tied=True):
    config = Qwen2Config(
        vocab_size=97, hidden_size=64, intermediate_size=96, num_hidden_layers=2,
        num_attention_heads=4, num_key_value_heads=2, tie_word_embeddings=tied,
        max_position_embeddings=256, rope_theta=1_000_000, eos_token_id=3, bos_token_id=1,
    )
    with torch.random.fork_rng(devices=[]), torch.no_grad():
        torch.manual_seed(42)
        hf = Qwen2ForCausalLM(config).eval()
        for layer in hf.model.layers:
            for name in ("q_proj", "k_proj", "v_proj"):
                getattr(layer.self_attn, name).bias.uniform_(-.2, .2)
    hf.generation_config.eos_token_id = [3, 4]
    hf.save_pretrained(path, safe_serialization=True)
    return hf


class Qwen2Tests(unittest.TestCase):
    @torch.inference_mode()
    def test_prefill_and_cached_logits_match_hugging_face(self):
        ids = torch.arange(2 * 135).reshape(2, 135) % 97
        for tied in (True, False):
            with self.subTest(tied=tied), tempfile.TemporaryDirectory() as root:
                hf = export(root, tied)
                model = load_decoder(root)
                self.assertIsInstance(model.config, Qwen2Spec)
                self.assertEqual(model.lm_head is None, tied)
                self.assertIsNone(model.layers[0].self_attn.o_proj.bias)
                expected = hf(ids, use_cache=False).logits
                torch.testing.assert_close(model(ids).logits, expected, atol=2e-6, rtol=1e-4)
                pool = PagePool(model, 288, 8)
                for cache in (StaticKVCache(model, 135, 2), PagedKVCache(pool, [134, 134])):
                    model(ids[:, :-1], use_cache=True, past_key_values=cache, logits_to_keep=1)
                    last = model(ids[:, -1:], use_cache=True, past_key_values=cache)
                    torch.testing.assert_close(last.logits, expected[:, -1:], atol=2e-6, rtol=1e-4)
                    cache.close()

    @torch.inference_mode()
    def test_precision_preserves_projection_bias(self):
        ids = torch.tensor([[2, 5, 8]])
        with tempfile.TemporaryDirectory() as root:
            hf = export(root)
            for mode in ("fp16", "int8", "int4"):
                model = load_decoder(root, precision=mode)
                q = model.layers[0].self_attn.q_proj
                self.assertEqual(isinstance(q, Int8Linear), mode == "int8")
                self.assertEqual(isinstance(q, Int4Linear), mode == "int4")
                torch.testing.assert_close(q.bias, hf.model.layers[0].self_attn.q_proj.bias.half())
                torch.testing.assert_close(model(ids).logits, hf(ids).logits,
                                           atol=.12 if mode == "int4" else .025, rtol=0)

    def test_packed_and_fallback_add_bias_once(self):
        bias = torch.arange(32).half() / 32
        layer = Int8Linear(torch.eye(32), bias)
        x = torch.ones(2, 3, 32).half()
        torch.testing.assert_close(layer(x), x + bias, atol=.002, rtol=0)
        with patch.object(torch, "_weight_int8pack_mm", None, create=True):
            torch.testing.assert_close(layer(x), x + bias, atol=.002, rtol=0)
        with self.assertRaises(ValueError):
            Int8Linear(torch.eye(32), torch.full((32,), 70000.))

    def test_instruct_stop_tokens_and_disabled_window(self):
        with tempfile.TemporaryDirectory() as root:
            export(root)
            path = Path(root) / "config.json"
            raw = json.loads(path.read_text())
            raw.update(sliding_window=32768, use_sliding_window=False)
            path.write_text(json.dumps(raw))
            tokenizer = Tokenizer(models.WordLevel({"<unk>": 0, "a": 1}, unk_token="<unk>"))
            PreTrainedTokenizerFast(tokenizer_object=tokenizer, unk_token="<unk>").save_pretrained(root)
            runner = TorchRunner.load(root, local_files_only=True, scratch=True, preallocate=True)
            self.assertEqual(runner.eos, {3, 4})
            self.assertEqual(runner.model.config.rope_theta, 1_000_000)

    def test_unsupported_families_and_windowing(self):
        cfg = Qwen2Config().to_dict()
        for override in (dict(model_type="qwen3_moe"), dict(model_type="qwen2_moe"),
                         dict(architectures=["Qwen2ForSequenceClassification"]),
                         dict(use_sliding_window=True), dict(layer_types=["sliding_attention"]),
                         dict(rope_scaling={"rope_type": "yarn"}), dict(qkv_bias=False)):
            with self.subTest(override=override), self.assertRaises(ValueError):
                parse_architecture({**cfg, **override})

    def test_missing_bias_is_a_checkpoint_error(self):
        with tempfile.TemporaryDirectory() as root:
            export(root)
            path = Path(root) / "model.safetensors"
            state = {k: v.clone() for k, v in load_file(path).items()}
            del state["model.layers.0.self_attn.q_proj.bias"]
            save_file(state, path)
            with self.assertRaisesRegex(RuntimeError, "q_proj.bias"):
                load_decoder(root)
