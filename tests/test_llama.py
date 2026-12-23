"""Independent, offline parity tests for the hand-written Llama stack."""

import tempfile
import unittest
from importlib.util import find_spec
from pathlib import Path

if find_spec("torch") is None or find_spec("transformers") is None:
    raise unittest.SkipTest("install the pytorch extra for decoder tests")

import torch
from safetensors.torch import load_file, save_file
from transformers import LlamaConfig, LlamaForCausalLM

from inference_engine.llama import LlamaSpec
from inference_engine.llama_layers import RMSNorm, rotate, rotary_tables
from inference_engine.llama_weights import load_llama


def reference(tied=True):
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(9)
        return LlamaForCausalLM(LlamaConfig(
            vocab_size=37, hidden_size=32, num_hidden_layers=3,
            intermediate_size=64, num_attention_heads=4, num_key_value_heads=2,
            max_position_embeddings=256, tie_word_embeddings=tied, rope_theta=100000,
        )).eval()


class LlamaTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.hf = reference()
        with tempfile.TemporaryDirectory() as tmp:
            cls.hf.save_pretrained(tmp, safe_serialization=True)
            cls.model = load_llama(tmp)

    def test_rms_and_rotation(self):
        x = torch.tensor([[1., 2., 3., 4.]])
        torch.testing.assert_close(RMSNorm(4, 0)(x), x / (7.5 ** 0.5))
        tables = rotary_tables(torch.tensor([0, 1]), torch.tensor([torch.pi / 2, 0.]))
        rotated = rotate(x, tables)
        torch.testing.assert_close(rotated, torch.tensor([[1., 2., 3., 4.], [-3., 2., 1., 4.]]))

    @torch.inference_mode()
    def test_long_batch_crosses_attention_chunk(self):
        ids = torch.arange(2 * 139).reshape(2, 139) % 37
        expected = self.hf(ids, use_cache=False).logits
        result = self.model(ids)
        self.assertIsNone(result.past_key_values)
        torch.testing.assert_close(result.logits, expected, atol=1e-6, rtol=1e-4)
        self.assertIsNone(self.model.lm_head)

    @torch.inference_mode()
    def test_cached_chunk_and_request_isolation(self):
        prefix = torch.tensor([[3, 4, 5]])
        initial = self.model(prefix, use_cache=True).past_key_values
        for suffix in (torch.tensor([[6, 7, 8]]), torch.tensor([[12]])):
            result = self.model(suffix, past_key_values=initial, use_cache=True)
            expected = self.hf(torch.cat((prefix, suffix), dim=1), use_cache=False)
            torch.testing.assert_close(
                result.logits, expected.logits[:, 3:], atol=1e-6, rtol=1e-4
            )
            self.assertEqual(initial[0][0].shape, (1, 2, 3, 8))
            self.assertEqual(result.past_key_values[0][0].size(2), 3 + suffix.size(1))

    @torch.inference_mode()
    def test_causality(self):
        ids = torch.tensor([[2, 3, 4, 5], [2, 3, 12, 13]])
        logits = self.model(ids).logits
        torch.testing.assert_close(logits[0, :2], logits[1, :2])

    @torch.inference_mode()
    def test_untied_output_projection(self):
        hf = reference(tied=False)
        with tempfile.TemporaryDirectory() as tmp:
            hf.save_pretrained(tmp, safe_serialization=True)
            model = load_llama(tmp)
        ids = torch.tensor([[2, 5, 8]])
        torch.testing.assert_close(
            model(ids, logits_to_keep=1).logits, hf(ids).logits[:, -1:], atol=1e-6, rtol=1e-4
        )

    def test_invalid_inputs(self):
        with self.assertRaises(ValueError):
            self.model(torch.ones((1, 257), dtype=torch.long))
        with self.assertRaises(ValueError):
            self.model(torch.tensor([[1]]), past_key_values=())

    def test_reject_unsupported_config(self):
        cfg = self.hf.config.to_dict()
        for change in ({"num_key_value_heads": 3}, {"model_type": "other"},
                       {"rope_scaling": {"rope_type": "linear", "factor": 2}}):
            with self.subTest(change=change), self.assertRaises(ValueError):
                LlamaSpec.parse({**cfg, **change})

    def test_checkpoint_integrity(self):
        with tempfile.TemporaryDirectory() as tmp:
            self.hf.save_pretrained(tmp, safe_serialization=True)
            path = Path(tmp) / "model.safetensors"
            state = {key: value.clone() for key, value in load_file(path).items()}
            save_file({**state, "lm_head.weight": state["model.embed_tokens.weight"] + 1}, path)
            with self.assertRaisesRegex(ValueError, "conflicting"):
                load_llama(tmp)
            state.pop("model.layers.1.self_attn.k_proj.weight")
            save_file(state, path)
            with self.assertRaisesRegex(RuntimeError, "Missing key"):
                load_llama(tmp)
