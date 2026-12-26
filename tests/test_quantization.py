"""Weight-only projection accuracy and compact checkpoint execution."""

import tempfile
import unittest
from importlib.util import find_spec
from unittest.mock import patch

if find_spec("torch") is None or find_spec("transformers") is None:
    raise unittest.SkipTest("install the pytorch extra for precision tests")

import torch
from transformers import LlamaConfig, LlamaForCausalLM

from inference_engine.kv_cache import StaticKVCache
from inference_engine.llama_layers import RMSNorm
from inference_engine.llama_weights import load_llama
from inference_engine.paged_cache import PagePool, PagedKVCache
from inference_engine.quantization import Int4Linear, Int8Linear
from inference_engine.torch_runner import TorchRunner


class ProjectionTests(unittest.TestCase):
    def test_scale_and_bound(self):
        w = torch.tensor([[0., 0., 0.], [0.11, -0.6, 1.], [0.003, 0.01, -0.001]])
        layer = Int8Linear(w)
        self.assertEqual(layer.codes.dtype, torch.int8)
        self.assertEqual(layer.scale.dtype, torch.float16)
        self.assertFalse(list(layer.parameters()))
        self.assertEqual(layer.codes[0].count_nonzero().item(), 0)
        restored = layer.codes.float() * layer.scale[:, None]
        self.assertTrue(((restored - w).abs() <= layer.scale[:, None] * 0.501).all())
        x = torch.tensor([[1., 2., -1.]]).half()
        torch.testing.assert_close(layer(x), x @ restored.half().T)
        with self.assertRaises(ValueError):
            layer(x.float())
        for value in [torch.inf, torch.nan, 70000.]:
            with self.assertRaises(ValueError):
                Int8Linear(torch.tensor([[value]]))

    def test_native_and_fallback(self):
        g = torch.Generator().manual_seed(70)
        w = torch.randn(64, 96, generator=g) / 10
        x = torch.randn(3, 5, 96, generator=g).half().transpose(0, 1)
        layer = Int8Linear(w)
        expected = (x.float() @ layer.codes.float().T) * layer.scale
        torch.testing.assert_close(layer(x).float(), expected, atol=0.003, rtol=0.003)
        with patch.object(torch, "_weight_int8pack_mm", None, create=True):
            torch.testing.assert_close(layer(x).float(), expected, atol=0.003, rtol=0.003)

    def test_large_norm_and_options(self):
        x = torch.tensor([[1000., -1000.]]).half()
        torch.testing.assert_close(RMSNorm(2, 1e-6).half()(x), x.sign())
        with self.assertRaises(ValueError):
            TorchRunner.load("unused", precision="int8")
        with self.assertRaises(ValueError):
            load_llama("unused", precision="invalid")


class PrecisionTests(unittest.TestCase):
    def test_fp16_overflow_is_rejected(self):
        with tempfile.TemporaryDirectory() as root:
            model = LlamaForCausalLM(LlamaConfig(
                vocab_size=12, hidden_size=16, num_hidden_layers=1,
                intermediate_size=32, num_attention_heads=2,
            ))
            with torch.no_grad():
                model.model.embed_tokens.weight[0, 0] = 1e6
            model.save_pretrained(root, safe_serialization=True)
            with self.assertRaisesRegex(ValueError, "FP16 conversion"):
                load_llama(root, precision="fp16")

    @torch.inference_mode()
    def test_tied_and_untied_checkpoint_with_all_caches(self):
        for tied in (True, False):
            with torch.random.fork_rng(devices=[]), tempfile.TemporaryDirectory() as root:
                torch.manual_seed(71)
                reference = LlamaForCausalLM(LlamaConfig(
                    vocab_size=97, hidden_size=64, num_hidden_layers=2,
                    intermediate_size=96, num_attention_heads=4, num_key_value_heads=2,
                    max_position_embeddings=256, tie_word_embeddings=tied,
                )).eval()
                reference.save_pretrained(root, safe_serialization=True)
                ids = torch.arange(139)[None, :] % 97
                baseline = load_llama(root)(ids).logits
                for mode in ("fp16", "int8", "int4"):
                    model = load_llama(root, precision=mode)
                    self.assertEqual(model.inv_freq.dtype, torch.float32)
                    self.assertTrue(all(p.dtype == torch.float16 for p in model.parameters()))
                    self.assertEqual(model.lm_head is None, tied)
                    self.assertEqual(sum(isinstance(m, Int8Linear) for m in model.modules()),
                                     14 if mode == "int8" else 0)
                    self.assertEqual(sum(isinstance(m, Int4Linear) for m in model.modules()),
                                     14 if mode == "int4" else 0)
                    full = model(ids).logits
                    self.assertEqual(full.dtype, torch.float32)
                    torch.testing.assert_close(full, baseline, rtol=0, atol=0.12 if mode == "int4" else 0.015)
                    pool = PagePool(model, 160, 8, prefix_cache=True)
                    self.assertEqual(pool.layers[0].dtype, torch.float16)
                    self.assertEqual(pool.reserved_bytes, 160 * 2 * 2 * 2 * 16 * 2)
                    for cache in (None, StaticKVCache(model, 139), PagedKVCache(pool, [138])):
                        result = model(ids[:, :-1], use_cache=True, past_key_values=cache)
                        if cache is None:
                            self.assertEqual(result.past_key_values[0][0].dtype, torch.float16)
                        last = model(ids[:, -1:], use_cache=True,
                                     past_key_values=result.past_key_values)
                        torch.testing.assert_close(last.logits, full[:, -1:], atol=0.003, rtol=0)
                        if cache is not None:
                            cache.close()
