"""Dense Qwen3 parity with an attention width different from the residual width."""

import tempfile
import unittest
from importlib.util import find_spec
from pathlib import Path

if find_spec("torch") is None or find_spec("transformers") is None:
    raise unittest.SkipTest("install the pytorch extra")

import torch
from transformers import Qwen3Config, Qwen3ForCausalLM

from inference_engine.architectures import Qwen3Spec, parse_architecture
from inference_engine.awq import calibrate, fold_scales
from inference_engine.int4_checkpoint import save_int4
from inference_engine.kv_cache import StaticKVCache
from inference_engine.llama_weights import load_decoder
from inference_engine.paged_cache import PagePool, PagedKVCache


def export(root, tied=True):
    config = Qwen3Config(
        vocab_size=97, hidden_size=64, intermediate_size=96, num_hidden_layers=2,
        num_attention_heads=4, num_key_value_heads=2, head_dim=32,
        max_position_embeddings=512, tie_word_embeddings=tied, rope_theta=1000000,
    )
    with torch.random.fork_rng(devices=[]), torch.no_grad():
        torch.manual_seed(38)
        hf = Qwen3ForCausalLM(config).eval()
        for layer in hf.model.layers:
            layer.self_attn.q_norm.weight.uniform_(.3, 1.7)
            layer.self_attn.k_norm.weight.uniform_(.3, 1.7)
        hf.save_pretrained(root, safe_serialization=True, max_shard_size="80KB")
    return hf


class Qwen3Tests(unittest.TestCase):
    @torch.inference_mode()
    def test_hf_and_all_caches(self):
        ids = torch.arange(2 * 139).reshape(2, 139) % 97
        for tied in (True, False):
            with self.subTest(tied=tied), tempfile.TemporaryDirectory() as root:
                hf = export(root, tied)
                model = load_decoder(root)
                self.assertIsInstance(model.config, Qwen3Spec)
                attn = model.layers[0].self_attn
                self.assertEqual(attn.q_proj.weight.shape, (128, 64))
                self.assertEqual(attn.o_proj.weight.shape, (64, 128))
                self.assertIsNone(attn.q_proj.bias)
                expected = hf(ids, use_cache=False).logits
                torch.testing.assert_close(model(ids).logits, expected, atol=3e-6, rtol=1e-4)
                pool = PagePool(model, 304, 8)
                for cache in (None, StaticKVCache(model, 139, 2), PagedKVCache(pool, [138, 138])):
                    prefix = model(ids[:, :-1], use_cache=True, past_key_values=cache)
                    last = model(ids[:, -1:], use_cache=True, past_key_values=prefix.past_key_values)
                    torch.testing.assert_close(last.logits, expected[:, -1:], atol=3e-6, rtol=1e-4)
                    if cache is not None:
                        cache.close()
                self.assertEqual(pool.available, pool.count)

    @torch.inference_mode()
    def test_left_padding_and_partial_prefix_hit(self):
        with tempfile.TemporaryDirectory() as root:
            hf = export(root)
            model = load_decoder(root)
            rows = [list(range(21)), [7, 9, 10]]
            pool = PagePool(model, 64, 8, prefix_cache=True)
            seed = PagedKVCache(pool, [16])
            seed.match([rows[0][:16]])
            model(torch.tensor([rows[0][:16]]), past_key_values=seed, use_cache=True)
            seed.close()
            cache = PagedKVCache(pool, list(map(len, rows)))
            suffixes = cache.match(rows)
            self.assertEqual(cache.starts, [16, 0])
            width = max(map(len, suffixes))
            inputs = torch.tensor([[0] * (width - len(row)) + row for row in suffixes])
            for _ in range(3):
                logits = model(inputs, past_key_values=cache, use_cache=True).logits[:, -1]
                expected = torch.cat([hf(torch.tensor([row])).logits[:, -1] for row in rows])
                torch.testing.assert_close(logits, expected, atol=3e-6, rtol=1e-4)
                inputs = logits.argmax(-1, keepdim=True)
                for row, token in zip(rows, inputs.tolist()):
                    row.extend(token)
            cache.close()

    def test_precision_awq_and_native_reload(self):
        with tempfile.TemporaryDirectory() as root:
            export(root)
            ids = torch.arange(28).view(2, 14)
            for precision in ("fp16", "int8", "int4"):
                model = load_decoder(root, precision=precision)
                self.assertTrue(model(ids).logits.isfinite().all())
                self.assertEqual(model.layers[0].self_attn.q_norm.weight.dtype, torch.float16)
            model = load_decoder(root)
            scales = calibrate(model, ids, clip=True)
            fold_scales(model, scales, pack=True)
            for child in model.children():
                child.half()
            path = Path(root) / "packed"
            save_int4(model, path)
            restored = load_decoder(path, precision="int4")
            torch.testing.assert_close(model(ids).logits, restored(ids).logits, rtol=0, atol=0)

    def test_reject_incompatible_variants(self):
        raw = Qwen3Config().to_dict()
        self.assertEqual(parse_architecture(raw).head_dim, 128)
        for change in (dict(model_type="qwen3_moe"), dict(attention_bias=True),
                       dict(qk_norm=False), dict(head_dim=31), dict(use_sliding_window=True),
                       dict(rope_scaling={"rope_type": "yarn"}), dict(num_experts=8)):
            with self.subTest(change=change), self.assertRaises(ValueError):
                parse_architecture({**raw, **change})
