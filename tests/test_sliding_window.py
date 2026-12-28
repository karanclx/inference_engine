"""Boundary, cache recycling and checkpoint parity checks for local attention."""

import tempfile
import unittest
from importlib.util import find_spec

if find_spec("torch") is None:
    raise unittest.SkipTest("install PyTorch for SWA tests")

import torch

from inference_engine.architectures import Qwen3Spec, parse_architecture
from inference_engine.kv_cache import StaticKVCache
from inference_engine.llama import TransformerDecoder
from inference_engine.paged_cache import PagePool, PagedKVCache


def decoder(window, mixed=False, dim=64):
    torch.manual_seed(41)
    types = ("full_attention", "sliding_attention") if mixed else None
    spec = Qwen3Spec(97, 128, 192, 2, 4, 2, 512, dim, 1e-6, 10000, False, 2, window, types)
    return TransformerDecoder(spec).requires_grad_(False).eval()


class WindowTests(unittest.TestCase):
    def test_configuration(self):
        raw = dict(model_type="qwen2", vocab_size=97, hidden_size=64, intermediate_size=96,
                   num_hidden_layers=2, num_attention_heads=2, max_position_embeddings=128,
                   sliding_window=9, use_sliding_window=True, max_window_layers=1)
        cfg = parse_architecture(raw)
        self.assertEqual([cfg.window_for(i) for i in range(2)], [None, 9])
        self.assertIsNone(parse_architecture(dict(raw, use_sliding_window=False)).window_for(1))
        for w in (True, 0, -2, 1.5, None):
            with self.assertRaises(ValueError):
                parse_architecture(dict(raw, sliding_window=w))

    @unittest.skipUnless(find_spec("transformers"), "requires Transformers")
    @torch.inference_mode()
    def test_hugging_face(self):
        from transformers import Qwen2Config, Qwen2ForCausalLM, Qwen3Config, Qwen3ForCausalLM
        from inference_engine.llama_weights import load_decoder

        ids = torch.arange(139)[None] % 97
        for config, cls in ((Qwen2Config, Qwen2ForCausalLM), (Qwen3Config, Qwen3ForCausalLM)):
            for full in (0, 1):
                cfg = config(vocab_size=97, hidden_size=64, intermediate_size=96,
                             num_hidden_layers=2, num_attention_heads=4, num_key_value_heads=2,
                             head_dim=16, max_position_embeddings=256, use_sliding_window=True,
                             sliding_window=9, max_window_layers=full, attn_implementation="eager")
                hf = cls(cfg).eval()
                with tempfile.TemporaryDirectory() as root:
                    hf.save_pretrained(root)
                    model = load_decoder(root)
                    expected = hf(ids, use_cache=False).logits
                    torch.testing.assert_close(model(ids).logits, expected, atol=4e-6, rtol=1e-4)
                    pool = PagePool(model, 144 if full else 16, 8)
                    cache = PagedKVCache(pool, [138])
                    model(ids[:, :-1], past_key_values=cache, use_cache=True)
                    last = model(ids[:, -1:], past_key_values=cache, use_cache=True)
                    torch.testing.assert_close(last.logits, expected[:, -1:], atol=4e-6, rtol=1e-4)
                    cache.close()

    @unittest.skipUnless(find_spec("transformers"), "requires Transformers")
    @torch.inference_mode()
    def test_mistral_checkpoint_and_int4_round_trip(self):
        from pathlib import Path
        from transformers import MistralConfig, MistralForCausalLM
        from inference_engine.int4_checkpoint import save_int4
        from inference_engine.llama_weights import load_decoder

        ids = torch.arange(53)[None]
        cfg = MistralConfig(vocab_size=97, hidden_size=64, intermediate_size=96,
                            num_hidden_layers=2, num_attention_heads=4, num_key_value_heads=2,
                            max_position_embeddings=256, sliding_window=11,
                            attn_implementation="eager")
        hf = MistralForCausalLM(cfg).eval()
        with tempfile.TemporaryDirectory() as root:
            hf.save_pretrained(root)
            model = load_decoder(root)
            self.assertEqual(model.layers[0].self_attn.window, 11)
            torch.testing.assert_close(model(ids).logits, hf(ids, use_cache=False).logits,
                                       atol=4e-6, rtol=1e-4)
            quantized = load_decoder(root, precision="int4")
            path = Path(root) / "packed"
            save_int4(quantized, path)
            restored = load_decoder(path, precision="int4")
            self.assertEqual(restored.config.sliding_window, 11)
            torch.testing.assert_close(quantized(ids).logits, restored(ids).logits)

    @torch.inference_mode()
    def test_ring_wrap_chunked_and_static(self):
        ids = torch.arange(158)[None] % 97
        for w in (1, 7, 16, 19, 200):
            for mode in ("auto", "int8"):
                model = decoder(w)
                capacity = ((min(w, 158) + 7) // 8) * 8
                pool = PagePool(model, capacity, 8, kv_cache_dtype=mode)
                cache = PagedKVCache(pool, [144], chunked=True)
                static = StaticKVCache(model, 158, kv_cache_dtype=mode)
                ref = model(ids, past_key_values=static, use_cache=True).logits
                chunks = [ids[:, :39], ids[:, 39:142], ids[:, 142:144], *ids[:, 144:].split(1, 1)]
                actual = torch.cat([model(x, past_key_values=cache, use_cache=True).logits
                                    for x in chunks], dim=1)
                torch.testing.assert_close(actual, ref, rtol=1e-4, atol=3e-5)
                self.assertEqual(cache.length, 158)
                self.assertEqual(pool.peak_pages, capacity // 8)
                cache.close()
                self.assertEqual(pool.available, pool.count)

    @torch.inference_mode()
    def test_ragged_move_and_prefix_reuse(self):
        for prefix in (True, False):
            model = decoder(5)
            pool = PagePool(model, 128 if prefix else 16, 4, prefix_cache=prefix)
            rows = [list(range(27)), [2, 9]]
            for _ in range(2):
                cache = PagedKVCache(pool, list(map(len, rows)))
                suffixes = cache.match(rows) if prefix else rows
                width = max(map(len, suffixes))
                ids = torch.tensor([[0] * (width - len(r)) + r for r in suffixes])
                model(ids, past_key_values=cache, use_cache=True)
                moved = PagedKVCache.move([(cache, 1), (cache, 0)])
                cache.close()
                actual = model(torch.tensor([[4], [5]]), use_cache=True, past_key_values=moved)
                for j, r in enumerate(reversed(rows)):
                    expected = model(torch.tensor([r + [4 + j]])).logits[0, -1]
                    torch.testing.assert_close(actual.logits[j, -1], expected, atol=2e-5, rtol=1e-4)
                moved.close()
                self.assertEqual(pool.available, pool.count)

    @torch.inference_mode()
    def test_exact_receptive_field_and_tuple_cache(self):
        model = decoder(5)
        # Two layers propagate eight previous positions, including the left edge.
        ids = torch.arange(13)[None]
        changed = ids.clone()
        changed[0, 3] = 44
        ref = model(ids).logits
        torch.testing.assert_close(model(changed).logits[:, -1], ref[:, -1], atol=0, rtol=0)
        changed[0, 4] = 45
        self.assertFalse(torch.equal(model(changed).logits[:, -1], ref[:, -1]))
        past = model(ids[:, :-3], use_cache=True).past_key_values
        torch.testing.assert_close(model(ids[:, -3:], past_key_values=past).logits,
                                   ref[:, -3:], atol=2e-5, rtol=1e-4)
