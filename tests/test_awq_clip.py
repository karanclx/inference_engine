"""Check clipping against direct output error and both native decoder families."""

import tempfile
import unittest
from importlib.util import find_spec
from pathlib import Path

if find_spec("torch") is None or find_spec("transformers") is None:
    raise unittest.SkipTest("install the pytorch extra for clipping tests")

import torch
from transformers import LlamaConfig, LlamaForCausalLM, Qwen2Config, Qwen2ForCausalLM

from inference_engine.awq import calibrate, fold_scales
from inference_engine.awq_clip import SHRINK, apply_clip, search_clip
from inference_engine.awq_file import save_scales
from inference_engine.int4 import Int4Linear
from inference_engine.llama_weights import load_decoder


class ClipTests(unittest.TestCase):
    def test_matches_direct_group_output_search(self):
        rng = torch.Generator().manual_seed(91)
        weight = torch.randn(257, 49, generator=rng)
        x = torch.randn(2, 17, 49, generator=rng)
        original = weight.clone()
        chosen = search_clip(weight, x)
        self.assertEqual(chosen.shape, (257, 2))
        self.assertTrue(torch.equal(weight, original))
        self.assertGreater(chosen.count_nonzero().item(), 0)
        clipped = weight.clone()
        apply_clip(clipped, chosen)
        for i, (w, inputs, adjusted) in enumerate(zip(
                original.split(32, 1), x.flatten(0, 1).split(32, 1), clipped.split(32, 1))):
            def error(candidate):
                delta = Int4Linear(candidate).dequantize().float() - w
                return (inputs @ delta.T).square().sum(0)

            peak = w.abs().amax(-1, keepdim=True)
            errors = []
            for percent in SHRINK:
                bound = peak * (1 - torch.tensor(percent / 100))
                errors.append(error(w.clamp(-bound, bound)))
            torch.testing.assert_close(error(adjusted), torch.stack(errors).amin(0),
                                       rtol=1e-5, atol=1e-5)
            self.assertLess(error(adjusted).sum(), errors[0].sum())
        self.assertFalse(search_clip(weight, x.zero_()).any())

    def test_clipped_checkpoint_and_legacy_scales(self):
        for config, cls in [(LlamaConfig, LlamaForCausalLM), (Qwen2Config, Qwen2ForCausalLM)]:
            with self.subTest(model=cls.__name__), tempfile.TemporaryDirectory() as directory:
                root = Path(directory)
                with torch.random.fork_rng(devices=[]):
                    torch.manual_seed(13)
                    hf = cls(config(vocab_size=97, hidden_size=64, intermediate_size=96,
                                    num_hidden_layers=1, num_attention_heads=4,
                                    num_key_value_heads=2, max_position_embeddings=64))
                    hf.bfloat16().save_pretrained(root, safe_serialization=True)
                model = load_decoder(root)
                ids = torch.arange(48).reshape(2, 24)
                ref = model(ids).logits
                plain = calibrate(model, ids)
                clipped = calibrate(model, ids, clip=True)
                self.assertEqual(len(clipped), len(plain) + 5)
                self.assertTrue(all(torch.equal(v, clipped[k]) for k, v in plain.items()))
                self.assertTrue(torch.equal(model(ids).logits, ref))
                models = []
                for name, data in [("plain", plain), ("clip", clipped)]:
                    path = root / f"{name}.safetensors"
                    save_scales(path, data, root / "config.json", root / "model.safetensors")
                    models.append(load_decoder(root, precision="int4", awq_scales=path))
                a, b = (m.state_dict() for m in models)
                self.assertEqual(a.keys(), b.keys())
                for key in a:
                    self.assertEqual(a[key].nbytes, b[key].nbytes)
                    if "q_proj" in key or "k_proj" in key or key.endswith("bias"):
                        self.assertTrue(torch.equal(a[key], b[key]))
                self.assertFalse(torch.equal(models[0](ids).logits, models[1](ids).logits))
                prefix = models[1](ids[:, :-1], use_cache=True)
                last = models[1](ids[:, -1:], past_key_values=prefix.past_key_values)
                torch.testing.assert_close(last.logits, models[1](ids).logits[:, -1:],
                                           rtol=0, atol=.003)
                key = "0.clip.down"
                for bad in (clipped[key].float(), clipped[key][:1],
                            torch.full_like(clipped[key], 3), torch.full_like(clipped[key], 50)):
                    with self.assertRaisesRegex(ValueError, "clipping"):
                        fold_scales(model, {**clipped, key: bad})
                del clipped[key]
                with self.assertRaisesRegex(ValueError, "keys"):
                    fold_scales(model, clipped)
                self.assertTrue(torch.equal(model(ids).logits, ref))
