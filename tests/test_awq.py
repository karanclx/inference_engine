"""Offline AWQ calibration, scale folding and checkpoint identity."""

import tempfile
import unittest
from importlib.util import find_spec
from pathlib import Path

if find_spec("torch") is None or find_spec("transformers") is None:
    raise unittest.SkipTest("install the pytorch extra for AWQ tests")

import torch
from transformers import LlamaConfig, LlamaForCausalLM, Qwen2Config, Qwen2ForCausalLM

from inference_engine.awq import _search, calibrate, fold_scales
from inference_engine.awq_file import load_scales, save_scales
from inference_engine.int4 import Int4Linear
from inference_engine.llama_weights import load_decoder
from inference_engine.torch_runner import TorchRunner


class AWQTests(unittest.TestCase):
    def test_salient_channel_improves_output_error(self):
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(77)
            projection = torch.nn.Linear(64, 32, bias=False)
            x = torch.randn(128, 64)
        x[:, 4] *= 50
        scale = _search(x, [projection])
        w = projection.weight
        baseline = Int4Linear(w).dequantize().float()
        adjusted = Int4Linear(w * scale).dequantize().float() / scale
        self.assertLess((x @ (adjusted - w).T).square().mean(),
                        (x @ (baseline - w).T).square().mean())

    def test_model_roundtrip(self):
        for config, cls in [(LlamaConfig, LlamaForCausalLM), (Qwen2Config, Qwen2ForCausalLM)]:
            with self.subTest(model=cls.__name__), tempfile.TemporaryDirectory() as directory:
                root = Path(directory)
                with torch.random.fork_rng(devices=[]), torch.no_grad():
                    torch.manual_seed(22)
                    hf = cls(config(vocab_size=97, hidden_size=64, intermediate_size=96,
                                    num_hidden_layers=2, num_attention_heads=4,
                                    num_key_value_heads=2, max_position_embeddings=64))
                    if config is Qwen2Config:
                        hf.model.layers[0].self_attn.q_proj.bias.fill_(.125)
                    hf.to(torch.bfloat16).save_pretrained(root, safe_serialization=True)
                model = load_decoder(root)
                ids = torch.arange(32).reshape(2, 16)
                ref = model(ids).logits
                scales = calibrate(model, ids)
                self.assertEqual(len(scales), 6)
                torch.testing.assert_close(ref, model(ids).logits, atol=0, rtol=0)
                fold_scales(model, scales)
                torch.testing.assert_close(ref, model(ids).logits, atol=2e-6, rtol=1e-5)

                path = root / "scales.safetensors"
                save_scales(path, scales, root / "config.json", root / "model.safetensors")
                calibrated = load_decoder(root, precision="int4", awq_scales=path)
                plain = load_decoder(root, precision="int4")
                self.assertEqual([t.nbytes for t in calibrated.state_dict().values()],
                                 [t.nbytes for t in plain.state_dict().values()])
                self.assertFalse(torch.equal(plain(ids).logits, calibrated(ids).logits))
                result = calibrated(ids[:, :-1], use_cache=True)
                last = calibrated(ids[:, -1:], past_key_values=result.past_key_values)
                torch.testing.assert_close(last.logits, calibrated(ids).logits[:, -1:],
                                           atol=.003, rtol=0)
                with self.assertRaisesRegex(ValueError, "invalid AWQ"):
                    fold_scales(model, {**scales, "1.down": torch.zeros(96)})
                with self.assertRaisesRegex(ValueError, "keys"):
                    fold_scales(model, {})
                with self.assertRaisesRegex(ValueError, "token IDs"):
                    calibrate(model, ids[:, :0])

    def test_mismatched_file_and_precision(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            config, weights, path = root / "cfg", root / "weights", root / "scales"
            config.write_text("{}")
            weights.write_bytes(b"original")
            save_scales(path, {"scale": torch.ones(3)}, config, weights)
            weights.write_bytes(b"different")
            with self.assertRaisesRegex(ValueError, "do not match"):
                load_scales(path, config, weights)
        with self.assertRaisesRegex(ValueError, "int4"):
            TorchRunner.load("unused", scratch=True, precision="fp16", awq_scales="unused")
