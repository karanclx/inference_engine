"""Native INT4 serialization, validation and offline bundle tests."""

import json
import tempfile
import unittest
from importlib.util import find_spec
from pathlib import Path
from unittest.mock import patch

if find_spec("torch") is None or find_spec("transformers") is None:
    raise unittest.SkipTest("install the pytorch extra for checkpoint tests")

import torch
from safetensors import safe_open
from safetensors.torch import load_file, save_file
from tokenizers import Tokenizer, models
from transformers import (LlamaConfig, LlamaForCausalLM, PreTrainedTokenizerFast,
                          Qwen2Config, Qwen2ForCausalLM)

from inference_engine.awq import calibrate
from inference_engine.awq_file import save_scales
from inference_engine.int4 import Int4Linear
from inference_engine.int4_checkpoint import save_int4
from inference_engine.llama_weights import load_decoder
from inference_engine.torch_runner import TorchRunner


def checkpoint(root, qwen=False, tied=False):
    cfg, cls = (Qwen2Config, Qwen2ForCausalLM) if qwen else (LlamaConfig, LlamaForCausalLM)
    with torch.random.fork_rng(devices=[]), torch.no_grad():
        torch.manual_seed(85)
        hf = cls(cfg(vocab_size=97, hidden_size=64, intermediate_size=83,
                     num_hidden_layers=1, num_attention_heads=4, num_key_value_heads=2,
                     tie_word_embeddings=tied, max_position_embeddings=128, eos_token_id=3))
        if qwen:
            hf.model.layers[0].self_attn.q_proj.bias.uniform_(-.1, .1)
            hf.generation_config.eos_token_id = [3, 4]
        hf.save_pretrained(root, safe_serialization=True)


class CheckpointTests(unittest.TestCase):
    def test_exact_reloads_without_quantization(self):
        for qwen, tied, clip in [(False, False, None), (True, True, True), (True, False, False)]:
            with self.subTest(qwen=qwen, tied=tied, clip=clip), tempfile.TemporaryDirectory() as tmp:
                root = Path(tmp)
                checkpoint(root, qwen, tied)
                ids = torch.arange(32).view(2, 16)
                path = None
                if clip is not None:
                    path = root / "awq.safetensors"
                    data = calibrate(load_decoder(root), ids, clip=clip)
                    save_scales(path, data, root / "config.json", root / "model.safetensors")
                original = load_decoder(root, precision="int4", awq_scales=path)
                output = root / "packed"
                save_int4(original, output)
                with patch.object(Int4Linear, "__init__", side_effect=AssertionError):
                    loaded = load_decoder(output, precision="int4")
                self.assertFalse(loaded.training)
                self.assertEqual(loaded.inv_freq.dtype, torch.float32)
                self.assertEqual(loaded.lm_head is None, tied)
                torch.testing.assert_close(original.state_dict(), loaded.state_dict(), rtol=0, atol=0)
                torch.testing.assert_close(original(ids).logits, loaded(ids).logits, rtol=0, atol=0)
                with self.assertRaises(FileExistsError):
                    save_int4(original, output)
                for options in [dict(precision="fp16"), dict(precision="int4", awq_scales="bad")]:
                    with self.assertRaisesRegex(ValueError, "prequantized"):
                        load_decoder(output, **options)

    def test_bundle_without_source(self):
        with tempfile.TemporaryDirectory() as target, tempfile.TemporaryDirectory() as source:
            output = Path(target) / "packed"
            with tempfile.TemporaryDirectory(dir=source) as root:
                checkpoint(root, qwen=True)
                tokenizer = Tokenizer(models.WordLevel({"<unk>": 0, "a": 1}, unk_token="<unk>"))
                fast = PreTrainedTokenizerFast(tokenizer_object=tokenizer, unk_token="<unk>")
                fast.chat_template = "{{ messages[0]['content'] }}"
                fast.save_pretrained(root)
                runner = TorchRunner.load(root, scratch=True, precision="int4", local_files_only=True)
                save_int4(runner.model, output, tokenizer=runner.tokenizer)
            restored = TorchRunner.load(str(output), scratch=True, precision="int4",
                                        preallocate=True, local_files_only=True)
            self.assertEqual(restored.eos, {3, 4})
            self.assertEqual(restored.tokenizer.chat_template, fast.chat_template)
            self.assertEqual(list(restored.tokens("a", 3)), list(runner.tokens("a", 3)))

    def test_rejects_invalid_tensor_layout_and_config(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            checkpoint(root)
            output = root / "packed"
            with self.assertRaises(ValueError):
                save_int4(load_decoder(root), output)
            self.assertFalse(output.exists())
            save_int4(load_decoder(root, precision="int4"), output)
            weights = output / "model.safetensors"
            with safe_open(weights, framework="pt") as source:
                metadata = source.metadata()
            state = load_file(weights)
            key = "layers.0.self_attn.q_proj.metadata"
            tensor = state.pop(key)
            for invalid in (None, tensor.float(), tensor[:1], torch.zeros_like(tensor),
                            torch.full_like(tensor, torch.nan)):
                bad = dict(state)
                if invalid is not None:
                    bad[key] = invalid
                temp = root / "replacement"
                save_file(bad, temp, metadata=metadata)
                temp.replace(weights)
                with self.assertRaises(ValueError):
                    load_decoder(output, precision="int4")
            config = output / "config.json"
            raw = json.loads(config.read_text())
            raw["rope_theta"] *= 2
            config.write_text(json.dumps(raw))
            with self.assertRaisesRegex(ValueError, "metadata"):
                load_decoder(output, precision="int4")
            raw["native_int4"]["version"] = 99
            config.write_text(json.dumps(raw))
            with self.assertRaisesRegex(ValueError, "unsupported"):
                load_decoder(output, precision="int4")
