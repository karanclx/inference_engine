"""Parity across interleaved shards, malformed indexes and Hub snapshots."""

import json
import tempfile
import unittest
from importlib.util import find_spec
from pathlib import Path
from unittest.mock import patch

if find_spec("torch") is None or find_spec("transformers") is None:
    raise unittest.SkipTest("install the pytorch extra for sharded checkpoint tests")

import torch
from safetensors import safe_open
from safetensors.torch import load_file, save_file
from transformers import LlamaConfig, LlamaForCausalLM, Qwen2Config, Qwen2ForCausalLM

from inference_engine.awq import calibrate
from inference_engine.awq_file import save_scales
from inference_engine.checkpoint_files import INDEX, Checkpoint, Shards
from inference_engine.int4_checkpoint import save_int4
from inference_engine.llama_weights import load_decoder
from inference_engine.quantization import quantize_projections


def export(root, qwen=False):
    cfg, cls = (Qwen2Config, Qwen2ForCausalLM) if qwen else (LlamaConfig, LlamaForCausalLM)
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(83)
        model = cls(cfg(vocab_size=97, hidden_size=64, intermediate_size=83,
                        num_hidden_layers=3, num_attention_heads=4,
                        num_key_value_heads=2, tie_word_embeddings=not qwen,
                        max_position_embeddings=128))
        model.bfloat16().save_pretrained(root, safe_serialization=True)


def split(root, extra=None):
    # Keep the monolith and an unrelated file to check index precedence.
    path = root / "model.safetensors"
    with safe_open(path, framework="pt") as source:
        metadata = source.metadata()
    state = load_file(path)
    state.update(extra or {})
    keys = sorted(state, reverse=True)
    mapping = {}
    for i in range(3):
        filename = f"part-{i}.safetensors"
        subset = {key: state[key] for key in keys[i::3]}
        save_file(subset, root / filename, metadata=metadata)
        mapping.update(dict.fromkeys(subset, filename))
    (root / INDEX).write_text(json.dumps({"weight_map": mapping}))
    return mapping


class ShardTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)

    def test_all_modes_both_families(self):
        for qwen in (False, True):
            root = self.root / str(qwen)
            export(root, qwen)
            modes = ("fp32", "fp16", "int8", "int4")
            refs = {mode: load_decoder(root, precision=mode) for mode in modes}
            split(root)
            for mode in modes:
                with self.subTest(qwen=qwen, mode=mode):
                    model = load_decoder(root, precision=mode)
                    self.assertFalse(any(p.is_meta or p.requires_grad for p in model.parameters()))
                    torch.testing.assert_close(model.state_dict(), refs[mode].state_dict(),
                                               rtol=0, atol=0)
                    ids = torch.arange(18).view(2, 9)
                    ref = refs[mode](ids).logits
                    torch.testing.assert_close(model(ids).logits, ref, atol=0, rtol=0)

    def test_pack_before_next_block(self):
        export(self.root)
        split(self.root)
        events = []
        read = Shards.read

        def traced(shards, names):
            for name, value in read(shards, names):
                events.append(name)
                yield name, value

        def pack(layers, precision):
            self.assertEqual(len(layers), 1)
            events.append("pack")
            quantize_projections(layers, precision)

        with patch.object(Shards, "read", traced), patch(
                "inference_engine.stream_weights.quantize_projections", pack):
            load_decoder(self.root, precision="int4")
        self.assertEqual(events.count("pack"), 3)
        for index in (1, 2):
            start = next(i for i, name in enumerate(events) if f"layers.{index}." in name)
            self.assertEqual(events[:start].count("pack"), index)

    def test_awq_and_packed_reload(self):
        export(self.root, True)
        ids = torch.arange(32).view(2, 16)
        data = calibrate(load_decoder(self.root), ids, clip=True)
        scales = self.root / "awq.safetensors"
        save_scales(scales, data, self.root / "config.json", self.root / "model.safetensors")
        expected = load_decoder(self.root, precision="int4", awq_scales=scales)
        split(self.root)
        with self.assertRaisesRegex(ValueError, "do not match"):
            load_decoder(self.root, precision="int4", awq_scales=scales)
        checkpoint = Checkpoint(self.root)
        save_scales(scales, data, checkpoint.config, checkpoint.weights)
        model = load_decoder(self.root, precision="int4", awq_scales=scales)
        packed = self.root / "packed"
        save_int4(model, packed)
        split(packed)
        restored = load_decoder(packed, precision="int4")
        for candidate in (model, restored):
            torch.testing.assert_close(candidate.state_dict(), expected.state_dict(), rtol=0, atol=0)

    def test_hub_pins_config_revision(self):
        root = self.root / "snapshots" / ("a" * 40)
        export(root)
        mapping = split(root)

        def fetch(repo, name, *, revision, local_files_only):
            self.assertEqual(repo, "test/model")
            self.assertTrue(local_files_only)
            self.assertEqual(revision, None if name == "config.json" else root.name)
            return root / name

        with patch("inference_engine.checkpoint_files.hf_hub_download", side_effect=fetch) as hub:
            load_decoder("test/model", local_files_only=True)
        self.assertEqual(hub.call_count, 2 + len(set(mapping.values())))

    def test_reject_config_before_requesting_weights(self):
        config = self.root / "config.json"
        config.write_text('{"model_type":"unsupported"}')
        with patch("inference_engine.checkpoint_files.hf_hub_download", return_value=config) as hub:
            with self.assertRaisesRegex(ValueError, "unsupported model_type"):
                load_decoder("test/model")
        self.assertEqual(hub.call_count, 1)

    def test_invalid_index_fails_closed(self):
        export(self.root)
        index = self.root / INDEX
        for data in ['{}', '{"weight_map":{"a":"a.safetensors","a":"b.safetensors"}}',
                     '{"weight_map":{"a":"../a.safetensors"}}', '{"weight_map":{"a":1}}']:
            index.write_text(data)
            with self.assertRaises(ValueError):
                load_decoder(self.root)
        mapping = split(self.root)
        mapping.pop(next(iter(mapping)))
        index.write_text(json.dumps({"weight_map": mapping}))
        with self.assertRaisesRegex(ValueError, "disagree"):
            load_decoder(self.root)
        index.write_text(json.dumps({"weight_map": {"x": "missing.safetensors"}}))
        with self.assertRaises(FileNotFoundError):
            load_decoder(self.root)

    def test_duplicate_alias_and_conflicting_tied_head(self):
        for name, message in [("lm_head.weight", "conflicting"), ("embed_tokens.weight", "duplicate")]:
            root = self.root / name
            export(root)
            split(root, {name: torch.ones(97, 64)})
            with self.assertRaisesRegex(ValueError, message):
                load_decoder(root)
