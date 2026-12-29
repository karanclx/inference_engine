"""Compare request-local LoRA with independently merged dense weights."""

from copy import deepcopy
from importlib.util import find_spec
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

if find_spec("torch") is None or find_spec("transformers") is None:
    raise unittest.SkipTest("install the pytorch extra for LoRA tests")

import torch
from safetensors.torch import save_file

from inference_engine.architectures import Qwen2Spec
from inference_engine.llama import TransformerDecoder
from inference_engine.lora import LoRABatch, load_adapter
from inference_engine.paged_cache import PagePool, PagedKVCache
from inference_engine.projections import fuse_projections
from inference_engine.quantization import quantize_projections


class LoRATests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(43)
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.base = TransformerDecoder(
            Qwen2Spec(97, 128, 192, 2, 4, 2, 128, 32, 1e-6, 10000, False, 2)
        ).eval()

    def adapter(self, rank):
        merged = deepcopy(self.base)
        config = dict(peft_type="LORA", base_model_name_or_path="test", r=rank,
                      lora_alpha=4, use_rslora=rank == 4)
        (self.root / "adapter_config.json").write_text(json.dumps(config))
        weights = {}
        for name, module in merged.named_modules():
            if not name.endswith("_proj"):
                continue
            a = torch.randn(rank, module.in_features) * .05
            b = torch.randn(module.out_features, rank) * .05
            prefix = f"base_model.model.model.{name}.lora_"
            weights[prefix + "A.weight"] = a
            weights[prefix + "B.weight"] = b
            with torch.no_grad():
                module.weight.add_(b @ a, alpha=2)  # alpha/r for r=2, alpha/sqrt(r) for r=4
        save_file(weights, self.root / "adapter_model.safetensors")
        return merged

    @torch.inference_mode()
    def compare(self, device, fuse):
        model = deepcopy(self.base)
        if fuse:
            fuse_projections(model)
        model.to(device)
        if device == "mps":
            model.half()
        refs, adapters = {None: self.base}, {}
        for name, rank in (("a", 2), ("b", 4)):
            refs[name] = self.adapter(rank)
            adapters[name] = load_adapter(model, self.root, base_name="test")
        names = ("a", None, "b", "b", "a")
        ids = torch.randint(0, 97, (5, 8))
        plan = LoRABatch(adapters, names)
        pool = PagePool(model, 64, 2, prefix_cache=True)
        cache = PagedKVCache(pool, [7] * 5, adapters=names)
        cache.match(ids[:, :7].tolist())
        before = model(ids.to(device)).logits.clone()
        for start, end in [(0, 7), (7, 8)]:
            logits = model(ids[:, start:end].to(device), use_cache=True,
                           past_key_values=cache, lora=plan).logits
            expected = torch.cat([refs[n](row[None, :end]).logits[:, start:]
                                  for n, row in zip(names, ids)])
            tol = .006 if device == "mps" else 3e-6
            torch.testing.assert_close(logits.float().cpu(), expected, atol=tol, rtol=tol)
        torch.testing.assert_close(before, model(ids.to(device)).logits)
        with self.assertRaisesRegex(ValueError, "adapter mismatch"):
            model(ids[:, :1].to(device), use_cache=True, past_key_values=cache)
        moved = PagedKVCache.move([(cache, 2), (cache, 0)])
        self.assertEqual(moved.adapters, ("b", "a"))
        moved.close()
        cache.close()
        self.assertEqual(pool.available, pool.count)
        prompt = ids[0, :7].tolist()
        self.assertEqual(pool.prefix.match_tokens(prompt, "a"), 6)
        self.assertEqual(pool.prefix.match_tokens(prompt, "other"), 0)
        self.assertEqual(pool.prefix.match_tokens(prompt), 0)

    def test_split_and_packed(self):
        for fuse in (False, True):
            self.compare("cpu", fuse)

    @unittest.skipUnless(torch.backends.mps.is_available(), "requires MPS")
    def test_packed_half(self):
        self.compare("mps", True)

    @torch.inference_mode()
    def test_quantized_base_preserves_unadapted_rows(self):
        self.adapter(2)
        ids = torch.randint(0, 97, (1, 7)).repeat(2, 1)
        for precision in ("int4", "int8"):
            model = deepcopy(self.base).half()
            quantize_projections(model.layers, precision)
            fuse_projections(model)
            adapters = {"a": load_adapter(model, self.root, base_name="test")}
            before = model(ids).logits
            mixed = model(ids, lora=LoRABatch(adapters, [None, "a"])).logits
            torch.testing.assert_close(mixed[0], before[0])
            self.assertGreater((mixed[1] - before[1]).abs().max().item(), .01)
            torch.testing.assert_close(model(ids).logits, before)

    def test_invalid(self):
        self.adapter(2)
        with self.assertRaisesRegex(ValueError, "base model"):
            load_adapter(self.base, self.root, base_name="other")
        with self.assertRaisesRegex(ValueError, "unknown"):
            LoRABatch({}, ["other"])
        config = self.root / "adapter_config.json"
        original = json.loads(config.read_text())
        for invalid in [dict(r=3), dict(lora_alpha=float("nan")), dict(use_dora=True),
                        dict(modules_to_save=["lm_head"]), dict(rank_pattern={"q_proj": 8})]:
            config.write_text(json.dumps(original | invalid))
            with self.assertRaises(ValueError):
                load_adapter(self.base, self.root, base_name="test")
        config.write_text(json.dumps(original))
        key = "model.layers.0.self_attn.q_proj.lora_A.weight"
        for tensors in [{key: torch.ones(2, 128)}, {"unsupported": torch.ones(1)},
                        {key: torch.full((2, 128), float("nan")),
                         key.replace("_A.", "_B."): torch.ones(128, 2)}]:
            save_file(tensors, self.root / "adapter_model.safetensors")
            with self.assertRaises(ValueError):
                load_adapter(self.base, self.root, base_name="test")
