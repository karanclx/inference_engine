"""Calibration policy, cache integrity and inference-only dispatch."""
from importlib.util import find_spec
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

if find_spec("torch") is None:
    raise unittest.SkipTest("install PyTorch for MLP autotuning tests")

import torch

from inference_engine import metal_mlp, mlp_tuning as tuning
from inference_engine.architectures import LlamaSpec
from inference_engine.llama import TransformerDecoder
from inference_engine.paged_cache import PagePool
from inference_engine.persistent_kv import cache_identity
from inference_engine.projections import fuse_projections


def model():
    result = TransformerDecoder(LlamaSpec(97, 128, 192, 2, 4, 2, 128, 32, 1e-6,
                                           10000, False, 2)).eval().half()
    fuse_projections(result)
    return result


class PolicyTests(unittest.TestCase):
    def test_margin_and_consistency(self):
        values = {"packed": [100] * 6, "fused": [99] * 6, "norm": [70] * 3 + [110] * 3}
        self.assertEqual(tuning.choose(values), "packed")
        values["norm"] = [90] * 4 + [110] * 2
        self.assertEqual(tuning.choose(values), "norm")
        values["fused"] = [80] * 6
        self.assertEqual(tuning.choose(values), "fused")

    def test_reject_inaccurate_or_missing_kernel(self):
        ref = torch.ones(4)
        self.assertTrue(tuning.agrees(ref, ref + .001))
        for result in (None, ref * 2, ref.half(), ref[:1], ref * float("nan")):
            self.assertFalse(tuning.agrees(ref, result))

    def test_reuse_corruption_and_device_change(self):
        identity = dict(gpu="test", cores=10)
        row = dict(choice="fused", samples_us=dict(packed=[100]*6, fused=[80]*6))
        decoder = model()
        with tempfile.TemporaryDirectory() as directory, \
                patch.object(tuning, "fingerprint", return_value=identity), \
                patch.object(tuning, "measure", return_value=row) as measure:
            def configure():
                return tuning.configure(decoder, "fp16", directory)["cache_hit"]

            self.assertFalse(configure())
            self.assertTrue(configure())
            self.assertEqual(measure.call_count, len(tuning.SHAPES))
            path, = Path(directory).glob("*.json")
            data = json.loads(path.read_text())
            data["records"]["1x1"]["choice"] = "packed"
            path.write_text(json.dumps(data))
            self.assertFalse(configure())
            path.write_text("{")
            self.assertFalse(configure())
            identity["cores"] += 1
            self.assertFalse(configure())
            self.assertEqual(len(list(Path(directory).glob("*.json"))), 2)

    def test_unknown_gpu_never_reuses_or_writes_a_plan(self):
        row = dict(choice="packed", samples_us=dict(packed=[100]*6))
        with tempfile.TemporaryDirectory() as directory, \
                patch.object(tuning, "fingerprint", return_value=dict(gpu=None, cores=None)), \
                patch.object(tuning, "measure", return_value=row):
            report = tuning.configure(model(), "int4", directory)
            self.assertFalse(report["persistent"])
            self.assertFalse(report["cache_hit"])
            self.assertEqual(list(Path(directory).iterdir()), [])

    def test_unwritable_directory_uses_memory(self):
        row = dict(choice="packed", samples_us=dict(packed=[100]*6))
        with tempfile.TemporaryDirectory() as directory, \
                patch.object(tuning, "fingerprint", return_value=dict(gpu="test", cores=1)), \
                patch.object(tuning, "measure", return_value=row), \
                patch.object(tuning, "save_cache", side_effect=PermissionError), self.assertWarns(UserWarning):
            self.assertFalse(tuning.configure(model(), "fp16", directory)["persistent"])

    @torch.inference_mode()
    def test_exact_shape_and_kv_namespace(self):
        decoder = model()
        pool = PagePool(decoder, 32, 16)
        before = cache_identity(pool, 32)
        for block in decoder.layers:
            block.mlp.mlp_plan = {(2, 1): "fused", (1, 1): "norm"}
        self.assertNotEqual(before, cache_identity(pool, 32))
        with patch.object(metal_mlp, "run", return_value=None) as fused, \
                patch.object(metal_mlp, "residual_norm", return_value=None) as norm:
            decoder(torch.ones(1, 2, dtype=torch.long))
            norm.assert_not_called()
            decoder(torch.ones(1, 1, dtype=torch.long))
            self.assertEqual(norm.call_count, 2)
            fused.assert_not_called()
            decoder(torch.ones(2, 1, dtype=torch.long))
            self.assertEqual(fused.call_count, 2)

    @unittest.skipUnless(find_spec("transformers"), "requires transformers")
    def test_invalid_runner_flags_before_loading(self):
        from inference_engine.torch_runner import TorchRunner

        for kwargs in (dict(device="cpu"), dict(device="mps", metal_mlp=True)):
            with self.assertRaises(ValueError):
                TorchRunner.load("unused", scratch=True, precision="fp16", autotune_mlp=".", **kwargs)


@unittest.skipUnless(torch.backends.mps.is_available() and hasattr(torch.mps, "compile_shader"),
                     "requires MPS shader compilation")
class CalibrationTests(unittest.TestCase):
    @torch.inference_mode()
    def test_mps_calibration_and_cached_decode(self):
        decoder = model().to("mps")
        prompt = torch.randint(97, (1, 32), device="mps")
        token = prompt[:, :1]

        def run():
            result = decoder(prompt, use_cache=True)
            return result.logits, decoder(token, use_cache=True,
                                          past_key_values=result.past_key_values).logits

        reference = run()
        state = torch.get_rng_state()
        with tempfile.TemporaryDirectory() as directory:
            report = tuning.configure(decoder, "fp16", directory)
            self.assertIn("fused", report["records"]["1x1"]["samples_us"])
            self.assertNotIn("fused", report["records"]["1x128"]["samples_us"])
            self.assertTrue(torch.equal(state, torch.get_rng_state()))
            with patch.object(tuning, "measure", side_effect=AssertionError):
                if report["persistent"]:
                    self.assertTrue(tuning.configure(decoder, "fp16", directory)["cache_hit"])
                torch.testing.assert_close(run(), reference, atol=.008, rtol=.008)
