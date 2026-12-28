"""Check packed decoder projections, cache layouts and checkpoint interoperability."""

import tempfile
import unittest
from importlib.util import find_spec
from pathlib import Path

if find_spec("torch") is None:
    raise unittest.SkipTest("install PyTorch for projection tests")

import torch

from inference_engine import metal_decoder
from inference_engine.architectures import LlamaSpec, Qwen2Spec, Qwen3Spec
from inference_engine.llama import TransformerDecoder
from inference_engine.llama_layers import RMSNorm
from inference_engine.projections import fuse_projections, split_projection_state
from inference_engine.quantization import quantize_projections


def decoder(spec):
    torch.manual_seed(40)
    dim = 64 if spec is Qwen3Spec else 32
    return TransformerDecoder(spec(97, 128, 192, 2, 4, 2, 128, dim, 1e-6,
                                   10000, False, 2)).eval().requires_grad_(False)


class ProjectionTests(unittest.TestCase):
    @torch.inference_mode()
    def test_dense_models_and_tuple_cache(self):
        for spec in (LlamaSpec, Qwen2Spec, Qwen3Spec):
            model = decoder(spec)
            ids = torch.randint(97, (2, 21))
            padding = torch.tensor([0, 5])

            def run():
                first = model(ids[:, :-1], use_cache=True, left_padding=padding)
                last = model(ids[:, -1:], past_key_values=first.past_key_values,
                             use_cache=True, left_padding=padding)
                return first.logits, last.logits, last.past_key_values

            reference = run()
            state = model.state_dict()
            fuse_projections(model)
            layer = model.layers[0]
            self.assertFalse(hasattr(layer.self_attn, "q_proj"))
            self.assertFalse(hasattr(layer.mlp, "up_proj"))
            packed = layer.self_attn.qkv_proj
            fuse_projections(model)
            self.assertIs(layer.self_attn.qkv_proj, packed)
            torch.testing.assert_close(state, split_projection_state(model), atol=0, rtol=0)
            torch.testing.assert_close(run(), reference, atol=2e-5, rtol=2e-5)
            _, v = model(ids, use_cache=True).past_key_values[0]
            self.assertEqual(v.untyped_storage().nbytes(), v.nbytes)

    @torch.inference_mode()
    def test_quantized_scales_and_bias(self):
        for precision in ("int4", "int8"):
            model = decoder(Qwen2Spec)
            quantize_projections(model.layers, precision)
            model.half()
            ids = torch.randint(97, (2, 9))
            state = model.state_dict()
            reference = model(ids).logits
            fuse_projections(model)
            torch.testing.assert_close(state, split_projection_state(model), atol=0, rtol=0)
            torch.testing.assert_close(model(ids).logits, reference, atol=0.005, rtol=0.005)

    @unittest.skipUnless(find_spec("safetensors"), "requires safetensors")
    def test_export_fused_int4(self):
        from inference_engine.int4_checkpoint import save_int4
        from inference_engine.llama_weights import load_decoder

        model = decoder(Qwen2Spec)
        quantize_projections(model.layers, "int4")
        model.half()
        state = model.state_dict()
        with tempfile.TemporaryDirectory() as tmp:
            dest = Path(tmp) / "bundle"
            save_int4(fuse_projections(model), dest)
            restored = load_decoder(dest, precision="int4")
            torch.testing.assert_close(state, restored.state_dict(), atol=0, rtol=0)

    def test_fused_workspace_limit(self):
        from inference_engine.int4_prefill import strategy

        self.assertEqual(strategy(128, 896, 9728), "tiled")
        self.assertEqual(strategy(128, 896, 9728, fused=True), "unpack")
        self.assertEqual(strategy(128, 1024, 9728, fused=True), "tiled")

    def test_training_rejected(self):
        with self.assertRaisesRegex(ValueError, "eval"):
            fuse_projections(decoder(LlamaSpec).train())

    @unittest.skipUnless(torch.backends.mps.is_available() and hasattr(torch.mps, "compile_shader"),
                         "requires Metal shaders")
    @torch.inference_mode()
    def test_metal_reads_packed_rows(self):
        for dim in (64, 128):
            packed = torch.randn(2, 7, 8 * dim, device="mps", dtype=torch.half)
            q, k, _ = [t.view(2, 7, -1, dim).transpose(1, 2)
                       for t in packed.split([4 * dim, 2 * dim, 2 * dim], dim=-1)]
            tables = tuple(torch.rand(2, 1, 7, dim // 2, device="mps", dtype=torch.half)
                           for _ in range(2))
            for norm in (None, RMSNorm(dim, 1e-6).to("mps").half()):
                ref = metal_decoder.qk_rope(q.transpose(1, 2).contiguous().transpose(1, 2),
                                            k.transpose(1, 2).contiguous().transpose(1, 2),
                                            tables, norm, norm)
                actual = metal_decoder.qk_rope(q, k, tables, norm, norm, packed=packed)
                self.assertIsNotNone(actual)
                torch.testing.assert_close(actual, ref, rtol=0, atol=0)
            gate, up = packed.chunk(2, dim=-1)
            torch.testing.assert_close(metal_decoder.packed_swiglu(packed),
                                       metal_decoder.swiglu(gate.contiguous(), up.contiguous()),
                                       rtol=0, atol=0)
