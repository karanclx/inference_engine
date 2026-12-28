"""Tiny offline MoE checkpoints, sparse dispatch and cache parity."""

import tempfile
import unittest
from importlib.util import find_spec
from pathlib import Path

if find_spec("torch") is None or find_spec("transformers") is None:
    raise unittest.SkipTest("install the pytorch extra for MoE tests")

import torch
from transformers import MixtralConfig, MixtralForCausalLM, Qwen3MoeConfig, Qwen3MoeForCausalLM

from inference_engine.architectures import parse_architecture
from inference_engine.awq import calibrate
from inference_engine.int4_checkpoint import save_int4
from inference_engine.kv_cache import StaticKVCache
from inference_engine.llama import TransformerDecoder
from inference_engine.llama_weights import load_decoder
from inference_engine.moe import SparseMoE
from inference_engine.paged_cache import PagePool, PagedKVCache
from inference_engine.projections import fuse_projections, split_projection_state


def config(mixtral=False, **kwargs):
    params = dict(vocab_size=97, hidden_size=64, intermediate_size=96,
                  num_hidden_layers=2, num_attention_heads=4, num_key_value_heads=2,
                  max_position_embeddings=128, num_experts_per_tok=2, attn_implementation="eager")
    if mixtral:
        return MixtralConfig(**params, num_local_experts=4, sliding_window=7, **kwargs)
    return Qwen3MoeConfig(**params, num_experts=4, moe_intermediate_size=32, **kwargs)


class ExpertTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(42)

    @torch.inference_mode()
    def test_bounded_dispatch_and_extreme_top_k(self):
        x = torch.randn(3, 11, 64)
        for k in (1, 4):
            cfg = parse_architecture(dict(config().to_dict(), num_experts_per_tok=k,
                                          norm_topk_prob=True))
            mlp = TransformerDecoder(cfg).layers[0].mlp
            ref = mlp(x)
            mlp.max_routed_elements = k * 64 * 4
            torch.testing.assert_close(mlp(x), ref, atol=1e-6, rtol=1e-5)

    def test_configuration_and_layer_schedule(self):
        raw = config().to_dict()
        spec = parse_architecture(dict(raw, num_hidden_layers=6, decoder_sparse_step=2,
                                       mlp_only_layers=[3]))
        self.assertEqual([i for i in range(6) if spec.uses_experts(i)], [1, 5])
        for field, value in (("num_experts", 0), ("num_experts_per_tok", 5),
                             ("num_experts_per_tok", True), ("decoder_sparse_step", 0),
                             ("norm_topk_prob", 1), ("moe_intermediate_size", -1),
                             ("mlp_only_layers", [2]), ("shared_expert_intermediate_size", 64)):
            with self.subTest(field=field), self.assertRaises(ValueError):
                parse_architecture(dict(raw, **{field: value}))

    @torch.inference_mode()
    def test_only_selected_experts_receive_tokens(self):
        for normalize in (False, True):
            spec = parse_architecture(config(norm_topk_prob=normalize).to_dict())
            mlp = TransformerDecoder(spec).layers[0].mlp
            mlp.gate.weight.zero_()
            mlp.gate.weight[:, :4] = torch.eye(4)
            x = torch.zeros(1, 3, 64)
            x[0, :, :4] = torch.tensor([[4, 2, 0, -1], [0, 3, 2, -1], [2, 0, 4, -1]])
            weights, ids = mlp.route(x[0])
            self.assertEqual(ids.tolist(), [[0, 1], [1, 2], [2, 0]])
            self.assertEqual(bool(torch.allclose(weights.sum(-1), torch.ones(3))), normalize)
            expected = torch.zeros_like(x)
            for row in range(3):
                for i in range(2):
                    expected[0, row] += mlp.experts[ids[row, i]](x[0, row]) * weights[row, i]
            calls = []
            for i, expert in enumerate(mlp.experts):
                expert.register_forward_pre_hook(lambda _, args, i=i: calls.append((i, len(args[0]))))
            torch.testing.assert_close(mlp(x), expected)
            self.assertEqual(calls, [(0, 2), (1, 2), (2, 2)])
            calls.clear()
            torch.testing.assert_close(mlp(x[:, :1]), expected[:, :1])
            self.assertEqual(calls, [(0, 1), (1, 1)])

    @torch.inference_mode()
    def test_hf_and_caches(self):
        ids = torch.arange(38).reshape(2, 19)
        for mixed, cfg in ((False, config()), (False, config(norm_topk_prob=True, mlp_only_layers=[0])),
                           (True, config(True))):
            hf = (MixtralForCausalLM if mixed else Qwen3MoeForCausalLM)(cfg).eval()
            ref = hf(ids, use_cache=False).logits
            with tempfile.TemporaryDirectory() as tmp:
                hf.save_pretrained(tmp, max_shard_size="64KB")
                model = load_decoder(tmp)
                self.assertIsInstance(model.layers[-1].mlp, SparseMoE)
                torch.testing.assert_close(model(ids).logits, ref, atol=4e-6, rtol=1e-4)
                fuse_projections(model)
                pool = PagePool(model, 48, 4)
                for cache in (None, StaticKVCache(model, 19, 2), PagedKVCache(pool, [18, 18])):
                    prompt = model(ids[:, :-1], past_key_values=cache, use_cache=True)
                    last = model(ids[:, -1:], past_key_values=prompt.past_key_values, use_cache=True)
                    torch.testing.assert_close(last.logits, ref[:, -1:], atol=4e-6, rtol=1e-4)
                    if cache is not None:
                        cache.close()
                self.assertEqual(pool.available, pool.count)

    @torch.inference_mode()
    def test_packed_experts_and_round_trip(self):
        ids = torch.arange(13)[None]
        for mixtral in (False, True):
            hf = (MixtralForCausalLM if mixtral else Qwen3MoeForCausalLM)(config(mixtral)).eval()
            with tempfile.TemporaryDirectory() as tmp:
                hf.save_pretrained(tmp, max_shard_size="64KB" if mixtral else "1GB")
                with self.assertRaisesRegex(ValueError, "dense"):
                    calibrate(load_decoder(tmp), ids)
                for precision in ("int8", "int4"):
                    model = load_decoder(tmp, precision=precision)
                    self.assertIsInstance(model.layers[0].mlp.gate, torch.nn.Linear)
                    self.assertEqual(model.layers[0].mlp.gate.weight.dtype, torch.float16)
                    state = model.state_dict()
                    ref = model(ids).logits
                    fuse_projections(model)
                    torch.testing.assert_close(split_projection_state(model), state, atol=0, rtol=0)
                    torch.testing.assert_close(model(ids).logits, ref, atol=.005, rtol=.005)
                bundle = Path(tmp) / "packed"
                save_int4(model, bundle)
                loaded = load_decoder(bundle, precision="int4")
                torch.testing.assert_close(loaded.state_dict(), state, atol=0, rtol=0)
                torch.testing.assert_close(loaded(ids).logits, ref, atol=0, rtol=0)
