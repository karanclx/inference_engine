"""Compare native paged logits on each available device without model downloads."""

from importlib.util import find_spec
import unittest

if find_spec("torch") is None:
    raise unittest.SkipTest("needs torch")

import torch

from inference_engine.devices import resolve_device
from inference_engine.llama import LlamaDecoder, LlamaSpec
from inference_engine.paged_cache import PagePool, PagedKVCache
from inference_engine.sdpa import prefill


class AttentionTests(unittest.TestCase):
    def test_right_aligned_mask_across_tile_boundary(self):
        q = torch.zeros(2, 4, 132, 4)
        k = torch.zeros(2, 2, 139, 4)
        v = torch.arange(139.).view(1, 1, -1, 1).expand_as(k)
        padding = torch.arange(139) < torch.tensor([0, 6])[:, None, None, None]
        result = prefill(q, k, v, padding, 5)
        for row, start in enumerate((0, 6)):
            for i in (0, 1, 127, 128, 131):
                end = i + 7
                expected = (max(start, end - 4) + end) / 2
                torch.testing.assert_close(result[row, :, i], torch.full((4, 4), expected))

    @torch.inference_mode()
    def long_prompt(self, device, dtype):
        # Uniform scores make each causal result a known prefix average.
        q = torch.zeros(1, 4, 1031, 32, device=device, dtype=dtype)
        k = torch.zeros_like(q[:, :2])
        v = (torch.arange(1031, device=device, dtype=dtype) / 1024).view(1, 1, -1, 1)
        actual = prefill(q, k, v.expand_as(k).contiguous(), None, None)
        torch.testing.assert_close(actual, v.expand_as(q) / 2, atol=0.001, rtol=0.001)

    @torch.inference_mode()
    def compare(self, name, dtype):
        device = resolve_device(name)
        cfg = LlamaSpec(vocab_size=32, hidden_size=128, intermediate_size=192,
                        num_hidden_layers=2, num_attention_heads=4, num_key_value_heads=2,
                        max_position_embeddings=256, head_dim=32, rms_norm_eps=1e-6,
                        rope_theta=10000, tie_word_embeddings=True, eos_token_id=4)
        with torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(42)
            model = LlamaDecoder(cfg).eval().to(device=device, dtype=dtype)

        def run(backend, lengths, widths, mode):
            pool = PagePool(model, 512, 16, attention=backend, kv_cache_dtype=mode)
            cache = PagedKVCache(pool, lengths, chunked=len(lengths) == 1)
            outputs = []
            try:
                for width in widths:
                    ids = torch.arange(width * len(lengths), device=device).view(len(lengths), width)
                    result = model(ids % 32, past_key_values=cache, use_cache=True, logits_to_keep=1)
                    self.assertEqual(result.logits.device, pool.layers[0].device)
                    outputs.append(result.logits.cpu())
            finally:
                cache.close()
            self.assertEqual(pool.available, pool.count)
            return torch.cat(outputs, 1)

        for window in (None, 17):
            if window:
                model.set_sliding_window(window)
            for mode in ("auto", "int8"):
                for lengths, widths in (([29], [16, 13, 1]), ([3, 128], [128, 1, 1]),
                                        ([2, 9], [9, 1, 1])):
                    with self.subTest(window=window, mode=mode, lengths=lengths):
                        ref = run("torch", lengths, widths, mode)
                        actual = run("sdpa", lengths, widths, mode)
                        tol = 0.01 if dtype == torch.float16 else 1e-4
                        torch.testing.assert_close(actual, ref, atol=tol, rtol=tol)

    def test_cpu(self):
        self.compare("cpu", torch.float32)
        self.long_prompt("cpu", torch.float32)

    @unittest.skipUnless(torch.backends.mps.is_available(), "needs MPS")
    def test_mps(self):
        self.compare("mps", torch.float16)

    @unittest.skipUnless(torch.cuda.is_available(), "needs CUDA")
    def test_cuda(self):
        device = f"cuda:{torch.cuda.device_count() - 1}"
        self.compare(device, torch.float16)
        self.long_prompt(device, torch.float16)
