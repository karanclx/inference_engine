"""Offline correctness checks for NVIDIA hardware or the Triton CPU interpreter."""

from contextlib import nullcontext
from importlib.util import find_spec
import os
import unittest
from unittest.mock import patch

if find_spec("torch") is None:
    raise unittest.SkipTest("requires PyTorch")

import torch

from inference_engine.kv_quantization import quantize_kv
from inference_engine.llama import LlamaDecoder, LlamaSpec
from inference_engine.paged_attention import paged_attention, read_tiles
from inference_engine.paged_cache import PagePool, PagedKVCache
from inference_engine.triton_attention import TritonPlan, check_backend


INTERPRET = os.getenv("TRITON_INTERPRET") == "1"
CUDA = (torch.version.cuda is not None and torch.cuda.is_available()
        and torch.cuda.get_device_capability()[0] >= 8)


class PlanTests(unittest.TestCase):
    def test_window_and_partial_pages(self):
        plan = TritonPlan([[8, 3, 9, 1], [4]], [14, 3], 4, "cpu", 5)
        self.assertEqual(plan.rows.tolist(), [[5, 1, 9, 1], [3, 0, 4, 0]])
        self.assertEqual(plan.splits, 1)
        with self.assertRaisesRegex(ValueError, "incomplete"):
            TritonPlan([[0]], [5], 4, "cpu")

    def test_invalid_page_ids_never_reach_kernel(self):
        with self.assertRaisesRegex(ValueError, "negative"):
            TritonPlan([[-1]], [4], 4, "cpu")
        plan = TritonPlan([[1]], [4], 4, "cpu")
        with self.assertRaisesRegex(ValueError, "layout"):
            plan(torch.zeros(1, 1, 1, 32), torch.zeros(1, 4, 2, 1, 32), None)

    def test_reject_cpu(self):
        with self.assertRaisesRegex(ValueError, "NVIDIA"):
            check_backend(torch.zeros(1), 64)

    @unittest.skipUnless(find_spec("aiohttp"), "requires server extra")
    def test_cli(self):
        from inference_engine.server import arguments

        self.assertEqual(arguments(["--device", "cuda:1", "--attention", "triton"]).attention, "triton")
        with patch("sys.stderr"), self.assertRaises(SystemExit):
            arguments(["--device", "cpu", "--attention", "triton"])


@unittest.skipUnless((INTERPRET or CUDA) and find_spec("triton"), "requires Triton interpreter or SM80+")
class KernelTests(unittest.TestCase):
    device = "cpu" if INTERPRET else "cuda"

    @torch.inference_mode()
    def test_fragmented_gqa(self):
        # Unequal rows, shared prefix page, poisoned tails, noncontiguous queries.
        rng = torch.Generator().manual_seed(31)
        for n, size, dim, window, quant in (
                (31, 7, 32, None, False), (132, 16, 64, 51, True),
                (545, 16, 128, None, False), (1049, 16, 32, 1031, True),
                (2065, 16, 32, None, False)):
            with self.subTest(n=n):
                count = (n + size - 1) // size
                tables = [list(reversed(range(count))), [count - 1, count]]
                lengths = [n, size + 1]
                kv = torch.randn(count + 1, size, 2, 2, dim, generator=rng)
                kv[count, 1:] = torch.nan
                if n % size:
                    kv[0, n % size:] = torch.nan
                kv = kv.to(self.device, torch.float16)
                q = torch.randn(2, 4, 1, dim * 2, generator=rng).to(self.device, torch.float16)[..., ::2]
                kv, scales = quantize_kv(kv) if quant else (kv, None)
                tiles = tuple(read_tiles(tables, lengths, size, self.device, window))
                expected = paged_attention(q, kv, tiles, scales)
                plan = TritonPlan(tables, lengths, size, self.device, window)
                actual = plan(q, kv, scales).reshape_as(q)
                torch.testing.assert_close(actual, expected, atol=0.002, rtol=0.002)

    @torch.inference_mode()
    def test_decoder_and_ring_wrap(self):
        cfg = LlamaSpec(vocab_size=32, hidden_size=64, intermediate_size=128, num_hidden_layers=1,
                        num_attention_heads=2, num_key_value_heads=1, max_position_embeddings=128,
                        head_dim=32, rms_norm_eps=1e-6, rope_theta=10000, tie_word_embeddings=True,
                        eos_token_id=4)
        with torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(51)
            model = LlamaDecoder(cfg).eval().to(self.device)

        def run(backend, mode):
            # Bypass only the production hardware guard during CPU interpretation.
            guard = patch("inference_engine.triton_attention.check_backend") if INTERPRET else nullcontext()
            with guard:
                pool = PagePool(model, 128, 8, attention=backend, kv_cache_dtype=mode)
            cache = PagedKVCache(pool, [19, 4])
            outputs = []
            try:
                for width in (19, 1, 1):
                    ids = torch.arange(width * 2, device=self.device).reshape(2, width) % 32
                    outputs.append(model(ids, use_cache=True, past_key_values=cache, logits_to_keep=1).logits)
            finally:
                cache.close()
            self.assertEqual(pool.available, pool.count)
            return torch.cat(outputs, dim=1)

        for mode in ("auto", "int8"):
            if mode == "int8":
                model.set_sliding_window(9)
            torch.testing.assert_close(run("triton", mode), run("sdpa", mode), rtol=0.001, atol=0.001)
