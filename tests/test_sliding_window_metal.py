"""SWA parity for tiled prefill and direct paged Metal attention."""

import platform
import unittest
from importlib.util import find_spec

if find_spec("torch") is None:
    raise unittest.SkipTest("install PyTorch for Metal attention")

import torch
from torch.nn import functional as F

from inference_engine.architectures import Qwen3Spec
from inference_engine.flash_prefill import prefill
from inference_engine.llama import TransformerDecoder
from inference_engine.paged_cache import PagePool, PagedKVCache


@unittest.skipUnless(platform.machine() == "arm64" and torch.backends.mps.is_available()
                     and hasattr(torch.mps, "compile_shader"), "requires Apple GPU shaders")
class SlidingMetalTests(unittest.TestCase):
    @torch.inference_mode()
    def test_tiled_suffix_matches_explicit_band(self):
        torch.manual_seed(41)
        for dim in (64, 128):
            q, k, v = [torch.randn(2, h, n, dim).half()
                       for h, n in ((4, 139), (2, 191), (2, 191))]
            positions = torch.arange(191)
            padding = positions < torch.tensor([0, 136])[:, None, None, None]
            distance = positions[-139:, None] - positions
            for window in (1, 17, 65, 300):
                allowed = (distance >= 0) & (distance < window) & ~padding
                ref = F.scaled_dot_product_attention(
                    q.float(), k.float().repeat_interleave(2, 1),
                    v.float().repeat_interleave(2, 1), attn_mask=allowed)
                actual = prefill(q.to("mps"), k.to("mps"), v.to("mps"),
                                 padding.to("mps"), window)
                torch.testing.assert_close(actual.cpu().float(),
                                           ref.transpose(1, 2).reshape(2, 139, -1),
                                           atol=0.002, rtol=0.002)

    @torch.inference_mode()
    def test_local_and_hybrid_paged_decode(self):
        torch.manual_seed(42)
        ids = torch.randint(97, (2, 78), device="mps")
        for types in (None, ("sliding_attention", "full_attention")):
            cfg = Qwen3Spec(97, 128, 192, 2, 4, 2, 512, 64, 1e-6, 10000, False, 2, 5, types)
            model = TransformerDecoder(cfg).half().to("mps").eval()
            for dtype in ("auto", "int8"):
                def run(backend):
                    pool = PagePool(model, 160 if types else 16, 8, attention=backend,
                                    kv_cache_dtype=dtype)
                    cache = PagedKVCache(pool, [73, 3])
                    try:
                        chunks = [ids[:, :73], *ids[:, 73:].split(1, 1)]
                        return torch.cat([model(x, past_key_values=cache, use_cache=True,
                                                logits_to_keep=1).logits for x in chunks], dim=1)
                    finally:
                        cache.close()

                ref = run("torch")
                for backend in ("metal", "metal-decode"):
                    torch.testing.assert_close(run(backend), ref, atol=0.012, rtol=0.01)
