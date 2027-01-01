"""Exercise fixed-address decode staging everywhere and CUDA replay when available."""

from importlib.util import find_spec
import unittest
from types import SimpleNamespace
from unittest.mock import patch

if find_spec("torch") is None:
    raise unittest.SkipTest("requires PyTorch")

import torch

from inference_engine.cuda_graphs import DecodeGraphs
from inference_engine.llama import LlamaDecoder, LlamaSpec
from inference_engine.paged_cache import PagePool, PagedKVCache


CUDA = torch.version.cuda is not None and torch.cuda.is_available()


def decoder(device="cpu", **options):
    config = LlamaSpec(vocab_size=32, hidden_size=64, intermediate_size=128,
                       num_hidden_layers=2, num_attention_heads=2, num_key_value_heads=1,
                       max_position_embeddings=1024, head_dim=32, rms_norm_eps=1e-6,
                       rope_theta=10000, tie_word_embeddings=True, eos_token_id=4, **options)
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(78)
        return LlamaDecoder(config).eval().to(device)


class GraphTests(unittest.TestCase):
    def test_guards(self):
        model = decoder()
        with self.assertRaisesRegex(ValueError, "NVIDIA"):
            PagePool(model, 128, 16, attention="sdpa", cuda_graphs=[1])
        pool = PagePool(model, 128, 16, attention="sdpa")
        for batches in ([], [0], [9], [1, 1]):
            with self.assertRaisesRegex(ValueError, "distinct"):
                DecodeGraphs(pool, batches, capture=False)
        pool.grow([[]], [1])
        with self.assertRaisesRegex(ValueError, "fresh"):
            DecodeGraphs(pool, [1], capture=False)

    @unittest.skipUnless(find_spec("prometheus_client"), "requires metrics")
    def test_graph_metrics(self):
        from inference_engine.metrics import ServingMetrics

        pool = PagePool(decoder(), 128, 16, attention="sdpa")
        provider = SimpleNamespace(pool=pool, preemptions=0, recomputed_tokens=0)
        metrics = ServingMetrics(provider)
        self.assertNotIn(b"inference_cuda_graph", metrics.render())
        pool.graphs = SimpleNamespace(stream=object(), shapes=[1, 2], replays=5, fallbacks=3)
        data = metrics.render()
        self.assertIn(b"inference_cuda_graphs 2.0", data)
        self.assertIn(b"inference_cuda_graph_replays_total 5.0", data)
        self.assertIn(b"inference_cuda_graph_fallbacks_total 3.0", data)

    @unittest.skipUnless(find_spec("aiohttp"), "requires server extra")
    def test_cli(self):
        from inference_engine.server import arguments

        self.assertFalse(arguments([]).cuda_graphs)
        args = arguments("--device cuda:1 --attention triton --cuda-graphs 1 2 4".split())
        self.assertEqual(args.cuda_graphs, [1, 2, 4])
        for flags in ("--device cpu", "--device cuda --attention torch", "--device cuda --batch-size 1",
                      "--device cuda --profile-dir /tmp", "--device cuda --echo"):
            with patch("sys.stderr"), self.assertRaises(SystemExit):
                arguments(flags.split() + ["--cuda-graphs", "1", "2"])

    @torch.inference_mode()
    def compare(self, device, backend="sdpa", *, capture=False, mode="auto", **options):
        model = decoder(device, **options)
        if capture:
            model.half()
        eager, candidate = [PagePool(model, 1024, 16, attention=backend, kv_cache_dtype=mode)
                            for _ in range(2)]
        graphs = candidate.graphs = DecodeGraphs(candidate, [1, 2], capture=capture)
        shape = graphs.shapes[2, 1]
        pointers = [x.data_ptr() for x in (shape.ids, shape.positions, shape.slots)]
        # Reuse graphs with shrinking histories and recycled pages. Cross
        # page boundaries, attention tile boundaries and the split-KV boundary.
        for lengths in ([15, 3], [127, 6], [2, 5], [4, 3, 2], [511], [3]):
            caches = [PagedKVCache(pool, lengths) for pool in (eager, candidate)]
            outputs = [[], []]
            try:
                for step, width in enumerate((max(lengths), 1, 1, 1)):
                    ids = torch.arange(len(lengths) * width, device=device).view(len(lengths), width)
                    for cache, history in zip(caches, outputs, strict=True):
                        result = model((ids + step) % 32, past_key_values=cache, use_cache=True,
                                       logits_to_keep=1)
                        history.append(result.logits)
                    self.assertEqual(caches[0].lengths, caches[1].lengths)
                # Delayed comparison catches output aliasing between replays.
                tol = .01 if capture else .0001
                torch.testing.assert_close(torch.cat(outputs[0], 1), torch.cat(outputs[1], 1),
                                           rtol=tol, atol=tol)
            finally:
                for cache in caches:
                    cache.close()
            self.assertEqual(candidate.available, candidate.count)
        self.assertEqual(pointers, [x.data_ptr() for x in (shape.ids, shape.positions, shape.slots)])
        self.assertEqual(graphs.replays + graphs.staged + graphs.fallbacks, 18)
        self.assertEqual(graphs.fallbacks, 5 if backend == "sdpa" and not candidate.ring else 3)
        self.assertEqual(graphs.staged if capture else graphs.replays, 0)

    def test_staging_mixed_windows(self):
        self.compare("cpu", sliding_window=17, layer_types=("sliding_attention", "full_attention"))

    def test_staging_int8_ring(self):
        self.compare("cpu", mode="int8", sliding_window=17)

    @torch.inference_mode()
    def test_single_token_chunk_is_prefill(self):
        model = decoder()
        pool = PagePool(model, 128, 16, attention="sdpa")
        graphs = pool.graphs = DecodeGraphs(pool, [1], capture=False)
        cache = PagedKVCache(pool, [5], chunked=True)
        for width in (4, 1, 1):
            model(torch.arange(width)[None], past_key_values=cache, use_cache=True)
        self.assertEqual((graphs.staged, graphs.fallbacks, cache.length), (1, 0, 6))
        cache.close()

    @torch.inference_mode()
    def test_triton_split_staging(self):
        from inference_engine.triton_attention import TritonPlan

        # Inspect the recorded inputs at the boundary to the GPU kernel.
        model = decoder()
        with patch("inference_engine.triton_attention.check_backend"):
            pool = PagePool(model, 1024, 16, attention="triton")
        graphs = DecodeGraphs(pool, [1], capture=False)
        for length in (512, 513, 32):
            table = list(reversed(range((length + 15) // 16)))
            source = TritonPlan([table], [length], 16, "cpu")
            shape = graphs.shapes[1, source.splits]
            buffer = shape.layers[0].triton.rows
            address = buffer.data_ptr()
            cache = PagedKVCache(pool, [length])
            cache.tables = [table]
            cache.lengths = [length - 1]
            layers = cache.prepare(model, 1, 1)
            with patch.object(shape, "forward", return_value=torch.zeros(1, 1, 32)):
                graphs.run(torch.tensor([[7]]), torch.tensor([length - 1]), layers, eligible=True)
            self.assertEqual(buffer.data_ptr(), address)
            torch.testing.assert_close(buffer[:, :source.rows.size(1)], source.rows)
            self.assertEqual(shape.positions.item(), length - 1)
            self.assertEqual(shape.slots.item(), (length - 1) % 16)
        self.assertEqual(graphs.staged, 3)

    @torch.inference_mode()
    def test_replay_output_ownership(self):
        model = decoder()
        pool = PagePool(model, 64, 16, attention="sdpa")
        shape = DecodeGraphs(pool, [1], capture=False).shapes[1, 1]
        cache = PagedKVCache(pool, [1])
        model(torch.tensor([[2]]), use_cache=True, past_key_values=cache)
        layers = cache.prepare(model, 1, 1)
        shape.output = torch.zeros(1, 1, 32)
        with patch.object(shape, "graph") as graph:
            graph.replay.side_effect = lambda: shape.output.add_(1)
            first = shape.run(torch.tensor([[3]]), torch.tensor([1]), layers)
            second = shape.run(torch.tensor([[4]]), torch.tensor([2]), layers)
            self.assertEqual(graph.replay.call_count, 2)
            self.assertEqual(first[0, 0, 0].item(), 1)
            self.assertEqual(second[0, 0, 0].item(), 2)
        cache.close()

    @unittest.skipUnless(CUDA, "requires CUDA")
    def test_sdpa_replay(self):
        self.compare(f"cuda:{torch.cuda.device_count() - 1}", capture=True)

    @unittest.skipUnless(CUDA and find_spec("triton") and torch.cuda.get_device_capability()[0] >= 8,
                         "requires NVIDIA SM80+ and Triton")
    def test_triton_replay(self):
        self.compare("cuda", "triton", capture=True, mode="int8")
