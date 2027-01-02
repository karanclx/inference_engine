"""Triton tuning decisions, persistence and graph dispatch without downloaded weights."""

from importlib.util import find_spec
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import Mock, patch

if find_spec("torch") is None:
    raise unittest.SkipTest("requires torch")

import torch

from inference_engine.cuda_graphs import DecodeGraphs
from inference_engine.llama import LlamaDecoder, LlamaSpec
from inference_engine.paged_cache import PagePool, PagedKVCache
from inference_engine.triton_attention import Launch, TritonPlan, candidates
from inference_engine.triton_tuning import choose, decode_records, load_or_measure, probes, tune


BASE = Launch(32, 4, 1)
OTHER = Launch(16, 2, 1)


class TuningTests(unittest.TestCase):
    def test_stability(self):
        for values in ([1.] * 7, [.98] * 7, [.5] * 4 + [1.1] * 3):
            self.assertEqual(choose({BASE: [1.] * 7, OTHER: values}), BASE)
        self.assertEqual(choose({BASE: [1.] * 7, OTHER: [.95] * 5 + [1.05] * 2}), OTHER)

    def test_grid_and_page_limits(self):
        self.assertEqual(list(probes([1, 2, 2, 4, 32], 2048, 2048, 16)),
                         [(1, 256), (1, 1024), (1, 2048), (2, 256), (2, 1024), (4, 256), (32, 64)])
        self.assertEqual(list(probes([1], 513, 1024, 16)), [(1, 256), (1, 513)])
        for bucket in (1, 2, 4, 8):
            grid = list(candidates(bucket, 256))
            self.assertEqual(grid[0], Launch(32, 4, bucket))
            self.assertTrue(all(c.tile <= 32 and c.splits in (1, 2, 4, 8) for c in grid))

    def test_cache_integrity(self):
        key = dict(dim=64, shapes=[[1, 128]], gpu="test")
        records = [dict(launch=BASE, ms=[1.] * 7), dict(launch=OTHER, ms=[.8] * 7)]
        measure = Mock(return_value=records)
        with TemporaryDirectory() as root:
            self.assertEqual(load_or_measure(root, key, measure), ({(1, 1): OTHER}, False))
            self.assertEqual(load_or_measure(root, key, measure), ({(1, 1): OTHER}, True))
            measure.assert_called_once_with(1, 128)
            path = next(Path(root).glob("*.json"))
            saved = json.loads(path.read_text())
            saved["records"][0][1]["launch"][0] = 0
            path.write_text(json.dumps(saved))
            self.assertFalse(load_or_measure(root, key, measure)[1])
            path.write_text("{broken")
            self.assertFalse(load_or_measure(root, key, measure)[1])
            self.assertFalse(load_or_measure(root, dict(key, gpu="other"), measure)[1])
            self.assertEqual(measure.call_count, 4)
            self.assertEqual(len(list(Path(root).iterdir())), 2)
        for bad in (float("nan"), 0, -2., True):
            with self.assertRaises(ValueError):
                decode_records([[dict(launch=BASE, ms=[bad] * 7)]], key)

    @unittest.skipUnless(find_spec("aiohttp"), "requires server extra")
    def test_arguments(self):
        from inference_engine.server import arguments

        flags = "--device cuda:0 --attention triton --cuda-graphs 1 2 --autotune-triton tune".split()
        self.assertEqual(arguments(flags).autotune_triton, "tune")
        for args in ("--device cuda --autotune-triton tune", "--attention triton --autotune-triton tune"):
            with patch("sys.stderr"), self.assertRaises(SystemExit):
                arguments(args.split())

    def test_no_cpu_tuning(self):
        with TemporaryDirectory() as root, self.assertRaisesRegex(ValueError, "NVIDIA"):
            tune(root, torch.device("cpu"), heads=2, kv=1, dim=32, page=16, dtype=torch.float16,
                 int8=False, batches=[1], limit=512, capacity=512)

    @torch.inference_mode()
    def test_graph_and_eager_pick_same_launch(self):
        cfg = LlamaSpec(vocab_size=8, hidden_size=64, intermediate_size=128, num_hidden_layers=1,
                        num_attention_heads=2, num_key_value_heads=1, max_position_embeddings=1024,
                        head_dim=32, rms_norm_eps=1e-6, rope_theta=10000, tie_word_embeddings=True,
                        eos_token_id=4)
        model = LlamaDecoder(cfg).eval()
        # Distinct length buckets deliberately choose the same partition count.
        choices = {(1, 1): OTHER, (1, 2): BASE}
        with self.assertRaisesRegex(ValueError, "invalid Triton tuning"):
            PagePool(model, 1024, 16, attention="triton", triton_tuning={(1, 1): Launch(32, 4, 3)})
        with patch("inference_engine.triton_attention.check_backend"):
            pool = PagePool(model, 1024, 16, attention="triton", triton_tuning=choices)
        graphs = DecodeGraphs(pool, [1], capture=False)
        for length, bucket in ((512, 1), (513, 2)):
            cache = PagedKVCache(pool, [length - 1])
            pool.grow(cache.tables, [length - 1])
            cache.lengths = [length - 1]
            layers = cache.prepare(model, 1, 1)
            shape = graphs.shapes[1, bucket]
            self.assertEqual(layers[0].triton.launch, choices[1, bucket])
            self.assertEqual(shape.layers[0].triton.launch, choices[1, bucket])
            with patch.object(shape, "forward", return_value="selected"):
                self.assertEqual(graphs.run(torch.tensor([[1]]), torch.tensor([length - 1]),
                                            layers, eligible=True), "selected")
            cache.close()
        self.assertEqual(pool.available, pool.count)
        plan = TritonPlan([[1], [2]], [1, 2], 16, "cpu", tuning=choices)
        self.assertEqual(plan.launch, BASE)

    @unittest.skipUnless(os.getenv("TRITON_INTERPRET") == "1" and find_spec("triton"),
                         "requires Triton interpreter")
    @torch.inference_mode()
    def test_ragged_candidate_validation(self):
        from inference_engine.triton_tuning import validated_probes

        for quant in (False, True):
            plan, _, _, _, valid = validated_probes(
                torch.device("cpu"), 2, 1, 32, 16, torch.float16, quant, 3, 545)
            self.assertEqual(valid, list(candidates(2, 32)))
            self.assertEqual(plan.rows[:, 0].tolist(), [545, 528, 513])

    @unittest.skipUnless(torch.version.cuda and torch.cuda.is_available() and find_spec("triton")
                         and torch.cuda.get_device_capability()[0] >= 8
                         and os.getenv("TRITON_INTERPRET") != "1", "requires SM80+ CUDA and Triton")
    def test_cuda_warm_cache(self):
        with TemporaryDirectory() as root:
            for int8 in (False, True):
                options = dict(heads=4, kv=2, dim=64, page=16, dtype=torch.float16, int8=int8,
                               batches=[2], limit=545, capacity=1152)
                device = torch.device("cuda", torch.cuda.current_device())
                table, hit = tune(root, device, **options)
                self.assertFalse(hit)
                self.assertEqual(set(table), {(2, 1), (2, 2)})
                self.assertEqual(tune(root, device, **options), (table, True))
