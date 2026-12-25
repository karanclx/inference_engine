"""Distribution support, boundary conditions and per-request RNG isolation."""

import unittest
from importlib.util import find_spec

from inference_engine.text_generation import TextRequest


class SamplingOptionsTests(unittest.TestCase):
    def test_validation(self):
        for name, values in {
            "top_k": [-1, 1.5, True],
            "top_p": [False, 0, -1, 1.01, float("nan"), float("inf")],
            "seed": [True, 1.0, 2**63, -(2**63) - 1],
        }.items():
            for value in values:
                with self.subTest(name=name, value=value), self.assertRaisesRegex(ValueError, name):
                    TextRequest("local", "hello", **{name: value})
        for seed in (0, -(2**63), 2**63 - 1):
            TextRequest("local", "hello", top_k=0, top_p=1, seed=seed)


@unittest.skipUnless(find_spec("torch"), "install the pytorch extra")
class DistributionTests(unittest.TestCase):
    def test_top_k_precedes_nucleus(self):
        import torch
        from inference_engine.sampling import distribution

        logits = torch.tensor([.2, .4, .1, .3]).log()
        weights, ids = distribution(logits, 1, 2, .55)
        self.assertEqual(ids.tolist(), [1])
        self.assertEqual(weights.tolist(), [1.0])
        weights, ids = distribution(logits, 1, 0, .55)
        self.assertEqual(ids.tolist(), [1, 3])
        torch.testing.assert_close(weights, torch.tensor([4/7, 3/7]))

    def test_boundaries_and_ties(self):
        import torch
        from inference_engine.sampling import distribution

        for k in (0, 2, 4, 100):
            weights, ids = distribution(torch.zeros(4), 1, k, .5)
            self.assertEqual(ids.tolist(), [0] if k == 2 else [0, 1])
            self.assertAlmostEqual(weights.sum().item(), 1)
        weights, ids = distribution(torch.tensor([0., 3., 3., 3., 2.]), .5, 4, .01)
        self.assertEqual(ids.tolist(), [1])
        self.assertEqual(weights.tolist(), [1.])

    def test_temperature_and_no_truncation(self):
        import torch
        from inference_engine.sampling import distribution

        logits = torch.tensor([-2., 0., 1.])
        weights, ids = distribution(logits, .5, 99, 1)
        self.assertIsNone(ids)
        torch.testing.assert_close(weights, torch.softmax(logits / .5, 0))
        weights, _ = distribution(logits, 1e-300, 0, 1)
        self.assertEqual(weights.tolist(), [0., 0., 1.])

    def test_seeded_draws_are_private(self):
        import torch
        from inference_engine.sampling import RowSampler

        logits = torch.zeros(8)
        state = torch.random.get_rng_state()
        first, second, peer = [RowSampler(.7, 4, .9, seed) for seed in (0, 0, 17)]
        expected = [first.draw(logits) for _ in range(40)]
        mixed = [(peer.draw(logits), second.draw(logits)) for _ in range(40)]
        self.assertEqual(expected, [b for _, b in mixed])
        self.assertNotEqual(expected, [a for a, _ in mixed])
        self.assertTrue(all(0 <= x < 4 for x in expected))
        self.assertTrue(torch.equal(state, torch.random.get_rng_state()))
