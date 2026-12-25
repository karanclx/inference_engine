"""Exact equivalence to the original stable PyTorch vocabulary sort."""

import unittest
from importlib.util import find_spec
from unittest.mock import patch

if find_spec("torch") is None:
    raise unittest.SkipTest("install the pytorch extra")

import numpy as np
import torch

from inference_engine.logit_sort import stable_descending
from inference_engine.sampling import distribution


def reference(scores):
    return scores.sort(descending=True, stable=True)


class LogitSortTests(unittest.TestCase):
    def check_order(self, scores):
        original = scores.clone()
        values, ids = stable_descending(scores)
        expected, indices = reference(scores)
        self.assertEqual(ids.dtype, torch.int64)
        self.assertTrue(torch.equal(ids, indices))
        # Compare bytes too, including the sign of zero and NaN payloads.
        self.assertTrue(torch.equal(values.view(torch.int32), expected.view(torch.int32)))
        self.assertTrue(torch.equal(scores.view(torch.int32), original.view(torch.int32)))

    def test_all_non_nan_half_encodings(self):
        encodings = np.arange(65536, dtype=np.uint16).view(np.float16)
        values = encodings[~np.isnan(encodings)].astype(np.float32)
        np.random.default_rng(42).shuffle(values)
        # Ensure the fast path was actually used.
        with patch("inference_engine.logit_sort.np.where", wraps=np.where) as build_keys:
            self.check_order(torch.from_numpy(values))
            build_keys.assert_called_once()

    def test_noncontiguous_ties_and_signed_zero(self):
        scores = torch.tensor([0., -0., 2., -2., 0., 2., -0., -2.]).repeat(1024)
        self.check_order(scores)
        self.check_order(scores[::2])

    def test_lossy_rows_fall_back_even_with_zero_low_mantissa_bits(self):
        for value in (1.0000001192092896, 65536., 2**-25, 2**-130, float("nan")):
            with self.subTest(value=value), patch("inference_engine.logit_sort.np.where") as build_keys:
                scores = torch.zeros(8192)
                scores[-1] = value
                self.check_order(scores)
                build_keys.assert_not_called()

    def test_small_or_differentiable_rows_stay_in_torch(self):
        self.check_order(torch.arange(32, dtype=torch.float32))
        scores = torch.zeros(8192, requires_grad=True)
        values, _ = stable_descending(scores)
        values.sum().backward()
        self.assertTrue(torch.equal(scores.grad, torch.ones_like(scores)))

    def test_exact_weights_and_ids_after_filtering(self):
        generator = torch.Generator().manual_seed(42)
        for scores in (torch.randn(49152, generator=generator).half().float(), torch.zeros(8192)):
            for k, p in ((0, .9), (0, .0001), (0, .99999), (50, .8), (50, 1)):
                with self.subTest(k=k, p=p):
                    with patch("inference_engine.sampling.stable_descending", reference):
                        expected, indices = distribution(scores, .8, k, p)
                    actual, ids = distribution(scores, .8, k, p)
                    self.assertTrue(torch.equal(actual, expected))
                    self.assertTrue(torch.equal(ids, indices))
