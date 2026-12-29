"""Scheduling invariants without a model or accelerator."""

import unittest
from collections import deque
from dataclasses import dataclass
from types import SimpleNamespace

from inference_engine.prefix_cache import PrefixCache
from inference_engine.providers.prefix_policy import LOOKAHEAD, MAX_BYPASSES, prioritize


@dataclass(eq=False)
class Job:
    row: SimpleNamespace
    bypasses: int = 0


def job(*ids, pages=2):
    return Job(SimpleNamespace(ids=list(ids), pages=pages))


class PolicyTests(unittest.TestCase):
    def setUp(self):
        self.cache = PrefixCache(2)
        self.cache.publish([1, 2, 3, 4], [0, 1], 0, [])
        self.cache.release([0, 1], [])
        self.cold = job(9, 9, 9)
        self.warm = job(1, 2, 9)
        self.hot = job(1, 2, 3, 4, 5)

    def plan(self, pending, slots=1, available=8):
        return prioritize(pending, slots, available, lambda row: row.pages, self.cache)

    def test_host_only_hit_survives_empty_device_index(self):
        secondary = self.cache
        self.cache = PrefixCache(2, secondary)
        queue = deque([self.cold, self.hot])
        self.assertEqual(self.plan(queue), 1)
        self.assertEqual(queue[0], self.hot)
        self.assertEqual(secondary.requests, 0)
        self.assertEqual(list(secondary.idle), [1, 0])

    def test_probe_is_read_only_and_leaves_final_token(self):
        for _ in range(3):
            self.assertEqual(self.cache.match_tokens([1, 2, 3, 4]), 2)
            self.assertEqual(self.cache.match_tokens([1, 2, 3, 4, 5]), 4)
            self.assertEqual(self.cache.match_tokens([1, 9, 3]), 0)
        self.assertEqual(list(self.cache.idle), [1, 0])
        self.assertEqual(self.cache.refs, {0: 0, 1: 0})
        self.assertEqual((self.cache.requests, self.cache.hits, self.cache.reused_tokens), (0, 0, 0))

    def test_longest_first_stable_ties_and_remaining_queue(self):
        tie = job(1, 2, 3, 4, 9)
        queue = deque([self.cold, self.warm, self.hot, tie])
        self.assertEqual(self.plan(queue, slots=2), 2)
        self.assertEqual(list(queue), [self.hot, tie, self.cold, self.warm])
        self.assertEqual(self.cold.bypasses, 2)

    def test_no_reorder_if_all_fit_or_promotion_costs_more(self):
        queue = deque([self.cold, self.hot])
        self.assertEqual(self.plan(queue, slots=2), 0)
        self.hot.row.pages = 3
        self.assertEqual(self.plan(queue), 0)
        self.assertEqual(queue[0], self.cold)

    def test_fit_under_live_decode_reservations(self):
        queue = deque([self.cold, self.warm])
        self.assertEqual(self.plan(queue, available=1), 0)
        self.warm.row.pages = 1
        self.assertEqual(self.plan(queue, available=1), 1)
        self.assertEqual(queue[0], self.warm)

    def test_new_hits_cannot_starve_a_miss(self):
        queue = deque([self.cold])
        for _ in range(MAX_BYPASSES):
            queue.append(job(1, 2, 9))
            self.assertEqual(self.plan(queue), 1)
            self.assertIsNot(queue.popleft(), self.cold)
        queue.append(self.hot)
        self.assertEqual(self.plan(queue), 0)
        self.assertIs(queue[0], self.cold)

    def test_bounded_lookahead(self):
        queue = deque(job(9, 9, 9) for _ in range(LOOKAHEAD))
        queue.append(self.hot)
        self.assertEqual(self.plan(queue), 0)
        self.assertIs(queue[-1], self.hot)
