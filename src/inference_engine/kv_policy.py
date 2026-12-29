"""Bounded reuse estimates guide admission, never KV identity or correctness."""

from collections import OrderedDict

from inference_engine.kv_feedback import KVFeedback


class OffloadPolicy:
    def __init__(self, mode, pages, page_size, min_tokens):
        if mode not in ("always", "reuse", "adaptive"):
            raise ValueError("unknown KV offload policy")
        if type(min_tokens) is not int or min_tokens < 0:
            raise ValueError("expected a nonnegative KV offload threshold")
        self.feedback = KVFeedback(page_size) if mode == "adaptive" else None
        self.mode = mode
        self.size = page_size
        self.minimum = min_tokens
        self.limit = 4 * pages
        self.recent = OrderedDict()
        self.skipped_pages = self.skipped_snapshots = 0

    def admit(self, ids, adapter, count, *, device_hit=0, free=None, busy=False):
        if self.mode == "always":
            return count
        # Hashes are hints only. Exact token tuples and adapter generations
        # are still checked in both tries. Only admit contiguous leading pages.
        key = hash(adapter)
        eligible = 0
        for i in range(count):
            key = hash((key, tuple(ids[i * self.size:(i + 1) * self.size])))
            if self.recent.pop(key, None) and i == eligible:
                eligible += 1
            self.recent[key] = True
            if len(self.recent) > self.limit:
                self.recent.popitem(last=False)
        if self.feedback:
            eligible = self.feedback.admit(count, eligible, device_hit,
                                           count if free is None else free, busy)
        self.skipped_pages += count - eligible
        return eligible

    def snapshot(self, tokens, *, pages=None, free=None, busy=False):
        if pages is None:
            pages = (tokens + self.size - 1) // self.size
        if tokens < self.minimum or (self.feedback and not self.feedback.snapshot(
                tokens, pages, pages if free is None else free, busy)):
            self.skipped_snapshots += 1
            return False
        return True
