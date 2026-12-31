"""Page-aligned token trie for one immutable model and one scheduler worker."""

from collections import OrderedDict


class PrefixCache:
    """Edges are keyed by (parent physical page, exact token tuple).

    Pin whole paths root first, release them leaf first. An idle ancestor
    therefore follows all its descendants in the eviction queue. Its physical
    ID cannot be recycled while a child still uses it as a key.
    """

    def __init__(self, page_size, secondary=None, *, allow_secondary=None):
        self.allow_secondary = allow_secondary
        self.secondary = secondary
        self.size = page_size
        self.edges = {}
        self.keys = {}
        self.refs = {}
        self.idle = OrderedDict()
        self.requests = self.hits = self.reused_tokens = self.evictions = 0

    def _pin(self, page):
        self.idle.pop(page, None)
        self.refs[page] += 1

    def _matches(self, ids, adapter=None, complete=False):
        """Only backup lookups can include the final prompt token."""
        parent = adapter  # String roots never collide with integer page IDs.
        for end in range(self.size, len(ids) + int(complete), self.size):
            page = self.edges.get((parent, tuple(ids[end - self.size:end])))
            if page is None:
                break
            yield page
            parent = page

    def local_tokens(self, ids, adapter=None):
        """Read only this tier, without acquiring pages or changing LRU order."""
        return sum(self.size for _ in self._matches(ids, adapter))

    def match_tokens(self, ids, adapter=None):
        """Probe without pinning, touching eviction order or counting a lookup."""
        local = self.local_tokens(ids, adapter)
        if self.secondary is None or (self.allow_secondary and not self.allow_secondary()):
            return local
        return max(local, self.secondary.match_tokens(ids, adapter))

    def acquire(self, ids, adapter=None, *, complete=False):
        pages = list(self._matches(ids, adapter, complete))
        for page in pages:
            self._pin(page)
        self.requests += 1
        self.hits += bool(pages)
        self.reused_tokens += len(pages) * self.size
        return pages

    def publish(self, ids, table, reused, free, adapter=None):
        """Index complete prompt pages only after a successful forward."""
        parent = table[reused - 1] if reused else adapter
        for i in range(reused, len(ids) // self.size):
            key = (parent, tuple(ids[i * self.size:(i + 1) * self.size]))
            page = table[i]
            if key in self.edges:
                # Two rows can independently compute the same cold prefix.
                free.append(page)
                page = table[i] = self.edges[key]
                self._pin(page)
            else:
                self.edges[key] = page
                self.keys[page] = key
                self.refs[page] = 1
            parent = page

    def release(self, table, free):
        for page in reversed(table):
            if page not in self.refs:
                free.append(page)
                continue
            self.refs[page] -= 1
            if not self.refs[page]:
                self.idle[page] = None

    def evict(self):
        page, _ = self.idle.popitem(last=False)
        del self.edges[self.keys.pop(page)]
        del self.refs[page]
        self.evictions += 1
        return page
