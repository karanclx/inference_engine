"""Fixed physical KV pool with movable per-request page tables."""

from collections.abc import Callable
from dataclasses import dataclass

import torch

from inference_engine.kv_quantization import cache_dtype, dequantize_kv, quantize_kv
from inference_engine.paged_attention import read_tiles
from inference_engine.prefix_cache import PrefixCache


class PagePool:
    """One worker owns this pool. Each page ID names the same slots in every layer."""

    def __init__(self, model, capacity, page_size, *, prefix_cache=False, attention="torch",
                 kv_cache_dtype="auto"):
        if (type(page_size) is not int or page_size < 1 or type(capacity) is not int
                or capacity < page_size or capacity % page_size):
            raise ValueError("KV budget must be a positive multiple of a positive page size")
        if attention not in ("torch", "metal", "metal-decode"):
            raise ValueError("unknown paged attention backend")
        self.attention = attention
        weight = model.embed_tokens.weight
        self.activation_dtype = weight.dtype
        self.kv_cache_dtype = kv_cache_dtype
        dtype = cache_dtype(kv_cache_dtype, weight.dtype)
        if attention != "torch":
            from inference_engine.metal_attention import shaders

            if (weight.device.type != "mps" or weight.dtype not in (torch.float16, torch.float32)
                    or model.config.head_dim not in (64, 128)):
                raise ValueError("Metal attention requires MPS, FP16 or FP32 and head_dim of 64 or 128")
            shaders(weight.dtype, model.config.head_dim, dtype == torch.int8)
        self.prefix = PrefixCache(page_size) if prefix_cache else None
        self.model = model
        self.size = page_size
        self.count = capacity // page_size
        self.free = list(reversed(range(self.count)))
        self.peak_pages = 0
        cfg = model.config
        shape = (self.count, self.size, 2, cfg.num_key_value_heads, cfg.head_dim)
        self.layers = [weight.new_empty(shape, dtype=dtype) for _ in model.layers]
        self.scales = [weight.new_empty((*shape[:-1], 1), dtype=torch.float32)
                       if dtype == torch.int8 else None for _ in model.layers]
        self.reserved_bytes = (sum(x.nbytes for x in self.layers)
                               + sum(x.nbytes for x in self.scales if x is not None))

    @property
    def available(self):
        """Immediately writable pages plus unpinned, evictable prefix pages."""
        return len(self.free) + (len(self.prefix.idle) if self.prefix else 0)

    def pages(self, length):
        return (length + self.size - 1) // self.size

    def grow(self, tables, ends):
        needs = [self.pages(n) - len(t) for t, n in zip(tables, ends, strict=True)]
        required = sum(needs)
        if required > self.available:
            raise ValueError("KV page pool exhausted")
        for _ in range(required - len(self.free)):
            self.free.append(self.prefix.evict())
        for table, need in zip(tables, needs, strict=True):
            table.extend(self.free.pop() for _ in range(need))
        self.peak_pages = max(self.peak_pages, self.count - len(self.free))


@dataclass
class PagedLayer:
    storage: torch.Tensor
    slots: torch.Tensor
    gather: torch.Tensor | None
    tiles: tuple
    context_slots: torch.Tensor | None
    metal: Callable | None = None
    scales: torch.Tensor | None = None
    allow_flash_prefill: bool = False

    def context(self):
        # Right-align real KV histories. Masked placeholders repeat a valid
        # slot from the same row, never an uninitialized or unrelated page.
        batch, width = self.context_slots.shape
        pairs = self.storage.flatten(0, 1).index_select(0, self.context_slots.flatten())
        if self.scales is not None:
            scales = self.scales.flatten(0, 1).index_select(0, self.context_slots.flatten())
            pairs = dequantize_kv(pairs, scales)
        return pairs.view(batch, width, *pairs.shape[1:]).transpose(1, 3).unbind(2)

    def write(self, key, value):
        pairs = torch.stack((key.transpose(1, 2), value.transpose(1, 2)), dim=2).flatten(0, 1)
        if self.gather is not None:
            pairs = pairs.index_select(0, self.gather)
        if self.scales is not None:
            if self.metal is not None:
                self.metal.write(pairs.contiguous(), self.slots, self.storage, self.scales)
                return
            pairs, scales = quantize_kv(pairs)
            self.scales.flatten(0, 1).index_copy_(0, self.slots, scales)
        self.storage.flatten(0, 1).index_copy_(0, self.slots, pairs)


class PagedKVCache:
    """Padded or incremental prompt prefill followed by single-token decode steps."""

    def __init__(self, pool, prompts, *, chunked=False):
        if not prompts or any(type(n) is not int or n < 1 for n in prompts):
            raise ValueError("expected positive prompt lengths")
        if chunked and len(prompts) != 1:
            raise ValueError("incremental prefill requires one prompt")
        self.chunked = chunked
        self.pool = pool
        self.prompts = list(prompts)
        self.tables = [[] for _ in prompts]
        self.lengths = [0] * len(prompts)
        self._pending = None
        self._ids = None
        self.starts = [0] * len(prompts)

    def match(self, rows):
        if (self.pool.prefix is None or self._ids is not None or self.length
                or any(t != [] for t in self.tables) or list(map(len, rows)) != self.prompts):
            raise ValueError("expected a fresh prefix-enabled prompt batch")
        self._ids = rows
        for i, ids in enumerate(rows):
            self.tables[i] = self.pool.prefix.acquire(ids)
            self.starts[i] = len(self.tables[i]) * self.pool.size
        return [ids[start:] for ids, start in zip(rows, self.starts, strict=True)]

    @property
    def length(self):
        return max(self.lengths)

    def prepare(self, model, batch, width):
        if (model is not self.pool.model or batch != len(self.tables)
                or any(t is None for t in self.tables)):
            raise ValueError("wrong model, batch or retired paged cache")
        weight = model.embed_tokens.weight
        layer = self.pool.layers[0]
        if weight.device != layer.device or weight.dtype != self.pool.activation_dtype:
            raise ValueError("KV pool device or dtype changed")
        decode = self.length > 0 and (not self.chunked or self.length >= self.prompts[0])
        starts = self.lengths if self.length else self.starts
        ends = [n + 1 for n in self.lengths] if decode else self.prompts
        if self.chunked and not decode:
            if width < 1 or starts[0] + width > self.prompts[0]:
                raise ValueError("invalid prompt chunk length")
            ends = [starts[0] + width]
        sizes = [end - start for end, start in zip(ends, starts, strict=True)]
        if width != max(sizes):
            raise ValueError("expected full prefill or one decode token per row")
        if max(ends) > model.config.max_position_embeddings:
            raise ValueError("context window exceeded")
        self.pool.grow(self.tables, ends)
        device = self.pool.layers[0].device
        size = self.pool.size
        slots = []
        gather = None
        for table, start, end in zip(self.tables, starts, ends, strict=True):
            slots.extend(table[i // size] * size + i % size for i in range(start, end))
        if len(slots) != batch * width:
            gather = torch.tensor([i * width + j for i, n in enumerate(sizes)
                                   for j in range(width - n, width)], device=device)
        slots = torch.tensor(slots, device=device)
        if self.pool.attention == "metal" or (decode and self.pool.attention == "metal-decode"):
            from inference_engine.metal_attention import MetalPlan

            plan = MetalPlan(self.pool, self.tables, ends, sizes, width, decode)
            self._pending = ends
            return [PagedLayer(x, slots, gather, (), None, plan, scale)
                    for x, scale in zip(self.pool.layers, self.pool.scales, strict=True)]

        tiles = tuple(read_tiles(self.tables, ends, size, device)) if decode else ()
        context = None
        if not decode and (any(starts) or layer.dtype == torch.int8):
            indices = []
            for table, end in zip(self.tables, ends, strict=True):
                row = [table[i // size] * size + i % size for i in range(end)]
                indices.append([row[0]] * (max(ends) - end) + row)
            context = torch.tensor(indices, device=device)
        self._pending = ends
        return [PagedLayer(x, slots, gather, tiles, context, scales=scale,
                           allow_flash_prefill=self.pool.attention == "metal-decode")
                for x, scale in zip(self.pool.layers, self.pool.scales, strict=True)]

    def commit(self, end):
        # Publish only after every layer and the output projection succeeded.
        if (self._pending is None or max(self._pending) != end
                or any(t is None for t in self.tables)):
            raise ValueError("invalid paged KV commit")
        if self._ids is not None and self._pending == self.prompts:
            for ids, table, start in zip(self._ids, self.tables, self.starts, strict=True):
                self.pool.prefix.publish(ids, table, start // self.pool.size, self.pool.free)
            self._ids = None
        self.lengths = self._pending.copy()
        self._pending = None

    def release_row(self, i):
        table = self.tables[i]
        if table is not None:
            if self.pool.prefix is None:
                self.pool.free.extend(table)
            else:
                self.pool.prefix.release(table, self.pool.free)
            self.tables[i] = None

    def retire(self, keep):
        keep = set(keep)
        for i in range(len(self.tables)):
            if i not in keep:
                self.release_row(i)

    def close(self):
        self.retire(())

    @classmethod
    def move(cls, sources):
        pool = sources[0][0].pool
        if len(set(sources)) != len(sources) or any(
            cache.pool is not pool or i < 0 or cache.tables[i] is None
            or cache.lengths[i] < cache.prompts[i]
            for cache, i in sources
        ):
            raise ValueError("expected distinct live rows from a shared pool")
        result = cls(pool, [cache.prompts[i] for cache, i in sources])
        result.lengths = [cache.lengths[i] for cache, i in sources]
        for j, (cache, i) in enumerate(sources):
            result.tables[j], cache.tables[i] = cache.tables[i], None
        return result
