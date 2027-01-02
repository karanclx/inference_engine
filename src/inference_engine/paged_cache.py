"""Fixed physical KV pool with movable per-request page tables."""

from collections.abc import Callable
from dataclasses import dataclass

import torch

from inference_engine.host_kv import HostKV
from inference_engine.kv_quantization import cache_dtype, dequantize_kv, quantize_kv
from inference_engine.paged_attention import read_tiles
from inference_engine.prefix_cache import PrefixCache


class PagePool:
    """One worker owns this pool. Each page ID names the same slots in every layer."""

    def __init__(self, model, capacity, page_size, *, prefix_cache=False, attention="torch",
                 kv_cache_dtype="auto", cpu_kv_tokens=0, async_kv=False,
                 offload_policy="always", min_spill_tokens=0, disk_kv_tokens=0, disk_kv_dir=None,
                 async_disk=False, kv_prefetch=False, persist_kv=False, cuda_graphs=(),
                 triton_tuning=None):
        if (type(page_size) is not int or page_size < 1 or type(capacity) is not int
                or capacity < page_size or capacity % page_size):
            raise ValueError("KV budget must be a positive multiple of a positive page size")
        if attention not in ("torch", "sdpa", "triton", "metal", "metal-decode"):
            raise ValueError("unknown paged attention backend")
        self.attention = attention
        self.triton_tuning = dict(triton_tuning or {})
        if self.triton_tuning:
            from inference_engine.triton_attention import Launch, candidates

            for (batch, bucket), launch in self.triton_tuning.items():
                if (attention != "triton" or type(batch) is not int or batch < 1
                        or type(bucket) is not int or bucket not in (1, 2, 4, 8)
                        or not isinstance(launch, Launch) or any(type(x) is not int for x in launch)
                        or launch not in candidates(bucket, model.config.head_dim)):
                    raise ValueError("invalid Triton tuning table")
        weight = model.embed_tokens.weight
        self.activation_dtype = weight.dtype
        self.kv_cache_dtype = kv_cache_dtype
        dtype = cache_dtype(kv_cache_dtype, weight.dtype)
        if attention == "triton":
            from inference_engine.triton_attention import check_backend

            check_backend(weight, model.config.head_dim)
        if attention.startswith("metal"):
            from inference_engine.metal_attention import shaders

            if (weight.device.type != "mps" or weight.dtype not in (torch.float16, torch.float32)
                    or model.config.head_dim not in (64, 128)):
                raise ValueError("Metal attention requires MPS, FP16 or FP32 and head_dim of 64 or 128")
            shaders(weight.dtype, model.config.head_dim, dtype == torch.int8)
        if type(cpu_kv_tokens) is not int or cpu_kv_tokens < 0 or cpu_kv_tokens % page_size:
            raise ValueError("CPU KV tokens require a nonnegative page-aligned budget")
        if (type(disk_kv_tokens) is not int or disk_kv_tokens < 0 or disk_kv_tokens % page_size
                or (disk_kv_tokens and not cpu_kv_tokens) or (disk_kv_dir is not None and not disk_kv_tokens)):
            raise ValueError("disk KV requires CPU capacity and a page-aligned disk budget")
        if (type(async_disk) is not bool or type(kv_prefetch) is not bool
                or (async_disk and not disk_kv_tokens) or (kv_prefetch and not (async_disk and prefix_cache))):
            raise ValueError("async disk requires disk capacity and prefetch requires async disk and prefixes")
        if (type(persist_kv) is not bool or (persist_kv and not (
                disk_kv_tokens and disk_kv_dir and prefix_cache))):
            raise ValueError("persistent KV requires disk capacity, an explicit directory and prefix caching")
        self.kv_prefetch = kv_prefetch
        if type(async_kv) is not bool or (not cpu_kv_tokens and
                (async_kv or offload_policy != "always" or min_spill_tokens)):
            raise ValueError("KV transfer options require CPU KV capacity")
        self.model = model
        self.size = page_size
        self.count = capacity // page_size
        self.free = list(reversed(range(self.count)))
        self.peak_pages = 0
        cfg = model.config
        self.windows = tuple(layer.self_attn.window for layer in model.layers)
        self.config = cfg
        # Physical page IDs are shared by all layers. Only overwrite private
        # slots if no global layer or prefix reader can still depend on them.
        self.ring = self.windows[0] if not prefix_cache and len(set(self.windows)) == 1 else None
        shape = (self.count, self.size, 2, cfg.num_key_value_heads, cfg.head_dim)
        self.layers = [weight.new_empty(shape, dtype=dtype) for _ in model.layers]
        self.scales = [weight.new_empty((*shape[:-1], 1), dtype=torch.float32)
                       if dtype == torch.int8 else None for _ in model.layers]
        self.reserved_bytes = (sum(x.nbytes for x in self.layers)
                               + sum(x.nbytes for x in self.scales if x is not None))

        self.graphs = None
        if cuda_graphs:
            from inference_engine.cuda_graphs import DecodeGraphs

            self.graphs = DecodeGraphs(self, cuda_graphs)

        namespace = None
        if persist_kv:
            from inference_engine.persistent_kv import cache_identity

            namespace = cache_identity(self, disk_kv_tokens)
        self.host = HostKV(self, cpu_kv_tokens, async_kv=async_kv, policy=offload_policy,
                           min_tokens=min_spill_tokens, disk_tokens=disk_kv_tokens,
                           disk_dir=disk_kv_dir, async_disk=async_disk, namespace=namespace) if cpu_kv_tokens else None
        feedback = self.host.feedback if self.host else None
        self.prefix = PrefixCache(
            page_size, self.host.prefix if self.host else None,
            allow_secondary=feedback.prefer_read if feedback else None,
        ) if prefix_cache else None

    def prefetch(self, ids, adapter=None):
        """Schedule the next known prompt without promoting it to the device."""
        if not self.kv_prefetch:
            return False
        host = self.host
        if host.feedback and not host.feedback.prefer_read():
            return False
        hit = sum(self.size for _ in self.prefix._matches(ids, adapter))
        return host.disk.prefetch(ids, adapter, host, hit)

    @property
    def available(self):
        """Immediately writable pages plus unpinned, evictable prefix pages."""
        return len(self.free) + (len(self.prefix.idle) if self.prefix else 0)

    def pages(self, length):
        if self.ring:
            length = min(length, self.ring)
        return (length + self.size - 1) // self.size

    def grow(self, tables, ends):
        needs = [self.pages(n) - len(t) for t, n in zip(tables, ends, strict=True)]
        required = sum(needs)
        if required > self.available:
            raise ValueError("KV page pool exhausted")
        for _ in range(required - len(self.free)):
            self.free.append(self.prefix.evict())
        if required and self.host and self.host.transfers:
            # Recycling a page must never race an outstanding device-to-host read.
            self.host.transfers.poll(self.free[-required:])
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
    ring_prefill: bool = False
    use_sdpa: bool = False
    triton: Callable | None = None

    def append_window(self, key, value):
        # Preserve earlier context before writing a chunk that can wrap
        # multiple times. Only the final W real tokens enter persistent KV.
        previous = self.context() if self.context_slots is not None else None
        self.write(key, value)
        if self.scales is not None:
            key, value = (dequantize_kv(*quantize_kv(t)) for t in (key, value))
        if previous is not None:
            key = torch.cat((previous[0], key), dim=2)
            value = torch.cat((previous[1], value), dim=2)
        return key, value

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

    def __init__(self, pool, prompts, *, chunked=False, adapters=None):
        if not prompts or any(type(n) is not int or n < 1 for n in prompts):
            raise ValueError("expected positive prompt lengths")
        if chunked and len(prompts) != 1:
            raise ValueError("incremental prefill requires one prompt")
        self.chunked = chunked
        self.pool = pool
        self.prompts = list(prompts)
        self.adapters = tuple(adapters) if adapters is not None else (None,) * len(prompts)
        if len(self.adapters) != len(prompts) or any(
                a is not None and not isinstance(a, str) for a in self.adapters):
            raise ValueError("expected one adapter name or None per prompt")
        self.tables = [[] for _ in prompts]
        self.lengths = [0] * len(prompts)
        self._pending = None
        self._ids = None
        self.starts = [0] * len(prompts)
        self._indexed = [0] * len(prompts)
        self._device_hits = [0] * len(prompts)
        self._timing = None
        self.loads = []
        self.transfer = None

    def match(self, rows):
        if (self.pool.prefix is None or self._ids is not None or self.length
                or any(t != [] for t in self.tables) or list(map(len, rows)) != self.prompts):
            raise ValueError("expected a fresh prefix-enabled prompt batch")
        self._ids = rows
        for i, ids in enumerate(rows):
            self.tables[i] = self.pool.prefix.acquire(ids, self.adapters[i])
            if self.pool.host is not None:
                self._device_hits[i] = self._indexed[i] = len(self.tables[i])
                self.pool.host.promote(self.pool, ids, self.adapters[i], self.tables[i], self.loads)
            if not self.pool.host or not self.pool.host.transfers:
                self._indexed[i] = len(self.tables[i])
            self.starts[i] = len(self.tables[i]) * self.pool.size
        return [ids[start:] for ids, start in zip(rows, self.starts, strict=True)]

    @property
    def length(self):
        return max(self.lengths)

    def _finish_loads(self, *, abort=False):
        # Only successfully restored paths may enter the shared device trie.
        try:
            if self.transfer:
                if abort:
                    self.transfer.future.exception()  # Join without masking the forward failure.
                else:
                    self.transfer.future.result()
                    for pages, _, held in self.loads:
                        self.pool.host.restored += len(pages)
                        self.pool.host.resumes += int(held is None)
        finally:
            for _, _, held in self.loads:
                if held is not None:
                    self.pool.host.prefix.release(held, self.pool.host.free)
            self.loads.clear()
            self.transfer = None

    def prepare(self, model, batch, width):
        if (model is not self.pool.model or batch != len(self.tables)
                or any(t is None for t in self.tables)):
            raise ValueError("wrong model, batch or retired paged cache")
        if self.pool.config is not model.config:
            raise ValueError("create a new page pool after changing the attention window")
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
        host = self.pool.host
        if host and host.feedback and not decode and not any(starts) and not self.loads:
            self._timing = host.feedback.begin(weight.device, sum(sizes))
        if self.loads:
            if self.transfer is not None:
                raise ValueError("previous KV restoration still active")
            self.transfer = self.pool.host.restore_layers(self.loads)
        device = self.pool.layers[0].device
        size = self.pool.size
        slots = []
        gather = None
        ring = self.pool.ring
        stored = [min(n, ring) for n in sizes] if ring else sizes
        for table, count, end in zip(self.tables, stored, ends, strict=True):
            for i in range(end - count, end):
                slot = i % ring if ring else i
                slots.append(table[slot // size] * size + slot % size)
        if len(slots) != batch * width:
            gather = torch.tensor([i * width + j for i, n in enumerate(stored)
                                   for j in range(width - n, width)], device=device)
        slots = torch.tensor(slots, device=device)
        if ring and not decode:
            # Only single-row chunked prefill has a previous private prefix.
            previous = None
            if starts[0] and ring > 1:
                table = self.tables[0]
                indices = [table[(i % ring) // size] * size + (i % ring) % size
                           for i in range(max(0, starts[0] - ring + 1), starts[0])]
                previous = torch.tensor([indices], device=device)
            self._pending = ends
            return [PagedLayer(x, slots, gather, (), previous, scales=scale,
                               allow_flash_prefill=self.pool.attention.startswith("metal"),
                               use_sdpa=self.pool.attention in ("sdpa", "triton"), ring_prefill=True)
                    for x, scale in zip(self.pool.layers, self.pool.scales, strict=True)]

        # During one-token decode, paired K/V slots may be read in physical
        # order. RoPE already encodes absolute positions before the write.
        visible = [min(end, ring) for end in ends] if ring else ends
        windows = (None,) * len(self.pool.layers) if ring else self.pool.windows
        if decode and self.pool.attention == "triton":
            from inference_engine.triton_attention import TritonPlan

            plans = {w: TritonPlan(self.tables, visible, size, device, w, tuning=self.pool.triton_tuning)
                     for w in set(windows)}
            self._pending = ends
            return [PagedLayer(x, slots, gather, (), None, scales=scale, triton=plans[w])
                    for x, scale, w in zip(self.pool.layers, self.pool.scales, windows, strict=True)]
        if self.pool.attention == "metal" or (decode and self.pool.attention == "metal-decode"):
            from inference_engine.metal_attention import MetalPlan

            plans = {w: MetalPlan(self.pool, self.tables, visible, sizes, width, decode, w)
                     for w in set(windows)}
            self._pending = ends
            return [PagedLayer(x, slots, gather, (), None, plans[w], scale)
                    for x, scale, w in zip(self.pool.layers, self.pool.scales, windows, strict=True)]

        tiles = {w: tuple(read_tiles(self.tables, visible, size, device, w)) if decode else ()
                 for w in set(windows)}
        context = None
        if not decode and (any(starts) or layer.dtype == torch.int8):
            indices = []
            for table, end in zip(self.tables, ends, strict=True):
                row = [table[i // size] * size + i % size for i in range(end)]
                indices.append([row[0]] * (max(ends) - end) + row)
            context = torch.tensor(indices, device=device)
        self._pending = ends
        return [PagedLayer(x, slots, gather, tiles[w], context, scales=scale,
                           allow_flash_prefill=self.pool.attention == "metal-decode",
                           use_sdpa=self.pool.attention in ("sdpa", "triton"))
                for x, scale, w in zip(self.pool.layers, self.pool.scales, windows, strict=True)]

    def commit(self, end):
        # Publish only after every layer and the output projection succeeded.
        if (self._pending is None or max(self._pending) != end
                or any(t is None for t in self.tables)):
            raise ValueError("invalid paged KV commit")
        if self._timing is not None:
            self.pool.host.feedback.finish(self._timing)
            self._timing = None
        if self.loads:
            self._finish_loads()
        if self._ids is not None and self._pending == self.prompts:
            for ids, table, start, adapter, hit in zip(
                    self._ids, self.tables, self._indexed, self.adapters, self._device_hits, strict=True):
                self.pool.prefix.publish(ids, table, start, self.pool.free, adapter)
                if self.pool.host is not None:
                    self.pool.host.backup(ids, adapter, table, device_hit=hit)
            self._ids = None
        self.lengths = self._pending.copy()
        self._pending = None

    def release_row(self, i):
        if self.loads:
            self._finish_loads(abort=True)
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
        result = cls(pool, [cache.prompts[i] for cache, i in sources],
                     adapters=[cache.adapters[i] for cache, i in sources])
        result.lengths = [cache.lengths[i] for cache, i in sources]
        for j, (cache, i) in enumerate(sources):
            result.tables[j], cache.tables[i] = cache.tables[i], None
        return result
