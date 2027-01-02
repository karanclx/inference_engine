"""Pool-local, exact-batch CUDA graphs for single-token paged decoding."""

import torch

from inference_engine.paged_cache import PagedLayer
from inference_engine.triton_attention import TritonPlan, split_count


class DecodeShape:
    """Keep all addresses referenced by one recording alive for its lifetime."""

    def __init__(self, pool, batch, splits):
        self.model = pool.model
        device = pool.layers[0].device
        self.ids = torch.zeros((batch, 1), dtype=torch.long, device=device)
        self.positions = torch.zeros((batch, 1, 1), dtype=torch.long, device=device)
        # Warmup writes only the first slot of each unused dummy page.
        self.slots = torch.arange(batch, device=device) * pool.size
        self.layers = []
        self.unique = {}
        windows = (None,) * len(pool.layers) if pool.ring else pool.windows
        for i, (window, kv, scale) in enumerate(zip(windows, pool.layers, pool.scales, strict=True)):
            if window not in self.unique:
                self.unique[window] = i
                if pool.attention == "triton":
                    plan = TritonPlan([[j] for j in range(batch)], [1] * batch, pool.size, device)
                    # A window can start part way through its first page.
                    width = min(pool.count, (pool.config.max_position_embeddings + pool.size - 1) // pool.size)
                    rows = plan.rows.new_zeros((batch, width + 2))
                    rows[:, :3].copy_(plan.rows)
                    plan.rows = rows
                    bucket = min(splits, split_count(window)) if window else splits
                    plan.configure(bucket, pool.triton_tuning)
                    tiles = ()
                else:
                    plan = None
                    pages = min(pool.count, max(1, 128 // pool.size))
                    tiles = []
                    for tile in range(splits):
                        ids = torch.arange(batch, device=device)[:, None].repeat(1, pages)
                        invalid = torch.ones(batch, pages * pool.size, device=device, dtype=torch.bool)
                        if tile == 0:
                            invalid[:, 0] = False
                        tiles.append((ids.flatten(), invalid))
            else:
                previous = self.layers[self.unique[window]]
                plan, tiles = previous.triton, previous.tiles
            self.layers.append(PagedLayer(kv, self.slots, None, tiles, None, scales=scale,
                                          triton=plan, use_sdpa=True))
        self.graph = None

    def forward(self):
        return self.model._run_layers(self.ids, self.positions, self.layers)[0]

    def capture(self, stream):
        # All JIT compilation and library initialization must finish before capture.
        stream.wait_stream(torch.cuda.current_stream(self.ids.device))
        with torch.cuda.stream(stream):
            for _ in range(3):
                self.forward()
        stream.synchronize()
        self.graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(self.graph, stream=stream):
            self.output = self.forward()

    def run(self, ids, positions, layers):
        self.ids.copy_(ids)
        self.positions.copy_(positions.reshape_as(self.positions))
        self.slots.copy_(layers[0].slots)
        for i in self.unique.values():
            src, dst = layers[i], self.layers[i]
            if dst.triton is not None:
                if src.triton.last_page >= dst.storage.size(0):
                    raise ValueError("invalid physical page for CUDA graph")
                rows = src.triton.rows
                # The kernel masks loads by the new length, ignoring old columns.
                dst.triton.rows[:, :rows.size(1)].copy_(rows)
            else:
                batch = ids.size(0)
                for tile, (target, invalid) in enumerate(dst.tiles):
                    output = target.view(batch, -1)
                    if tile >= len(src.tiles):
                        output.copy_(src.tiles[0][0].view(batch, -1)[:, :1])
                        invalid.fill_(True)
                        continue
                    pages, mask = src.tiles[tile]
                    source = pages.view(batch, -1)
                    output[:, :source.size(1)].copy_(source)
                    invalid[:, :mask.size(1)].copy_(mask)
                    if mask.size(1) < invalid.size(1):
                        output[:, source.size(1):].copy_(source[:, :1])
                        invalid[:, mask.size(1):].fill_(True)
        if self.graph is None:
            return self.forward()  # Explicit staging diagnostic on non-CUDA hosts.
        self.graph.replay()
        # A returned result may outlive the next replay, e.g. in a sampler.
        return self.output.clone()


class DecodeGraphs:
    """Construct once before the first allocation. One worker owns all replays."""

    @torch.inference_mode()
    def __init__(self, pool, batches, *, capture=True):
        device = pool.layers[0].device
        if capture and (device.type != "cuda" or torch.version.cuda is None):
            raise ValueError("CUDA graphs require NVIDIA CUDA")
        if pool.attention not in ("sdpa", "triton") or pool.peak_pages:
            raise ValueError("graph setup requires a fresh SDPA or Triton pool")
        if any(pool.config.uses_experts(i) for i in range(len(pool.layers))):
            raise ValueError("CUDA graphs require a dense decoder")
        if (not batches or any(type(n) is not int or not 1 <= n <= pool.count for n in batches)
                or len(batches) != len(set(batches))):
            raise ValueError("graph batches must be distinct positive sizes within the page budget")
        self.shapes = {}
        self.replays = self.fallbacks = self.staged = 0
        self.stream = None
        limit = min(pool.count * pool.size, pool.config.max_position_embeddings)
        if all(pool.windows):
            limit = min(limit, max(pool.windows))
        if pool.attention == "triton":
            widths = (1, 2, 4, 8)
            maximum = split_count(limit)
        else:
            # SDPA unrolls each tile in the recording. Bound graph memory.
            widths = (1, 2, 3, 4)
            stride = max(1, 128 // pool.size)
            maximum = min(4, (pool.count + stride - 1) // stride)
        if capture:
            self.stream = torch.cuda.current_stream(device)
            side = torch.cuda.Stream(device=device)
        for batch in batches:
            for splits in widths:
                if splits > maximum:
                    break
                shape = DecodeShape(pool, batch, splits)
                if capture:
                    with torch.cuda.device(device):
                        shape.capture(side)
                self.shapes[batch, splits] = shape

    def run(self, ids, positions, layers, *, eligible):
        # Prefill (including a last chunk of width one) has no decode plan.
        if not layers[0].tiles and layers[0].triton is None:
            return None
        splits = max(layer.triton.bucket if layer.triton else len(layer.tiles) for layer in layers)
        shape = self.shapes.get((ids.size(0), splits))
        if (not eligible or shape is None or ids.dtype not in (torch.int32, torch.int64)
                or ids.device != shape.ids.device
                or (self.stream is not None and torch.cuda.current_stream(ids.device) != self.stream)):
            self.fallbacks += 1
            return None
        output = shape.run(ids, positions, layers)
        if self.stream is None:
            self.staged += 1
        else:
            self.replays += 1
        return output
