"""Bounded per-model capture for the native decoder. No inputs or activations retained."""

from collections import Counter
from math import isfinite
from threading import Lock
from time import perf_counter_ns

import torch

from inference_engine.kv_cache import StaticKVCache
from inference_engine.paged_cache import PagedKVCache


def _event(device):
    if device.type == "cuda":
        event = torch.cuda.Event(enable_timing=True)
        event.record(torch.cuda.current_stream(device))
    elif device.type == "mps":
        event = torch.mps.Event(enable_timing=True)
        event.record()
    else:
        return None
    return event


def _shape(past, batch, width):
    if isinstance(past, PagedKVCache):
        decode = bool(past.length) and (not past.chunked or past.length >= past.prompts[0])
        starts = past.lengths if past.length else past.starts
        tokens = batch * width if decode or past.chunked else sum(past.prompts) - sum(starts)
        return ("decode" if decode else "prefill", "paged", max(starts), tokens,
                past.pool.reserved_bytes)
    if isinstance(past, StaticKVCache):
        length, kind, reserved = past.length, "static", past.reserved_bytes
    elif past:
        length, kind, reserved = past[0][0].size(2), "tuple", None
    else:
        length, kind, reserved = 0, "none", None
    return ("decode" if length and width == 1 else "prefill", kind, length, batch * width, reserved)


class _Step:
    def __init__(self, owner, info):
        self.owner = owner
        self.info = info
        self.layer = None
        self.points = []
        self.mark("setup")

    def mark(self, name):
        # One boundary ends the previous span and starts the next one.
        self.points.append((self.layer, name, perf_counter_ns(), _event(self.owner.device)))

    def finish(self):
        self.mark(None)
        device = self.owner.device
        if device.type == "cuda":
            self.info["allocated_bytes"] = torch.cuda.memory_allocated(device)
        elif device.type == "mps":
            self.info["allocated_bytes"] = torch.mps.current_allocated_memory()
        self.owner.completed.append(self)

    def resolve(self):
        last = self.points[-1][-1]
        if last is not None:
            last.synchronize()
        spans = []
        for start, end in zip(self.points, self.points[1:]):
            layer, name, ns, event = start
            row = dict(layer=layer, name=name, host_ms=(end[2] - ns) / 1e6)
            if event is not None:
                ms = event.elapsed_time(end[-1])
                if not isfinite(ms) or ms < 0:
                    raise RuntimeError("invalid device event duration")
                row["device_ms"] = ms
            spans.append(row)
        return dict(**self.info, start_us=(self.points[0][2] - self.owner.origin) / 1000,
                    spans=spans)


class LayerProfiler:
    """Use around a single worker's inference run. Limit and stride apply per phase."""

    def __init__(self, model, *, steps=8, skip=0, every=1):
        from inference_engine.llama import TransformerDecoder

        if not isinstance(model, TransformerDecoder):
            raise TypeError("layer profiling requires a native decoder")
        if any(type(n) is not int for n in (steps, skip, every)) or steps < 1 or skip < 0 or every < 1:
            raise ValueError("positive steps and stride and nonnegative skip required")
        self.model = model
        self.device = model.embed_tokens.weight.device
        self.steps, self.skip, self.every = steps, skip, every
        self.seen = Counter()
        self.selected = Counter()
        self.completed = []
        self.lock = Lock()
        self.report = None

    def __enter__(self):
        if self.model._profiler is not None or self.report is not None:
            raise RuntimeError("use a fresh profiler on an unprofiled decoder")
        self.origin = perf_counter_ns()
        self.model._profiler = self
        return self

    def begin(self, past, batch, width):
        phase, cache, context, tokens, reserved = _shape(past, batch, width)
        with self.lock:
            index = self.seen[phase]
            self.seen[phase] += 1
            if (self.selected[phase] >= self.steps or index < self.skip
                    or (index - self.skip) % self.every):
                return None
            self.selected[phase] += 1
        return _Step(self, dict(phase=phase, index=index, batch=batch, width=width, tokens=tokens,
                                max_context_before=context, cache=cache, kv_reserved_bytes=reserved))

    def __exit__(self, exc_type, exc, tb):
        self.model._profiler = None
        try:
            samples = [step.resolve() for step in self.completed]
            self.report = dict(device=str(self.device), dtype=str(self.model.embed_tokens.weight.dtype),
                               layers=len(self.model.layers), torch=str(torch.__version__),
                               steps=self.steps, skip=self.skip, every=self.every,
                               seen=dict(self.seen), selected=dict(self.selected), samples=samples)
        finally:
            self.completed.clear()
