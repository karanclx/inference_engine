"""Per-worker scheduling times in milliseconds. No model or request data retained."""

from dataclasses import dataclass, field


def interpolate(points, x):
    """Piecewise linear interpolation with bounded endpoint slopes."""
    keys = sorted(points)
    if x <= keys[0]:
        return points[keys[0]]
    for lo, hi in zip(keys, keys[1:]):
        if x <= hi:
            return points[lo] + (points[hi] - points[lo]) * (x - lo) / (hi - lo)
    last = keys[-1]
    if len(keys) == 1:
        return points[last]
    previous = keys[-2]
    slope = (points[last] - points[previous]) / (last - previous)
    return points[last] + (x - last) * min(points[last] / last, max(0, slope))


@dataclass
class SchedulingCost:
    page: int
    step: int | None
    prefill: dict = field(default_factory=dict)
    decode: dict = field(default_factory=dict)
    context_ms: float = 0.0
    lookup_ms: float = 0.0
    host_ms: float = 0.0
    disk_ms: float = 0.0
    startup_ms: float = 0.0

    def forward(self, grid, batch, length):
        return interpolate({b: interpolate(curve, length) for b, curve in grid.items()}, batch)

    def prompt(self, tokens, cached=0, cpu=0, disk=0, backfill=0):
        """Price the suffix in chunks, charging transfers once per prompt."""
        if not tokens:
            return 0.0
        width = self.step or tokens
        full, tail = divmod(tokens, width)
        total = full * self.forward(self.prefill, 1, width)
        if tail:
            total += self.forward(self.prefill, 1, tail)
        # Each chunk attends over the prefix and earlier chunks.
        launches = full + bool(tail)
        contexts = cached * launches + width * launches * (launches - 1) / 2
        return (total + self.lookup_ms + contexts * self.context_ms
                + (cpu + disk) / self.page * self.host_ms
                + (disk + backfill) / self.page * self.disk_ms)

    def budget(self, cap, rows, context, gap_ms, waiting):
        """Keep the largest measured prefill size that leaves room for decode."""
        remaining = gap_ms - self.forward(self.decode, rows, context)
        # Consider padded groups as well as a single partial prompt.
        for size in sorted({cap, *(n for n in self.prefill[1] if n <= cap)}, reverse=True):
            batch = min(waiting, size, max(self.prefill))
            if max(self.forward(self.prefill, b, size // b) for b in {1, batch}) <= remaining:
                return size
        return min(cap, min(self.prefill[1]))  # always make progress
