"""Server-owned latency objectives shared with the HTTP load generator."""

from contextvars import ContextVar
from dataclasses import dataclass
from math import isfinite


# Only the engine knows when a request started waiting for a slot.
request_started = ContextVar("request_started", default=None)


@dataclass(frozen=True)
class Targets:
    short_tokens: int = 128
    first_ms: float = 500
    bulk_ms: float = 2000
    gap_ms: float = 100

    def __post_init__(self):
        if type(self.short_tokens) is not int or self.short_tokens < 1:
            raise ValueError("short request cutoff must be a positive integer")
        if (any(type(x) not in (int, float) or not isfinite(x) or x <= 0
                for x in (self.first_ms, self.bulk_ms, self.gap_ms))
                or self.bulk_ms < self.first_ms):
            raise ValueError("use finite positive SLOs with bulk TTFT >= short TTFT")

    def first(self, prompt, limit):
        return self.first_ms if prompt + limit <= self.short_tokens else self.bulk_ms


def add_targets(parser):
    parser.add_argument("--slo-short-tokens", type=int, default=Targets.short_tokens,
                        help="short request threshold including the requested output limit")
    parser.add_argument("--slo-ttft-ms", type=float, default=Targets.first_ms)
    parser.add_argument("--slo-bulk-ttft-ms", type=float, default=Targets.bulk_ms)
    parser.add_argument("--slo-gap-ms", type=float, default=Targets.gap_ms)


def targets(args):
    return Targets(args.slo_short_tokens, args.slo_ttft_ms, args.slo_bulk_ttft_ms, args.slo_gap_ms)
