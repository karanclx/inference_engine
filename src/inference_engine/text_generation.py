"""Text options used by the local batched provider and HTTP adapter."""

from dataclasses import dataclass

from inference_engine.models import InferenceRequest


def invalid_sampling_field(top_k, top_p, seed):
    if type(top_k) is not int or top_k < 0:
        return "top_k"
    if type(top_p) not in (int, float) or not 0 < top_p <= 1:
        return "top_p"
    if seed is not None and (type(seed) is not int or not -(2**63) <= seed < 2**63):
        return "seed"
    return None


@dataclass(frozen=True, slots=True)
class TextRequest(InferenceRequest):
    add_special_tokens: bool = True
    stop: tuple[str, ...] = ()
    top_k: int = 0
    top_p: float = 1.0
    seed: int | None = None

    def __post_init__(self):
        InferenceRequest.__post_init__(self)
        field = invalid_sampling_field(self.top_k, self.top_p, self.seed)
        if field:
            raise ValueError(f"invalid {field}")


class StopBuffer:
    """Withhold only the suffix that could begin a stop string in the next delta."""

    def __init__(self, stops):
        self.stops = stops
        self.pending = ""

    def push(self, delta, reason):
        text = self.pending + delta
        self.pending = ""
        end = min((i for s in self.stops if (i := text.find(s)) >= 0), default=None)
        if end is not None:
            return text[:end], "stop"
        if not reason:
            for stop in self.stops:
                for size in range(min(len(text), len(stop) - 1), len(self.pending), -1):
                    if text.endswith(stop[:size]):
                        self.pending = text[-size:]
                        break
        return text[:len(text) - len(self.pending)], reason
