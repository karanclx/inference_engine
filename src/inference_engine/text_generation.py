"""Text options used by the local batched provider and HTTP adapter."""

from dataclasses import dataclass

from inference_engine.models import InferenceRequest


@dataclass(frozen=True, slots=True)
class TextRequest(InferenceRequest):
    add_special_tokens: bool = True
    stop: tuple[str, ...] = ()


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
