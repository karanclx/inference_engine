"""Text options used by the local batched provider and HTTP adapter."""

from dataclasses import dataclass

from inference_engine.models import InferenceRequest
from inference_engine.tool_calling import ToolPlan


def invalid_sampling_field(top_k, top_p, seed):
    if type(top_k) is not int or top_k < 0:
        return "top_k"
    if type(top_p) not in (int, float) or not 0 < top_p <= 1:
        return "top_p"
    if seed is not None and (type(seed) is not int or not -(2**63) <= seed < 2**63):
        return "seed"
    return None


def validate_choices(labels):
    if not isinstance(labels, (tuple, list)) or not 1 <= len(labels) <= 64:
        raise ValueError("Expected 1 to 64 choices.")
    if any(not isinstance(s, str) or not 1 <= len(s) <= 256 for s in labels):
        raise ValueError("Each choice must be a string of 1 to 256 characters.")
    if len(set(labels)) != len(labels):
        raise ValueError("Choices must be distinct.")
    for label in labels:
        try:
            label.encode("utf-8")
        except UnicodeError:
            raise ValueError("Invalid Unicode in choice.") from None
    return tuple(labels)


@dataclass(frozen=True, slots=True)
class TextRequest(InferenceRequest):
    add_special_tokens: bool = True
    stop: tuple[str, ...] = ()
    top_k: int = 0
    top_p: float = 1.0
    seed: int | None = None
    choices: tuple[str, ...] | None = None
    json_schema: dict | None = None
    tool_plan: ToolPlan | None = None

    def __post_init__(self):
        InferenceRequest.__post_init__(self)
        if self.tool_plan is not None and (
            self.json_schema is not None or self.choices is not None or self.stop
        ):
            raise ValueError("Tool calls cannot be combined with other output constraints.")
        if self.json_schema is not None:
            if not isinstance(self.json_schema, dict) or self.choices is not None or self.stop:
                raise ValueError("Expected a schema object without choices or stop strings.")
        if self.choices is not None:
            if self.stop:
                raise ValueError("Stop strings could truncate a choice.")
            object.__setattr__(self, "choices", validate_choices(self.choices))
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
