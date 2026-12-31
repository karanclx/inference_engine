"""Validated startup plans for the native paged MPS server."""

from dataclasses import asdict, dataclass, replace
from hashlib import sha256
from importlib.resources import files
import json
from pathlib import Path

from .mlp_tuning import MODES, SHAPES, fingerprint


@dataclass(frozen=True)
class Plan:
    attention: str = "torch"
    mlp: str = "packed"
    batch: int = 4
    page: int = 16
    step: int | None = None

    def options(self, capacity):
        return dict(attention=self.attention, max_batch_size=self.batch,
                    max_batch_tokens=capacity, page_size=self.page, max_step_tokens=self.step)


def kernels(batch):
    return [Plan(attention, mlp, batch)
            for attention in ("torch", "metal-decode", "metal")
            for mlp in ("packed", "auto", "fused")]


def schedules(base, capacity):
    """Preserve the KV token budget and never raise the requested batch cap."""
    return [replace(base, batch=b, page=p, step=s)
            for b in sorted({base.batch, max(1, base.batch // 2)}, reverse=True)
            for p in (16, 32) if capacity % p == 0
            for s in (None, 64, 128) if s is None or b <= s <= capacity]


def identity(runner, precision, capacity, batch, awq=None):
    info = fingerprint(runner.model, precision)
    if not info["gpu"] or not info["cores"]:
        raise ValueError("execution plans require MPS device identification")
    digest = sha256()
    for name in ("execution_plan.py", "execution_tuning.py", "batch_decoder.py",
                 "paged_cache.py", "paged_attention.py", "attention.metal", "metal_attention.py",
                 "flash_prefill.py", "flash_prefill.metal", "providers/continuous.py",
                 "providers/chunked.py", "providers/batched.py"):
        digest.update(files("inference_engine").joinpath(name).read_bytes())
    return dict(version=1, device=info, model=str(runner.name), kv=runner.kv_cache_dtype,
                awq=sha256(Path(awq).read_bytes()).hexdigest() if awq else None,
                capacity=capacity, batch=batch, source=digest.hexdigest())


def apply(runner, plan, choices):
    """Install only on an idle runner, before constructing its KV pool."""
    for layer in runner.model.layers:
        layer.mlp.use_metal_mlp = plan.mlp == "fused"
        layer.mlp.mlp_plan = choices if plan.mlp == "auto" else None


def export_plan(key, plan, choices):
    return dict(identity=key, plan=asdict(plan),
                choices={f"{b}x{t}": mode for (b, t), mode in choices.items()}
                if plan.mlp == "auto" else {})


def load_plan(path, key):
    """Accept only settings from the measured grid. Never load code or tensor data."""
    path = Path(path)
    if path.stat().st_size > 128 * 1024:
        raise ValueError("execution plan is too large")
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        if data["identity"] != key:
            raise ValueError("execution plan mismatch, retune for this device, model and budget")
        plan = Plan(**data["plan"])
        if (type(plan.batch) is not int or type(plan.page) is not int
                or (plan.step is not None and type(plan.step) is not int)
                or not any(plan in schedules(base, key["capacity"]) for base in kernels(key["batch"]))):
            raise ValueError("invalid execution plan settings")
        raw = data["choices"]
        expected = SHAPES if plan.mlp == "auto" else ()
        choices = {(b, t): raw[f"{b}x{t}"] for b, t in expected}
        if (not isinstance(raw, dict) or len(raw) != len(choices)
                or any(mode not in MODES for mode in choices.values())):
            raise ValueError("invalid MLP choices")
        return plan, choices
    except (KeyError, TypeError, RecursionError) as exc:
        raise ValueError("malformed execution plan") from exc
