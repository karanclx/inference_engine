"""Bounded startup calibration for the dense Apple GPU feed-forward block."""

from hashlib import sha256
from importlib.resources import files
import json
from math import isfinite
import os
from pathlib import Path
import platform
import warnings
from statistics import median
from tempfile import NamedTemporaryFile
from time import perf_counter

import torch

from .llama_layers import SwiGLU


SHAPES = tuple((b, 1) for b in range(1, 9)) + ((1, 32), (1, 64), (1, 96), (1, 128))
MODES = ("packed", "norm", "fused")
ROUNDS = 6


def fingerprint(model, precision):
    gpu = torch.backends.mps
    digest = sha256()
    for filename in ("mlp_tuning.py", "llama_layers.py", "metal_mlp.py", "metal_decoder.py",
                     "int4.py", "int4_mlp.py", "int4_decode.py", "int4_prefill.py",
                     "mlp.metal", "decoder.metal", "int4_mlp.metal", "int4_decode.metal",
                     "int4_prefill.metal"):
        digest.update(files("inference_engine").joinpath(filename).read_bytes())
    return dict(version=1, gpu=getattr(gpu, "get_name", lambda: None)(),
                cores=getattr(gpu, "get_core_count", lambda: None)(),
                os=platform.mac_ver()[0], torch=str(torch.__version__), precision=precision,
                config=repr(model.config), source=digest.hexdigest(),
                settings={k: os.getenv(k) for k in ("PYTORCH_MPS_FAST_MATH", "PYTORCH_MPS_PREFER_METAL")})


def choose(samples):
    """Keep packed on ties, small gains or inconsistent paired measurements."""
    base = samples["packed"]
    qualified = ["packed"]
    for mode, values in samples.items():
        if (median(values) < .98 * median(base)
                and sum(a < b for a, b in zip(values, base, strict=True)) >= 4):
            qualified.append(mode)
    return min(qualified, key=lambda mode: median(samples[mode]))


def agrees(ref, value):
    if value is None or ref.shape != value.shape or ref.dtype != value.dtype:
        return False
    a, b = ref.float(), value.float()
    return bool(torch.isfinite(b).all() and
                (a - b).norm() <= .005 * a.norm().clamp_min(1e-8))


def measure(layers, shape, generator):
    width = layers[0].mlp.down_proj.out_features
    x, update = torch.randn((2, *shape, width), generator=generator, dtype=torch.half).to("mps").unbind()
    # A view with a nonzero storage offset would disable custom shaders.
    update = update.clone()

    def run(layer, mode):
        return layer.feed_forward(x, update, mode, probe=True)

    refs = [run(layer, "packed") for layer in layers]
    samples = {"packed": []}
    for mode in MODES[1:]:
        if all(agrees(ref, run(layer, mode)) for layer, ref in zip(layers, refs)):
            samples[mode] = []
    # Cycle order to spread first/last position across eligible candidates.
    order = list(samples)
    # Single-token runs can be shorter than clock ramp-up and host scheduling jitter.
    # Warm the first shape, then target about 2 ms of work per decode sample.
    loops = 1
    if shape[1] == 1:
        start = perf_counter()
        for _ in range(32 if shape == SHAPES[0] else 1):
            for mode in order:
                for layer in layers:
                    run(layer, mode)
            torch.mps.synchronize()
            if perf_counter() - start >= .08:
                break
        start = perf_counter()
        for layer in layers:
            run(layer, "packed")
        torch.mps.synchronize()
        loops = min(24, max(1, round(.002 / max(1e-6, perf_counter() - start))))
    for _ in range(ROUNDS):
        for mode in order:
            torch.mps.synchronize()
            start = perf_counter()
            for _ in range(loops):
                for layer in layers:
                    run(layer, mode)
            torch.mps.synchronize()
            samples[mode].append((perf_counter() - start) * 1e6 / (loops * len(layers)))
        order = order[1:] + order[:1]
    return dict(choice=choose(samples), samples_us=samples)


def load_cache(path, identity):
    try:
        if path.stat().st_size > 128 * 1024:
            return None
        data = json.loads(path.read_text(encoding="utf-8"))
        if data["identity"] != identity:
            return None
        records = data["records"]
        if not isinstance(records, dict) or len(records) != len(SHAPES):
            return None
        for b, t in SHAPES:
            record = records[f"{b}x{t}"]
            samples = record["samples_us"]
            if not isinstance(samples, dict) or not set(samples).issubset(MODES):
                return None
            for values in samples.values():
                if (not isinstance(values, list) or len(values) != ROUNDS
                        or not all(type(v) in (float, int) and isfinite(v) and v > 0 for v in values)):
                    return None
            if record["choice"] != choose(samples):
                return None
        return records
    except (OSError, KeyError, ValueError, TypeError, OverflowError, RecursionError):
        return None


def save_cache(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = NamedTemporaryFile(dir=path.parent, delete=False, mode="w", encoding="utf-8")
    name = Path(tmp.name)
    try:
        with tmp:
            json.dump(data, tmp, allow_nan=False)
        name.replace(path)
    finally:
        name.unlink(missing_ok=True)


@torch.inference_mode()
def configure(model, precision, directory):
    """Calibrate once before serving. No timing or file access during generation."""
    dense = [layer for layer in model.layers if isinstance(layer.mlp, SwiGLU)]
    if not dense:
        raise ValueError("MLP autotuning requires a dense decoder layer")
    identity = fingerprint(model, precision)
    key = sha256(json.dumps(identity, sort_keys=True).encode()).hexdigest()
    path = Path(directory).expanduser() / f"mlp-{key}.json"
    persistent = bool(identity["gpu"] and identity["cores"])
    records = load_cache(path, identity) if persistent else None
    hit = records is not None
    if not hit:
        layers = [dense[i] for i in sorted({0, len(dense) // 2, len(dense) - 1})]
        generator = torch.Generator().manual_seed(55)
        records = {f"{b}x{t}": measure(layers, (b, t), generator) for b, t in SHAPES}
        if persistent:
            try:
                save_cache(path, dict(identity=identity, records=records))
            except OSError as exc:
                warnings.warn(f"MLP tuning cache unavailable, using in-memory plan: {exc}")
                persistent = False
    plan = {(b, t): records[f"{b}x{t}"]["choice"] for b, t in SHAPES}
    for layer in dense:
        layer.mlp.mlp_plan = plan
    return dict(identity=identity, records=records, cache_hit=hit, persistent=persistent)
