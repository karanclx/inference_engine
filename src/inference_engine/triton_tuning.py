"""Offline or startup tuning of the complete paged Triton decode operation."""

from hashlib import sha256
from importlib.resources import files
import json
from math import isfinite
import os
from pathlib import Path
from statistics import median
from tempfile import NamedTemporaryFile
import warnings

import torch

from .kv_quantization import quantize_kv
from .paged_attention import paged_attention, read_tiles
from .triton_attention import Launch, TritonPlan, candidates, check_backend, split_count


ROUNDS = 7


def choose(samples):
    """Require a repeatable improvement over the fixed launch."""
    base = next(iter(samples))
    reference = samples[base]
    eligible = [base]
    for config, values in samples.items():
        if (median(values) < 0.97 * median(reference)
                and sum(a < b for a, b in zip(values, reference, strict=True)) >= 5):
            eligible.append(config)
    return min(eligible, key=lambda key: median(samples[key]))


def probes(batches, limit, capacity, page):
    """One representative context per reachable launch bucket, bounded scratch."""
    for batch in sorted(set(batches)):
        available = min(limit, capacity // (batch * page) * page)
        seen = set()
        for target in (256, 1024, 2048, 4096):
            length = min(available, target)
            if length and split_count(length) not in seen:
                seen.add(split_count(length))
                yield batch, length


def identity(device, heads, kv, dim, page, dtype, int8, shapes):
    import triton

    props = torch.cuda.get_device_properties(device)
    digest = sha256()
    for name in ("triton_kernels.py", "triton_attention.py", "triton_tuning.py"):
        digest.update(files("inference_engine").joinpath(name).read_bytes())
    return dict(gpu=props.name, sm=[props.major, props.minor], units=props.multi_processor_count,
                memory=props.total_memory, cuda=torch.version.cuda, torch=str(torch.__version__),
                triton=triton.__version__, heads=heads, kv=kv, dim=dim, page=page, dtype=str(dtype),
                int8=int8, shapes=[list(shape) for shape in shapes], source=digest.hexdigest())


def decode_records(records, key):
    """Reject stale or malformed measurements, including out-of-grid launches."""
    result = {}
    if len(records) != len(key["shapes"]):
        raise ValueError("incomplete Triton tuning cache")
    for (batch, length), record in zip(key["shapes"], records, strict=True):
        bucket = split_count(length)
        allowed = tuple(candidates(bucket, key["dim"]))
        samples = {}
        for row in record:
            config = Launch(*row["launch"])
            times = row["ms"]
            if (any(type(x) is not int for x in config) or config not in allowed or config in samples
                    or len(times) != ROUNDS or any(type(t) not in (float, int) or not isfinite(t)
                                                  or t <= 0 for t in times)):
                raise ValueError("invalid Triton measurements")
            samples[config] = times
        if next(iter(samples), None) != allowed[0]:
            raise ValueError("missing fixed launch")
        result[batch, bucket] = choose(samples)
    return result


def load_or_measure(directory, key, measure):
    root = Path(directory)
    name = sha256(json.dumps(key, sort_keys=True).encode()).hexdigest()
    path = root / f"triton-{name}.json"
    try:
        saved = json.loads(path.read_text())
        if saved["identity"] == key:
            return decode_records(saved["records"], key), True
    except (OSError, ValueError, TypeError, KeyError, OverflowError):
        pass
    records = [measure(*shape) for shape in key["shapes"]]
    choices = decode_records(records, key)
    tmp = None
    try:
        root.mkdir(parents=True, exist_ok=True)
        with NamedTemporaryFile("w", dir=root, delete=False) as f:
            tmp = Path(f.name)
            json.dump(dict(identity=key, records=records), f, allow_nan=False)
        tmp.replace(path)
    except OSError as exc:
        warnings.warn(f"Triton tuning cache unavailable: {exc}", stacklevel=2)
    finally:
        if tmp is not None:
            tmp.unlink(missing_ok=True)
    return choices, False


def validated_probes(device, heads, kv, dim, page, dtype, int8, batch, length):
    from triton.runtime.errors import OutOfResources
    from triton.compiler.errors import CompilationError

    gen = torch.Generator(device=device).manual_seed(67)
    count = (length + page - 1) // page
    # Vary row lengths and scatter pages. Never touch the live serving pool.
    lengths = [max(1, length - (i % 3) * page - i % 2) for i in range(batch)]
    perm = torch.randperm(batch * count, generator=torch.Generator().manual_seed(67))
    tables = [row[:(n + page - 1) // page] for row, n in
              zip(perm.view(batch, count).tolist(), lengths, strict=True)]
    q = torch.randn(batch, heads, 1, dim, device=device, dtype=dtype, generator=gen)
    storage = torch.randn(batch * count, page, 2, kv, dim, device=device, dtype=dtype, generator=gen)
    storage, scales = quantize_kv(storage) if int8 else (storage, None)
    tiles = tuple(read_tiles(tables, lengths, page, device))
    ref = paged_attention(q, storage, tiles, scales)
    plan = TritonPlan(tables, lengths, page, device)
    valid = []
    for candidate in candidates(plan.bucket, dim):
        plan.launch = candidate
        try:
            output = plan(q, storage, scales).reshape_as(q)
            torch.testing.assert_close(output, ref, atol=0.002, rtol=0.002)
        except (AssertionError, OutOfResources, CompilationError):
            if not valid:
                raise
            continue
        valid.append(candidate)
    return plan, q, storage, scales, valid


def measure_shape(device, heads, kv, dim, page, dtype, int8, batch, length):
    plan, q, storage, scales, valid = validated_probes(
        device, heads, kv, dim, page, dtype, int8, batch, length)
    samples = {candidate: [] for candidate in valid}
    for candidate in valid:
        plan.launch = candidate
        for _ in range(3):
            plan(q, storage, scales)
    torch.cuda.synchronize(device)
    order = list(samples)
    start, stop = (torch.cuda.Event(enable_timing=True) for _ in range(2))
    for _ in range(ROUNDS):
        for config in order:
            plan.launch = config
            start.record()
            for _ in range(8):
                plan(q, storage, scales)
            stop.record()
            stop.synchronize()
            samples[config].append(start.elapsed_time(stop) / 8)
        order = order[1:] + order[:1]
    return [dict(launch=config, ms=times) for config, times in samples.items()]


@torch.inference_mode()
def tune(directory, device, *, heads, kv, dim, page, dtype, int8, batches, limit, capacity):
    """Return a pool-local launch table and cache-hit flag before graph capture."""
    if device.type != "cuda" or os.getenv("TRITON_INTERPRET") == "1":
        raise ValueError("Triton autotuning requires NVIDIA CUDA execution")
    if min(heads, kv, dim, page, capacity, limit) < 1 or heads % kv or any(b < 1 for b in batches):
        raise ValueError("invalid Triton tuning dimensions")
    with torch.cuda.device(device):
        if torch.cuda.is_current_stream_capturing():
            raise ValueError("tune before CUDA graph capture")
    check_backend(torch.empty(1, dtype=dtype, device=device), dim)
    shapes = list(probes(batches, limit, capacity, page))
    if not shapes:
        raise ValueError("no reachable Triton tuning shapes")
    args = (device, heads, kv, dim, page, dtype, int8)
    with torch.cuda.device(device):
        return load_or_measure(directory, identity(*args, shapes),
                               lambda b, n: measure_shape(*args, b, n))


def tune_model(runner, directory, page, capacity, batch, graph_batches):
    cfg = runner.model.config
    windows = [layer.self_attn.window for layer in runner.model.layers]
    limit = min(runner.context, max(windows)) if all(windows) else runner.context
    batches = {1, min(batch, 2), min(batch, 4), batch, *graph_batches}
    return tune(directory, runner.device, heads=cfg.num_attention_heads, kv=cfg.num_key_value_heads,
                dim=cfg.head_dim, page=page, dtype=runner.model.embed_tokens.weight.dtype,
                int8=runner.kv_cache_dtype == "int8", batches=batches, limit=limit, capacity=capacity)
