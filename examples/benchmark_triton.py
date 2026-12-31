"""One paged decode layer with prepared metadata. No weights or network required."""

import argparse
import json
import os
from statistics import median
from time import perf_counter

import torch

from inference_engine.devices import resolve_device, synchronize
from inference_engine.kv_quantization import quantize_kv
from inference_engine.paged_attention import paged_attention, read_tiles
from inference_engine.triton_attention import TritonPlan, check_backend


@torch.inference_mode()
def measure(args, device, length):
    size = 16
    count = (length + size - 1) // size
    rng = torch.Generator().manual_seed(65)
    ids = torch.randperm(count * args.batch, generator=rng).view(args.batch, count).tolist()
    lengths = [length] * args.batch
    q = torch.randn(args.batch, 8, 1, 64, generator=rng).to(device, torch.float16)
    storage = torch.randn(count * args.batch, size, 2, 2, 64, generator=rng).to(device, q.dtype)
    storage, scales = quantize_kv(storage) if args.int8 else (storage, None)
    tiles = tuple(read_tiles(ids, lengths, size, device))
    plan = TritonPlan(ids, lengths, size, device)

    def baseline():
        return paged_attention(q, storage, tiles, scales, use_sdpa=True)

    def candidate():
        return plan(q, storage, scales).reshape_as(q)

    ref, actual = baseline(), candidate()
    torch.testing.assert_close(actual, ref, atol=0.002, rtol=0.002)
    times = {"sdpa": [], "triton": []}
    calls = [("sdpa", baseline), ("triton", candidate)]
    for i in range(args.repeats + 2):
        for name, call in calls:
            synchronize(device)
            start = perf_counter()
            call()
            synchronize(device)
            if i >= 2:
                times[name].append((perf_counter() - start) * 1000)
        calls.reverse()
    return dict(tokens=length, splits=plan.splits,
                max_error=(actual.float() - ref.float()).abs().max().item(),
                median_ms={name: round(median(values), 5) for name, values in times.items()})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--batch", type=int, default=4)
    parser.add_argument("--lengths", type=int, nargs="+", default=[64, 512, 2048, 8192])
    parser.add_argument("--int8", action="store_true")
    parser.add_argument("--repeats", type=int, default=30)
    args = parser.parse_args()
    if min(args.batch, args.repeats, *args.lengths) < 1:
        parser.error("all counts must be positive")
    device = resolve_device(args.device)
    interpreter = os.getenv("TRITON_INTERPRET") == "1"
    if interpreter:
        if device.type != "cpu":
            parser.error("use --device cpu for interpreter diagnostics")
    else:
        check_backend(torch.empty(1, device=device), 64)
    import triton

    print(json.dumps(dict(config=vars(args), torch=torch.__version__, triton=triton.__version__,
                          runtime="CPU interpreter (diagnostic only)" if interpreter else
                          torch.cuda.get_device_name(device),
                          results=[measure(args, device, n) for n in args.lengths]), indent=2))


if __name__ == "__main__":
    main()
