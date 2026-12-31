"""Single-device selection. Keep the HTTP echo server independent of torch."""

import argparse
import re


def device_name(value):
    if not re.fullmatch(r"auto|cpu|mps|cuda(?::[0-9]+)?", value):
        raise argparse.ArgumentTypeError("expected auto, cpu, mps, cuda or cuda:N")
    return value


def resolve_device(value):
    """Pin the visible CUDA ordinal before handing work to worker threads."""
    import torch

    name = str(value)
    if name == "auto":
        if torch.cuda.is_available():
            name = "cuda"
        else:
            name = "mps" if torch.backends.mps.is_available() else "cpu"
    if re.fullmatch(r"cuda(?::[0-9]+)?", name):
        if not torch.cuda.is_available():
            raise ValueError("CUDA unavailable. Check the PyTorch CUDA build, driver and visible GPUs")
        index = torch.cuda.current_device() if name == "cuda" else int(name[5:])
        count = torch.cuda.device_count()
        if not 0 <= index < count:
            raise ValueError(f"CUDA index {index} outside {count} visible devices")
        return torch.device("cuda", index)
    if name in ("mps", "mps:0") and not torch.backends.mps.is_available():
        raise ValueError("MPS unavailable. Check Apple GPU and PyTorch support")
    if name not in ("cpu", "mps", "mps:0", "cpu:0"):
        raise ValueError(f"unsupported execution device {name!r}")
    return torch.device(name)


def synchronize(device):
    import torch

    if device.type == "cuda":
        torch.cuda.synchronize(device)
    elif device.type == "mps":
        torch.mps.synchronize()
