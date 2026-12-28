"""Reshard one cached floating-point model and compare fresh CPU loader processes."""

import argparse
import gc
import hashlib
import json
import resource
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path
from statistics import median
from time import perf_counter


def peak_mib():
    units = 1 if sys.platform == "darwin" else 1024
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * units / 2**20


def worker(root, precision):
    import torch
    from inference_engine.llama_weights import load_decoder

    before = peak_mib()
    start = perf_counter()
    model = load_decoder(root, precision=precision, local_files_only=True)
    ms = (perf_counter() - start) * 1000
    peak = peak_mib()
    # Read every byte for correctness only after sampling the loader high-water mark.
    def digest(items):
        result = hashlib.sha256()
        for key, tensor in items:
            result.update(str((key, tensor.shape, tensor.dtype)).encode())
            result.update(tensor.contiguous().view(torch.uint8).numpy())
        return result.hexdigest()

    with torch.inference_mode():
        state = digest(sorted(model.state_dict().items()))
        ids = torch.arange(16)[None, :] % model.config.vocab_size
        first = model(ids, use_cache=True, logits_to_keep=1)
        last = model(ids[:, -1:], past_key_values=first.past_key_values)
        logits = digest([("prefill", first.logits), ("decode", last.logits)])
    print(json.dumps(dict(load_ms=ms, peak_mib=peak, before_mib=before,
                          state_sha256=state, logits_sha256=logits)))


def prepare(args, directory):
    from huggingface_hub import save_torch_state_dict
    from safetensors.torch import load_file
    from inference_engine.checkpoint_files import Checkpoint, Shards

    checkpoint = Checkpoint(args.model, local_files_only=args.offline)
    config, weights = checkpoint.config, checkpoint.weights
    if isinstance(weights, Shards) or "native_int4" in json.loads(config.read_text()):
        raise ValueError("benchmark needs one floating-point source file")
    shutil.copyfile(config, directory / "config.json")
    save_torch_state_dict(load_file(weights), directory, max_shard_size=args.shard_mib * 2**20)
    if not (directory / "model.safetensors.index.json").exists():
        raise ValueError("reduce --shard-mib to split the checkpoint")
    return config.parent


def benchmark(args, directory):
    single = prepare(args, directory)
    gc.collect()
    paths = {"single": single, "indexed": directory}
    runs = {key: [] for key in paths}
    parity = None
    for i in range(args.repeats + 1):
        for name in (list(paths) if i % 2 == 0 else list(reversed(paths))):
            output = subprocess.check_output([sys.executable, __file__, "--worker", str(paths[name]),
                                              "--precision", args.precision], text=True)
            sample = json.loads(output)
            hashes = {key: sample.pop(key) for key in ("state_sha256", "logits_sha256")}
            if parity is not None and hashes != parity:
                raise AssertionError("state or logits differ")
            parity = hashes
            if i:
                runs[name].append(sample)
    medians = {name: {key: median(row[key] for row in rows) for key in rows[0]}
               for name, rows in runs.items()}
    return dict(model=args.model, precision=args.precision, shard_mib=args.shard_mib,
                shards=len(list(directory.glob("*.safetensors"))), repeats=args.repeats,
                platform=sys.platform, parity=parity, medians=medians, samples=runs)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default="HuggingFaceTB/SmolLM2-135M")
    parser.add_argument("--offline", action="store_true")
    parser.add_argument("--precision", choices=("fp32", "fp16", "int8", "int4"), default="int4")
    parser.add_argument("--shard-mib", type=int, default=64)
    parser.add_argument("--repeats", type=int, default=4)
    parser.add_argument("--worker", help=argparse.SUPPRESS)
    args = parser.parse_args()
    if min(args.shard_mib, args.repeats) < 1:
        parser.error("use positive shard size and repeats")
    if args.worker:
        worker(args.worker, args.precision)
    else:
        with tempfile.TemporaryDirectory() as tmp:
            print(json.dumps(benchmark(args, Path(tmp)), indent=2, allow_nan=False))
