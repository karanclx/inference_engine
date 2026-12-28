"""Compare matched INT4 startup paths with a warm filesystem and fresh runners."""

import argparse
import gc
import json
from pathlib import Path
from statistics import median
from time import perf_counter

import torch

from inference_engine.checkpoint_files import Checkpoint, Shards
from inference_engine.torch_runner import TorchRunner


PROMPT = "A telescope gathers light from distant stars. Its primary mirror"


def benchmark(args):
    def load(packed):
        return TorchRunner.load(
            args.packed if packed else args.model, scratch=True, precision="int4",
            preallocate=True, local_files_only=packed or args.offline, device=args.device,
            awq_scales=None if packed else args.awq_scales,
        )

    def sync():
        if args.device == "mps":
            torch.mps.synchronize()

    def verify():
        baseline, restored = load(False), load(True)
        a, b = baseline.model.state_dict(), restored.model.state_dict()
        if a.keys() != b.keys():
            raise AssertionError("state keys differ")
        for key, value in a.items():
            torch.testing.assert_close(value, b[key], rtol=0, atol=0, msg=key)
        if (baseline.eos != restored.eos
                or baseline.tokenizer.chat_template != restored.tokenizer.chat_template
                or baseline.tokenizer.encode(PROMPT) != restored.tokenizer.encode(PROMPT)):
            raise AssertionError("tokenizer or stop settings differ")
        ids = baseline.tokenizer.encode(PROMPT)
        left = right = None
        for _ in range(8):
            x, left = baseline.forward(ids, left)
            y, right = restored.forward(ids, right)
            torch.testing.assert_close(x, y, rtol=0, atol=0)
            ids = [x.argmax().item()]
        return dict(equal_tensors=len(a), equal_logit_steps=8)

    def trial(packed):
        gc.collect()
        sync()
        start = perf_counter()
        runner = load(packed)
        sync()
        ready = perf_counter()
        first = next(runner.tokens(PROMPT, 1))
        sync()
        end = perf_counter()
        return first.token_id, dict(load_ms=1000 * (ready - start),
                                    start_to_token_ms=1000 * (end - start))

    parity = verify()
    modes = ("on_load", "prepacked")
    samples = {mode: [] for mode in modes}
    expected = None
    for i in range(args.repeats + 1):
        for mode in (modes if i % 2 == 0 else modes[::-1]):
            token, metrics = trial(mode == "prepacked")
            if expected is not None and token != expected:
                raise AssertionError("different first token")
            expected = token
            if i:
                samples[mode].append(metrics)

    def weight_bytes(name):
        weights = Checkpoint(name, local_files_only=True).weights
        paths = weights.files.values() if isinstance(weights, Shards) else [weights]
        return sum(path.stat().st_size for path in paths)

    sizes = dict(source=weight_bytes(args.model),
                 awq=Path(args.awq_scales).stat().st_size if args.awq_scales else 0,
                 packed=weight_bytes(args.packed))
    medians = {mode: {key: median(row[key] for row in rows) for key in rows[0]}
               for mode, rows in samples.items()}
    return dict(config=vars(args), torch=torch.__version__, parity=parity, file_bytes=sizes,
                medians=medians, samples=samples)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default="HuggingFaceTB/SmolLM2-135M")
    parser.add_argument("--awq-scales")
    parser.add_argument("--packed", required=True)
    parser.add_argument("--device", choices=("cpu", "mps"), default="cpu")
    parser.add_argument("--offline", action="store_true")
    parser.add_argument("--repeats", type=int, default=4)
    args = parser.parse_args()
    if args.repeats < 1:
        parser.error("repeats must be positive")
    print(json.dumps(benchmark(args), indent=2, allow_nan=False))
