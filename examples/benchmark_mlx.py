"""Compare native MPS and MLX LM on one local Qwen3 checkpoint."""

import argparse
from importlib.metadata import version
import json
from pathlib import Path
import platform
from statistics import median
from time import perf_counter

from huggingface_hub import snapshot_download
import mlx.core as mx
from mlx_lm import load
from mlx_lm.models.cache import make_prompt_cache
import torch

from benchmark_precision import TEXTS
from inference_engine.paged_cache import PagePool, PagedKVCache
from inference_engine.torch_runner import TorchRunner


@torch.inference_mode()
def main(args):
    path = snapshot_download("Qwen/Qwen3-0.6B", local_files_only=True, revision=args.revision)
    runner = TorchRunner.load(path, device="mps", scratch=True, preallocate=True,
                              local_files_only=True, precision="fp16", fuse_projections=True)
    mx.set_default_device(mx.gpu)
    model, _ = load(path)
    model.set_dtype(mx.float16)
    mx.eval(model.parameters())
    assert model.args.tie_word_embeddings and model.model.embed_tokens.weight.dtype == mx.float16
    assert runner.model.embed_tokens.weight.dtype == torch.float16
    result = dict(model="Qwen/Qwen3-0.6B", revision=Path(path).name, precision="fp16",
                  torch=torch.__version__, mlx=version("mlx"), mlx_lm=version("mlx-lm"),
                  device=mx.device_info()["device_name"], macos=platform.mac_ver()[0],
                  prompt=args.length, decode=args.steps, repeats=args.repeats)
    width = args.length + args.steps
    tokens = runner.tokenizer.encode(" ".join(TEXTS))
    stream = tokens * (1 + (width + 4 * 17) // len(tokens))
    for batch in (1, 4):
        rows = [stream[i * 17:i * 17 + width] for i in range(batch)]
        ids = torch.tensor(rows, device="mps")
        inputs = mx.array(rows, dtype=mx.int32)
        pool = PagePool(runner.model, batch * ((width + 15) // 16) * 16, 16,
                        attention="metal-decode")

        def trial(name, verify=False):
            native = name == "native"
            if native:
                cache = PagedKVCache(pool, [args.length] * batch)
                data = ids
                sync = torch.mps.synchronize

                def predict(x):
                    logits = runner.model(x, past_key_values=cache, use_cache=True,
                                          logits_to_keep=1).logits
                    return logits[:, -1].argmax(-1, keepdim=True)
            else:
                cache = make_prompt_cache(model)
                data = inputs
                sync = mx.synchronize

                def predict(x):
                    # Match logits_to_keep=1 before the tied vocabulary projection.
                    hidden = model.model(x, cache=cache)[:, -1:, :]
                    logits = model.model.embed_tokens.as_linear(hidden)
                    token = mx.argmax(logits[:, -1], axis=-1, keepdims=True)
                    mx.async_eval(token)
                    return token

            try:
                sync()
                start = perf_counter()
                token = predict(data[:, :args.length])
                sync()
                first = perf_counter()
                predictions = [token.tolist()] if verify else []
                for i in range(args.length, width):
                    token = predict(data[:, i:i + 1] if verify else token)
                    if verify:
                        predictions.append(token.tolist())
                sync()
                end = perf_counter()
                if verify:
                    return predictions
                return dict(prefill_ms=1000 * (first - start),
                            decode_tps=batch * args.steps / (end - first))
            finally:
                if native:
                    cache.close()

        mx.eval(inputs)
        samples = {"native": [], "mlx_lm": []}
        reference, candidate = [torch.tensor(trial(k, True)) for k in samples]
        for i in range(args.repeats + 1):
            for k in (samples if i % 2 == 0 else reversed(samples)):
                sample = trial(k)
                if i:
                    samples[k].append(sample)
        medians = {k: {field: median(x[field] for x in runs) for field in runs[0]}
                   for k, runs in samples.items()}
        result[f"batch_{batch}"] = dict(medians=medians, samples=samples,
                                        teacher_forced_matches=int((reference == candidate).sum()),
                                        positions=reference.numel())
    print(json.dumps(result, indent=2, allow_nan=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--length", type=int, default=128)
    parser.add_argument("--steps", type=int, default=32)
    parser.add_argument("--repeats", type=int, default=6)
    parser.add_argument("--revision", default="main")
    args = parser.parse_args()
    if min(args.length, args.steps, args.repeats) < 1:
        parser.error("positive sizes required")
    main(args)
