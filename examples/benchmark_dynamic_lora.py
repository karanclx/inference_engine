"""Compare rebuilding a startup-only worker with changing a live adapter."""

import argparse
import asyncio
import gc
import json
from pathlib import Path
from statistics import median
from tempfile import TemporaryDirectory
from time import perf_counter

import torch
from safetensors.torch import save_file
from transformers import AutoConfig

from inference_engine import InferenceRequest
from inference_engine.server import arguments, build_engine


def write_weights(root, model):
    cfg = AutoConfig.from_pretrained(model, local_files_only=True)
    torch.manual_seed(44)
    for name in ("a", "b"):
        path = root / name
        path.mkdir()
        weights = {}
        for layer in range(cfg.num_hidden_layers):
            for proj, heads in (("q", cfg.num_attention_heads), ("v", cfg.num_key_value_heads)):
                key = f"base_model.model.model.layers.{layer}.self_attn.{proj}_proj.lora_"
                weights[key + "A.weight"] = torch.randn(8, cfg.hidden_size) * .01
                weights[key + "B.weight"] = torch.randn(heads * cfg.head_dim, 8) * .01
        (path / "adapter_config.json").write_text(json.dumps(dict(
            peft_type="LORA", r=8, lora_alpha=8, base_model_name_or_path=model)))
        save_file(weights, path / "adapter_model.safetensors")


async def run(args, root):
    write_weights(root, args.model)
    flags = ["--offline", "--model", args.model, "--device", args.device, "--batch-tokens", "512",
             "--fuse-projections", "--max-tokens", "16"]
    if args.device == "mps":
        flags += ["--precision", "fp16", "--attention", "metal-decode"]

    def now():
        if args.device == "mps":
            torch.mps.synchronize()
        return perf_counter()

    async def request(engine):
        start = now()
        result = await engine.infer(InferenceRequest("task", "Explain how attention works.", 16))
        return (now() - start) * 1000, result.output

    samples = []
    for i in range(args.repeats + 1):
        row = {}
        outputs = {}
        for mode in (("static", "live") if i % 2 else ("live", "static")):
            gc.collect()
            if mode == "static":
                # Rebuild once per version, excluding process startup and teardown.
                for version in ("a", "b"):
                    config = arguments(flags + ["--lora-modules", f"task={root / version}"])
                    start = now()
                    engine, _, _ = build_engine(config)
                    row["restart_" + version] = (now() - start) * 1000
                    row["static_request_" + version], outputs[mode, version] = await request(engine)
                    if version == "b":
                        row["static_warm"], _ = await request(engine)
                    del engine
                    gc.collect()
            else:
                engine, _, _ = build_engine(arguments(flags + ["--lora-root", str(root)]))
                runtime = engine.lora_runtime
                now()
                for version in ("a", "b"):
                    start = now()
                    await runtime.load("task", version, load_inplace=version == "b")
                    row["load" if version == "a" else "replace"] = (now() - start) * 1000
                    row["live_request_" + version], outputs[mode, version] = await request(engine)
                row["live_warm"], _ = await request(engine)
                start = now()
                await runtime.unload("task")
                row["unload"] = (now() - start) * 1000
                del runtime, engine
        for version in ("a", "b"):
            if outputs["static", version] != outputs["live", version]:
                raise AssertionError("static and runtime output mismatch")
        if i:
            samples.append(row)
    print(json.dumps(dict(**vars(args), torch=torch.__version__, synthetic_rank=8,
                          targets=["q_proj", "v_proj"], max_tokens=16,
                          matching_completions=2 * len(samples),
                          median_ms={k: median(s[k] for s in samples) for k in samples[0]},
                          samples_ms=samples), indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", choices=("mps", "cpu"), default="mps")
    parser.add_argument("--model", default="Qwen/Qwen3-0.6B")
    parser.add_argument("--repeats", type=int, default=5)
    args = parser.parse_args()
    if args.repeats < 1:
        parser.error("positive repeat count required")
    with TemporaryDirectory() as directory:
        asyncio.run(run(args, Path(directory)))
