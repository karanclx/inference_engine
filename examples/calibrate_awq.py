"""Calibrate once on representative text and save reusable INT4 channel scales."""

import argparse
import json
from pathlib import Path
from time import perf_counter

import torch
from huggingface_hub import hf_hub_download
from transformers import AutoTokenizer

from inference_engine.awq import EXPONENTS, calibrate
from inference_engine.awq_file import save_scales
from inference_engine.llama_weights import load_decoder


def main(args):
    def resolve(filename):
        if Path(args.model).is_dir():
            return Path(args.model) / filename
        return Path(hf_hub_download(args.model, filename, local_files_only=args.offline))

    if args.output.exists():
        raise FileExistsError(args.output)
    config, weights = resolve("config.json"), resolve("model.safetensors")
    tokenizer = AutoTokenizer.from_pretrained(args.model, local_files_only=args.offline,
                                              trust_remote_code=False)
    model = load_decoder(config.parent)
    tokens = tokenizer.encode(args.text.read_text(encoding="utf-8"), add_special_tokens=False)
    length = min(args.length, model.config.max_position_embeddings, len(tokens))
    if length < 1 or args.samples < 1:
        raise ValueError("provide nonempty text and positive length and samples")
    count = min(args.samples, len(tokens) // length)
    ids = torch.tensor(tokens[:count * length]).view(count, length)
    start = perf_counter()
    scales = calibrate(model, ids, clip=args.clip)
    elapsed = perf_counter() - start
    save_scales(args.output, scales, config, weights)
    clips = [v for k, v in scales.items() if ".clip." in k]
    vectors = [v for k, v in scales.items() if ".clip." not in k]
    print(json.dumps(dict(model=args.model, samples=count, length=length, exponents=EXPONENTS,
                          calibration_seconds=elapsed, scale_bytes=args.output.stat().st_size,
                          changed=sum(bool((s != 1).any()) for s in vectors),
                          groups=len(vectors), clip=args.clip,
                          clipped=sum(int(v.count_nonzero()) for v in clips),
                          searched=sum(v.numel() for v in clips)), indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default="HuggingFaceTB/SmolLM2-135M")
    parser.add_argument("--text", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--length", type=int, default=64)
    parser.add_argument("--samples", type=int, default=8)
    parser.add_argument("--clip", action="store_true", help="search group clipping after scaling")
    parser.add_argument("--offline", action="store_true")
    main(parser.parse_args())
