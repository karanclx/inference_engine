"""Pack a native INT4 checkpoint once, including its tokenizer and optional AWQ adjustments."""

import argparse
from pathlib import Path

from inference_engine.int4_checkpoint import save_int4
from inference_engine.torch_runner import TorchRunner


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default="HuggingFaceTB/SmolLM2-135M")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--awq-scales", help="optional scale-only or clipped AWQ file")
    parser.add_argument("--offline", action="store_true")
    args = parser.parse_args()
    if args.output.exists():
        parser.error("choose a new output directory")
    runner = TorchRunner.load(args.model, scratch=True, precision="int4",
                              awq_scales=args.awq_scales, local_files_only=args.offline)
    save_int4(runner.model, args.output, tokenizer=runner.tokenizer)
    print(args.output / "model.safetensors")


if __name__ == "__main__":
    main()
