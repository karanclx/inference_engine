"""Verify the in-repo Llama or Qwen2 decoder against an independent Transformers model."""

import argparse
import json
from contextlib import ExitStack

import torch
import transformers

from inference_engine.kv_cache import StaticKVCache
from inference_engine.torch_runner import TorchRunner


def capture(model, layers, inputs):
    """Collect post-residual states before the final norm in either implementation."""
    states = []

    def save(module, args, output):
        states.append(output[0] if isinstance(output, tuple) else output)

    with ExitStack() as stack:
        for layer in layers:
            stack.callback(layer.register_forward_hook(save).remove)
        logits = model(input_ids=inputs, use_cache=False).logits
    return states, logits


@torch.inference_mode()
def verify(native, reference, prompt, count, *, verbose=True):
    ids = native.tokenizer.encode(prompt)
    inputs = torch.tensor([ids], device=native.device)
    actual, logits = capture(native.model, native.model.layers, inputs)
    expected, target = capture(reference.model, reference.model.model.layers, inputs)
    if len(actual) != len(expected) or len(actual) != native.model.config.num_hidden_layers:
        raise AssertionError("missing block outputs")
    errors = []
    for index, (left, right) in enumerate(zip(actual, expected, strict=True)):
        torch.testing.assert_close(
            left, right, atol=1e-3, rtol=1e-4, msg=lambda msg: f"block {index}: {msg}"
        )
        errors.append((left - right).abs().max().item())
    torch.testing.assert_close(logits, target, atol=1e-3, rtol=1e-4)
    prefill_error = (logits - target).abs().max().item()

    reference_ids = reference.model.generate(
        inputs, attention_mask=torch.ones_like(inputs), use_cache=False,
        max_new_tokens=count, do_sample=False, repetition_penalty=1.0,
        temperature=1.0, top_p=1.0, top_k=50, pad_token_id=reference.tokenizer.eos_token_id,
    )[0, len(ids):].tolist()
    steps = list(native.tokens(prompt, count, 0))
    if [s.token_id for s in steps] != reference_ids:
        raise AssertionError(f"ID mismatch: {[s.token_id for s in steps]} vs {reference_ids}")
    text = "".join(s.text for s in steps)
    if text != reference.tokenizer.decode(
        reference_ids, skip_special_tokens=True, clean_up_tokenization_spaces=False
    ):
        raise AssertionError("streamed text differs from reference decoding")

    cache = StaticKVCache(native.model, len(ids) + count - 1) if native.preallocate else None
    worst = 0.0
    for index, token in enumerate(reference_ids):
        row, cache = native.forward(ids if index == 0 else ids[-1:], cache)
        if cache is None:
            raise AssertionError("no native KV state returned")
        baseline, _ = reference.forward(ids)
        torch.testing.assert_close(row, baseline, atol=1e-3, rtol=1e-4)
        worst = max(worst, (row - baseline).abs().max().item())
        ids.append(token)
    if verbose:
        print(f"{native.device} | {len(errors)} blocks | {len(steps)} greedy IDs and text matched")
        print(f"max absolute error: blocks={max(errors):.6g} prefill={prefill_error:.6g} "
              f"cached={worst:.6g}")
        print(f"{prompt!r} -> {text!r}")
    return dict(prompt=prompt, greedy_ids=reference_ids, text=text, layer_max_abs=errors,
                prefill_max_abs=prefill_error, cached_max_abs=worst)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default="HuggingFaceTB/SmolLM2-135M")
    parser.add_argument("--device", default="cpu", choices=("cpu", "mps", "cuda"))
    parser.add_argument("--offline", action="store_true")
    parser.add_argument("--json", action="store_true", help="emit per-layer parity data")
    parser.add_argument("--max-tokens", type=int, default=16)
    parser.add_argument("--prompt", action="append", help="can be supplied multiple times")
    parser.add_argument("--preallocate", action="store_true")
    args = parser.parse_args()
    options = dict(device=args.device, local_files_only=args.offline)
    native = TorchRunner.load(args.model, scratch=True, preallocate=args.preallocate, **options)
    reference = TorchRunner.load(args.model, use_cache=False, **options)
    reports = []
    for prompt in args.prompt or [
        "The capital of France is",
        "The sequence of prime numbers begins with 2, 3, 5,",
        "In a transformer, attention computes",
    ]:
        reports.append(verify(native, reference, prompt, args.max_tokens, verbose=not args.json))
    if args.json:
        print(json.dumps(dict(config=vars(args), torch=torch.__version__,
                              transformers=transformers.__version__, reports=reports),
                         indent=2, allow_nan=False))
