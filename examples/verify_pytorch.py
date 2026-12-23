"""Cross-check cached logits and greedy token IDs on a real checkpoint."""

import argparse

import torch

from inference_engine.torch_runner import TorchRunner


@torch.inference_mode()
def verify(runner: TorchRunner, prompt: str, count: int):
    inputs = runner.tokenizer(prompt, return_tensors="pt").to(runner.device)
    steps = list(runner.tokens(prompt, count, temperature=0))
    reference = runner.model.generate(
        **inputs, max_new_tokens=count, use_cache=False, do_sample=False,
        pad_token_id=runner.tokenizer.eos_token_id,
    )
    ids = inputs.input_ids[0].tolist()
    expected = reference[0, len(ids):].tolist()
    actual = [step.token_id for step in steps]
    if actual != expected:
        raise AssertionError(f"greedy mismatch: {actual} vs {expected}")
    cache = None
    max_error = 0.0
    for token in expected:
        cached, cache = runner.forward(ids if cache is None else ids[-1:], cache)
        if cache is None:
            raise AssertionError("model did not return a KV cache")
        full = runner.model(
            torch.tensor([ids], device=runner.device), use_cache=False
        ).logits[0, -1]
        max_error = max(max_error, (cached - full).abs().max().item())
        torch.testing.assert_close(cached, full, atol=1e-3, rtol=1e-4)
        ids.append(token)
    print(f"{runner.device}: {len(actual)} greedy IDs matched, max logit error {max_error:.6g}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default="HuggingFaceTB/SmolLM2-135M")
    parser.add_argument("--device", default="cpu", choices=("cpu", "mps", "cuda"))
    parser.add_argument("--offline", action="store_true")
    args = parser.parse_args()
    verify(
        TorchRunner.load(args.model, device=args.device, local_files_only=args.offline),
        "The capital of France is", 12,
    )
