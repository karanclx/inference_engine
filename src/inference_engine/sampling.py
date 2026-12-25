"""Per-request sampling state for continuous and dynamic batches."""

import torch

from inference_engine.logit_sort import stable_descending


def distribution(logits, temperature, top_k, top_p):
    """Return normalized weights and an optional map back to vocabulary IDs."""
    scores = logits.to(device="cpu", dtype=torch.float32)
    ids = None
    if 0 < top_k < scores.numel():
        # Check one extra score for a tie at the cutoff. Resolve boundary
        # ties by token ID so a different subset cannot enter the nucleus.
        values, ids = scores.topk(top_k + 1)
        if values[top_k - 1] == values[top_k]:
            values, ids = stable_descending(scores)
        elif top_p < 1 and (values[1:top_k] == values[:top_k - 1]).any():
            # A nucleus can also split a tie inside the retained set.
            ids = ids[:top_k].sort().values
            values, order = scores[ids].sort(descending=True, stable=True)
            ids = ids[order]
        scores, ids = values[:top_k], ids[:top_k]
    elif top_p < 1:
        scores, ids = stable_descending(scores)

    weights = torch.softmax((scores - scores.max()) / max(temperature, 1e-38), dim=0)
    if top_p < 1:
        # Include the token crossing the threshold, even when the first one suffices.
        count = int(torch.searchsorted(weights.cumsum(0), top_p)) + 1
        weights = weights[:count]
        weights = weights / weights.sum()
        ids = ids[:count]
    return weights, ids


class RowSampler:
    """One instance follows the job through compaction, pause and replay."""

    def __init__(self, temperature, top_k, top_p, seed):
        self.temperature = temperature
        self.top_k = top_k
        self.top_p = top_p
        self.generator = None if seed is None else torch.Generator(device="cpu").manual_seed(seed)

    def draw(self, logits):
        weights, ids = distribution(logits, self.temperature, self.top_k, self.top_p)
        index = torch.multinomial(weights, 1, generator=self.generator).item()
        return index if ids is None else ids[index].item()
