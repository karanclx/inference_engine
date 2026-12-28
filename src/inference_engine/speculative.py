"""Request-local speculative decoding for the preallocated scratch runner."""

from dataclasses import dataclass

import torch
from tokenizers.decoders import DecodeStream

from inference_engine.kv_cache import StaticKVCache
from inference_engine.torch_runner import TokenStep, TorchRunner, select_token


@dataclass
class SpeculationStats:
    target_forwards: int = 0
    draft_forwards: int = 0
    proposed: int = 0
    accepted: int = 0
    corrections: int = 0
    bonus: int = 0


class NGramDraft:
    """Index only committed tokens. Prefer the longest and most recent match."""

    def __init__(self):
        self.following = {}
        self.cursor = 2

    def propose(self, ids, limit):
        while self.cursor < len(ids):
            end = self.cursor
            for size in range(2, min(8, end) + 1):
                self.following[tuple(ids[end - size:end])] = end
            self.cursor += 1
        for size in range(min(8, len(ids)), 1, -1):
            start = self.following.get(tuple(ids[-size:]))
            if start is not None:
                # Overlapping matches can repeat a short period.
                period = len(ids) - start
                return [ids[start + i % period] for i in range(limit)]
        return []


def probabilities(logits, temperature):
    scores = logits.float()
    return torch.softmax((scores - scores.max()) / temperature, dim=-1)


def model_proposals(draft, cache, ids, limit, temperature, stats):
    guesses, distributions = [], []
    # After full acceptance, the draft can lag by both its last guess and
    # the target's bonus token. Feed every missing committed ID in order.
    inputs = ids[cache.length:]
    for _ in range(limit):
        logits, _ = draft.forward(inputs, cache)
        stats.draft_forwards += 1
        if temperature:
            q = probabilities(logits, temperature)
            distributions.append(q)
            token = int(torch.multinomial(q, 1).item())
        else:
            token = select_token(logits, None)
        guesses.append(token)
        if token in draft.eos:
            break
        inputs = [token]
    return guesses, distributions


def verify(logits, guesses, distributions, temperature, eos, stats):
    """Return the accepted prefix and at most one correction or bonus."""
    greedy = logits.argmax(-1).tolist() if not temperature else None
    result = []
    for i, guess in enumerate(guesses):
        if distributions:
            p, q = probabilities(logits[i], temperature), distributions[i]
            if torch.rand((), device=p.device) < p[guess] / q[guess]:
                token = guess
            else:
                token = int(torch.multinomial((p - q).clamp_min(0), 1).item())
        else:
            # For a deterministic proposal the target draw itself implements
            # both acceptance and, on mismatch, residual sampling.
            token = greedy[i] if greedy is not None else select_token(logits[i], temperature)
        result.append(token)
        if token != guess:
            stats.corrections += 1
            return result
        stats.accepted += 1
        if token in eos:
            return result
    if guesses:
        stats.bonus += 1
    result.append(greedy[-1] if greedy is not None else select_token(logits[-1], temperature))
    return result


class SpeculativeRunner:
    """Single-request token iterator compatible with PyTorchProvider."""

    preallocate = False  # Batched providers manage their own per-row cache state.

    def __init__(self, target: TorchRunner, lookahead=4, draft: TorchRunner | None = None):
        if type(lookahead) is not int or lookahead < 1:
            raise ValueError("lookahead must be a positive integer")
        if not target.preallocate or (draft is not None and not draft.preallocate):
            raise ValueError("speculation requires preallocated scratch runners")
        if draft is not None and (
            target.device != draft.device or target.eos != draft.eos
            or target.model.config.vocab_size != draft.model.config.vocab_size
            or target.tokenizer.get_vocab() != draft.tokenizer.get_vocab()
        ):
            raise ValueError("draft and target must share device, vocabulary and EOS IDs")
        self.name = target.name
        self.target = target
        self.draft = draft
        self.lookahead = lookahead

    @classmethod
    def from_target(cls, target, lookahead, *, draft_model=None, precision="fp32",
                    local_files_only=False):
        """Attach an optional draft checkpoint to an already loaded target."""
        draft = None
        if draft_model:
            draft = TorchRunner.load(
                draft_model, device=target.device, scratch=True, preallocate=True,
                precision=precision, local_files_only=local_files_only, kv_cache_dtype=target.kv_cache_dtype,
            )
        return cls(target, lookahead, draft)

    @torch.inference_mode()
    def _round(self, ids, limit, temperature, cache, draft_cache, lookup, stats):
        if limit and self.draft is not None:
            guesses, probs = model_proposals(
                self.draft, draft_cache, ids, limit, temperature, stats
            )
        else:
            guesses = lookup.propose(ids, limit) if limit else []
            probs = []
        stats.proposed += len(guesses)
        inputs = torch.tensor([[ids[-1], *guesses]], device=self.target.device)
        logits = self.target.model(inputs, past_key_values=cache, use_cache=True).logits[0]
        stats.target_forwards += 1
        confirmed = verify(logits, guesses, probs, temperature, self.target.eos, stats)
        # The last confirmed ID is pending input for the next forward.
        end = len(ids) + len(confirmed) - 1
        cache.truncate(end)
        if draft_cache is not None:
            draft_cache.truncate(min(end, draft_cache.length))
        return confirmed

    def tokens(self, prompt, max_tokens, temperature=None, *, stats=None):
        target = self.target
        ids = target.tokenizer.encode(prompt, add_special_tokens=True)
        length = len(ids)
        context = min(target.context, self.draft.context) if self.draft else target.context
        if not length or max_tokens < 1 or length + max_tokens > context:
            raise ValueError("invalid token budget for speculative decoding")
        stats = stats if stats is not None else SpeculationStats()
        lookup = NGramDraft()
        decoder = DecodeStream(skip_special_tokens=True)
        capacity = length + max_tokens - 1
        cache = StaticKVCache(target.model, capacity, kv_cache_dtype=target.kv_cache_dtype)
        draft_cache = None
        try:
            # Emit the first token immediately, before any draft work.
            logits, _ = target.forward(ids, cache)
            stats.target_forwards += 1
            confirmed = [select_token(logits, temperature)]
            del logits
            while True:
                for token in confirmed:
                    ids.append(token)
                    count = len(ids) - length
                    if token in target.eos:
                        yield TokenStep(token, "", length, count, "stop")
                        return
                    text = decoder.step(target.tokenizer.backend_tokenizer, token) or ""
                    reason = "length" if count == max_tokens else None
                    yield TokenStep(token, text, length, count, reason)
                    if reason:
                        return
                limit = min(self.lookahead, max_tokens - count - 1)
                if limit and self.draft and draft_cache is None:
                    draft_cache = StaticKVCache(
                        self.draft.model, capacity, kv_cache_dtype=self.draft.kv_cache_dtype
                    )
                confirmed = self._round(ids, limit, temperature, cache, draft_cache, lookup, stats)
        finally:
            cache.close()
            if draft_cache is not None:
                draft_cache.close()
