"""Compile finite text choices to a token trie with one cursor per job."""

from dataclasses import dataclass, field

from tokenizers.decoders import DecodeStream

from inference_engine.errors import ChoiceError


@dataclass
class _Node:
    children: dict[int, "_Node"] = field(default_factory=dict)
    terminal: bool = False


class ChoiceCursor:
    def __init__(self, runner, choices, limit):
        tokenizer = runner.tokenizer
        vocab = runner.model.config.vocab_size
        self.eos = {i for i in runner.eos if isinstance(i, int) and 0 <= i < vocab}
        forbidden = set(tokenizer.all_special_ids) | self.eos
        self.node = _Node()
        self.longest = 0
        for label in choices:
            ids = tokenizer.encode(label, add_special_tokens=False)
            if (not ids or len(ids) > limit
                    or any(i in forbidden or not 0 <= i < vocab for i in ids)):
                raise ChoiceError("Choice exceeds the token budget or contains unsupported tokens.")
            # Validate the exact incremental decoding path used by BatchDecoder.
            decoder = DecodeStream(skip_special_tokens=True)
            text = "".join(decoder.step(tokenizer.backend_tokenizer, i) or "" for i in ids)
            if text != label:
                raise ChoiceError("Choice does not round-trip through the model tokenizer.")
            self.longest = max(self.longest, len(ids))
            node = self.node
            for token in ids:
                if node.terminal and not self.eos:
                    raise ChoiceError("Overlapping choices require an EOS token.")
                node = node.children.setdefault(token, _Node())
            if node.children and not self.eos:
                raise ChoiceError("Overlapping choices require an EOS token.")
            node.terminal = True

    def advance(self, logits, sampler):
        """Select only among legal continuations. Leaves need no extra EOS step."""
        allowed = list(self.node.children)
        if self.node.terminal:
            allowed.extend(self.eos)
        if len(allowed) == 1:
            token = allowed[0]
        else:
            allowed.sort()  # Preserve token-ID tie order for greedy and filtered sampling.
            scores = logits.cpu()[allowed]
            index = sampler.draw(scores) if sampler else scores.argmax().item()
            token = allowed[index]
        if token in self.eos:
            return token, True
        self.node = self.node.children[token]
        return token, not self.node.children
