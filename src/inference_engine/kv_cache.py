"""Contiguous, request-owned KV storage for the scratch decoder."""

import torch


class LayerBuffer:
    """The attention layer can read only its populated prefix."""

    def __init__(self, key, value):
        self.key = key
        self.value = value

    def append(self, offset, key, value):
        end = offset + key.size(2)
        self.key[:, :, offset:end].copy_(key)
        self.value[:, :, offset:end].copy_(value)
        return self.key[:, :, :end], self.value[:, :, :end]


class StaticKVCache:
    """One mutable sequence (or equal-length batch) with a fixed token budget.

    Only the decoder commits length, after all layers and the head succeed.
    Reset reuses the allocation. Close drops ownership of the tensor storage.
    """

    def __init__(self, model, capacity: int, batch_size: int = 1):
        cfg = model.config
        if type(capacity) is not int or not 1 <= capacity <= cfg.max_position_embeddings:
            raise ValueError("invalid KV cache capacity")
        if type(batch_size) is not int or batch_size < 1:
            raise ValueError("invalid KV batch size")
        weight = model.embed_tokens.weight
        self.capacity = capacity
        self.batch_size = batch_size
        self._length = 0
        self._owner = model
        shape = (batch_size, cfg.num_key_value_heads, capacity, cfg.head_dim)
        self._layers = tuple(
            LayerBuffer(weight.new_empty(shape), weight.new_empty(shape))
            for _ in model.layers
        )
        self.bytes_per_token = (
            len(self._layers) * 2 * batch_size * cfg.num_key_value_heads
            * cfg.head_dim * weight.element_size()
        )

    @property
    def length(self):
        return self._length

    @property
    def reserved_bytes(self):
        return self.capacity * self.bytes_per_token if self._layers else 0

    @property
    def used_bytes(self):
        return self.length * self.bytes_per_token

    def prepare(self, model, batch_size, count):
        if self._owner is not model or self.batch_size != batch_size:
            raise ValueError("KV cache is closed or belongs to a different model or batch")
        weight = model.embed_tokens.weight
        key = self._layers[0].key
        if weight.device != key.device or weight.dtype != key.dtype:
            raise ValueError("KV cache device or dtype changed")
        if count < 1 or self.length + count > self.capacity:
            raise ValueError("KV cache capacity exceeded")
        return self._layers

    def commit(self, end):
        if not self._layers or not self.length < end <= self.capacity:
            raise ValueError("invalid KV commit")
        self._length = end

    @classmethod
    @torch.inference_mode()
    def repack(cls, model, rows, remaining: int):
        """Right-align live prefixes from (cache, row index, logical length) triples."""
        if not rows or remaining < 1:
            raise ValueError("need live rows and positive decode space")
        for source, index, length in rows:
            if source._owner is not model or not 0 <= index < source.batch_size:
                raise ValueError("invalid source cache or row")
            if not 1 <= length <= source.length:
                raise ValueError("invalid live prefix length")
        width = max(length for _, _, length in rows)
        target = cls(model, width + remaining, len(rows))
        for row, (source, index, length) in enumerate(rows):
            start = width - length
            for dst, src in zip(target._layers, source._layers, strict=True):
                for out, old in ((dst.key, src.key), (dst.value, src.value)):
                    # Masking scores alone cannot suppress NaNs in uninitialized V.
                    if start:
                        out[row, :, :start].zero_()
                    out[row, :, start:width].copy_(
                        old[index, :, source.length - length:source.length]
                    )
        target.commit(width)
        return target

    def truncate(self, length):
        """Discard a speculative suffix. The next append overwrites stale slots."""
        if not self._layers or type(length) is not int or not 0 <= length <= self.length:
            raise ValueError("invalid KV rollback")
        self._length = length

    def reset(self):
        if not self._layers:
            raise ValueError("KV cache is closed")
        self._length = 0

    def close(self):
        self._layers = ()
        self._owner = None
        self._length = 0
