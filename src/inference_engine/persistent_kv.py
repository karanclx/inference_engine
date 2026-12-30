"""Versioned base-model KV records. No pickle, paths or tensor shapes from disk."""

from collections import defaultdict, deque
from hashlib import sha256
import os
from pathlib import Path
import stat
from struct import Struct
import sys

import torch


def cache_identity(pool, capacity):
    """Hash actual weights and buffers once per pool, including packed quantization."""
    model = pool.model
    digest = sha256()

    def field(value):
        digest.update(repr(value).encode() + b"\0")

    # Bump the format for changes to decoder semantics or page encoding.
    field(("inference-kv-v1", sys.byteorder, str(torch.__version__), type(model).__qualname__,
           model.config, pool.windows, pool.size, capacity, pool.kv_cache_dtype,
           pool.attention, model.embed_tokens.weight.device.type))
    if any(getattr(layer.mlp, "use_metal_mlp", False) for layer in model.layers):
        field("metal-mlp-v1")
    for index, layer in enumerate(model.layers):
        plan = getattr(layer.mlp, "mlp_plan", None)
        if plan is not None:
            field(("autotuned-mlp-v1", index, sorted(plan.items())))
    for name, module in model.named_modules():
        field((name, type(module).__module__, type(module).__qualname__))
    for tensors in (model.named_parameters(), model.named_buffers()):
        for name, value in tensors:
            field((name, tuple(value.shape), str(value.dtype)))
            # Bound the device-to-host copy even for the embedding matrix.
            for chunk in value.detach().reshape(-1).split(4 * 1024 * 1024):
                digest.update(memoryview(chunk.cpu().contiguous().view(torch.uint8).numpy()))
    return digest.digest()


class PersistentKV:
    """One locked file per namespace. Scan metadata only, verify payload on demand."""

    def __init__(self, directory, namespace, disk):
        import fcntl

        self.root = namespace
        self.tokens = Struct(f"<{disk.size}I")
        # parent identity, token IDs, payload digest, record identity
        self.width = 96 + self.tokens.size
        self.base = ((self.width * disk.count + 4095) // 4096) * 4096
        self.page_bytes = disk.page_bytes
        self.records = {}
        self.rejected = 0
        self.path = Path(directory) / f"kv-v1-{namespace.hex()}.bin"
        fd = os.open(self.path, os.O_RDWR | os.O_CREAT | os.O_NOFOLLOW | os.O_NONBLOCK, 0o600)
        self.file = os.fdopen(fd, "r+b", buffering=0)
        try:
            info = os.fstat(fd)
            if (not stat.S_ISREG(info.st_mode) or info.st_uid != os.getuid()
                    or info.st_nlink != 1 or info.st_mode & 0o077):
                raise PermissionError("persistent KV requires a private, single-owner regular file")
            try:
                fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError as exc:
                raise RuntimeError("persistent KV namespace already in use") from exc
            self._recover(disk, info.st_size)
        except BaseException:
            self.file.close()
            raise

    def _recover(self, disk, length):
        children = defaultdict(list)
        for slot in range(disk.count):
            if slot * self.width >= length:
                break
            raw = self.file.read(self.width)
            if not any(raw):
                continue
            if (len(raw) != self.width or self.base + (slot + 1) * self.page_bytes > length
                    or sha256(self.root + raw[:-32]).digest() != raw[-32:]):
                self.rejected += 1
                continue
            children[raw[:32]].append((slot, self.tokens.unpack(raw[32:-64]), raw[-64:-32], raw[-32:]))

        # Parent identities include the ancestor KV bytes. Recycled physical
        # slots cannot turn an orphan into a child of an unrelated prompt.
        frontier = deque([(self.root, None)])
        trie = disk.prefix
        while frontier:
            parent_id, parent = frontier.popleft()
            for slot, tokens, checksum, identity in children.pop(parent_id, ()):
                key = parent, tokens
                if key in trie.edges:
                    self.rejected += 1
                    continue
                self.records[slot] = checksum, identity
                trie.edges[key] = slot
                trie.keys[slot] = key
                trie.refs[slot] = 0
                frontier.append((identity, slot))
        self.rejected += sum(map(len, children.values()))
        # Reverse breadth-first order evicts descendants before their parents.
        trie.idle.update((slot, None) for slot in reversed(self.records))
        disk.free = [slot for slot in disk.free if slot not in self.records]
        self.recovered = len(self.records)

    def write(self, slot, previous, tokens, data):
        parent = self.root if previous is None else self.records[previous][1]
        checksum = sha256(data).digest()
        header = parent + self.tokens.pack(*tokens) + checksum
        identity = sha256(self.root + header).digest()
        self.file.seek(self.base + slot * self.page_bytes)
        if self.file.write(data) != self.page_bytes:
            raise OSError("short persistent KV write")
        self.file.seek(slot * self.width)
        if self.file.write(header + identity) != self.width:
            raise OSError("short persistent KV header")
        self.records[slot] = checksum, identity

    def read(self, slot, data):
        self.file.seek(self.base + slot * self.page_bytes)
        if self.file.readinto(data) != self.page_bytes or sha256(data).digest() != self.records[slot][0]:
            self.file.seek(slot * self.width)
            self.file.write(bytes(self.width))
            raise OSError("invalid persistent KV payload")
