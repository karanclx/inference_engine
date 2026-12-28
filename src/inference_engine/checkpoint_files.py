"""Resolve local or Hub safetensors and validate indexed checkpoint membership."""

import hashlib
import json
import re
from collections import defaultdict
from functools import cached_property
from pathlib import Path

from huggingface_hub import hf_hub_download
from huggingface_hub.errors import EntryNotFoundError
from safetensors import safe_open


INDEX = "model.safetensors.index.json"


def _unique(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"duplicate checkpoint index key: {key}")
        result[key] = value
    return result


class Shards:
    """Keep paths and names only. Read just the requested tensors for each block."""

    def __init__(self, index, resolve):
        data = json.loads(index.read_text(), object_pairs_hook=_unique)
        mapping = data.get("weight_map") if isinstance(data, dict) else None
        if not isinstance(mapping, dict) or not mapping:
            raise ValueError("expected nonempty safetensors weight_map")
        grouped = defaultdict(set)
        for name, filename in mapping.items():
            if (not name or not isinstance(filename, str)
                    or not re.fullmatch(r"[A-Za-z0-9_-][A-Za-z0-9_.-]*\.safetensors", filename)):
                raise ValueError(f"invalid shard filename or tensor name for {name!r}")
            grouped[filename].add(name)
        self.mapping = mapping
        self.files = {}
        self.metadata = {}
        for filename, names in sorted(grouped.items()):
            path = resolve(filename)
            with safe_open(path, framework="pt", device="cpu") as source:
                if set(source.keys()) != names:
                    raise ValueError(f"tensor names disagree with index in {filename}")
                self.metadata[filename] = source.metadata()
            self.files[filename] = path

    def read(self, keys):
        by_file = defaultdict(list)
        for key in keys:
            by_file[self.mapping[key]].append(key)
        for filename, names in by_file.items():
            with safe_open(self.files[filename], framework="pt", device="cpu") as source:
                for name in names:
                    yield name, source.get_tensor(name)

    def digest(self):
        # Bind calibration to shard names and contents independently of JSON order.
        digest = hashlib.sha256(b"native-shards-v1\0")
        for filename, path in self.files.items():
            digest.update(filename.encode() + b"\0")
            with path.open("rb") as source:
                digest.update(hashlib.file_digest(source, "sha256").digest())
        return digest.hexdigest()


class Checkpoint:
    """Read the config before requesting any potentially large weight files."""

    def __init__(self, name, *, local_files_only=False):
        self.name = str(name)
        self.local = Path(name).is_dir()
        self.local_files_only = local_files_only
        self.revision = None
        self.config = self._resolve("config.json")
        if not self.local and self.config.parent.parent.name == "snapshots":
            self.revision = self.config.parent.name

    def _resolve(self, filename):
        if self.local:
            path = Path(self.name) / filename
            if not path.is_file():
                raise FileNotFoundError(path)
            return path
        return Path(hf_hub_download(self.name, filename, revision=self.revision,
                                    local_files_only=self.local_files_only))

    @cached_property
    def weights(self):
        try:
            index = self._resolve(INDEX)
        except (FileNotFoundError, EntryNotFoundError):
            return self._resolve("model.safetensors")
        return Shards(index, self._resolve)
