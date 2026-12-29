"""Event-loop owned adapter lifecycle for one native serving worker."""

import asyncio
from dataclasses import dataclass, field
from pathlib import Path
import re

from inference_engine.lora import load_adapter
from inference_engine.models import ModelSpec


@dataclass(frozen=True, slots=True)
class ResidentAdapter(ModelSpec):
    # A resolved request owns this snapshot even while waiting for admission.
    factors: dict = field(kw_only=True, repr=False, compare=False)


class AdapterError(ValueError):
    def __init__(self, message, status=400):
        super().__init__(message)
        self.status = status


class LoRARuntime:
    """Serialize writers. Readers only see complete, immutable generations."""

    def __init__(self, runner, registry, base, root):
        self.root = Path(root).resolve(strict=True)
        if not self.root.is_dir() or getattr(runner.model, "prequantized", False):
            raise ValueError("runtime LoRA requires a directory and a non-exported base")
        self.runner = runner
        self.registry = registry
        self.base = base
        self._generation = 0
        self._writer = asyncio.Lock()
        for name, factors in runner.adapters.items():
            self.registry.register(self._snapshot(name, factors))

    def _snapshot(self, name, factors):
        self._generation += 1
        # Only this string enters the prefix trie. Idle pages cannot pin weights.
        key = f"{name}#{self._generation}"
        return ResidentAdapter(name, self.base.provider, self.base.upstream_model,
                               self.base.max_tokens, adapter=key, factors=factors)

    @staticmethod
    def _validate(name):
        if not isinstance(name, str) or not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]*", name):
            raise AdapterError("Invalid adapter name.")

    def _read(self, path):
        # Only the operator writes this directory. Reject links escaping it,
        # including links to individual files inside an otherwise valid folder.
        directory = (self.root / path).resolve(strict=True)
        if not directory.is_relative_to(self.root) or not directory.is_dir():
            raise ValueError("invalid adapter directory")
        for filename in ("adapter_config.json", "adapter_model.safetensors"):
            file = directory / filename
            if file.is_symlink() or not file.is_file():
                raise ValueError("invalid adapter file")
        return load_adapter(self.runner.model, directory, base_name=self.runner.name)

    async def load(self, name, path, *, load_inplace=False):
        self._validate(name)
        if not isinstance(path, str) or not path.strip() or type(load_inplace) is not bool:
            raise AdapterError("Expected lora_path and an optional boolean load_inplace.")
        async with self._writer:
            exists = self.registry.find(name) is not None
            if exists and (not load_inplace or name not in self.runner.adapters):
                raise AdapterError("Model name already registered.", 409)
            # Stage on a worker. Failed or cancelled reads cannot remove a working alias.
            read = asyncio.create_task(asyncio.to_thread(self._read, path))
            try:
                factors = await asyncio.shield(read)
            except asyncio.CancelledError:
                # Keep the writer lock until the native read completes.
                await asyncio.gather(read, return_exceptions=True)
                raise
            except Exception as exc:
                raise AdapterError("Unable to load local LoRA adapter.") from exc
            snapshot = self._snapshot(name, factors)
            # No await between validation and publication on the serving loop.
            if exists:
                self.registry.unregister(name)
            self.registry.register(snapshot)
            self.runner.adapters[name] = factors
            return snapshot

    async def unload(self, name):
        self._validate(name)
        async with self._writer:
            if name == self.base.name:
                raise AdapterError("Cannot unload the base model.", 409)
            if name not in self.runner.adapters:
                raise AdapterError("Adapter not found.", 404)
            self.registry.unregister(name)
            del self.runner.adapters[name]
