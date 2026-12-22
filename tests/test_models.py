import unittest

from inference_engine import InferenceRequest, ModelRegistry, ModelSpec
from inference_engine.errors import UnknownModelError


class ModelTests(unittest.TestCase):
    def test_registry(self):
        model = ModelSpec("chat", "local", "llama3")
        registry = ModelRegistry([model])
        self.assertIs(registry.get("chat"), model)
        self.assertEqual(registry.names(), ("chat",))
        with self.assertRaises(UnknownModelError):
            registry.get("missing")
        with self.assertRaises(ValueError):
            ModelRegistry([model, model])

    def test_limits(self):
        for value in (False, True, 1.5, 0, -1, "3"):
            with self.subTest(value=value), self.assertRaises(ValueError):
                InferenceRequest("demo", "hello", max_tokens=value)
            with self.assertRaises(ValueError):
                ModelSpec("demo", "local", "echo", value)

    def test_invalid_fields(self):
        for key, value in [
            ("model", None), ("prompt", " "), ("request_id", ""),
            ("metadata", {"key": 1}), ("temperature", True),
            ("temperature", float("nan")), ("temperature", 2.1),
        ]:
            with self.subTest(key=key, value=value), self.assertRaises(ValueError):
                InferenceRequest(**{"model": "demo", "prompt": "hello", key: value})

    def test_metadata_snapshot(self):
        tags = {"source": "test"}
        request = InferenceRequest("demo", "hello", metadata=tags)
        tags.clear()
        self.assertEqual(request.metadata["source"], "test")
        with self.assertRaises(TypeError):
            request.metadata["source"] = "changed"
