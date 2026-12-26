"""Bounded schema profile and per-provider XGrammar compilation."""

import json
from threading import Lock

import numpy as np
import xgrammar as xgr
from jsonschema import Draft202012Validator
from jsonschema.exceptions import SchemaError

from inference_engine.errors import InvalidSchemaError
from inference_engine.tool_calling import ToolPlan


def checked_schema(schema):
    """Accept a documented subset. Never silently discard a validation keyword."""
    try:
        raw = json.dumps(schema, ensure_ascii=False, allow_nan=False).encode()
        if len(raw) > 16384:
            raise InvalidSchemaError("Schema exceeds 16 KiB.")
        schema = json.loads(raw)
    except (ValueError, TypeError, RecursionError) as exc:
        raise InvalidSchemaError("Invalid schema document.") from exc
    if not isinstance(schema, dict) or schema.get("type") not in ("object", "array"):
        raise InvalidSchemaError("Expected an object or array schema.")
    remaining = 128

    def visit(node, depth):
        nonlocal remaining
        remaining -= 1
        if not isinstance(node, dict) or depth > 8 or remaining < 0:
            raise InvalidSchemaError("Invalid or overly complex schema.")
        allowed = {"type", "title", "description"}
        kind = node.get("type")
        if kind == "object":
            allowed.update(("properties", "required", "additionalProperties"))
            props = node.get("properties", {})
            required = node.get("required", [])
            if (not isinstance(props, dict) or not isinstance(required, list)
                    or any(not isinstance(k, str) or k not in props for k in required)
                    or node.get("additionalProperties", False) is not False):
                raise InvalidSchemaError("Invalid object fields.")
            for sub in props.values():
                visit(sub, depth + 1)
        elif kind == "array":
            allowed.update(("items", "minItems", "maxItems"))
            low, high = node.get("minItems", 0), node.get("maxItems", 256)
            if type(low) is not int or type(high) is not int or not 0 <= low <= high <= 256:
                raise InvalidSchemaError("Invalid array bounds.")
            visit(node.get("items"), depth + 1)
        elif kind == "string":
            allowed.add("enum")
            if "enum" in node:
                enum = node["enum"]
                if (not isinstance(enum, list) or not 1 <= len(enum) <= 128
                        or any(not isinstance(v, str) for v in enum)):
                    raise InvalidSchemaError("Invalid string enum.")
        elif kind not in ("integer", "number", "boolean", "null"):
            raise InvalidSchemaError("Unsupported type.")
        if node.keys() - allowed:
            raise InvalidSchemaError("Unsupported schema keyword.")

    visit(schema, 1)
    try:
        Draft202012Validator.check_schema(schema)
    except SchemaError as exc:
        raise InvalidSchemaError("Invalid JSON Schema.") from exc
    return schema


def tool_schema(plan):
    """Bind each name to its own argument grammar. Only we construct the union."""
    def record(fields):
        return {"type": "object", "properties": fields, "required": list(fields),
                "additionalProperties": False}

    branches = [record({"name": {"type": "string", "enum": [name]},
                        "arguments": checked_schema(spec["parameters"])})
                for name, spec in plan.functions.items()]
    if plan.auto:
        branches.append(record({"content": {"type": "string"}}))
    return branches[0] if len(branches) == 1 else {"anyOf": branches}


class SchemaCompiler:
    """Share compiled grammars, never matcher state, across one tokenizer's jobs."""

    def __init__(self, runner):
        self.vocab = runner.model.config.vocab_size
        self.special = set(runner.tokenizer.all_special_ids) | runner.eos
        info = xgr.TokenizerInfo.from_huggingface(
            runner.tokenizer, vocab_size=self.vocab, stop_token_ids=sorted(runner.eos)
        )
        self.compiler = xgr.GrammarCompiler(info, max_threads=2, cache_limit_bytes=32 << 20)
        self.lock = Lock()

    def cursor(self, schema):
        schema = tool_schema(schema) if isinstance(schema, ToolPlan) else checked_schema(schema)
        try:
            with self.lock:
                grammar = self.compiler.compile_json_schema(
                    schema, any_whitespace=False, separators=(",", ":"), strict_mode=True
                )
        except (RuntimeError, ValueError) as exc:
            raise InvalidSchemaError("Schema compilation failed.") from exc
        return SchemaCursor(grammar, self.vocab, self.special, Draft202012Validator(schema))


class SchemaCursor:
    def __init__(self, grammar, vocab, special, validator):
        self.matcher = xgr.GrammarMatcher(grammar, terminate_without_stop_token=True)
        self.mask = xgr.allocate_token_bitmask(1, vocab)
        self.vocab = vocab
        self.excluded = [i for i in special if isinstance(i, int) and 0 <= i < vocab]
        self.validator = validator

    def advance(self, logits, sampler):
        self.matcher.fill_next_token_bitmask(self.mask)
        # One bit per vocabulary ID, least significant bit first, padded to 32.
        legal = np.unpackbits(self.mask.numpy().view(np.uint8), bitorder="little")[:self.vocab]
        legal[self.excluded] = 0
        ids = np.flatnonzero(legal)
        if not len(ids):
            raise RuntimeError("No legal token for this grammar state.")
        token = int(ids[0])
        if len(ids) > 1:
            scores = logits.cpu()[ids]
            index = sampler.draw(scores) if sampler else scores.argmax().item()
            token = int(ids[index])
        if not self.matcher.accept_token(token):
            raise RuntimeError("Grammar matcher rejected a selected token.")
        return token, self.matcher.is_terminated()

    def validate(self, text):
        self.validator.validate(json.loads(text))
