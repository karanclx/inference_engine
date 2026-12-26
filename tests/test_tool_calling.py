"""Function selection, argument constraints and OpenAI chat history."""

import json
import unittest
from importlib.util import find_spec
from unittest.mock import Mock

from inference_engine.models import ModelSpec
from inference_engine.openai_protocol import APIError, parse_completion

TOOLS = [
    {"type": "function", "function": {
        "name": name, "parameters": {
            "type": "object", "properties": {"code": {"type": "string", "enum": [code]}},
            "required": ["code"], "additionalProperties": False,
        },
    }}
    for name, code in (("airport", "SFO"), ("stock", "IBM"))
]
USER = {"role": "user", "content": "Check SFO."}
NAMED = {"type": "function", "function": {"name": "airport"}}


def parse(**options):
    body = {"model": "local", "messages": [USER], "tools": TOOLS, **options}
    return parse_completion(body, ModelSpec("local", "native", "tiny", 64),
                            True, Mock(chat_template=None))


class ToolTests(unittest.TestCase):
    def test_modes_and_auto_text(self):
        auto = parse().request.tool_plan
        self.assertTrue(auto.auto)
        self.assertEqual(auto.unpack('{"content":"hello"}', "stop"), ("hello", None, "stop"))
        required = parse(tool_choice="required").request.tool_plan
        self.assertFalse(required.auto)
        with self.assertRaises(ValueError):
            required.unpack('{"content":"hello"}', "stop")
        self.assertEqual(set(parse(tool_choice=NAMED).request.tool_plan.functions), {"airport"})
        plain = parse(tool_choice="none").request
        self.assertIsNone(plain.tool_plan)
        self.assertNotIn("Available functions", plain.prompt)

    def test_reject_invalid_requests(self):
        for change in (dict(tools=[]), dict(tools=TOOLS * 2), dict(tools=[{"type": "custom"}]),
                       dict(tools=[{"type": "function", "function": {"name": "a b"}}]),
                       dict(tools=None, tool_choice="required"), dict(tool_choice="any"),
                       dict(tool_choice={"type": "function", "function": {"name": "unknown"}}),
                       dict(parallel_tool_calls=True), dict(stop="}"),
                       dict(structured_outputs={"choice": ["ok"]})):
            with self.subTest(change=change), self.assertRaises(APIError):
                parse(**change)

    def test_call_history_is_correlated_without_exposing_ids_to_model(self):
        plan = parse().request.tool_plan
        value = '{"name":"airport","arguments":{"code":"SFO"}}'
        _, call, reason = plan.unpack(value, "stop")
        self.assertEqual(reason, "tool_calls")
        self.assertEqual(json.loads(call["function"]["arguments"]), {"code": "SFO"})
        assistant = {"role": "assistant", "tool_calls": [call], "content": None}
        result = {"role": "tool", "tool_call_id": call["id"], "content": "San Francisco"}
        history = [USER, assistant, result]
        prompt = parse(messages=history, tools=None).request.prompt
        self.assertIn("San Francisco", prompt)
        self.assertIn("airport", prompt)
        self.assertNotIn(call["id"], prompt)
        for broken in ([USER, result], history[:-1], history + [assistant, result],
                       [USER, assistant, dict(result, tool_call_id="wrong")]):
            with self.assertRaises(APIError):
                parse(messages=broken)

    def test_incomplete_call_is_never_exposed(self):
        plan = parse().request.tool_plan
        self.assertEqual(plan.unpack('{"name":', "length"), ("", None, "length"))

    @unittest.skipUnless(find_spec("xgrammar"), "install pytorch extra")
    def test_name_selects_argument_schema(self):
        from jsonschema import Draft202012Validator
        from inference_engine.json_schema import tool_schema

        validator = Draft202012Validator(tool_schema(parse(tool_choice="required").request.tool_plan))
        self.assertTrue(validator.is_valid(dict(name="airport", arguments={"code": "SFO"})))
        self.assertFalse(validator.is_valid(dict(name="airport", arguments={"code": "IBM"})))
        self.assertFalse(validator.is_valid(dict(name="airport", arguments={})))
        self.assertFalse(validator.is_valid(dict(content="hello")))
