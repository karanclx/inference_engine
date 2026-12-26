"""Single-call chat protocol. Only the application can execute a function."""

import json
import re
from dataclasses import dataclass
from uuid import uuid4


class ToolError(ValueError):
    def __init__(self, message, param="tools"):
        super().__init__(message)
        self.param = param


def compact(value):
    try:
        return json.dumps(value, separators=(",", ":"), allow_nan=False)
    except (ValueError, RecursionError) as exc:
        raise ToolError("Invalid JSON in tool data.") from exc


def valid_name(name):
    return isinstance(name, str) and re.fullmatch(r"[a-zA-Z0-9_-]{1,64}", name)


@dataclass(frozen=True)
class ToolPlan:
    functions: dict
    auto: bool

    def instruction(self):
        rule = 'Return one JSON object {"name":"function_name","arguments":{...}}.'
        if self.auto:
            rule += ' If no tool is needed, return {"content":"your answer"}.'
        return rule + " Available functions: " + compact(list(self.functions.values()))

    def unpack(self, output, reason):
        """Never expose a partial argument object as an executable call."""
        if reason == "length":
            return "", None, reason
        if reason != "stop":
            raise ValueError("Unexpected tool generation result.")
        value = json.loads(output)
        if self.auto and set(value) == {"content"} and isinstance(value["content"], str):
            return value["content"], None, "stop"
        if (set(value) != {"name", "arguments"} or value["name"] not in self.functions
                or not isinstance(value["arguments"], dict)):
            raise ValueError("Invalid tool envelope.")
        function = dict(name=value["name"], arguments=compact(value["arguments"]))
        call = dict(id="call_" + uuid4().hex, type="function", function=function)
        return None, call, "tool_calls"


def parse_tools(body):
    tools = body.get("tools")
    selection = body.get("tool_choice")
    parallel = body.get("parallel_tool_calls")
    if parallel is not None and parallel is not False:
        raise ToolError("Only one tool call per turn is supported.", "parallel_tool_calls")
    if tools is None:
        if selection not in (None, "none"):
            raise ToolError("Tool selection requires tools.", "tool_choice")
        return None
    if not isinstance(tools, list) or not 1 <= len(tools) <= 16 or len(compact(tools)) > 16384:
        raise ToolError("Expected 1 to 16 tools within 16 KiB.")
    functions = {}
    for tool in tools:
        if (not isinstance(tool, dict) or set(tool) != {"type", "function"}
                or tool["type"] != "function" or not isinstance(tool["function"], dict)):
            raise ToolError("Expected a function tool.")
        spec = tool["function"]
        name = spec.get("name")
        if (set(spec) - {"name", "description", "parameters", "strict"} or not valid_name(name)
                or name in functions or not isinstance(spec.get("description", ""), str)
                or type(spec.get("strict", True)) is not bool):
            raise ToolError("Invalid or duplicate function declaration.")
        params = spec.get("parameters", {"type": "object", "properties": {}})
        if not isinstance(params, dict) or params.get("type") != "object":
            raise ToolError("Function parameters must be an object schema.")
        functions[name] = dict(name=name, description=spec.get("description", ""), parameters=params)
    if selection == "none":
        return None
    if isinstance(selection, dict):
        target = selection.get("function")
        if (set(selection) != {"type", "function"} or selection["type"] != "function"
                or not isinstance(target, dict) or set(target) != {"name"}
                or not valid_name(target["name"]) or target["name"] not in functions):
            raise ToolError("Choose a declared function by name.", "tool_choice")
        functions = {target["name"]: functions[target["name"]]}
    elif selection not in (None, "auto", "required"):
        raise ToolError("Unknown tool choice.", "tool_choice")
    return ToolPlan(functions, selection in (None, "auto"))


def tool_messages(messages, plan):
    """Adapt assistant calls and correlated tool results to text-only templates."""
    if not isinstance(messages, list) or not messages:
        raise ToolError("Expected chat messages.", "messages")
    output, seen = [], set()
    pending = None
    for raw in messages:
        if not isinstance(raw, dict):
            raise ToolError("Expected a message object.", "messages")
        msg = {k: v for k, v in raw.items() if v is not None}
        if pending is not None:
            call_id, function_name = pending
            if (set(msg) != {"role", "tool_call_id", "content"} or msg["role"] != "tool"
                    or msg["tool_call_id"] != call_id or not isinstance(msg["content"], str)):
                raise ToolError("Expected a matching tool result.", "messages")
            # IDs correlate the wire messages. Only the name and result belong
            # in the model's context, especially with a plain text template.
            result = compact({"name": function_name, "result": msg["content"]})
            output.append(dict(role="user", content="Tool result: " + result))
            pending = None
        elif msg.get("role") == "assistant" and "tool_calls" in msg:
            calls = msg["tool_calls"]
            if (set(msg) - {"role", "content", "tool_calls"} or not isinstance(calls, list)
                    or len(calls) != 1 or not isinstance(calls[0], dict)
                    or not isinstance(msg.get("content", ""), str)):
                raise ToolError("Expected one assistant function call.", "messages")
            call = calls[0]
            call_id = call.get("id")
            fn = call.get("function")
            if (not isinstance(call_id, str) or not call_id.strip() or call_id in seen
                    or call.get("type") != "function" or not isinstance(fn, dict)
                    or not valid_name(fn.get("name")) or not isinstance(fn.get("arguments"), str)):
                raise ToolError("Invalid assistant function call.", "messages")
            try:
                args = json.loads(fn["arguments"])
            except (ValueError, RecursionError):
                raise ToolError("Invalid historical arguments.", "messages") from None
            if not isinstance(args, dict):
                raise ToolError("Expected historical argument object.", "messages")
            seen.add(call_id)
            pending = (call_id, fn["name"])
            record = dict(name=fn["name"], arguments=args)
            output.append(dict(role="assistant", content=msg.get("content", "") + compact(record)))
        else:
            output.append(msg)
    if pending is not None:
        raise ToolError("Missing tool result.", "messages")
    if plan:
        if output[0].get("role") == "system" and isinstance(output[0].get("content"), str):
            output[0]["content"] += "\n" + plan.instruction()
        else:
            output.insert(0, dict(role="system", content=plan.instruction()))
    return output
