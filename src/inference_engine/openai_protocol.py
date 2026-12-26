"""OpenAI request validation and response shapes, independent of HTTP."""

import time
from dataclasses import dataclass, field
from uuid import uuid4

from inference_engine.text_generation import TextRequest, invalid_sampling_field, validate_choices
from inference_engine.tool_calling import ToolError, parse_tools, tool_messages


class APIError(Exception):
    def __init__(self, message, param=None, *, status=400, code="invalid_value"):
        super().__init__(message)
        self.status = status
        kind = {401: "authentication_error", 429: "rate_limit_error"}.get(status)
        self.payload = {"error": {
            "message": message, "param": param, "code": code,
            "type": kind or ("server_error" if status >= 500 else "invalid_request_error"),
        }}


def text(value, param):
    if not isinstance(value, str) or not value.strip():
        raise APIError("Expected a nonempty string.", param)
    try:
        value.encode("utf-8")
    except UnicodeError:
        raise APIError("Invalid Unicode.", param) from None
    return value


def chat_prompt(messages, tokenizer):
    if not isinstance(messages, list) or not messages:
        raise APIError("Expected a nonempty list of messages.", "messages")
    for message in messages:
        if not isinstance(message, dict) or set(message) != {"role", "content"}:
            raise APIError("Each message needs role and content only.", "messages")
        if message["role"] not in ("system", "user", "assistant"):
            raise APIError("Expected system, user or assistant.", "messages")
        text(message["content"], "messages")
    if getattr(tokenizer, "chat_template", None):
        try:
            prompt = tokenizer.apply_chat_template(
                messages, tokenize=False, add_generation_prompt=True
            )
        except Exception:
            raise APIError("Messages do not fit the model chat template.", "messages") from None
        return text(prompt, "messages"), False
    lines = [f"{m['role'].capitalize()}: {m['content']}" for m in messages]
    return "\n".join([*lines, "Assistant:"]), True


@dataclass(frozen=True)
class Completion:
    request: TextRequest
    chat: bool
    stream: bool
    include_usage: bool
    created: int = field(default_factory=lambda: int(time.time()))

    def response(self, content="", reason=None, counts=None, *, role=False, usage_only=False, tool=None):
        result = dict(id=self.request.request_id, created=self.created, model=self.request.model,
                      object="text_completion", choices=[])
        choice = dict(index=0, finish_reason=reason, logprobs=None)
        if self.chat:
            if self.stream:
                result["object"] = "chat.completion.chunk"
                choice["delta"] = {"role": "assistant"} if role else (
                    {"content": content} if content else {}
                )
            else:
                result["object"] = "chat.completion"
                choice["message"] = {"role": "assistant", "content": content}
        else:
            choice["text"] = content
        if tool:
            if self.stream:
                choice["delta"] = {"tool_calls": [dict(index=0, **tool)]}
            else:
                choice["message"] = {"role": "assistant", "content": None, "tool_calls": [tool]}
        if not usage_only:
            result["choices"].append(choice)
        if not self.stream or self.include_usage:
            result["usage"] = None
            if counts and "prompt_tokens" in counts and "completion_tokens" in counts:
                p, c = counts["prompt_tokens"], counts["completion_tokens"]
                result["usage"] = dict(prompt_tokens=p, completion_tokens=c, total_tokens=p + c)
        return result


def parse_completion(body, model, chat, tokenizer=None):
    if not isinstance(body, dict):
        raise APIError("Expected a JSON object.")
    allowed = {"model", "max_tokens", "stream", "stream_options", "temperature", "n", "user", "stop"}
    allowed.update({"top_k", "top_p", "seed", "structured_outputs", "response_format"})
    allowed.update({"messages", "max_completion_tokens"} if chat else {"prompt"})
    if chat:
        allowed.update({"tools", "tool_choice", "parallel_tool_calls"})
    for key, value in body.items():
        if key not in allowed and value is not None:
            raise APIError("Unsupported parameter.", key, code="unsupported_parameter")
    if text(body.get("model"), "model") != model.name:
        raise APIError("Model not found.", "model", status=404, code="model_not_found")
    if type(body.get("n", 1)) is not int or body.get("n", 1) != 1:
        raise APIError("Only n=1 is supported.", "n")
    stream = body.get("stream", False)
    if type(stream) is not bool:
        raise APIError("Expected a boolean.", "stream")
    options = body.get("stream_options")
    if options is not None and (not stream or not isinstance(options, dict)
                                or set(options) - {"include_usage"}
                                or type(options.get("include_usage", False)) is not bool):
        raise APIError("Use include_usage with stream=true.", "stream_options")
    if body.get("max_completion_tokens") is not None and body.get("max_tokens") is not None:
        raise APIError("Specify only one output limit.", "max_completion_tokens")
    field_name = "max_completion_tokens" if body.get("max_completion_tokens") is not None else "max_tokens"
    limit = body.get(field_name)
    if limit is None:
        limit = min(128, model.max_tokens)
    if type(limit) is not int or not 1 <= limit <= model.max_tokens:
        raise APIError(f"Expected an integer from 1 to {model.max_tokens}.", field_name)
    temperature = body.get("temperature")
    if temperature is not None and (type(temperature) not in (int, float) or not 0 <= temperature <= 2):
        raise APIError("Expected a temperature between 0 and 2.", "temperature")
    top_k = 0 if body.get("top_k") is None else body["top_k"]
    top_p = 1.0 if body.get("top_p") is None else body["top_p"]
    seed = body.get("seed")
    invalid = invalid_sampling_field(top_k, top_p, seed)
    if invalid:
        raise APIError({"top_k": "Expected a nonnegative integer.",
                        "top_p": "Expected a number in (0, 1].",
                        "seed": "Expected a signed 64-bit integer."}[invalid], invalid)
    if tokenizer is None and (top_k or top_p < 1 or seed is not None):
        field = "top_k" if top_k else "top_p" if top_p < 1 else "seed"
        raise APIError("Sampling controls require a local model.", field)
    stops = body.get("stop")
    if stops is None:
        stops = []
    elif isinstance(stops, str):
        stops = [stops]
    if (not isinstance(stops, list) or len(stops) > 4
            or any(not isinstance(s, str) or not 1 <= len(s) <= 256 for s in stops)):
        raise APIError("Expected up to four stop strings of 1 to 256 characters.", "stop")
    if stops and tokenizer is None:
        raise APIError("Stop strings require a local model.", "stop")
    choices, schema = output_constraints(body, stops, tokenizer)
    plan = None
    if chat:
        try:
            plan = parse_tools(body)
            messages = tool_messages(body.get("messages"), plan)
        except ToolError as exc:
            raise APIError(str(exc), exc.param) from None
        if plan and (tokenizer is None or stops or schema is not None or choices is not None):
            raise APIError("Use tools with a local model and no stop or output constraints.", "tools")
        prompt, special = chat_prompt(messages, tokenizer)
    else:
        prompt, special = text(body.get("prompt"), "prompt"), True
    request = TextRequest(
        model.name, prompt, max_tokens=limit, temperature=temperature, stop=tuple(stops),
        add_special_tokens=special, top_k=top_k, top_p=top_p, seed=seed, choices=choices,
        json_schema=schema, tool_plan=plan,
        request_id=("chatcmpl-" if chat else "cmpl-") + uuid4().hex,
    )
    return Completion(request, chat, stream, bool(options and options.get("include_usage")))


def output_constraints(body, stops, tokenizer):
    fmt = body.get("response_format")
    structure = body.get("structured_outputs")
    if fmt is None and structure is None:
        return None, None
    param = "response_format" if fmt is not None else "structured_outputs"
    if tokenizer is None:
        raise APIError("Structured output requires a local model.", param)
    if stops:
        raise APIError("Stop strings could truncate structured output.", "stop")
    if fmt is not None:
        if structure is not None:
            raise APIError("Specify only one output constraint.", param)
        if (not isinstance(fmt, dict) or set(fmt) != {"type", "json_schema"}
                or fmt["type"] != "json_schema"):
            raise APIError("Expected a JSON Schema response format.", param)
        spec = fmt["json_schema"]
        if (not isinstance(spec, dict) or set(spec) - {"name", "description", "schema", "strict"}
                or not isinstance(spec.get("name"), str) or not spec["name"].strip()
                or type(spec.get("strict", True)) is not bool):
            raise APIError("Expected a named JSON schema.", param)
        schema = spec.get("schema")
    elif isinstance(structure, dict) and set(structure) == {"choice"}:
        try:
            return validate_choices(structure["choice"]), None
        except ValueError as exc:
            raise APIError(str(exc), param) from None
    elif isinstance(structure, dict) and set(structure) == {"json"}:
        schema = structure["json"]
    else:
        raise APIError("Expected exactly one choice array or JSON schema.", param)
    if not isinstance(schema, dict):
        raise APIError("Expected a schema object.", param)
    return None, schema
