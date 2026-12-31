"""OpenAI-style text endpoints around a single resident inference engine."""

import asyncio
import hmac
import json
import time

from aiohttp import web

from inference_engine.errors import (
    AdmissionRejected, ChoiceError, EngineBusyError, InferenceTimeoutError, InvalidSchemaError, PromptLimitError, ProviderError,
)
from inference_engine.openai_protocol import APIError, parse_completion


def translate(exc):
    if isinstance(exc, APIError):
        return exc
    if isinstance(exc, AdmissionRejected):
        return APIError("Server under load. Retry later.", status=429, code="admission_" + exc.reason)
    if isinstance(exc, EngineBusyError):
        return APIError("Inference queue is full.", status=429, code="server_busy")
    if isinstance(exc, InferenceTimeoutError):
        return APIError("Inference timed out.", status=504, code="timeout")
    if isinstance(exc, ProviderError) and isinstance(exc.__cause__, InvalidSchemaError):
        return APIError("Invalid or unsupported JSON schema.", code="invalid_json_schema")
    if isinstance(exc, ProviderError) and isinstance(exc.__cause__, ChoiceError):
        return APIError("Choices must fit the output limit and round-trip through the tokenizer.",
                        "structured_outputs", code="invalid_choice")
    if isinstance(exc, ProviderError) and isinstance(exc.__cause__, PromptLimitError):
        return APIError("Input and output exceed the token budget.", code="context_length_exceeded")
    if isinstance(exc, web.HTTPException):
        return APIError(exc.reason, status=exc.status, code="http_error")
    return APIError("Inference failed.", status=500, code="server_error")


async def stream_response(http, engine, call):
    response = web.StreamResponse(headers={
        "Content-Type": "text/event-stream; charset=utf-8",
        "Cache-Control": "no-cache", "X-Accel-Buffering": "no",
        "X-Request-ID": call.request.request_id,
    })

    async def send(data):
        await response.write(("data: " + json.dumps(data, allow_nan=False) + "\n\n").encode())

    plan = call.request.tool_plan
    fragments = []
    async with engine.stream(call.request) as events:
        # Admission and first-forward failures must still be ordinary HTTP errors.
        event = await anext(events)
        await response.prepare(http)
        try:
            if call.chat:
                await send(call.response(role=True))
            while True:
                if plan:
                    # Hold the private envelope until the provider validates the final JSON.
                    fragments.append(event.delta)
                elif event.delta:
                    await send(call.response(event.delta))
                if event.done:
                    reason = event.finish_reason
                    if plan:
                        content, tool, reason = plan.unpack("".join(fragments), reason)
                        if tool or content:
                            await send(call.response(content, tool=tool))
                    await send(call.response(reason=reason))
                    if call.include_usage:
                        await send(call.response(counts=event.usage, usage_only=True))
                    break
                event = await anext(events)
        except ConnectionError:
            raise
        except Exception as exc:
            await send(translate(exc).payload)
        await response.write(b"data: [DONE]\n\n")
    return response


def create_app(engine, model, *, tokenizer=None, api_key=None, admin_key=None):
    """Serve the base and its live aliases. Enable handler cancellation when hosting."""
    created = int(time.time())
    runtime = engine.lora_runtime
    if runtime and (not admin_key or not admin_key.strip() or admin_key == api_key):
        raise ValueError("Runtime LoRA requires a separate INFERENCE_LORA_ADMIN_KEY")

    def visible(spec):
        return spec is not None and (spec.name == model.name or (
            spec.adapter is not None and spec.provider == model.provider
            and spec.upstream_model == model.upstream_model))

    def info(name):
        return dict(id=name, object="model", created=created, owned_by="local")

    expected = f"Bearer {api_key}".encode() if api_key else None

    @web.middleware
    async def guard(request, handler):
        try:
            key = None if handler is manage else expected
            if key and request.path != "/health":
                supplied = request.headers.get("Authorization", "").encode()
                if not hmac.compare_digest(supplied, key):
                    raise APIError("Invalid API key.", status=401, code="invalid_api_key")
            return await handler(request)
        except ConnectionError:
            raise
        except Exception as exc:
            error = translate(exc)
            headers = {}
            if isinstance(exc, (EngineBusyError, AdmissionRejected)):
                headers["Retry-After"] = str(getattr(exc, "retry_after", 1))
            return web.json_response(error.payload, status=error.status, headers=headers)

    async def health(request):
        return web.json_response({"status": "ok"})

    async def models(request):
        data = [info(spec.name) for spec in engine.models if visible(spec)]
        return web.json_response({"object": "list", "data": data})

    async def retrieve(request):
        name = request.match_info["name"]
        if not visible(engine.find_model(name)):
            raise APIError("Model not found.", "model", status=404, code="model_not_found")
        return web.json_response(info(name))

    async def read_json(request):
        if request.content_type != "application/json":
            raise APIError("Expected application/json.", status=415, code="invalid_content_type")
        try:
            return json.loads((await request.read()).decode("utf-8"))
        except (ValueError, RecursionError):
            raise APIError("Malformed JSON.", code="invalid_json") from None

    async def manage(request):
        from inference_engine.lora_runtime import AdapterError

        supplied = request.headers.get("Authorization", "").encode()
        if not hmac.compare_digest(supplied, f"Bearer {admin_key}".encode()):
            raise APIError("Invalid administrator key.", status=401, code="invalid_api_key")
        body = await read_json(request)
        load = request.path == "/v1/load_lora_adapter"
        allowed = {"lora_name", "lora_path", "load_inplace"} if load else {"lora_name"}
        if not isinstance(body, dict) or body.keys() - allowed:
            raise APIError("Invalid adapter request.")
        name = body.get("lora_name")
        try:
            if load:
                await runtime.load(name, body.get("lora_path"),
                                   load_inplace=body.get("load_inplace", False))
            else:
                await runtime.unload(name)
        except AdapterError as exc:
            raise APIError(str(exc), status=exc.status, code="adapter_error") from None
        return web.json_response({"lora_name": name, "loaded": load})

    async def complete(request):
        body = await read_json(request)
        name = body.get("model") if isinstance(body, dict) else None
        spec = engine.find_model(name) if isinstance(name, str) else None
        selected = spec if visible(spec) else model
        call = await asyncio.to_thread(parse_completion, body, selected,
                                       request.path == "/v1/chat/completions", tokenizer)
        # Parsing can yield while another task replaces or removes the alias.
        if runtime and engine.find_model(selected.name) is not selected:
            raise APIError("Adapter changed during parsing. Retry.", "model", status=409)
        if call.stream:
            return await stream_response(request, engine, call)
        result = await engine.infer(call.request)
        content, tool, reason = result.output, None, result.finish_reason
        if call.request.tool_plan:
            content, tool, reason = call.request.tool_plan.unpack(content, reason)
        return web.json_response(call.response(content, reason, result.usage, tool=tool),
                                 headers={"X-Request-ID": result.request_id})

    app = web.Application(middlewares=[guard], client_max_size=1024 * 1024)
    app.add_routes([
        web.get("/health", health),
        web.get("/v1/models", models),
        web.get("/v1/models/{name:.+}", retrieve),
        web.post("/v1/completions", complete),
        web.post("/v1/chat/completions", complete),
    ])
    if runtime:
        app.router.add_post("/v1/load_lora_adapter", manage)
        app.router.add_post("/v1/unload_lora_adapter", manage)
    if engine.metrics is not None:
        from prometheus_client import CONTENT_TYPE_LATEST

        registry = engine.metrics

        async def metrics(request):
            return web.Response(body=registry.render(), headers={"Content-Type": CONTENT_TYPE_LATEST})

        app.router.add_get("/metrics", metrics)
    return app
