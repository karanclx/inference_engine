"""Compare shared JSON constraints and function-specific schemas via the OpenAI SDK."""

import asyncio
import json
from statistics import median
from time import perf_counter

import openai
from aiohttp import web
from jsonschema import Draft202012Validator

from inference_engine.http_api import create_app
from inference_engine.server import arguments, build_engine
from inference_engine.tool_calling import parse_tools


def parameters(codes):
    return {"type": "object", "properties": {"code": {"type": "string", "enum": codes}},
            "required": ["code"], "additionalProperties": False}


CODES = {"airport_lookup": ["SFO", "JFK"], "stock_quote": ["IBM", "AMD"]}
TOOLS = [{"type": "function", "function": {"name": name, "parameters": parameters(codes)}}
         for name, codes in CODES.items()]
CASES = [(name, code) for name, codes in CODES.items() for code in codes]
SHARED = {"type": "object", "properties": {
    "name": {"type": "string", "enum": list(CODES)},
    "arguments": parameters([code for _, code in CASES]),
}, "required": ["name", "arguments"], "additionalProperties": False}


async def benchmark(client, model):
    instruction = parse_tools(dict(tools=TOOLS, tool_choice="required")).instruction()
    validators = {name: Draft202012Validator(parameters(codes)) for name, codes in CODES.items()}

    async def run(case, mode):
        name, code = case
        question = dict(role="user", content=f"Use {name} for {code}.")
        if mode == "tools":
            kwargs = dict(messages=[question], tools=TOOLS, tool_choice="required",
                          parallel_tool_calls=False)
        else:
            kwargs = dict(messages=[dict(role="system", content=instruction), question],
                          extra_body={"structured_outputs": {"json": SHARED}})
        result = await client.chat.completions.create(
            model=model, max_tokens=40, temperature=0, **kwargs)
        choice = result.choices[0]
        if mode == "tools":
            if choice.finish_reason != "tool_calls" or len(choice.message.tool_calls) != 1:
                raise AssertionError("missing function call")
            fn = choice.message.tool_calls[0].function
            selected, params = fn.name, json.loads(fn.arguments)
        else:
            obj = json.loads(choice.message.content)
            selected, params = obj["name"], obj["arguments"]
        valid = selected in validators and validators[selected].is_valid(params)
        if mode == "tools" and not valid:
            raise AssertionError("tool schema violation")
        return dict(valid=valid, correct=selected == name and params == {"code": code},
                    tokens=result.usage.completion_tokens, prompt=result.usage.prompt_tokens,
                    selected=selected, arguments=params)

    results = {}
    for level in (1, 4):
        samples = {"shared_json": [], "tools": []}
        examples = {}
        for trial in range(9):
            cases = [CASES[(trial + i) % len(CASES)] for i in range(level)]
            prompts = None
            for mode in (list(samples) if trial % 2 == 0 else list(reversed(samples))):
                start = perf_counter()
                rows = await asyncio.gather(*(run(case, mode) for case in cases))
                elapsed = perf_counter() - start
                counts = [row["prompt"] for row in rows]
                if prompts is not None and counts != prompts:
                    raise AssertionError("unequal input lengths")
                prompts = counts
                if trial:
                    examples[mode] = rows
                    samples[mode].append(dict(
                        wave_ms=elapsed * 1000,
                        **{key: sum(row[key] for row in rows) for key in ("tokens", "valid", "correct")},
                    ))
        results[level] = dict(
            summary={mode: dict(requests=level * len(rows),
                                median_wave_ms=median(row["wave_ms"] for row in rows),
                                **{k: sum(row[k] for row in rows) for k in ("tokens", "valid", "correct")})
                     for mode, rows in samples.items()}, last_wave=examples, samples=samples)
    return results


async def main(args):
    if args.echo or args.max_tokens < 40:
        raise ValueError("Use a checkpoint with at least 40 output tokens.")
    engine, model, tokenizer = build_engine(args)
    app = create_app(engine, model, tokenizer=tokenizer)
    server = web.AppRunner(app, handler_cancellation=True, access_log=None)
    await server.setup()
    try:
        await web.TCPSite(server, "127.0.0.1", 0).start()
        url = f"http://127.0.0.1:{server.addresses[0][1]}/v1"
        async with openai.AsyncOpenAI(api_key="local", base_url=url, max_retries=0) as client:
            results = await benchmark(client, model.name)
    finally:
        await server.cleanup()
    print(json.dumps(dict(baseline="20e7d49", config=vars(args), sdk=openai.__version__,
                          tools=TOOLS, results=results), indent=2))


if __name__ == "__main__":
    asyncio.run(main(arguments()))
