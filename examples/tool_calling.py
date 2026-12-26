"""Execute a single allowlisted local lookup and return its result to chat."""

import json
import os

from openai import OpenAI


def airport_lookup(code):
    return {"SFO": "San Francisco International Airport"}[code]


def main(client):
    tool = {
        "type": "function",
        "function": {
            "name": "airport_lookup",
            "description": "Look up the name of an airport by code.",
            "parameters": {
                "type": "object",
                "properties": {"code": {"type": "string", "enum": ["SFO"]}},
                "required": ["code"], "additionalProperties": False,
            },
        },
    }
    messages = [{"role": "user", "content": "What airport is SFO? Use airport_lookup."}]
    first = client.chat.completions.create(
        model="local", messages=messages, tools=[tool], max_tokens=48,
        tool_choice={"type": "function", "function": {"name": "airport_lookup"}},
    ).choices[0]
    if first.finish_reason != "tool_calls" or len(first.message.tool_calls) != 1:
        raise RuntimeError("Expected one complete call.")
    call = first.message.tool_calls[0]
    args = json.loads(call.function.arguments)
    if call.function.name != "airport_lookup" or args != {"code": "SFO"}:
        raise ValueError("Request outside the allowed lookup.")
    result = airport_lookup(**args)
    print("Local lookup returned", result)
    messages.append(first.message)
    messages.append({"role": "tool", "tool_call_id": call.id, "content": result})
    second = client.chat.completions.create(
        model="local", messages=messages, tools=[tool], tool_choice="none", max_tokens=32,
    )
    print("Model reply", second.choices[0].message.content)


if __name__ == "__main__":
    with OpenAI(base_url="http://127.0.0.1:8000/v1", api_key=os.getenv("INFERENCE_API_KEY") or "local") as sdk:
        main(sdk)
