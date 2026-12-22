"""Exercise the entire engine without a network or model weights."""

import asyncio

from inference_engine import InferenceEngine, InferenceRequest, ModelRegistry, ModelSpec
from inference_engine.providers.echo import EchoProvider


async def main() -> None:
    registry = ModelRegistry([ModelSpec("demo", "local", "echo")])
    engine = InferenceEngine(registry, {"local": EchoProvider()})
    response = await engine.infer(InferenceRequest("demo", "Hello, world!"))
    print(response.output)


if __name__ == "__main__":
    asyncio.run(main())
