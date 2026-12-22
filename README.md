# Inference Engine

An async Python 3.11+ library for routing text generation to a model runtime.
The core has no runtime dependencies. Echo runs offline, and the optional
Ollama adapter runs a model you already have installed locally.

## Start offline

```sh
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -e .
python examples/basic.py
python examples/load.py
```

The first example prints `Echo: Hello, world!`. The second simulates 1,000
simultaneous submissions with eight active slots and 24 waiting slots.
It should complete 32 and reject 968. It uses no model or network.

## Generate text locally

With Ollama running on 127.0.0.1:11434, choose an installed model from
`ollama list`. If needed, run `ollama serve` in another terminal first.

```sh
python -m pip install -e '.[ollama]'
python examples/local.py --model llama3 "Explain a semaphore in one sentence."
```

The example prints text, finish reason, available token counts and elapsed
milliseconds. It disables environment proxies and uses a 120-second deadline
to allow for cold starts. Only use a trusted runtime for private prompts.

## Stream a response

Run the first command offline, or the second with a local Ollama model.

```sh
python examples/stream.py "Hello"
python examples/stream.py --model llama3 "Explain attention KV caching in a transformer."
```

Text arrives on stdout as it becomes available. Timing and usage go to
stderr. Missing backend metrics display as `n/a`. A text chunk can contain
multiple tokens. See [stream timing and cleanup](NOTES.md#6-streaming-inference).

## Use the library

```python
from inference_engine import InferenceEngine, InferenceRequest, ModelRegistry, ModelSpec
from inference_engine.providers.echo import EchoProvider

registry = ModelRegistry([ModelSpec("demo", "local", "echo", max_tokens=128)])
engine = InferenceEngine(
    registry, {"local": EchoProvider()},
    max_concurrency=4, max_queue_size=8, timeout_seconds=10,
)

async def complete(prompt: str) -> str:
    result = await engine.infer(InferenceRequest("demo", prompt, max_tokens=32))
    return result.output
```

Share one engine per event loop. The defaults allow 100 active and 100
waiting requests per engine with a 60-second shared deadline. Tune them for
your runtime. A zero queue rejects additional work immediately when busy.

Both built-in providers also support incremental generation. Keep the
context manager around the loop so a break closes the underlying stream.

```python
async def display(prompt: str) -> None:
    async with engine.stream(InferenceRequest("demo", prompt)) as events:
        async for event in events:
            print(event.delta, end="", flush=True)
            if event.done:
                print(f"\nFirst text in {event.first_text_ms} ms")
```

Only a terminal event confirms success. An error after some text was
delivered leaves partial output. Catch engine errors around the whole block.

## Verify

```sh
python -m unittest discover -s tests -v
```

Install the Ollama extra for the adapter tests. They use mock HTTP responses
and require no running server. See the [technical walkthrough](NOTES.md) for
design decisions, failure handling, tuning exercises and deployment limits.
