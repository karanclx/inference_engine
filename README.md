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

## Benchmark streaming

```sh
python examples/benchmark.py --requests 100 --concurrency 1 2 4
python examples/benchmark.py --model llama3 --max-tokens 16 --requests 12 --concurrency 1 2
python examples/benchmark.py --model llama3 --max-tokens 16 --requests 12 --concurrency 2 --slots 2 --json > run.json
```

The first command uses offline Echo. The others require Ollama. Each client
sends another request as soon as its last one finishes. Change client count
with `--concurrency`, engine capacity with `--slots` and waiting capacity
with `--queue`. One serial warmup per level is excluded by default.

Goodput counts successful streams per second that meet both latency targets.
Set them with `--first-ms` and `--total-ms` (defaults 500 and 3000).
Inspect finish reasons for truncation. JSON exports include settings and
samples without prompt or response text. Save your prompt separately to
repeat a custom workload. See [benchmark design and results](NOTES.md#7-serving-benchmarks).

## Run the native PyTorch backend

This optional backend runs a decoder-only model in the Python process.
It uses a raw completion prompt. No Ollama server is required.

```sh
python -m pip install -e '.[pytorch]'
python examples/pytorch.py "The planets of the solar system are" --max-tokens 32
python examples/pytorch.py "The planets of the solar system are" --device mps --offline
python examples/verify_pytorch.py --offline --device mps
python -m unittest discover -s tests -p test_pytorch.py -v
```

The first run downloads the [SmolLM2-135M base checkpoint](https://huggingface.co/HuggingFaceTB/SmolLM2-135M).
Use `--offline` with cached files or `--model /path/to/checkpoint` for local
weights. The loader requires safetensors, a fast tokenizer and a supported
decoder-only architecture. CPU is the default. Use MPS on supported Macs.
CUDA is selectable with a compatible PyTorch installation.

Temperature defaults to greedy decoding. Use `--temperature 0.7` to sample
or `--no-cache` to recompute the prefix at each step. The existing benchmark
accepts `--torch-model HuggingFaceTB/SmolLM2-135M`. See the [implementation
notes and controlled comparison](NOTES.md#8-native-pytorch-decoding).

## Run the transformer built from scratch

Install the `pytorch` extra above. The default checkpoint is SmolLM2-135M.
Omit `--offline` on the first run if you need to download it. Use CPU by
default or append `--device mps` on Apple Silicon.

```sh
python examples/pytorch.py --scratch --offline --max-tokens 16 "The sequence of prime numbers begins with 2, 3, 5,"
python examples/verify_llama.py --offline
python examples/benchmark.py --torch-model HuggingFaceTB/SmolLM2-135M --scratch --offline --requests 8 --concurrency 1 2 --slots 2
```

With `--scratch`, our PyTorch modules run every transformer layer and own the
KV tensors. The tokenizer still comes from Transformers. Omit `--scratch` for
the existing Hugging Face implementation. Both support `--no-cache`.

The verifier loads both models at once and compares all decoder blocks,
prefill and cached logits, greedy IDs and decoded text. The scratch path
targets single-file, dense, bias-free Llama safetensors with standard
split-half RoPE and unpadded inputs. See [architecture and measured errors](NOTES.md#9-the-llama-decoder).

## Preallocate the scratch KV cache

With the PyTorch extra installed and SmolLM2-135M cached, run these commands
on Apple Silicon. Replace `mps` with `cpu` to compare on CPU.

```sh
python examples/pytorch.py --scratch --preallocate --offline --device mps "The planets are"
python examples/verify_llama.py --preallocate --offline --device mps
python examples/benchmark_kv.py --offline --device mps --lengths 32 512 2048 --steps 64 --repeats 4
```

The paired benchmark runs both cache modes automatically and emits JSON.
For the streaming workload, add `--scratch --preallocate` to a
`--torch-model` run of `examples/benchmark.py`. Omit `--preallocate` to
use the original growing cache. Preallocation reserves the full request
budget upfront and can cost more for short generations. See the
[design and timings](NOTES.md#10-preallocated-kv-storage).

## Batch concurrent requests

With the PyTorch extra installed and SmolLM2-135M cached, compare four
different prompts, run a load test, or reproduce the paired benchmark.

```sh
python examples/batch.py --offline --device mps
python examples/benchmark.py --torch-model HuggingFaceTB/SmolLM2-135M --scratch --preallocate --offline --device mps --slots 4 --concurrency 1 4 --batch-size 4 --batch-wait-ms 2 --batch-tokens 8192
python examples/benchmark_batch.py --offline --device mps
```

Use `--device cpu` for CPU. Omit `--offline` to download missing weights.
Omit `--batch-size` from the load test to run the original provider.
Set the engine's concurrency limit to at least the desired batch size.
The paired benchmark loads one model and compares both providers automatically.

```python
from inference_engine import InferenceEngine, ModelRegistry, ModelSpec
from inference_engine.providers.batched import DynamicBatchProvider
from inference_engine.torch_runner import TorchRunner

model = "HuggingFaceTB/SmolLM2-135M"
runner = TorchRunner.load(model, scratch=True, preallocate=True)
provider = DynamicBatchProvider(runner, max_batch_size=4, wait_ms=2)
engine = InferenceEngine(
    ModelRegistry([ModelSpec("chat", "local", model, 128)]),
    {"local": provider}, max_concurrency=4,
)
```

Use the same `infer` and `stream` interfaces. Share one provider per runner
and event loop. See [scheduling and performance](NOTES.md#11-dynamic-batching).

## Refill rows during generation

Use continuous batching when queued requests have different output lengths.
Install the PyTorch extra and cache the SmolLM2 checkpoint as above. The
first example starts two requests, submits two more after the first stream
starts and verifies every result against independent decoding.

```sh
python examples/continuous.py --offline --device mps
python examples/benchmark_continuous.py --offline --device mps --wait-ms 10
python examples/benchmark.py --torch-model HuggingFaceTB/SmolLM2-135M --offline --scratch --preallocate --continuous --batch-size 4 --slots 8 --concurrency 8 --requests 16 --device mps
```

Replace `mps` with `cpu` to run on CPU. In the Python example above, use
`ContinuousBatchProvider` from `inference_engine.providers.continuous` in
place of `DynamicBatchProvider`. Both support streaming and buffered calls.
Set engine concurrency above the model batch size so the scheduler can see
waiting work. Omitting `--continuous` keeps the existing dynamic scheduler.

[Design, memory costs and results](NOTES.md#12-continuous-batching)

## Paged KV cache and PagedAttention

Enable paging on the scratch continuous provider with
`ContinuousBatchProvider(runner, max_batch_size=4, page_size=16, max_batch_tokens=256)`.
The pool reserves memory at construction. Choose a token budget divisible by
the page size. Omitting the budget uses the model context length. Omitting
the page size keeps dense continuous batching.

With the PyTorch extra and checkpoint cached, run the mixed-prompt check,
then compare dense and paged continuous decoding on short and longer prompts.

```sh
python examples/continuous.py --offline --device mps --page-size 16 --batch-tokens 256
python examples/benchmark_continuous.py --offline --device mps --wait-ms 10 --page-size 16 --batch-tokens 256
python examples/benchmark_continuous.py --offline --device mps --wait-ms 10 --page-size 16 --batch-tokens 1024 --prompt-repeats 16
python -m unittest discover -s tests
```

Use `--device cpu` on CPU. The general serving benchmark also accepts
`--page-size 16 --batch-tokens 256` with `--continuous`. Paging eliminates
KV copies when rows change. Throughput varies by device and context length.
See [implementation and results](NOTES.md#13-paged-kv-cache-and-pagedattention).
