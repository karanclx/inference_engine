# How this inference engine works

Start with [the offline example](examples/basic.py). Then follow a real request
through [the local example](examples/local.py). Both use the same engine.

## 1. What actually generates a token?

This repository owns orchestration. Ollama owns model execution. For a decoder
model like Llama, the runtime tokenizes the formatted input, processes the
prompt (prefill), and uses scores for possible next tokens to select one.
During decoding it repeats that prediction with the growing context. A
key/value cache lets attention reuse work for earlier tokens. Longer contexts
and more concurrent sequences consume more cache memory.

That distinction matters when measuring speed. A cold call may load model
weights before prefill even starts. For the smoke test, Llama 3 answered
“42” to “What is 17 plus 25? Reply with the number only.” It reported 24
input tokens and two generated tokens in about 23.8 seconds end to end.
Dividing two by 23.8 would give a misleading estimate of decode speed.
Measure warm runs separately and use the runtime's generation duration for
decode throughput. Tokens need not align with words.

## 2. Trace the request

1. [models.py](src/inference_engine/models.py) creates an InferenceRequest.
   Type hints guide editors but Python accepts wrong types at runtime. The
   checks reject blank text, fractional budgets and even True, which Python
   otherwise treats as an integer. Frozen fields prevent reassignment. A
   copied, read-only metadata map also isolates the request from later edits
   to the caller's dictionary. Use dict(request.metadata) when serializing.
2. [registry.py](src/inference_engine/registry.py) indexes ModelSpec objects
   by logical name. In the example, chat selects the ollama provider and
   llama3 upstream model. Changing the upstream ID leaves callers unchanged.
3. [engine.py](src/inference_engine/engine.py) checks the output budget.
   With a cap of 128, a request for 129 fails before any network call. An
   omitted limit becomes 128 via dataclasses.replace, preserving the original
   request and its ID. This limits requested output. Input context size needs
   separate checks using the runtime's tokenizer and chat template.
4. [provider.py](src/inference_engine/provider.py) defines a Protocol.
   An adapter needs an async generate method with the right signature.
   It can implement that interface without inheriting a base class.
5. [ollama.py](src/inference_engine/providers/ollama.py) sends the upstream
   name, prompt and generation options. It preserves a temperature of zero,
   requests one complete JSON reply and keeps metadata local. The caller
   owns the async HTTP client so many requests can reuse its connections.
   See the [generate API](https://docs.ollama.com/api/generate) and
   [model parameters](https://docs.ollama.com/modelfile).
6. ProviderResult validates text and counts. The engine attaches the logical
   model, provider, request ID and timings. Missing usage stays absent.
   A missing count and a measured zero have different meanings.

## 3. Why two limits?

A semaphore controls how many tasks enter generate. By itself it lets an
arbitrary number wait. A separate counter caps the sum of running and waiting
work. Checking and incrementing that counter has no intervening await, so
other tasks on the same event loop cannot slip between the operations.

Run `python examples/load.py`. With eight permits and 24 waiting slots,
32 requests fit. The first eight sleep for about 25 ms each concurrently.
Three more waves follow. Expected queue times cluster near 0, 25, 50 and
75 ms, plus scheduling overhead. The remaining 968 submissions fail fast.
The simulation creates all 1,000 caller tasks on purpose. In a real producer,
bound incoming work before allocating tasks or buffering large prompts.

* queue_ms measures elapsed time until the engine acquires a permit.
* latency_ms includes that wait and generation. Subtract queue_ms to estimate
  adapter time, including connection pool waits, networking and decoding.
* A high queue time means callers are waiting locally. A low queue time with
  high total latency directs investigation toward the adapter or runtime.

**Exercise.** Change the queue size in a scratch copy to zero and update the
expected completed count to eight. Predict the rejected count before running.
It should be 992. A larger queue absorbs a burst but cannot make the model
generate tokens faster.

## 4. Failure and cleanup

| Condition | Caller sees | What to do |
| --- | --- | --- |
| Invalid input or excessive output budget | ValueError | Correct the request |
| Unknown name | UnknownModelError | Check registry configuration |
| Admission full | EngineBusyError | Slow the producer or shed load |
| Deadline or client timeout | InferenceTimeoutError | Check queue and runtime timings |
| Missing adapter, malformed reply or upstream failure | ProviderError | Inspect the cause in trusted diagnostics |
| Caller cancels | asyncio.CancelledError | Allow cancellation to propagate |

Catch InferenceTimeoutError before its parent ProviderError. The timeout
surrounds both semaphore acquisition and generation. The semaphore context
returns a permit on exit and finally decrements the admission count, even
when a queued task is cancelled. Async deadlines rely on cooperative adapters.
Blocking CPU work on the event loop delays every task. Cancelling local I/O
also cannot guarantee that a remote server stopped generating. Automatic
retries could duplicate work or charges. A request ID alone gives no
idempotency guarantee. Keep chained tracebacks out of public responses.

Read [the engine tests](tests/test_engine.py) to see how events hold a provider
open while another request queues. [The HTTP tests](tests/test_ollama.py)
inspect the real serialized payload through an in-memory transport.

## 5. Scaling beyond one process

Start with one active generation per local model and measure warm latency,
throughput, rejection rate and memory as concurrency rises. Compare p50 and
p95 at a fixed prompt length and output budget. Choose the smallest concurrency
that meets throughput goals without exceeding the latency budget.

Four processes with eight permits apiece can send 32 simultaneous calls to
one shared runtime. Use a shared quota or partition capacity before scaling
workers. All models on one engine share its permits. Separate engines can
isolate slow providers if their budgets are coordinated. For a public service,
add authentication, input byte limits, per-user quotas and sanitized telemetry
at the HTTP boundary. Streaming would also require holding the permit until
the stream closes, including when a client disconnects.
