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
at the HTTP boundary.

## 6. Streaming inference

**Why build it now?** A buffered call hides when the first useful output
appears. For agent workflows, a client can render a partial answer, inspect
a prefix, or stop an unwanted generation. Only treat a complete validated
result as ready for downstream actions.

### Follow a single generation

1. [provider.py](src/inference_engine/provider.py) adds an optional
   StreamingProvider protocol. Existing generate-only adapters keep working
   with infer. A streaming adapter yields strings followed by a ProviderResult
   containing any last text and the finish reason. An adapter that silently
   ends early would make a network failure look like a complete answer, so
   the engine rejects missing terminal records.
2. [ollama.py](src/inference_engine/providers/ollama.py) uses HTTPX streaming.
   HTTP boundaries can split one JSON record or even a UTF-8 character.
   Read complete lines, parse each record, and preserve whitespace inside
   text. The last record can itself contain text. An error can also arrive
   after HTTP success. See [Ollama streaming](https://docs.ollama.com/api/streaming)
   and [generation fields](https://docs.ollama.com/api/generate).
3. [engine.py](src/inference_engine/engine.py) shares model resolution and
   admission between infer and stream. A producer task reads the adapter.
   Its deadline covers the semaphore wait, generation and blocked writes.
   Putting the timeout directly around a yield in the caller's task could
   cancel unrelated application work while the client renders a chunk.
4. The producer hands events to the reader via an asyncio queue of size one.
   At most one event waits in the queue and one more can be blocked on a write.
   This bounds the engine's read-ahead by event count. Transport buffers,
   individual record sizes and remote generation are independent. A stalled
   reader eventually hits the deadline and the engine frees its permit.
5. [models.py](src/inference_engine/models.py) defines StreamEvent. Append
   each delta exactly once, including the final one. Sending the full prefix
   each time would repeatedly copy earlier text. For N equal-sized chunks
   the cumulative representation transmits N(N+1)/2 units instead of N.
   The [vLLM output processor](https://docs.vllm.ai/en/v0.10.2/api/vllm/v1/engine/output_processor.html)
   can merge pending deltas. Our simpler queue pauses the producer instead.
6. [examples/stream.py](examples/stream.py) uses async with for ownership.
   Leaving the block cancels and awaits the producer, closes the adapter and
   releases the HTTP body. The client stays reusable. A completed provider
   releases the permit before terminal delivery. Early exit cannot guarantee
   that a remote GPU immediately stops. Always exit the context after a break.

### How to read the measurements

The [SGLang serving benchmark guide](https://github.com/sgl-project/sglang/blob/main/docs/docs/developer_guide/benchmark_and_profiling.mdx)
distinguishes first-token latency, time per output token and inter-token
latency. Our HTTP interface exposes decoded text and aggregate token counts,
so we can measure some quantities only approximately.

| Field | How to interpret it |
| --- | --- |
| queue_ms | Time from admission to obtaining a permit |
| elapsed_ms | Time from admission to the producer observing this record |
| first_text_ms | First nonempty text, including queueing. A proxy for TTFT |
| chunk_gap_ms | Gap between successive nonempty text records. Includes reader backpressure |
| tpot_ms | On completion, (elapsed_ms − first_text_ms) / (completion_tokens − 1) for at least two tokens |
| decode_tokens_per_second | Ollama eval_count × 1e9 / eval_duration when duration is positive |

Timing begins inside the producer after resolution. Application rendering and
the delay before the producer starts are outside this clock. Empty generations
have no first-text measurement. TPOT can include protocol overhead, terminal
metadata and buffering. The inverse of that estimate can differ from the
runtime decode rate. Exact inter-token timing needs per-token timestamps.

### Local experiment

Run twice with the same Ollama server and model.

```sh
python examples/stream.py --model llama3 "Explain KV caching in exactly two sentences."
```

| Run | First text | Total | Estimated TPOT | Runtime decode |
| --- | ---: | ---: | ---: | ---: |
| First | 2291 ms | 5705 ms | 48.09 ms | 22.01 tokens/s |
| Repeat | 124 ms | 3373 ms | 45.76 ms | 22.27 tokens/s |

Both reported 72 completion tokens in 71 visible chunks. Most of the change
occurred before first text. These two observations cannot separate model
loading from prompt reuse or establish steady-state performance. They test
delivery, not answer quality. For a controlled benchmark, separate warmup
from measurement and vary prompt reuse independently of input length.

**Exercise.** Run `python -m unittest discover -s tests -k stalled -v`.
Read [the test](tests/test_stream.py) and predict why the reader gets a
buffered delta followed by a timeout. The first write fits, the second
blocks, and the deadline closes the source while the first event is still
available. [HTTP tests](tests/test_ollama.py) also exercise partial Unicode
records, premature EOF, cancellation and connection cleanup.

## 7. Serving benchmarks

**Why this exists.** A single stream answers how soon you saw text once.
The burst demo checks overload behavior. Neither tells you how many requests
per second finish within a latency budget under sustained demand. Use the
[benchmark CLI](examples/benchmark.py) to compare scheduling changes under
the same workload before deciding which optimization to build.

### Method

The [runner](src/inference_engine/benchmark.py) uses a closed loop. At each
level it first runs serial warmups outside the timer. It then starts C workers
for N total requests. A worker consumes the full stream before submitting its
next request with a fresh ID. This bounds outstanding work and reuses the
engine and HTTP pool. Sample storage grows with N. There is no fixed arrival
rate. Slower service reduces offered load, so this experiment can understate
the latency of independently arriving traffic. Rejections also free workers
quickly. Always inspect the status counts.

The design draws on [SGLang serving workloads](https://github.com/sgl-project/sglang/blob/main/docs/docs/developer_guide/benchmark_and_profiling.mdx)
and [vLLM's goodput objectives](https://docs.vllm.ai/en/stable/cli/bench/serve/#goodput).
Both are references. Neither is required to run this experiment.

- Request throughput equals terminal successes divided by elapsed wall time.
  Summing individual latencies would double-count overlapping work.
- Goodput uses the same denominator. Count a success only when it delivers
  nonempty text by the first deadline and a terminal event by the total
  deadline. A length stop can qualify. This measures timeliness, not accuracy.
- Output tokens/s uses backend counts over the whole run, including queueing.
  Missing token counts make the aggregate unavailable. Echo has no tokenizer.
- Latency and first text are observed by the client, starting just before
  stream entry. Queue and estimated TPOT come from engine events. Only
  completed streams contribute to latency distributions. Failed attempts
  still consume wall time and are recorded separately in the JSON samples.
- Nearest-rank percentiles select sorted observation ceil(p × n) with ranks
  starting at one. For 12 successes P95 and P99 both equal the maximum.
  Treat these short runs as diagnostics. Gather many more samples and repeat
  in different orders before making tail-latency or capacity claims.

### Experiment on local Llama 3

Use the two Ollama commands in the [README](README.md#benchmark-streaming).
Each row used the same prime-number prompt, temperature zero, a 16-token
cap, one warmup and 12 measured attempts. The two-slot run used a separate
server session. Repeated prompts may benefit from caching. Targets were
500 ms to first text and 3000 ms total, chosen for illustration.

| Clients | Slots | Median queue | Median first text | Median total | Requests/s | Good/s | Met both |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 1 | 0.01 ms | 111 ms | 783 ms | 1.28 | 1.28 | 12/12 |
| 2 | 1 | 810 ms | 925 ms | 1636 ms | 1.22 | 0.10 | 1/12 |
| 2 | 2 | 0.01 ms | 770 ms | 1447 ms | 1.37 | 0.11 | 1/12 |

All 36 streams ended at the token cap. The second slot removed local
queueing while 11 of 12 still missed the first-text target. A permit only
authorizes another provider call. Runtime scheduling and GPU execution remain
outside the engine's control. Instrument the backend before attributing the
remaining wait to a specific cause.

**Exercise.** Recompute goodput from a saved JSON run with a 1000 ms
first-text target. Count samples with status ok, a defined first_text_ms
at most 1000 and latency_ms at most 3000, then divide by seconds. This
changes your definition of service quality without changing execution speed.

### What remains for an independent runtime

The existing library routes, bounds, streams and measures inference. Ollama
still owns tokenization, model weights, forward passes, sampling and cache
allocation. The next milestone is a small native backend with a reference
test comparing next-token logits and greedy token IDs. Then add incremental
KV caching and verify parity against full-prefix decoding. Finally schedule
multiple sequences per decode iteration, with explicit memory budgets and
cancellation tests. Production HTTP serving, authentication, multi-worker
limits and operations are a separate deployment track.
