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

## 8. Native PyTorch decoding

**Why build a runner?** The Ollama adapter sees text after the runtime has
already chosen tokens. To investigate a sampling bug, change attention state
or compare decoding strategies, we need direct access to token IDs, logits
and the cache. The native path keeps the serving API and moves those decisions
into this repository.

### Trace one request

1. [TorchRunner.load](src/inference_engine/torch_runner.py) loads a fast tokenizer
   and safetensors weights once. Transformers provides the model layers and
   cache implementation. We use evaluation mode and FP32 as a numerical baseline.
   The native examples run raw text completion, without a chat template.
2. The engine resolves the logical model and caps the requested output.
   [PyTorchProvider](src/inference_engine/providers/pytorch.py) checks that the
   loaded checkpoint matches the registry. The runner tokenizes the prompt and
   rejects a prompt plus output budget beyond max_position_embeddings.
3. For a prompt of P tokens, prefill evaluates input IDs shaped [1, P].
   The final vocabulary row scores the first continuation token. On supporting
   models logits_to_keep=1 avoids projecting every position onto the vocabulary.
4. select_token uses argmax for zero or omitted temperature. For T > 0 it
   samples from softmax((logits − max(logits)) / T). Subtracting the maximum
   preserves probabilities and keeps large positive scores from overflowing.
   Sampling uses the process RNG. Concurrent stochastic requests share it.
5. The selected token is absent from the cache that produced it. Feed that
   token back as [1, 1] alongside past_key_values to predict the next token.
   Each sequence has its own cache. With --no-cache the runner reevaluates
   the entire prefix. The cached path still reads prior keys and values.
6. The incremental decoder can buffer token fragments until text is available.
   EOS counts toward usage and stays invisible. A length stop includes the
   final text delta. Buffered generation joins the same deltas used by streaming.

The [SGLang model runner](https://github.com/sgl-project/sglang/blob/main/python/sglang/srt/model_executor/model_runner.py)
informed the execution boundary. [vLLM's logits processing design](https://docs.vllm.ai/en/v0.31.0/design/logits_processors/)
informed the separate selection step. The small implementation here processes
one sequence per forward. Neither project is a runtime dependency.

### What cancellation actually guarantees

Each token step runs in a worker thread so the event loop can handle other
requests and deadlines. A per-provider lock serializes model steps. Another
sequence may run between steps. When the caller times out, the pending native
operation can still finish. Its completion callback releases the lock, and the
abandoned sequence schedules no further steps. This avoids overlapping an
unfinished forward with its replacement. More admitted sequences still consume
more cache memory. Start with one engine slot.

### Correctness before speed

[Unit tests](tests/test_pytorch.py) build a two-layer Llama and a small tokenizer
locally. They compare logits across prefixes, check greedy IDs against
Transformers generation, round-trip a local checkpoint, and test EOS, budgets,
sampling, concurrent requests and cancellation. The optional [pretrained
check](examples/verify_pytorch.py) compares every vocabulary entry at each step.
Only verification calls the reference model's generate method.

On SmolLM2-135M revision 93efa2f097d58c2a74874c7e644dbc9b0cee75a2,
PyTorch 2.16.0 and Transformers 4.57.6, the prompt “The capital of France is”
produced 12 matching greedy IDs on both CPU and Apple MPS. The largest absolute
logit differences from full-prefix execution were 0.0000639 and 0.0000477,
respectively. Equal argmax choices alone could have hidden larger differences
elsewhere in the distribution. The small base model's continuation was
repetitive. Reference parity measures implementation fidelity.

### Reproduce the cache experiment on Apple Silicon

```sh
prompt="A transformer processes a sequence of input tokens through attention layers. To speed up autoregressive generation, the inference runtime can store previous keys and values in memory. The reason why this is useful is that"
python examples/benchmark.py --torch-model HuggingFaceTB/SmolLM2-135M --offline --device mps --concurrency 1 --requests 5 --max-tokens 32 --prompt "$prompt"
python examples/benchmark.py --torch-model HuggingFaceTB/SmolLM2-135M --offline --device mps --concurrency 1 --requests 5 --max-tokens 32 --prompt "$prompt" --no-cache
```

| Mode | Output tokens/s | Median total | Median estimated time per output token |
| --- | ---: | ---: | ---: |
| Cached | 125.01 | 254.08 ms | 7.82 ms |
| Full prefix | 59.49 | 550.54 ms | 17.29 ms |

Each mode had one excluded warmup and five 32-token length stops. The observed
2.1× throughput ratio is specific to these short sequential runs. Model loading
is outside the timer. Vary prompt length, repeat in alternating order and
compare memory consumption before generalizing.

The next architectural step is a reference-checked implementation of a Llama
decoder block. Keep this runner as the correctness baseline while replacing
attention, normalization and the MLP one component at a time. Custom KV memory
management, continuous batching and production serving remain separate work.

## 9. The Llama decoder

**Why build the forward pass?** The previous runner chose tokens, but a
Transformers model decided how to compute their logits. Owning that operation
lets us change attention, inspect memory, and test future optimizations one
layer at a time. The serving interface and sampler stay fixed so a comparison
can isolate decoder changes.

### Trace a prompt through the weights

The [weight loader](src/inference_engine/llama_weights.py) reads config.json
and model.safetensors from disk or the Hub. It builds parameter shapes on
PyTorch's meta device, removes the checkpoint's model prefix and assigns
the actual FP32 tensors. Strict loading checks names and shapes. For
SmolLM2-135M there are 272 saved tensors. The embedding table also projects
the final features to vocabulary logits, so the missing lm_head weight is
intentional. An explicitly supplied conflicting tied head is an error.

[The decoder](src/inference_engine/llama.py) embeds IDs into a tensor with
shape [batch, sequence, 576]. Each of 30 [blocks](src/inference_engine/llama_layers.py)
performs two residual updates.

1. RMSNorm rescales each token by the reciprocal square root of its mean
   square plus epsilon, then applies learned channel weights. It preserves
   the residual stream while controlling the scale seen by the projections.
2. Q has nine heads and K and V each have three. Each head has 64 channels.
   RoPE rotates corresponding channels in the two halves of Q and K by
   position-dependent angles. A continuation starts at the cached length.
   Rotating the cached keys again would corrupt their positions.
3. Each group of three query heads shares one KV head. We fold the grouped
   query rows together for matrix multiplication, leaving cached keys and
   values at three heads. The score is Q times K transpose divided by eight.
   Mask future keys before softmax. Multiply the resulting weights by V,
   merge the heads, project to width 576 and add the residual.
4. Normalize again, project into two 1536-wide branches, multiply SiLU(gate)
   by the up projection, project down to 576 and add the second residual.
5. Apply final RMSNorm and vocabulary projection. Generation requests the
   last row only. Verification also checks all prompt rows across 49,152 logits.

The [vLLM Llama implementation](https://github.com/vllm-project/vllm/blob/main/vllm/model_executor/models/llama.py)
and [SGLang Llama implementation](https://github.com/sgl-project/sglang/blob/main/python/sglang/srt/models/llama.py)
were references for the block boundaries, projection layout and mapping of
pretrained weights. We keep separate Q, K and V matrices and explicit PyTorch
operations to make the tensors easy to inspect. We use neither runtime.

### Memory and causality

A full FP32 attention score tensor for an 8192-token prompt at batch one
would take 9 × 8192 × 8192 × 4 bytes, or 2304 MiB. Processing up to 128
query positions at a time limits each score tensor to 36 MiB in this case.
These are sizes of individual tensors, not peak process memory. Attention
still has quadratic prefill compute. For a tile starting after P positions,
row i sees keys 0 through P+i. During single-token decode every available
key is legal.

The cache stores rotated keys and values per layer, costing 30 × 2 × 3 ×
64 × 4 = 46,080 bytes per token per sequence in FP32. The implementation
concatenates tensors when appending. This copies old data and motivates a
future preallocated or paged cache. A cache belongs to one request. The
provider still interleaves individual steps and does not continuously batch.

### Differential verification

[verify_llama.py](examples/verify_llama.py) compares the scratch implementation
with a separately loaded Hugging Face model using full-prefix generation.
Forward hooks capture the residual output of every block before final norm.
Then we check all prompt logits and the entire next-token distribution
at each cached step. A close logit test and exact ID and text equality must
all pass. This catches discrepancies that looking only at argmax would miss.

```sh
python examples/verify_llama.py --offline
python examples/verify_llama.py --offline --device mps
long_prompt=$(python -c 'print("Once upon a time in the city of London, " * 15)')
python examples/verify_llama.py --offline --prompt "$long_prompt" --max-tokens 3
```

Local results with SmolLM2-135M revision 93efa2f097d58c2a74874c7e644dbc9b0cee75a2,
FP32, three default prompts of 16 generated tokens each and a fourth
prompt crossing the tile boundary with three generated tokens. Values are
maximum absolute differences across the four prompts.

| Device | Post-block states | Prefill logits | Cached logits | Greedy IDs |
| --- | ---: | ---: | ---: | ---: |
| CPU | 0.00137329 | 0.00009441 | 0.00008774 | 51/51 |
| Apple MPS | 0.00106812 | 0.00008249 | 0.00007105 | 51/51 |

Each element must satisfy absolute error ≤ 0.001 + 0.0001 × absolute
reference value. FP32 reductions can differ slightly across implementations.
All four decoded continuations matched on each device. This is a numerical
check on a small sample, with no claim about factual accuracy or other models.

The [offline tests](tests/test_llama.py) also exercise future-token isolation,
multi-token cache appends, tied and untied heads, batched long prompts and
broken checkpoints. Later sections add quantization, padding and
[sharded loading](#33-streaming-sharded-safetensors).

## 10. Preallocated KV storage

**Why change it?** In the original scratch decoder, appending one token
calls torch.cat twice in each of 30 layers. Each concatenation creates a
new tensor containing the old prefix and the new row. Attention still needs
to read old keys and values, but the cache need not copy them to grow.

### Ownership and updates

The [cache](src/inference_engine/kv_cache.py) reserves one key and one value
tensor per layer, each shaped [batch, KV heads, capacity, head dimension].
A request with P prompt tokens and a maximum of N generated tokens reserves
P + N − 1 positions. Prefill produces the first prediction and the last
prediction never needs to be fed back. Each request owns its mutable cache.
Do not share it across simultaneous requests or branches of a decoding tree.

For a three-token prefix and two new tokens, the decoder uses RoPE positions
3 and 4. [Attention](src/inference_engine/llama_layers.py) copies rotated keys
and raw values into positions [3, 5) and reads only [0, 5). The existing
causal mask still prevents query 3 from seeing key 4. No unused tail enters
the softmax. [The decoder](src/inference_engine/llama.py) commits length 5 only
after the vocabulary projection succeeds. A failed layer may leave bytes in
the uncommitted suffix. Retrying overwrites them from the old position.

The cache exposes length, reserved_bytes and used_bytes. Reset invalidates
the prefix without clearing or reallocating the buffers. Close drops owned
references. PyTorch may retain freed memory in its device allocator. The
[runner](src/inference_engine/torch_runner.py) closes the cache in a finally
block when token iteration ends. An outstanding worker can finish its current
step after cancellation before its storage becomes reclaimable.

The [vLLM cache manager](https://github.com/vllm-project/vllm/blob/main/vllm/v1/core/kv_cache_manager.py)
informed capacity checks and request ownership. [SGLang's memory pool](https://github.com/sgl-project/sglang/blob/main/python/sglang/srt/mem_cache/memory_pool.py)
illustrates writing KV entries into assigned locations. Here each request
gets contiguous tensors. There is no shared page allocator, prefix sharing
or global memory quota. Parallel requests reserve independent budgets.

### How much copying does this avoid?

For SmolLM2-135M in FP32, one position costs 2 × 30 × 3 × 64 × 4 = 46,080
bytes per sequence. Over D decode steps after prefill the old path recopies
46,080 × (D × P + D × (D − 1) / 2) bytes of existing KV entries. At P = 2048
and D = 64 that is 5.71 GiB cumulatively. The new buffers reserve 92.81 MiB
for 2112 positions and receive new rows in place. These are calculated tensor
sizes. They exclude backend workspace, attention reads and any layout copies
inside PyTorch. The 5.71 GiB figure is not a peak memory saving.

### Paired benchmark on Apple M4

[Run the benchmark](examples/benchmark_kv.py) with the commands in the README.
[Raw samples](benchmarks/kv_smollm2_m4.json) include configuration and timings.
Each trial uses the same resident FP32 scratch model, deterministic input IDs
and greedy argmax. Prefill yields one ID, followed by 64 decode forwards,
ignoring EOS to hold work fixed. All 65 IDs must match across modes and trials.
Each mode gets one excluded warmup, then four timed trials with alternating
order. Token extraction synchronizes each step. Total includes allocation,
prefill and decode, excluding model loading, tokenization, text rendering and
teardown. These medians describe the decoder, not HTTP service throughput.

| Device | Prompt tokens | Cat ms/step | In-place ms/step | Cat total ms | In-place total ms |
| --- | ---: | ---: | ---: | ---: | ---: |
| CPU | 32 | 11.19 | 11.59 | 736.6 | 762.3 |
| CPU | 512 | 13.35 | 11.62 | 1006.0 | 887.6 |
| CPU | 2048 | 16.22 | 13.41 | 1867.7 | 1677.1 |
| MPS | 32 | 10.96 | 11.04 | 714.1 | 719.8 |
| MPS | 512 | 10.11 | 9.97 | 723.4 | 717.4 |
| MPS | 2048 | 12.74 | 10.96 | 1467.2 | 1370.1 |

At 2048 tokens the median decode step took 17.3% less time on CPU and 14.0%
less on MPS. Total time fell 10.2% and 6.6%. Short prompts showed a small
regression. Four pairs cannot establish a universal crossover point. The
original path remains the default. Use preallocation for predictable capacity
or evaluate it at your own context lengths and concurrency.

[Tests](tests/test_kv_cache.py) check stable storage pointers, prefix contents,
failed steps, overflow, reset, isolation, generator cleanup and multi-token
batched appends. The pretrained verifier also matched 48 greedy IDs and text
across three prompts per device against Hugging Face with preallocation enabled.

## 11. Dynamic batching

**Why build it?** With the original PyTorch provider, four concurrent requests
could each acquire an engine permit, but the model still executed one row at
a time. Four equal 16-token completions needed 64 forwards. A full batch of
four needs 16. Larger matrix operations offer more work per weight read and
amortize Python dispatch. The number of output tokens stays the same.

### From incoming requests to a shared forward

1. The [provider](src/inference_engine/providers/batched.py) tokenizes off
   the event loop and queues jobs in the order tokenization finishes. The
   oldest queued job starts a collection window. The scheduler dispatches
   when the batch fills, its window expires, or the next row cannot fit.
   A previous batch may keep the device busy beyond that window. The engine's
   overall deadline still applies. The existing queue_ms reports only the
   wait for an engine permit. Client first-text latency includes batch waits.
2. For B jobs with longest prompt P and largest output budget N, the
   rectangular cache needs B × (P + N − 1) positions. The scheduler checks
   both per-row context and total padded capacity. The default total limit
   equals one model context, or 8192 positions for SmolLM2. At FP32 that
   covers 360 MiB of KV data, excluding model weights and workspaces.
   A single oversized job fails before entering a batch.
3. The [batch decoder](src/inference_engine/batch_decoder.py) left-pads prompts
   so every row's last column contains a real token. For lengths two and four,
   the first row is [pad, pad, A, B]. Physical column 2 holds A, whose logical
   RoPE position is zero. The next generated input occupies column 4 with
   logical position two. A key mask excludes padding during prefill and every
   decode step. The [mask test](tests/test_batching.py) also crosses a
   128-position attention tile with an entirely padded first tile.
4. Each step projects all rows in one model invocation. Greedy IDs travel
   back together. Temperature sampling, incremental text decoding, EOS,
   token accounting and maximum output lengths remain independent per row.
   Each request has its own output queue bounded by its token limit. A slow
   reader can accumulate its completion in memory while peers keep reading.
5. Cancelled waiting requests leave the queue. Completed and cancelled rows
   stop receiving output. Physical rows stay in the cache until the last active
   request ends. The provider closes that cache and schedules the next group.
   A failed forward fails the active rows together. A subsequent batch can run.

The [vLLM scheduler](https://github.com/vllm-project/vllm/blob/main/vllm/v1/core/sched/scheduler.py)
informed the separate limits on sequence count and token work. Our token
limit measures reserved KV positions. [SGLang's ScheduleBatch](https://github.com/sgl-project/sglang/blob/main/python/sglang/srt/managers/schedule_batch.py)
informed the separation of queued request state from the tensors used in a
forward. This implementation forms batches dynamically and fixes membership
until completion. Continuous batching would retire and replace rows between
decode steps. That requires independent cache positions and slot management.

### Paired experiment

[Benchmark code](examples/benchmark_batch.py) and [raw timings](benchmarks/dynamic_smollm2_m4.json).
Both paths used the same resident FP32 SmolLM2-135M scratch model with
preallocated KV storage on an Apple M4. The baseline is the existing
PyTorchProvider. Each path got one excluded warmup run per client count.
Four measured pairs alternated order. Each trial streamed eight requests,
each generating 16 tokens from the same prompt at temperature zero. The
batch cap was four and the collection window was 2 ms. Engine permits
equalled client count. The harness includes tokenization, scheduling and
stream delivery. It excludes model loading. Values below are medians across
the four trials, including medians of within-trial p50s.

| Device | Clients | Output tokens/s, original → batched | Median total ms | Median first text ms |
| --- | ---: | ---: | ---: | ---: |
| CPU | 1 | 88.0 → 87.3 | 181.9 → 183.4 | 19.0 → 21.6 |
| CPU | 4 | 88.2 → 202.2 | 722.7 → 312.0 | 57.0 → 26.0 |
| MPS | 1 | 93.7 → 94.0 | 165.6 → 168.4 | 13.7 → 16.7 |
| MPS | 4 | 113.1 → 360.9 | 554.8 → 174.6 | 39.9 → 14.4 |

Every four-client batched trial formed two full groups of four. This favorable
workload improved throughput 2.29× on CPU and 3.19× on MPS. Single-client
first text arrived later, which is why the feature is opt-in. Mixed prompt
lengths waste padding, and one long generation can delay the next group.
The [mixed-prompt example](examples/batch.py) checks correctness separately.
It matched text, usage, IDs and finish reasons on both devices. Do not infer
mixed-traffic speedups or production tail latency from the short uniform run.

## 12. Continuous batching

**What problem does this solve?** Consider a four-row batch with completion
limits [40, 8, 8, 8]. After eight steps only one request needs more tokens.
The original provider keeps computing the three finished rows until step 40.
Their callers have already received results, but queued prompts cannot use
those rows. The [continuous scheduler](src/inference_engine/providers/continuous.py)
checks for available rows at each step boundary.

### How one refill works

1. Collect an initial batch using the existing FIFO window. Apply prompt and
   output limits before dispatch. Run one forward and route results to the
   corresponding streams. Retire requests that reached EOS, their token
   budget or cancellation.
2. Examine the pending FIFO. Admit only what fits the row count, model
   context and padded KV budget. A large request at the front can delay
   smaller requests. During decoding there is no additional collection wait.
3. Prefill the admitted prompts together, apart from the running rows. Their
   first predictions go directly to their streams. Limit this to one prefill
   group between decode steps so existing generations keep progressing.
   A long prefill can still delay the next token of an ongoing response.
4. Recheck cancellation after the prefill. [BatchDecoder](src/inference_engine/batch_decoder.py)
   retains each survivor's text decoder, generated count and most recently
   predicted token. For P prompt tokens and G generated tokens, exactly
   P + G − 1 positions are cached. The most recent prediction becomes the
   next model input. Copying it into the cache too early would advance RoPE
   and corrupt the continuation.
5. [KV repacking](src/inference_engine/kv_cache.py) copies only valid cached
   suffixes into a new right-aligned batch. Shorter rows get zero padding
   and updated masks. The logical positions stay unchanged. Inactive rows
   disappear and previously computed prompts never run again. With unchanged
   membership the existing in-place cache remains in use.

For surviving prefix lengths L and remaining decode budgets R, reserve
rows × (max(L) + max(R)) positions. This bounds the resulting batch. During
a merge the old, incoming and replacement tensors can briefly coexist, so
the token budget does not bound peak device memory. Copying live KV tensors
on membership changes makes long contexts more expensive. A paged KV pool
could replace these copies with block-table updates.

The [vLLM scheduler](https://github.com/vllm-project/vllm/blob/main/vllm/v1/core/sched/scheduler.py)
informed the distinction between running and waiting requests.
[SGLang's scheduler](https://github.com/sgl-project/sglang/blob/main/python/sglang/srt/managers/scheduler.py)
and [ScheduleBatch](https://github.com/sgl-project/sglang/blob/main/python/sglang/srt/managers/schedule_batch.py)
informed filtering completed rows and merging new prefills. Our implementation
uses dense tensors and a single model worker. These engines are references.

### Controlled comparison against dynamic batching

[Benchmark](examples/benchmark_continuous.py) · [Raw timings](benchmarks/continuous_smollm2_m4.json)

Each trial submits 12 streaming requests to four model slots with a 10 ms
initial window. All use the same prompt, FP32 SmolLM2-135M scratch model,
preallocated KV storage and greedy decoding on Apple M4. Both providers
share one resident model and run sequentially in alternating order. One
warmup per mode and workload is excluded. Table entries are medians of
four measured trials. First-text times are medians of per-trial medians.

In exploratory trials, concurrent tokenization changed which requests entered
the same group. For this comparison a single executor worker keeps tokenization
in submission order. All workloads generate 192 tokens. Uniform requests
each generate 16. Interleaved requests repeat [40, 8, 8, 8] three times.
Clustered requests put the same three 40-token requests first, followed by
nine 8-token requests. The harness checks text equality and output counts.

| Device | Workload | Dynamic → continuous tokens/s | First text ms | Refilled rows |
| --- | --- | ---: | ---: | ---: |
| CPU | Uniform | 200.6 → 204.1 | 342 → 337 | 0 |
| CPU | Interleaved | 81.2 → 172.1 | 818 → 178 | 8 |
| CPU | Clustered | 172.3 → 179.3 | 820 → 423 | 8 |
| MPS | Uniform | 335.0 → 313.8 | 210 → 218 | 0 |
| MPS | Interleaved | 129.2 → 270.9 | 521 → 107 | 8 |
| MPS | Clustered | 285.3 → 288.3 | 491 → 275 | 8 |

The interleaved baseline needs 120 forwards across three groups. The recorded
continuous runs used 59 forwards including refills. In the clustered case
the baseline already needs only 56 and continuous used 53. Uniform groups
finish together, leaving no holes. The measured 6.3% uniform MPS regression
is a reason to keep continuous scheduling opt-in. Four trials per workload
cannot establish a universal speedup or bound tail latency.

The [late-arrival example](examples/continuous.py) separately checks mixed
prompts, IDs, usage, finish reasons and text. Two later requests finished
before the original 40-token generation on CPU and MPS. The offline tests
cover cancellation, repeated replacement, over-budget deferral, recovery
from a failed merge, and logits after reordering rows from multiple caches.

## 13. Paged KV cache and PagedAttention

### Why change the layout?

Continuous batching made the set of active rows variable. In the dense
decoder, removing one row or admitting a new one can force a copy of every
surviving prefix into a new right-aligned rectangle, across all 30 layers.
We want the cost of a row change to be independent of its context length.

The design draws on [vLLM's block pool](https://github.com/vllm-project/vllm/blob/main/vllm/v1/core/block_pool.py)
for reusable physical IDs, [SGLang's paged allocator](https://github.com/sgl-project/sglang/blob/main/python/sglang/srt/mem_cache/allocator/paged.py)
for incremental allocation at page boundaries and [vLLM's attention design](https://docs.vllm.ai/en/stable/design/paged_attention/)
for reading logical blocks in order. This implementation uses ordinary FP32
PyTorch operations and a single scheduler worker. By default each page has
one owner. Section 14 adds optional sharing for complete prompt pages.
Section 16 adds optional preemption. Attention uses PyTorch operations.

### Follow one request through the code

1. [ContinuousBatchProvider](src/inference_engine/providers/continuous.py)
   owns a fixed pool. For prompt length P, generation limit G and page size S,
   the scheduler budgets ceil((P + G − 1) / S) pages per request. The last
   prediction is returned without another forward. This conservative FIFO
   policy guarantees room for growth but can leave free pages idle until EOS.
2. [PagePool and PagedKVCache](src/inference_engine/paged_cache.py) allocate
   physical IDs as tokens arrive. Each layer has a tensor shaped
   [pages, S, 2, KV heads, head dimension]. For S = 16 and table [7, 2],
   logical position 19 lands at slot 3 of page 2, or flattened slot 35.
   The same addresses work in every layer. The model publishes the new
   lengths only after the output projection succeeds.
3. [LlamaDecoder](src/inference_engine/llama.py) derives initial left padding
   from real prompt lengths. [GroupedAttention](src/inference_engine/llama_layers.py)
   scatters only valid KV pairs after rotating keys. Prefill still uses the
   dense causal path because all prompt keys and values are already available.
   The next single-token forward uses each row's own length for RoPE.
4. [PagedAttention](src/inference_engine/paged_attention.py) gathers up to
   128 positions per tile (one page if S exceeds 128). It reuses each KV
   head across a group of query heads. Short rows have invalid scores set
   to negative infinity and stale values zeroed because zero times NaN is NaN.
   One tile uses ordinary softmax. For multiple tiles keep a running maximum
   m, numerator N and denominator Z per query head. For tile scores s and
   values V, set m' = max(m, max(s)), a = exp(m − m') and w = exp(s − m').
   Update N' = aN + wV and Z' = aZ + sum(w). Return N / Z after the last
   tile. The first tile contains at least one valid key per row, so later
   fully masked tiles add zero mass without an undefined subtraction.
5. [BatchDecoder.merge](src/inference_engine/batch_decoder.py) transfers
   ownership of each selected table alongside its sampling and text state.
   Retired rows release pages before refill. Closing old batches leaves
   transferred pages intact. The tests check [fragmentation and logits](tests/test_kv_cache.py)
   and [scheduler cleanup](tests/test_batching.py).

### Measurements on Apple M4

[Raw trials](benchmarks/paged_smollm2_m4.json) compare the existing continuous
scheduler with paging enabled and disabled. Both used SmolLM2-135M FP32,
four slots, 12 concurrent streams, one tokenizer worker, a 10 ms admission
window and 192 output tokens. Each cell gives median output tokens/s over
four measured pairs after a warmup pair, alternating order. The benchmark
checks exact greedy text per stream and completion lengths. Timing includes
streaming and tokenization, excludes model loading and provider construction,
and therefore excludes initial pool allocation. Dense batch allocations
during generation are included.

| Device and prompt | Uniform 16 each | Interleaved (40,8,8,8) × 3 | Clustered 3 long then 9 short |
| --- | ---: | ---: | ---: |
| CPU, original | 198.6 → 178.0 | 165.0 → 151.8 | 173.6 → 164.3 |
| MPS, original | 365.9 → 377.6 | 272.1 → 289.9 | 298.5 → 329.7 |
| MPS, repeated 16 times | 250.6 → 217.6 | 204.0 → 182.8 | 221.5 → 192.8 |

Each 16-token page costs 720 KiB across all layers. Short trials reserved
256 positions (11.25 MiB), with 8–10 pages assigned at peak. Longer trials
reserved 1024 positions (45 MiB), with 40–46 pages assigned at peak.
These are KV pool sizes only. Prefill, weights, temporary gathered tiles
and framework allocations also consume memory.

On interleaved streams dense merges copied 607 positions for short prompts
and 4,117 for longer ones, about 26.7 and 180.9 MiB of KV payload respectively.
Paging reduced both merge counts to zero. Decode still reads the history
on every step. The longer workload crosses the tile boundary and pays for
extra gathers, masks and reductions. Profiling would be needed to attribute
the slowdown to specific operations. Keep dense decoding as the default.
A useful next experiment is a fused attention kernel that reads physical
pages directly and keeps softmax statistics on chip.

## 14. Prefix caching

### Why reuse a prefix?

Consider twelve questions about the same document. PagedAttention lets KV
stay in place when the batch changes, but a fresh request still projects the
entire document through every transformer layer. Causality makes the earlier
tokens' keys and values independent of later questions. With fixed weights
and positions, we can reuse that computation for an exact token prefix.

[Our index](src/inference_engine/prefix_cache.py) combines the full-block
matching idea from [vLLM](https://docs.vllm.ai/en/stable/design/prefix_caching/)
with the protected paths and leaf eviction used in
[SGLang's radix cache](https://github.com/sgl-project/sglang/blob/main/python/sglang/srt/mem_cache/radix_cache.py).
It is a page-sized token trie. Each edge uses the parent page ID and the
exact token tuple. Identical text after two different histories must miss.
A parent ID can be recycled only after its last descendant has gone.

### Trace a hit

For a 227-token prompt and 16-token pages, a repeat matches 14 complete
pages. [BatchDecoder](src/inference_engine/batch_decoder.py) feeds positions
224–226 to the model. If the prompt is exactly 224 tokens, only 208 are
reused. We always need a final query to compute logits and only store KV.

1. [PagedKVCache](src/inference_engine/paged_cache.py) pins the longest
   matching path. It allocates writable private slots for the suffix.
   A partial last page stays private throughout decode.
2. [The decoder](src/inference_engine/llama.py) right-aligns suffix queries
   against full histories for RoPE and causal masking. New keys and values
   go only to private slots. During a hit, each layer temporarily gathers
   full KV histories for dense prefill attention. Only suffix positions run
   through projections and MLPs. Single-token decode still uses PagedAttention.
3. After the forward succeeds, full prompt pages become visible to later
   requests, including refills during live decoding. Simultaneous cold rows
   compute independently and then share one copy of identical complete pages.
   Generated tokens are never indexed. Usage counts the entire prompt.
4. Releasing a row decrements references from leaf to root. Zero-reference
   pages enter an ordered idle queue. Allocation consumes free pages first,
   then evicts the oldest idle entries. Live paths stay pinned. The cache
   stays within the existing pool. Default admission budgets each request's
   worst-case length independently, even on a hit.

### Use it

After caching the checkpoint, construct one provider per immutable model
and trust boundary.

```python
from inference_engine.providers.continuous import ContinuousBatchProvider
from inference_engine.torch_runner import TorchRunner

runner = TorchRunner.load(
    "HuggingFaceTB/SmolLM2-135M", scratch=True, preallocate=True, local_files_only=True
)
provider = ContinuousBatchProvider(
    runner, max_batch_size=4, page_size=16, max_batch_tokens=2048, prefix_cache=True
)
```

Sharing is off by default. A provider retains prompt token IDs and KV in
memory across requests. There is no per-user namespace. Use separate
providers for isolated tenants and rebuild the provider when weights change.
Inspect `provider.pool.prefix` for cumulative `requests`, `hits`,
`reused_tokens` and `evictions`. The serving sweep accepts `--prefix-cache`
with `--continuous --page-size 16` and the usual scratch batching flags.

### Paired benchmark

```sh
python examples/benchmark_prefix.py --offline --device cpu
python examples/benchmark_prefix.py --offline --device mps
```

[Raw samples](benchmarks/prefix_smollm2_m4.json) compare paged continuous
batching with reuse disabled and enabled on Apple M4, SmolLM2-135M FP32.
Both use 128 pages of 16 tokens. Each trial starts with an empty pool and
runs three successive groups of four requests, eight generated tokens each.
The first group is cold. First-text latency below covers groups two and
three. Throughput includes all three groups, including tokenization and
streaming, and excludes model loading and provider construction. Values
are medians of four alternating pairs after one warmup pair.

| Device | Workload | Output tokens/s, off → on | Later first text in ms, off → on |
| --- | --- | ---: | ---: |
| CPU | Identical | 67.5 → 95.0 | 203.9 → 26.0 |
| CPU | Shared document | 69.7 → 91.1 | 210.5 → 42.2 |
| CPU | First page differs | 60.2 → 66.1 | 237.2 → 214.7 |
| MPS | Identical | 138.6 → 200.0 | 117.5 → 17.8 |
| MPS | Shared document | 134.2 → 194.5 | 126.9 → 21.0 |
| MPS | First page differs | 134.3 → 135.4 | 127.6 → 126.6 |

The [benchmark](examples/benchmark_prefix.py) checks greedy text, token
usage and finish reasons against the baseline. Identical prompts reused
1,792 positions per trial. Different endings reused 1,664. The miss control
changed the beginning, reused zero positions and evicted 44 pages. Its
timing differences cannot be attributed to skipped work.

These are synthetic, prefill-heavy workloads. A long miss alongside hits
can force padding up to the longest suffix. Reused token counts then
overstate actual compute savings. Longer generations also spend more time
in unchanged decode steps. Profile the particular workload before enabling
sharing by default.

## 15. Chunked prefill and token budgets

### What stalls a stream?

When a new request arrives, the continuous scheduler can prefill its entire
prompt before the next decode step. A 443-token document can therefore stall
a stream that needs just one more forward to deliver its next token. Prefix
caching helps on repeated text. Chunking also works on a completely new prompt.

The [budgeted scheduler](src/inference_engine/providers/chunked.py) follows
[vLLM's decode-first policy](https://docs.vllm.ai/en/latest/configuration/optimization/)
and draws on [SGLang's handling of unfinished requests](https://github.com/sgl-project/sglang/blob/main/python/sglang/srt/managers/schedule_policy.py).
This PyTorch implementation runs a batched decode and at most one separate
prefill forward per iteration. It keeps one partial prompt in FIFO order.
Short prompts that arrive behind a partial prompt still wait their turn.

### Two different budgets

```python
from inference_engine.providers.continuous import ContinuousBatchProvider

provider = ContinuousBatchProvider(
    runner, max_batch_size=4, page_size=16,
    max_batch_tokens=1024, max_step_tokens=64, prefix_cache=True,
)
```

Use the scratch preallocated runner from section 14. Omit `max_step_tokens`
to keep whole-prompt scheduling. The option requires paged continuous batching.

- `max_batch_tokens` reserves KV storage across requests. Here the pool has
  64 pages. Default admission reserves each request’s worst-case history.
- `max_step_tokens` limits new input positions per iteration, including
  padding. It also caps the number of active rows so every decoder can run.
  Attention still reads past keys and values, so equal token budgets can
  take different amounts of time.

With three active rows, each gets one decode token. The remaining 61 slots
can fit a padded group of short prompts or one chunk of the next long prompt.
Group selection conservatively uses original prompt lengths. Prefix hits skip
matched pages before execution. Unused capacity expires at the end of the step.

[BatchDecoder](src/inference_engine/batch_decoder.py) advances a partial
prompt without sampling or emitting text. [PagedKVCache](src/inference_engine/paged_cache.py)
keeps committed lengths across chunks and scatters new entries into the
existing pages. [LlamaDecoder](src/inference_engine/llama.py) starts RoPE at
the absolute position of the chunk. The first chunk can start after a cached
prefix. Subsequent chunks gather the existing history for causal attention.
The final prompt forward publishes complete prefix pages, samples the first
output and makes the row eligible for batched decoding. Cancellation or
failure releases private pages and unpins borrowed pages.

### Measure the tradeoff

```sh
python examples/benchmark_chunked.py --offline --device cpu --step-tokens 64
python examples/benchmark_chunked.py --offline --device mps --step-tokens 64
```

[Paired trials](benchmarks/chunked_smollm2_m4.json) used FP32 SmolLM2-135M
on Apple M4 with two slots, 16-token pages, a 1,024-position pool and no
prefix caching. A 443-token prompt arrived after the first text from an
active 32-token completion. The new request generated eight tokens. With
one decoder, seven 63-token chunks left two tokens for the final prefill.
The [benchmark](examples/benchmark_chunked.py) checked exact greedy text,
usage and finish reasons. Each number is the median of four measured trials
per mode after one warmup pair, alternating order.

| Device | Whole → chunked, largest active text gap | New request first text | Combined output tokens/s |
| --- | ---: | ---: | ---: |
| CPU | 170.3 → 57.8 ms | 141.0 → 350.1 ms | 57.6 → 49.5 |
| MPS | 92.7 → 33.9 ms | 82.7 → 224.9 ms | 84.9 → 78.6 |

The gap measures consecutive nonempty text events as seen by the client.
A text event can span multiple tokens. Chunking reduced the longest observed
pause at the cost of more forwards, repeated KV gathers and a longer wait
for the new stream. Increase the budget if first-text latency matters more.
These two-request results do not establish a universal optimal budget.

## 16. Request preemption and recomputation

### Why admit a request that might need to pause?

Suppose a pool holds four 16-token pages. Two nine-token prompts each ask
for up to 40 output tokens. Each request can eventually occupy 48 KV positions
because its last prediction is never fed back into the model. Reserving three
pages per request leaves the second stream waiting even though both prompts
initially fit in two pages. If one ends early, they might never compete for
the last page.

The [continuous provider](src/inference_engine/providers/continuous.py)
keeps worst-case reservation as the default. With `preempt=True` it admits
by prompt pages and checks actual capacity before each forward. The design
draws on [vLLM's scheduling and preemption policy](https://docs.vllm.ai/en/stable/design/arch_overview/)
and [SGLang's decode retraction and token history](https://github.com/sgl-project/sglang/blob/main/python/sglang/srt/managers/schedule_batch.py).
It uses recomputation without swapping KV tensors to host memory.

### Trace a pause and resume

1. The [policy](src/inference_engine/providers/preemption.py) retires
   inactive rows and adds up the extra pages needed for the next decode
   across all live rows. [Available pages](src/inference_engine/paged_cache.py)
   include idle prefix pages. Active shared pages stay pinned.
2. If an unfinished prefill would run out of space, discard its partial KV
   and retry it later. If decode still needs space, pause the newest active
   rows until the older requests fit. Each checkpoint keeps sampled token
   IDs and the incremental text decoder. The job retains its original
   prompt, output queue, request identity and deadline.
3. Return the paused jobs to the front in arrival order. While any are
   paused, defer new admissions. Resume the oldest when the worst-case page
   budgets of that job and the surviving decoders fit together. This limits
   repeated replay but can leave capacity unused.
4. [BatchDecoder](src/inference_engine/batch_decoder.py) rebuilds private
   KV from the original prompt and generated IDs in bounded chunks. In the
   example, each row holds 32 KV positions after 24 predictions. The last
   prediction is still pending, so replay feeds 33 IDs. The first 32 are
   recomputation. The last one is the normal input for the next prediction.
   Only the final chunk samples a new token. Replay never republishes old
   text or indexes generated tokens in the prefix cache.
5. [Scheduler tests](tests/test_batching.py) cover simultaneous page growth,
   multiple victims, cancellation while paused, errors during replay, sampling
   counts, shared prefixes and repeated refills. Prior samples are preserved.
   Future stochastic draws can differ when scheduling changes the order of
   calls to the shared random generator.

### Run it

Use the scratch preallocated runner from section 14. Each individual request
must still fit the entire pool at its maximum length. This policy manages KV
capacity only. It cannot recover from a device allocation failure elsewhere.

```python
from inference_engine.providers.continuous import ContinuousBatchProvider

provider = ContinuousBatchProvider(
    runner, max_batch_size=2, page_size=16, max_batch_tokens=64,
    max_step_tokens=24, preempt=True,
)
```

The serving sweep accepts `--preempt` alongside `--continuous --page-size 16
--step-tokens 24`. Inspect `preemptions`, `resumptions`, `recomputed_tokens`
and `prefill_restarts` on the provider. A cancellation can cause fewer
resumptions than preemptions.

```sh
python examples/benchmark_preemption.py --offline --device cpu
python examples/benchmark_preemption.py --offline --device mps
```

### Results on Apple M4

The [benchmark](examples/benchmark_preemption.py) compares the same paged,
chunked scheduler with preemption off and on. Each trial starts two concurrent
greedy requests with the same nine-token prompt, prefix sharing off, a
20 ms admission window and the four-page pool above. SmolLM2-135M ran in
FP32. The [raw samples](benchmarks/preemption_smollm2_m4.json) include four
alternating measured pairs after one warmup pair. Medians below include
tokenization and streaming. Text, finish reasons and usage matched in every
pair.

| Device | Output lengths | Output tokens/s, off → on | Both streams have text, ms | Longest text gap, ms |
| --- | --- | ---: | ---: | ---: |
| CPU | 16 + 16 | 107.5 → 107.4 | 20.0 → 20.0 | 18.8 → 18.9 |
| CPU | 40 + 16 | 89.3 → 98.6 | 464.1 → 20.2 | 12.4 → 19.6 |
| CPU | 40 + 40 | 90.4 → 96.2 | 459.8 → 20.2 | 11.2 → 214.2 |
| MPS | 16 + 16 | 203.4 → 203.8 | 11.6 → 11.5 | 10.3 → 10.2 |
| MPS | 40 + 16 | 113.1 → 154.6 | 364.7 → 11.1 | 9.0 → 9.5 |
| MPS | 40 + 40 | 113.1 → 152.8 | 366.8 → 12.2 | 9.5 → 164.4 |

The mixed pair finished in 40 forwards instead of 56 without a pause.
The two long requests needed one preemption and 32 recomputed positions,
reducing forwards from 80 to 57. Earlier batching drove the throughput
gain. Replay cost extra work and moved some waiting into the middle of a
response. The gap column measures the largest interval between consecutive
nonempty text events in either stream and excludes waiting for first text.
These small synthetic trials illustrate the tradeoff. Measure real prompt
lengths and streaming latency targets before enabling optimistic admission.

## 17. Fused Metal attention

### Why fuse attention?

In section 13, paged decode gathered each tile into a temporary tensor,
masked unused slots, computed attention scores and then combined softmax
statistics. Each of those PyTorch operations can add GPU dispatches and
memory traffic. A longer history requires more tiles at every layer and
every decode step.

The [Metal kernels](src/inference_engine/attention.metal) follow physical
page IDs and fuse the query-key dot product, scaling, causal bounds, online
softmax and value accumulation in one dispatch per layer. They write the
result directly in the flattened head layout consumed by the output projection.
Projections, rotary embeddings, cache writes and the rest of the decoder
still run through PyTorch.

Design references include [vLLM Metal's paged shaders](https://github.com/vllm-project/vllm-metal/blob/main/vllm_metal/metal/README.md)
and [SGLang's attention backend](https://github.com/sgl-project/sglang/blob/main/python/sglang/srt/layers/attention/triton_backend.py)
for split KV work and separate extend and decode paths. The implementation
here uses [PyTorch's Metal compiler](https://docs.pytorch.org/docs/main/generated/torch.mps.compile_shader.html).
It has no MLX, Triton or vLLM runtime dependency.

### From page tables to GPU threads

[PagePool](src/inference_engine/paged_cache.py) selects the backend.
[MetalPlan](src/inference_engine/metal_attention.py) checks the page indices,
uploads a compact integer table once per model forward and shares it across
layers. Each row records the logical end, number of valid queries and physical
page IDs. [GroupedAttention](src/inference_engine/llama_layers.py) first
writes the new KV pairs, then launches the kernel. Query heads map to KV
heads by integer division, avoiding repeated KV data.

- **Prefill.** One 32-lane SIMD group processes a query head at one position.
  Eight teams of four lanes process eight key positions in parallel. Each
  team reduces a 64-channel dot product using lane shuffles. The causal
  bound is the row end minus the number of later queries. This also handles
  prefix hits and chunked prompts. Left-padding queries write zero.
- **Decode.** One 256-thread group handles a row and query head. Eight SIMD
  groups scan interleaved key positions. Each lane reads two adjacent
  channels. Partial statistics live in threadgroup memory. After a barrier,
  the first SIMD group combines the nonempty partitions, including when
  there are fewer than eight keys.
- **Normalization.** Each partition tracks a maximum m, exponential sum Z
  and weighted value sum N, as in section 13. For global maximum M, multiply
  each partition's N and Z by exp(m − M), sum across partitions and divide
  the two sums. This keeps the full attention matrix out of device memory.

### Selecting a backend

Use a scratch preallocated runner on Apple Silicon with MPS, FP32 or FP16 storage,
64 channels per head and a PyTorch build exposing `torch.mps.compile_shader`.
The runtime checks for 32-lane SIMD groups and adequate threadgroup size.
Explicit unsupported configurations raise an error. CPU and CUDA users
can keep the default PyTorch backend.

```python
from inference_engine.providers.continuous import ContinuousBatchProvider

provider = ContinuousBatchProvider(
    runner, max_batch_size=4, page_size=16, max_batch_tokens=4096,
    attention="metal-decode",
)
```

| Setting | Prefill | Decode |
| --- | --- | --- |
| `torch` (default) | PyTorch | PyTorch |
| `metal-decode` | PyTorch | Metal |
| `metal` | Metal | Metal |

The same choices work with `--attention` in the continuous demo and the
serving sweep. The packaged shader compiles on first use and the process
caches the library.

### Measurements

```sh
python examples/benchmark_metal.py --offline
```

[Raw M4 results](benchmarks/metal_smollm2_m4.json) use SmolLM2-135M FP32,
PyTorch 2.16.0 and 16-token pages. The [benchmark](examples/benchmark_metal.py)
times the full model on four equal-length rows. It synchronizes MPS at
each phase boundary, excludes compilation and warmup, rotates mode order,
and reports the median of six trials per configuration with 24 greedy
decode steps per trial. Tokens/s is aggregate throughput across the four rows.

| Prompt tokens per row | PyTorch prefill ms | Metal prefill ms | PyTorch decode tokens/s | Metal decode only | Both stages Metal |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 16 | 13.3 | 13.0 | 415.6 | 493.5 | 493.3 |
| 128 | 62.1 | 62.1 | 306.1 | 473.5 | 473.5 |
| 512 | 282.7 | 315.5 | 177.5 | 419.1 | 418.4 |

All greedy IDs matched across all modes. Maximum absolute logit difference
was 0.0000363 or less. The [GPU tests](tests/test_metal.py) additionally
compare against independent CPU attention with fragmented pages and NaN
tails, and check chunked prompts, cached prefixes and invalid layouts.

A separate interleaved streaming run with 12 requests and four slots went
from 307.3 to 365.0 output tokens/s with full Metal, an 18.8% improvement.
All streamed texts matched. The longer model-only test showed a different
tradeoff. At 512 tokens, fused prefill took 11.6% longer while decode-only
Metal delivered 2.36 times the baseline decode throughput. Start with
`metal-decode` on this hardware and measure your own prompt distribution.

## 18. FP16 execution and INT8 weights

### What gets smaller?

A decode step reads all transformer projection weights for a small number
of tokens. Smaller weights can reduce memory traffic. KV memory also grows
with the number and length of active requests. Reducing its element size
lets the same memory budget hold twice as many positions. The scheduler's
budget is expressed in tokens, so increase it explicitly to use that space.

The [loader](src/inference_engine/llama_weights.py) validates the original
floating-point safetensors file, including tied embeddings and parameter
shapes, then converts it on CPU before transfer to the target device.
The checkpoint on disk stays unchanged. INT8 conversion runs once per load.
This path accepts the same dense Llama checkpoint as FP32. It does not
import prequantized AWQ, GPTQ or GGUF files.

| Mode | Transformer projection weights | Embeddings, head and norms | Activations and KV |
| --- | --- | --- | --- |
| `fp32` (default) | FP32 | FP32 | FP32 |
| `fp16` | FP16 | FP16 | FP16 |
| `int8` (W8A16) | Signed INT8 plus FP16 scales | FP16 | FP16 |

The design separates weight storage from activation precision, following
[vLLM's quantization configuration](https://github.com/vllm-project/vllm/blob/main/vllm/model_executor/layers/quantization/compressed_tensors/compressed_tensors.py)
and [SGLang's linear layer dispatch](https://github.com/sgl-project/sglang/blob/main/python/sglang/srt/layers/linear.py).
The implementation is local to the scratch decoder and adds no dependencies.

### Trace a quantized projection

For a weight matrix W with shape [output, input], each output channel gets
one scale. [Int8Linear](src/inference_engine/quantization.py) computes the
following for row i.

1. Set sᵢ to max(abs(Wᵢ)) / 127, rounded to FP16. Clamp tiny scales to the
   smallest positive FP16 subnormal. Use scale 1 for all-zero rows.
2. Store Qᵢ = clamp(round(Wᵢ / sᵢ), −127, 127) as signed bytes. Each row has
   its own range so one large channel cannot reduce every row's resolution.
3. Compute yᵢ ≈ sᵢ × dot(x, Qᵢ). Aligned CPU and MPS projections use
   PyTorch's internal `_weight_int8pack_mm` when available. The portable
   fallback expands one projection temporarily for a floating-point linear
   operation. This fallback can cost extra time and temporary memory.

Only the four attention and three MLP projections per layer are quantized.
The 30-layer SmolLM2 model therefore has 210 quantized projections. Keeping
the tied embedding and vocabulary projection in FP16 explains why total
model storage exceeds one byte per parameter.

[RMSNorm and attention](src/inference_engine/llama_layers.py) compute
squared means, attention scores and softmax in FP32. RoPE frequencies and
angle computation stay FP32 before the tables are cast to activation dtype.
The [Metal kernels](src/inference_engine/attention.metal) read half-width
pairs and accumulate in float. The final projection runs in the selected
floating-point dtype and returns logits cast to FP32 for sampling. A cast
cannot restore precision already lost in the projection.

### Run and reproduce

```python
from inference_engine.torch_runner import TorchRunner

runner = TorchRunner.load(
    "HuggingFaceTB/SmolLM2-135M", scratch=True, preallocate=True,
    precision="int8", device="mps", local_files_only=True,
)
```

```sh
python examples/continuous.py --offline --device mps --precision int8 --attention metal-decode --page-size 16 --batch-tokens 256
python examples/benchmark_precision.py --offline --device mps --attention metal-decode
python examples/benchmark_precision.py --offline --device cpu
```

The [benchmark](examples/benchmark_precision.py) holds all three models
resident, rotates mode order and excludes loading, conversion and one warmup
round. Six measured rounds use 128 prompt tokens per row, 24 greedy decode
steps and 16-token pages. MPS synchronizes around each phase. CPU uses
PyTorch attention. MPS uses PyTorch prefill and Metal decode for all three
modes. Each mode feeds back its own predictions for speed measurements.

### Apple M4 results

[Raw SmolLM2 trials](benchmarks/precision_smollm2_m4.json) report model
parameters and buffers, including scales, separately from reserved KV bytes.
These figures exclude allocator overhead, transient activations, tokenizer
state and loading peaks. They measure tensor storage, not process RSS.

| Mode | Model MiB | KV per position | KV for four 160-position rows |
| --- | ---: | ---: | ---: |
| FP32 | 513.1 | 45 KiB | 28.125 MiB |
| FP16 | 256.6 | 22.5 KiB | 14.0625 MiB |
| INT8 | 155.6 | 22.5 KiB | 14.0625 MiB |

Median aggregate decode tokens/s and prefill latency follow. Prefill values
in the final column are in FP32 / FP16 / INT8 order.

| Device | Rows | FP32 | FP16 | INT8 | Prefill ms |
| --- | ---: | ---: | ---: | ---: | ---: |
| MPS | 1 | 123.5 | 173.3 | 178.1 | 19.3 / 17.8 / 20.4 |
| MPS | 4 | 443.4 | 573.9 | 676.0 | 64.7 / 58.9 / 61.2 |
| CPU | 1 | 76.9 | 90.1 | 89.2 | 44.5 / 157.0 / 231.2 |
| CPU | 4 | 128.1 | 194.8 | 164.5 | 122.5 / 670.7 / 891.4 |

### How much did predictions change?

The diagnostic feeds all models the same four short passages covering prose,
math, Python and a question-answer pair. Each next-token distribution sees
the same ground-truth prefix. This isolates numerical changes from divergence
after the first different generated token. Results below use MPS and the
ordinary uncached forward over 118 prediction positions.

| Mode | Top choice shared with FP32 | Mean KL from FP32, nats | Mean target NLL, nats |
| --- | ---: | ---: | ---: |
| FP32 | 118/118 | 0 | 1.97188 |
| FP16 | 118/118 | 0.000077 | 1.97192 |
| INT8 | 113/118 | 0.05903 | 2.06038 |

Agreement measures similarity to FP32. It says nothing about whether the
reference answer is correct. This small sample cannot establish general
task quality. On this M4, start with FP16 for GPU inference, use INT8 when
memory or batched decode throughput dominates, and keep FP32 for CPU
workloads with substantial prompt processing. Recheck on your own prompts.

## 19. Speculative decoding

### When does it help?

Ordinary greedy generation needs one target forward per output token.
A cheap proposer can guess several future IDs. A causal target can check
all those guesses in one forward because each position only sees its own
prefix. If the guesses match, several outputs share the cost of reading
the target's weights. Rejected guesses consume extra work.

The [implementation](src/inference_engine/speculative.py) draws on
[vLLM's proposer and rejection sampling options](https://docs.vllm.ai/en/latest/api/vllm/config/speculative/)
and [SGLang's n-gram and model-based speculation](https://docs.sglang.io/docs/advanced_features/speculative_decoding).
It follows a single chain of proposals per request. The normal preallocated
scratch runner remains the baseline. Paged batch scheduling and fused Metal
attention are separate execution paths. MPS tensor operations still work.

### Follow a verification round

Suppose the committed sequence ends in A. The cache holds the prefix
through the token before A. The draft proposes B, C and D.

1. Feed [A, B, C, D] to the target in one causal forward. Its four logits
   rows predict the first guess, the next two guesses and a possible bonus.
2. If the target predicts B, C and then X, emit B, C, X. The logits after D
   are invalid because they assume D was accepted. The next input is X.
3. [Truncate the cache](src/inference_engine/kv_cache.py) through C by
   moving its logical length back. Rejected slots are overwritten on the
   next append. This avoids a prefix copy and preserves the allocation.
4. If all guesses match, use the last logits row to emit a bonus. Limit
   proposals to remaining output slots minus one. Stop on EOS at any
   position, including a correction or bonus. Only confirmed IDs reach
   the streaming tokenizer and completion counts.

The first target token is returned before drafting. An n-gram miss costs
one ordinary decode forward. A separate model has its own cache. After
full acceptance, it may still need to consume the last guess and the bonus.
After a rejection, discard its invalid suffix too. Closing the generator
or raising during verification releases both caches.

### Proposals and sampling

- **N-gram lookup.** Index committed IDs from this request alone. Match
  the longest suffix of two through eight tokens and use the latest
  occurrence. Overlapping matches can repeat a short period. No draft
  weights are required. With temperature sampling, draw from the target
  at each valid position. Continue only while the sampled IDs match.
- **Draft model.** Use a second preallocated scratch runner with the same
  device, vocabulary mapping and EOS IDs. The request must fit both context
  windows. Greedy mode checks argmax IDs. For positive temperatures, let p
  and q be the target and draft distributions at the same temperature.
  For a proposal x drawn from q, accept with probability min(1, p(x)/q(x)).
  On rejection sample once from the normalized positive part of p − q
  and stop verifying. The accepted probability mass is min(p, q) and
  the correction supplies the remainder. This preserves the target
  distribution in exact arithmetic. The two algorithms consume randomness
  differently, so seeded strings can differ. Near ties can also flip greedy
  decisions when matrix shapes change floating-point rounding.

### Run locally

```python
from inference_engine.speculative import SpeculationStats, SpeculativeRunner
from inference_engine.torch_runner import TorchRunner

target = TorchRunner.load(
    "HuggingFaceTB/SmolLM2-135M", device="mps", scratch=True,
    preallocate=True, local_files_only=True,
)
runner = SpeculativeRunner(target, lookahead=4)
stats = SpeculationStats()
for step in runner.tokens("Item 1: check the logs. Item 2: check the logs. Item", 48, stats=stats):
    print(step.text, end="")
print(stats)
```

Pass the runner to `PyTorchProvider` for async streaming. Requests have
independent caches and histories. Concurrent clients share the provider's
device lock. The CLI serving sweep accepts `--speculative-tokens 4` alongside
`--torch-model`, `--scratch` and `--preallocate`. Omit `--batch-size`.
Add `--draft-model PATH` for a compatible draft on the same device. A
second model costs extra memory and sequential forward calls.

### Apple M4 comparison

```sh
python examples/benchmark_speculative.py --offline --device cpu
python examples/benchmark_speculative.py --offline --device mps
```

The [benchmark](examples/benchmark_speculative.py) compares ordinary
preallocated decoding against request-local n-grams using the same resident
FP32 SmolLM2-135M, four guesses per round and 48 output tokens per request.
[Raw trials](benchmarks/speculative_smollm2_m4.json) include four measured
pairs per prompt after a warmup pair, alternating order. Timing includes
tokenization, allocation, prefill, verification and text decoding. All
greedy token IDs, text fragments, counts and finish reasons matched.
The speed measurements cover n-grams only. The smaller-model path was
tested with local toy decoders.

| Prompt | CPU tokens/s, ordinary → speculative | MPS tokens/s, ordinary → speculative | Accepted / proposed | Target forwards |
| --- | ---: | ---: | ---: | ---: |
| Repeated colors | 88.0 → 66.0 | 101.9 → 90.5 | 0 / 67 | 48 → 48 |
| Numbered items | 86.3 → 120.2 | 103.3 → 179.9 | 24 / 56 | 48 → 24 |
| Story opening | 87.8 → 96.3 | 101.9 → 110.9 | 4 / 8 | 48 → 44 |

Count all proposed positions, including the unused tail after rejection.
Acceptance alone can mislead. The story had 50% acceptance but only eight
proposals. The numbered list accepted a smaller fraction and still saved
24 forwards. Repeated colors triggered many matches without useful guesses.
These three short prompts illustrate workload sensitivity rather than a
general speed guarantee.

## 20. OpenAI-compatible inference server

A Python caller used to own the engine. Two separate scripts could each load
a checkpoint and allocate their own KV pool. With `inference-serve`, one process
owns both. Independent clients can now share a continuous batch. The public
model name defaults to `local`, so switching checkpoints only changes the
server command.

### Follow one request

1. [server.py](src/inference_engine/server.py) loads a scratch decoder once
   and connects it to the paged continuous scheduler. The default engine
   admits eight active requests and queues 32 more. The scheduler runs up
   to four rows using a shared 4,096-token pool with 16-token pages. Those
   are separate limits. An admitted request may still wait for a free row.
2. [http_api.py](src/inference_engine/http_api.py) accepts JSON on loopback
   with a 1 MiB body limit. [openai_protocol.py](src/inference_engine/openai_protocol.py)
   validates parameters and turns messages into a prompt off the event loop.
   A tokenizer chat template already supplies special tokens, so the encoder
   skips inserting them again. Without a template we format role-labelled
   lines ending in `Assistant:`. The default SmolLM2-135M is a base model.
   Chat formatting alone cannot teach it to follow instructions.
3. [batched.py](src/inference_engine/providers/batched.py) checks the encoded
   prompt and generation budget before scheduling. Each row can have its own
   [stop buffer](src/inference_engine/text_generation.py). For a stop string
   `END`, a delta ending in `E` holds that character until the next delta
   resolves it. A match retires the row immediately. Usage counts sampled
   tokens including the hidden delimiter. At the length limit, any unmatched
   suffix is flushed.
4. Buffered calls return one JSON object. Streaming waits for the first
   engine event before sending HTTP headers, so an admission failure can
   still return 429. Chat sends an assistant role, then content deltas.
   Both endpoints send a finish reason, optional usage with empty choices,
   and `[DONE]` over server-sent events. Failures after headers become
   error events. Disconnect cancellation closes the stream and frees capacity.

### Local API

Follow the [quickstart](README.md#serve-the-model-locally). Omit `--offline`
on the first checkpoint download. For a transport check without PyTorch,
install `.[server]` and run `inference-serve --echo`. Echo has no tokenizer
and cannot provide model usage or stop matching.

The CLI binds to 127.0.0.1. Set `INFERENCE_API_KEY` before launch to require
a matching bearer token on all routes except `GET /health`. Otherwise any
local client can connect and the SDK key is a placeholder. This setup is
intended for a trusted local machine. Prefix caching is opt-in and shared.

- `GET /v1/models` lists the alias. `GET /v1/models/local` retrieves it.
- `POST /v1/completions` accepts one text prompt.
- `POST /v1/chat/completions` accepts text messages with system, user or
  assistant roles. With the quickstart client, try the following.

```python
stream = client.chat.completions.create(
    model="local", messages=[{"role": "user", "content": "Name a planet."}],
    max_completion_tokens=32, temperature=0, stop=["\nUser:"],
    stream=True, stream_options={"include_usage": True},
)
for chunk in stream:
    if chunk.choices:
        print(chunk.choices[0].delta.content or "", end="", flush=True)
    else:
        print(chunk.usage)
```

Both endpoints support one choice, greedy decoding by default, temperatures
from 0 to 2, and up to four stop strings of 1–256 characters each.
`max_tokens` defaults to 128 capped by the server limit (512 by default).
Chat also accepts `max_completion_tokens` in its place. The optional `user`
field is ignored. Chat supports [single function calls](#27-tool-calling).
Logprobs, multimodal input and the Responses API remain outside this subset. Invalid budgets return 400, missing models 404,
and engine timeouts 504. The server uses continuous decoding without
speculation.

### What does HTTP cost?

```sh
HF_HUB_OFFLINE=1 python -m unittest discover -s tests
python examples/benchmark_server.py --offline --device cpu
python examples/benchmark_server.py --offline --device mps --precision fp16 --attention metal-decode
```

The [benchmark](examples/benchmark_server.py) compares direct engine streams
with the official async OpenAI client over loopback TCP. Both paths use
the same resident SmolLM2-135M, prompt and greedy 24-token target. Each
concurrency level gets one warm-up pair and six measured pairs, alternating
order. Every run must match text, token counts and finish reason.

| Apple M4 | Streams | Direct tok/s | SDK tok/s | First text in ms, direct → SDK |
| --- | ---: | ---: | ---: | ---: |
| CPU FP32 | 1 | 88.3 | 85.6 | 20.57 → 22.08 |
| CPU FP32 | 4 | 107.0 | 101.2 | 49.45 → 56.05 |
| MPS FP16 Metal decode | 1 | 149.7 | 147.0 | 12.31 → 13.97 |
| MPS FP16 Metal decode | 4 | 501.2 | 478.8 | 20.12 → 21.43 |

Throughput is the median aggregate output rate per wave. First text is the
median across waves of each wave's median time to the first nonempty delta.
At four MPS streams the complete client path cost 4.5% throughput and added
1.31 ms to first text. The client and server share an event loop here.
These [samples](benchmarks/server_smollm2_m4.json) include SDK parsing and
local transport, exclude startup, and cover short bursts only.

### References

[vLLM's serving interface](https://docs.vllm.ai/en/latest/serving/online_serving/openai_compatible_server/)
guided the use of a configurable base URL and a served model name.
[SGLang's chat handler](https://github.com/sgl-project/sglang/blob/main/python/sglang/srt/entrypoints/openai/serving_chat.py)
informed the separation of chat formatting and streaming from scheduling.
The response envelopes follow the OpenAI [chat](https://platform.openai.com/docs/api-reference/chat/create)
and [completion](https://platform.openai.com/docs/api-reference/completions/create)
references. The CLI enables [aiohttp handler cancellation](https://docs.aiohttp.org/en/stable/web_advanced.html#web-handler-cancellation).

## 21. Serving metrics

When a client slows down, measure where requests spend time before changing
batch size or the KV budget. Following [vLLM's production metrics](https://docs.vllm.ai/en/latest/usage/metrics/)
and [SGLang's opt-in monitoring](https://docs.sglang.io/docs/advanced_features/observability),
the server exposes Prometheus text on the same loopback port as inference.

```sh
python -m pip install -e '.[pytorch,server,client]'
inference-serve --offline --device mps --precision fp16 --attention metal-decode --enable-metrics
```

Send a few requests using the [quickstart](README.md#serve-the-model-locally).
In another terminal run `curl -s http://127.0.0.1:8000/metrics`. If you set
`INFERENCE_API_KEY`, pass `-H "Authorization: Bearer $INFERENCE_API_KEY"`.
To keep history, configure a Prometheus scraper for that endpoint. The
[registry](src/inference_engine/metrics.py) belongs to one engine and resets
on restart. Its only application label is a fixed set of request outcomes.
Prompts, IDs, checkpoint names and credentials stay out of the series.

### Reading a slowdown

- **Admission.** `inference_requests_waiting` measures callers waiting for a
  semaphore slot. `inference_requests_active` includes callers holding slots
  while waiting for the scheduler. The queue histogram ends at slot acquisition.
  If waiting grows, inspect the active count and busy rejections together.
- **First text.** The [stream producer](src/inference_engine/engine.py) records
  the first nonempty delta once, including admission, tokenization, scheduling
  and prefill. Stop matching can delay visible text. Buffered requests have
  no first-text sample. A late stream failure retains the first-text sample
  even though the client already received HTTP 200.
- **Outcomes.** Each engine admission attempt ends in success, busy, timeout,
  cancelled, invalid token budget or provider error. Earlier HTTP validation
  failures are excluded. Successful engine completions contribute latency and
  provider-reported token counts, including sampled stop delimiters. A slow
  consumer can delay the producer when its event queue fills.
- **KV pressure.** The collector reads host counters at scrape time. Available
  pages include idle, evictable prefixes. If available pages approach zero
  and preemptions rise, check recomputed tokens to quantify replay work.
  Prefix hits count lookups that reused at least one page. Reused tokens
  distinguish a short match from a long one. These snapshots can miss short
  peaks between scrapes.

Useful PromQL expressions for a single server follow.

| Question | Query |
| --- | --- |
| Completed output tokens per second | `rate(inference_generated_tokens_total[5m])` |
| p95 seconds to first text | `histogram_quantile(0.95, rate(inference_first_text_seconds_bucket[5m]))` |
| Fraction of KV pages pinned | `1 - inference_kv_available_pages / inference_kv_pages` |
| Rejections per second | `rate(inference_requests_total{outcome="busy"}[5m])` |

### Cost of instrumentation

```sh
python examples/benchmark_server.py --enable-metrics --offline --device mps --precision fp16 --attention metal-decode
```

With this flag the [benchmark](examples/benchmark_server.py) compares two
OpenAI SDK paths on the same resident Apple M4 SmolLM2-135M engine. It
alternates collection off and on between completed waves. Each concurrency
level gets a warm-up pair and ten measured pairs of 24-token streams.
Every output, token count and finish reason must match. An authenticated
scrape verifies all 55 instrumented streams including warm-ups, 1,320
generated tokens and full KV availability.

| Streams | Median tok/s off → on | Median client first text in ms off → on |
| ---: | ---: | ---: |
| 1 | 153.2 → 151.3 | 13.39 → 14.10 |
| 4 | 495.0 → 489.6 | 19.04 → 20.56 |

At four streams the observed difference was 1.1% lower throughput.
The [raw samples](benchmarks/metrics_smollm2_m4.json) cover short bursts
on one machine. Timing noise can affect small differences. Scraping took
place outside the timed intervals, so these numbers exclude scrape cost.

## 22. Cache-aware scheduling

Suppose the KV pool holds documents A and B. The pending queue starts
with C, D, A, B. FIFO may evict A and B while computing C and D, then
immediately recompute A and B. The engine already knows how to reuse pages.
Scheduling determines whether those pages survive long enough to be used.

The [SGLang paper](https://arxiv.org/pdf/2312.07104) describes longest
shared prefix first scheduling. [vLLM's automatic prefix caching](https://docs.vllm.ai/en/latest/features/automatic_prefix_caching/)
illustrates how a cached document saves prefill computation. Here the new
policy ranks pending requests by their exact reusable token count. Both
policies use the same existing paged cache and decoder.

### How admission works

1. [PrefixCache.match_tokens](src/inference_engine/prefix_cache.py) walks
   the same complete pages as a real lookup. The last prompt token still
   needs a forward pass to produce logits. Probing leaves reference counts,
   eviction order and hit statistics untouched.
2. [ContinuousBatchProvider](src/inference_engine/providers/continuous.py)
   computes remaining slots and pages at initial admission and refill.
   Only tokenized requests in the provider queue participate. The engine's
   semaphore queue and active decode rows retain their order.
3. The [LPM policy](src/inference_engine/providers/prefix_policy.py) examines
   up to 16 queued jobs and skips ranking if the window fits. For each slot
   it prefers the longest hit that fits and costs no more pages than the
   current head. Equal scores preserve arrival order. A cold request can
   be overtaken by at most four younger requests. This bounds overtakes,
   without promising a wall-clock deadline.
4. Prefill acquires pages normally. A probe is only a hint, since a chunked
   prefill may see different cache contents later. The original reservation
   checks still apply. A prefix hit saves computation without increasing the
   configured batch size or memory limit.

Use `schedule_policy="lpm"` together with `prefix_cache=True` and a page size
in Python. To try the local server with a small pool and room for a backlog,
run the following on Apple Silicon after caching the checkpoint.

```sh
inference-serve --offline --device mps --precision fp16 --attention metal-decode \
  --prefix-cache --schedule-policy lpm --batch-size 2 --slots 12 \
  --batch-tokens 576 --enable-metrics
```

Watch `inference_prefix_promotions_total` alongside
`inference_prefix_reused_tokens_total` at `/metrics`. One promotion counts
one request moved forward, even if it passes several others. FIFO remains
the default. Choose it when arrival order matters. LPM can delay cold
requests, and a cache shared between clients requires a common trust boundary.

### Benchmark against FIFO

```sh
python examples/benchmark_schedule.py --offline --device mps --precision fp16 --attention metal-decode
```

The [benchmark](examples/benchmark_schedule.py) uses one resident SmolLM2-135M
on Apple M4, with a fresh cache for each burst. Both policies enable prefix
caching. Twelve simultaneous requests compete for two rows and 576 KV slots
in 16-token pages. The first workload rotates four document IDs three times.
The control gives each request a distinct ID near the beginning. Each
request generates four greedy tokens. A single executor thread preserves
submission order. The benchmark checks text, usage and finish reason by
input position and verifies that all pages are reclaimable after each burst.

| Workload | Output tok/s FIFO → LPM | Median request ms FIFO → LPM | Hits FIFO → LPM |
| --- | ---: | ---: | ---: |
| Interleaved documents | 89.0 → 142.6 | 316.6 → 214.9 | 0 → 8 |
| Unique documents | 91.0 → 91.2 | 309.1 → 308.4 | 0 → 0 |

These are medians over six measured pairs after one warm-up pair, with
alternating order. In each interleaved burst four promotions enabled
2,048 tokens of reuse and reduced page evictions from 170 to 42. The
60.2% throughput increase applies to this prefill-heavy workload under
deliberate cache pressure. The unique control showed little change.
Longer generations, a larger cache or an empty queue leave less room
for improvement. [Raw samples](benchmarks/schedule_smollm2_m4.json).

## 23. Per-request sampling

With a shared random generator, an unrelated request can consume the
draw that would otherwise select your next token. This complicates
experiments comparing prompts or scheduler changes. A seed now creates
a private generator for each submitted job. Top-k and nucleus sampling
also give callers explicit control over the tail of the distribution.

The [vLLM sampling parameters](https://docs.vllm.ai/en/latest/api/vllm/sampling_params/)
and [SGLang sampling controls](https://docs.sglang.io/docs/basic_usage/sampling_params)
informed the interface. The local defaults preserve existing behavior.
Use the [server quickstart](README.md#serve-the-model-locally) and try this
with the same client.

```python
response = client.completions.create(
    model="local", prompt="Once upon a time", max_tokens=24,
    temperature=0.8, seed=42, top_p=0.9, extra_body={"top_k": 50},
)
print(response.choices[0].text)
```

Chat and text completions accept the same options, including streams.
The SDK passes the local top-k extension through `extra_body`. In Python,
use [TextRequest](src/inference_engine/text_generation.py) with the dynamic
or continuous batch provider. These controls are scoped to the batched
backend. Echo, standalone generation and speculative decoding have separate
interfaces.

### How one token is selected

1. Zero or omitted temperature stays greedy, including when a seed is set.
   For positive temperature the original temperature-only call still uses
   the existing device sampler when all new options are inactive.
2. [RowSampler](src/inference_engine/sampling.py) keeps the k highest logits.
   Zero disables this cap. Values at least as large as the vocabulary retain
   all tokens. Equal scores at a filtering boundary favor lower token IDs.
3. Compute FP32 softmax after subtracting the maximum and dividing by
   temperature. For top-p in (0, 1), retain the smallest descending prefix
   whose cumulative probability reaches p, including the crossing token.
   Renormalize before drawing. The default of 1 disables this step.
4. For example, probabilities 0.4, 0.3, 0.2 and 0.1 with top-p 0.55 retain
   two tokens. Apply top-k 2 first and the largest probability becomes
   0.4 / 0.7, already above 0.55. Only one token remains. Changing k can
   change the output distribution even when p stays fixed.

The [provider](src/inference_engine/providers/batched.py) attaches the
generator to the job's input row. [BatchDecoder](src/inference_engine/batch_decoder.py)
keeps the same row when compacting or refilling a batch. Replaying KV
history consumes no new draws until the next prediction. A signed 64-bit
seed, including zero, initializes a CPU PyTorch generator. Without a seed,
filtered sampling uses the shared CPU generator. Model computations still
run on the selected device. A fully controlled batch copies logits to the
host once per step.

A seed isolates random draws. Floating-point changes from batch shapes,
kernels, precision or library versions can still alter the distribution.
Compare runs on a fixed configuration. Tests cover exact probability
boundaries, RNG isolation, mixed greedy and sampled rows, forced preemption
and validation on both HTTP endpoints.

### Benchmark against temperature-only sampling

```sh
python examples/benchmark_sampling.py --offline --device mps --precision fp16 --attention metal-decode
```

The [benchmark](examples/benchmark_sampling.py) runs one resident SmolLM2-135M
on Apple M4 through the paged continuous provider. Each wave generates
24 tokens per request at temperature 0.8. The baseline uses the original
temperature sampler. After a warm-up round, eight measured rounds rotate
the mode order. Results are median aggregate output tokens per second.

| Sampling mode | 1 request | 4 concurrent requests |
| --- | ---: | ---: |
| Original temperature only | 143.2 | 455.0 |
| Seeded, full vocabulary | 134.1 | 374.6 |
| Seeded, top-p 0.9 | 97.4 | 192.7 |
| Seeded, top-k 50 then top-p 0.9 | 129.3 | 370.4 |

At four requests, combined filtering was 18.6% slower than the original
path. Full-vocabulary nucleus sampling sorts the entire vocabulary on
the CPU. A top-k cap usually reduces that sort to a small subset, at
the cost of changing the distribution. Host transfers and row-wise CPU
sampling remain optimization targets. The benchmark verifies repeated
text, usage and finish reasons within each seeded configuration. Different
distributions can produce different text. [Raw measurements](benchmarks/sampling_smollm2_m4.json).

## 24. Lossless top-p sorting

Section 23 showed that full-vocabulary nucleus sampling was expensive.
A cap of 50 tokens made it faster but could exclude tokens inside the
nucleus. This change keeps the full vocabulary and optimizes the sorting
step. The server selects the path automatically.

[vLLM's top-k/top-p sampler](https://docs.vllm.ai/en/latest/api/vllm/v1/worker/gpu/sample/topk_topp_sampler/)
identifies sorting as a bottleneck and separates optimized implementations
from a reference path. [SGLang's sampling parameters](https://docs.sglang.io/docs/basic_usage/sampling_params)
describe the cumulative probability rule for nucleus selection. Our
implementation targets the CPU sort after the existing device transfer.
The probability cutoff, tie order and random generator stay unchanged.

### How the keys work

The [decoder](src/inference_engine/llama.py) casts projection logits to
FP32. With FP16 projection outputs, widening leaves the low 13 mantissa
bits zero. This creates an opportunity to rank the original scores using
smaller keys. [stable_descending](src/inference_engine/logit_sort.py)
checks the actual values because model precision alone cannot establish
that a row is safe to convert.

1. Keep the stable PyTorch sort for small rows (under 4,096 elements),
   non-CPU or non-FP32 inputs, and tensors requiring gradients. On eligible
   rows, a bitwise OR rejects any nonzero low mantissa bit.
2. Convert to FP16 and back, then compare every FP32 bit. This catches
   overflow and subnormal values that passed the first check. Any loss
   or NaN sends the entire row to the original sort.
3. View the half values as unsigned 16-bit words. Keep negative encodings
   unchanged and map positive encodings to `0x8000 - bits`. Ascending
   integer order now gives descending logit order. Both signed zeros map
   to the same key. A stable NumPy integer argsort preserves token-ID
   order within ties.
4. Gather the original FP32 values by those indices. The existing
   [sampler](src/inference_engine/sampling.py) handles temperature, softmax,
   the cumulative threshold and the seeded draw. The same optimization
   applies if a tie at the top-k boundary requires a full stable sort.

The [equivalence tests](tests/test_logit_sort.py) check all 63,490
non-NaN binary16 encodings, signed zero, tied and strided rows, FP32
fallbacks, and exact filtered weights and token IDs.

### Paired benchmark on Apple M4

```sh
python examples/benchmark_logit_sort.py --offline --device mps --precision fp16 --attention metal-decode
python examples/benchmark_logit_sort.py --offline --device cpu --precision fp32
```

The [benchmark](examples/benchmark_logit_sort.py) swaps only the sort
function between the PyTorch implementation from `de1c3fe` and the new
automatic path. Both use the same resident SmolLM2-135M, paged continuous
batching, temperature 0.8, top-p 0.9 and no top-k cap. Every request
generates 24 tokens, using seeds starting at 42. The harness checks IDs
by seed, including special tokens, plus text, usage and finish reasons.
Timing includes token recording on both paths and excludes model loading
and HTTP. Each result is median aggregate output tokens per second over
eight alternating pairs after one warm-up pair.

| Device | Requests | Previous sort | Automatic path | Change |
| --- | ---: | ---: | ---: | ---: |
| MPS FP16 | 1 | 98.5 | 138.7 | +40.8% |
| MPS FP16 | 4 | 203.9 | 415.7 | +103.9% |
| CPU FP32 | 1 | 69.5 | 70.8 | +1.8% |
| CPU FP32 | 4 | 125.0 | 126.0 | +0.8% |

In the [MPS samples](benchmarks/logit_sort_smollm2_m4.json) every measured
four-request wave exceeded the fastest baseline wave. The
[CPU control](benchmarks/logit_sort_smollm2_cpu_m4.json) had overlapping
timings. Treat those small differences as noise. The benefit depends on
the distribution of logit values and on the host's integer sort. Greedy
decoding and temperature-only sampling skip this sort entirely.

## 25. Constrained choice decoding

A router expecting `route_0` or `route_1` can fail when the model emits
an explanation, punctuation or another label. Constrained decoding makes
membership in a finite set a property of every successful completion.
It still takes a capable model to select the right label.

The API follows [vLLM's structured choice example](https://docs.vllm.ai/en/latest/examples/features/structured_outputs/).
[SGLang's frontend](https://docs.sglang.io/docs/references/frontend/frontend_tutorial)
also exposes a choice list for tasks such as tool selection. The choice
decoder handles finite strings. For nested data, see [JSON Schema
decoding](#26-json-schema-constrained-decoding).

### Try it

With the [local OpenAI client](README.md#serve-the-model-locally), send the
following request. The same extension works on text completions and streams.

```python
labels = ["shipping", "refund", "account", "other"]
response = client.chat.completions.create(
    model="local",
    messages=[{"role": "user", "content": "Classify this ticket. I need a refund."}],
    max_completion_tokens=16,
    temperature=0,
    extra_body={"structured_outputs": {"choice": labels}},
)
label = response.choices[0].message.content
assert label in labels
print(label)
```

For direct use, pass `TextRequest("local", prompt, choices=tuple(labels))`
from [text_generation.py](src/inference_engine/text_generation.py) to a
dynamic or continuous batching engine with the matching model alias.

- Supply 1–64 distinct strings of 1–256 characters each. Case and whitespace
  count. Each label must fit the output limit and decode exactly without
  special tokens. Choose a budget large enough for the longest label.
- Stop strings could truncate a label, so the server rejects that combination.
  Invalid choices return HTTP 400 before streaming begins. Echo mode cannot
  enforce choices.
- A successful stream ends with `finish_reason="stop"`. Accumulate all text
  deltas before consuming the result. A disconnected stream may be incomplete.

### Inside the decoder

1. The [batch provider](src/inference_engine/providers/batched.py) builds a
   [token trie](src/inference_engine/choices.py) off the event loop. Each
   path spells the tokenizer's canonical encoding of one label. Compilation
   checks incremental detokenization using the same decoder as generation.
   The scheduler reserves output space for the longest path, even if the
   caller specified a larger maximum.
2. Each job carries a cursor. At a branch, the
   [decoder](src/inference_engine/batch_decoder.py) gathers legal logits
   in token-ID order, applies greedy selection or the existing temperature,
   top-k and top-p sampler, then maps back to a vocabulary ID. This restricts
   the distribution before sampling. Greedy local choices need not maximize
   the joint likelihood of the whole label.
3. A single legal continuation consumes no random draw. Each step still
   runs a model forward to advance KV state. At a leaf the decoder finishes
   immediately. If a label is also a token prefix of another, EOS becomes
   legal alongside the next edges. Selecting EOS counts one generated
   token without emitting text.
4. Each cursor stays attached to its request during batch compaction and
   preemption. KV replay rebuilds past activations without advancing the
   cursor again. Unconstrained jobs can occupy other rows in the same batch.

### Comparison with prompt-only generation

```sh
python examples/benchmark_choices.py --offline --device mps --precision fp16 --attention metal-decode
```

The [benchmark](examples/benchmark_choices.py) compares the existing greedy
path from `d15090b` with constrained generation on the same resident
SmolLM2-135M, Apple M4 and paged scheduler. Both receive the same prompt
listing four routes and the same three-token budget. The harness verifies
equal token counts, measures the whole wave including trie construction,
and excludes startup and HTTP. Each concurrency level gets a warm-up pair
and eight measured pairs with alternating order.

| Concurrent requests | Median wave ms, free → choice | Exact label, free → choice | Correct route, free → choice |
| --- | ---: | ---: | ---: |
| 1 | 25.82 → 26.45 | 0/8 → 8/8 | 0/8 → 2/8 |
| 4 | 40.15 → 41.48 | 0/32 → 32/32 | 0/32 → 8/32 |

At four concurrent requests the median wave took about 1.32 ms longer.
All 40 constrained responses were legal, yet just 10 matched the intended
route. The final four-request wave returned `route_0` for all four questions.
The workload repeats four simple prompts on a base model. It measures format
compliance and overhead, with too few distinct examples to estimate general
classification quality. [Raw results](benchmarks/choices_smollm2_m4.json).

## 26. JSON Schema constrained decoding

A finite choice trie can represent three category names cheaply. Enumerating
every combination of those categories, a free-form note and a variable-length
list is impractical. A grammar instead tracks which continuations are legal
after each token. This lets the model generate new content inside a specified
structure.

The API draws on [vLLM structured outputs](https://docs.vllm.ai/en/latest/features/structured_outputs/)
and [SGLang's schema sampling parameter](https://docs.sglang.io/docs/basic_usage/sampling_params).
We use [XGrammar's matcher](https://xgrammar.mlc.ai/docs/latest/api/python/grammar_matcher.html)
for token masks and a separate Draft 2020-12 validator for the emitted text.

### Try it locally

Refresh the optional dependencies with `python -m pip install -e '.[pytorch,server,client]'`.
Start the [local server](README.md#serve-the-model-locally). In a second terminal
using the same environment, run the following Python code.

```python
import json
from openai import OpenAI

client = OpenAI(base_url="http://127.0.0.1:8000/v1", api_key="local")
schema = {
    "type": "object",
    "properties": {
        "topic": {"type": "string", "enum": ["billing", "shipping"]},
        "urgent": {"type": "boolean"},
    },
    "required": ["topic", "urgent"],
    "additionalProperties": False,
}
answer = client.chat.completions.create(
    model="local", temperature=0, max_completion_tokens=64,
    messages=[{"role": "user", "content": "Extract topic and urgency. My card was charged twice!"}],
    response_format={
        "type": "json_schema",
        "json_schema": {"name": "ticket", "strict": True, "schema": schema},
    },
)
choice = answer.choices[0]
if choice.finish_reason != "stop":
    raise RuntimeError("Incomplete document. Check the token budget.")
print(json.loads(choice.message.content))
```

Both HTTP endpoints also accept `extra_body={"structured_outputs": {"json": schema}}`
in place of `response_format`. Direct callers can pass
`TextRequest("local", prompt, json_schema=schema)` to a dynamic or continuous
batch provider. Include the task and field meanings in the prompt. The grammar
restricts output tokens without adding instructions to the prompt.

### Supported schema profile

- The root must be an object or array. Every node needs a single explicit
  type. Nest objects and arrays, with string, integer, number, boolean or
  null values. String enums accept up to 128 values.
- Use `properties`, `required` and optionally `additionalProperties: false`.
  The compiler uses compact JSON, schema property order and declared fields
  only, even when `additionalProperties` is omitted. Arrays need `items` and
  can specify `minItems` and `maxItems` in the range 0–256.
- `title` and `description` are accepted annotations. The engine always
  constrains decoding, even if the wrapper's optional `strict` flag is false.
  Schema size is capped at 16 KiB after serialization, eight levels and
  128 nodes. References, combinators, regex patterns, numeric bounds and
  other unsupported keywords return HTTP 400. Stop strings and simultaneous
  constraints are rejected.
- Streams contain partial fragments. Wait for a successful terminal
  `stop` before consuming the assembled document. A token budget exhausted
  mid-document yields `length` and may leave incomplete JSON. Discard
  partial output after errors or disconnects.

### Follow a token

1. The [provider](src/inference_engine/providers/batched.py) lazily creates
   one compiler per resident tokenizer. Validation and compilation run off
   the event loop. The compiler caches up to 32 MiB of compiled grammars.
   Every request gets a fresh matcher and mask.
2. The [schema cursor](src/inference_engine/json_schema.py) asks for one bit
   per vocabulary entry. It removes special tokens and gathers legal IDs
   in ascending order. At a branch the existing greedy or seeded sampler
   sees only legal logits. A forced continuation consumes no random draw.
3. The [batch decoder](src/inference_engine/batch_decoder.py) advances the
   matcher once per new token. The cursor stays on the input row through
   compaction, pause and replay. A failed matcher retires its own row.
   Once the root closes, generation ends without an extra EOS token.
4. Before reporting success the provider parses and validates the actual
   decoded text. This checks the boundary between token masks and the
   incremental text decoder. [Offline tests](tests/test_json_schema.py)
   exercise this with a byte tokenizer and tiny Llama, including cancellation
   and forced KV recomputation.

### Prompt-only comparison on Apple M4

```sh
HF_HUB_OFFLINE=1 python -m unittest discover -s tests
python examples/benchmark_json_schema.py --offline --device mps --precision fp16 --attention metal-decode
```

The [benchmark](examples/benchmark_json_schema.py) compares the existing
unconstrained path from `98fd866` with the new grammar on one resident
SmolLM2-135M. Both modes use the same prompt, greedy decoding and a 24-token
cap. Each concurrency level gets a warm-up pair and eight alternating
measured pairs. Timings include provider validation and exclude model load,
first compilation, HTTP and the benchmark's independent scoring.

| Concurrent requests | Valid JSON matching schema, prompt → grammar | Both fields correct | Median wave ms | Aggregate output tok/s |
| --- | ---: | ---: | ---: | ---: |
| 1 | 0/8 → 8/8 | 0/8 → 2/8 | 149.8 → 98.2 | 160.2 → 152.8 |
| 4 | 0/32 → 32/32 | 0/32 → 8/32 | 180.6 → 131.1 | 531.6 → 457.5 |

Constrained outputs averaged 15 tokens versus 24 for prompt-only generation.
This explains how waves finished sooner despite lower throughput. Different
output lengths prevent isolating the per-token cost of masking in this test.
The final constrained wave labeled all four tickets as urgent billing issues.
Only 10 of 40 outputs had both fields correct. These four repeated prompts
demonstrate format compliance, with too little variety to estimate general
extraction accuracy. [Raw measurements](benchmarks/json_schema_smollm2_m4.json).

## 27. Tool calling

A shared JSON schema can require a function name and an argument object,
yet still allow a stock symbol as an airport code. Each tool now contributes
a separate grammar branch that pairs its exact name with its own parameters.
A client can also match the result of a local function to the right chat turn.

The selection modes follow [vLLM's tool interface](https://docs.vllm.ai/en/latest/features/tool_calling/).
The [SGLang function calling example](https://docs.sglang.io/cookbook/autoregressive/Meta/MuseSparkOpen)
illustrates the client loop. The engine uses its existing XGrammar backend
with a compact JSON envelope and text prompts. It does not require a
checkpoint-specific parser.

### Try a complete turn

Start the [local server](README.md#serve-the-model-locally). In another
terminal with the same environment, run the [airport example](examples/tool_calling.py).

```sh
python examples/tool_calling.py
```

The example deliberately forces a single lookup so that the protocol can be
tested independently of routing ability. The client checks the finish
reason, name and arguments, calls a local Python function, appends the
assistant message, then sends the result as a `tool` message with the
matching `tool_call_id`. The second request uses `tool_choice="none"`.
On SmolLM2-135M the lookup returned San Francisco International Airport,
but the base model repeated part of the history in its reply. The result
printed by the local function is the authoritative value.

### Request contract

Pass `tools` to `client.chat.completions.create`. Each entry has
`type="function"` and a `function` object with a unique name, optional
description and object-valued `parameters` schema. Omit parameters for a
zero-argument function. The [schema profile](#26-json-schema-constrained-decoding)
applies to each active function. Names accept 1–64 ASCII letters, digits,
underscores or hyphens. The declaration limit is 16 functions and 16 KiB
of compact JSON. The server enforces schemas even when strict is false.

| Tool choice | Permitted output |
| --- | --- |
| `"auto"` or omitted with tools | One function call or a text answer |
| `"required"` | One call to a declared function |
| `{"type":"function","function":{"name":"airport_lookup"}}` | Only the named function |
| `"none"` | Ordinary chat without tool generation |

Use the modern `tools` and `tool_choice` fields. Legacy `functions` and
parallel calls are unsupported. Omit `parallel_tool_calls` or set it to
false. Active tools cannot be combined with stop strings, response formats
or other structured output constraints.

### From logits to a call

1. [Tool parsing](src/inference_engine/tool_calling.py) checks declarations,
   selection and history. The model sees function descriptions and
   schemas in a system instruction. Assistant calls and tool results are
   converted to text for existing chat templates. The API checks call IDs
   for duplicate, missing or mismatched results and omits IDs from the
   model prompt.
2. The [schema compiler](src/inference_engine/json_schema.py) constructs
   an internal union of closed objects. Each branch fixes the function
   name and constrains its arguments. Auto adds a text branch. External
   schemas still cannot supply arbitrary unions.
3. [Batched generation](src/inference_engine/providers/batched.py) applies
   masks before sampling and validates the completed object. Usage counts
   include the internal JSON envelope. The [HTTP adapter](src/inference_engine/http_api.py)
   converts a call to `message.tool_calls[0]` with a fresh ID, JSON string
   arguments, null content and `finish_reason="tool_calls"`.
4. For streaming, the server sends the assistant role and then buffers the
   envelope until validation. It emits one complete call delta at index 0
   or one text delta for an automatic answer. This delays visible output
   but keeps unfinished arguments out of the client. On `length` it
   returns no call. Wait for the terminal reason before acting.

The server never executes submitted functions. Applications should dispatch
only explicitly allowed operations, check arguments against the user's
intent and permissions, and treat tool results as untrusted data.

### Benchmark against the JSON Schema path

```sh
HF_HUB_OFFLINE=1 python -m unittest discover -s tests
python examples/benchmark_tools.py --offline --device mps --precision fp16 --attention metal-decode
```

The [benchmark](examples/benchmark_tools.py) runs the official OpenAI SDK
over loopback with one resident SmolLM2-135M on Apple M4. Both paths use
identical prompt text, greedy decoding and a 40-token cap. The previous
JSON Schema path from `20e7d49` allows two names and four codes in a common
object. The new required-tool path binds SFO and JFK to airport lookup and
IBM and AMD to stock quotes. The harness checks each result against the
selected function's schema, then separately checks the requested name
and code. Timing includes HTTP, SDK parsing and client-side checking,
with no external tool execution.

| Concurrent requests | Valid name and arguments, shared → tools | Exact task match | Median wave ms |
| --- | ---: | ---: | ---: |
| 1 | 4/8 → 8/8 | 2/8 → 2/8 | 136.62 → 137.88 |
| 4 | 16/32 → 32/32 | 8/32 → 8/32 | 223.84 → 219.56 |

After one warm-up pair, eight measured pairs alternated order at each
concurrency. Both modes generated 710 tokens across 40 measured requests.
The small timing differences give little evidence of a speed change.
Schema compliance rose from 50% to 100%, while exact task accuracy stayed
at 25% on four repeated prompts. A schema-valid call can still select the
wrong operation. [Raw samples](benchmarks/tools_smollm2_m4.json).

## 28. Native Qwen2 and Qwen2.5

Before this change, Qwen could run through the Hugging Face fallback.
The local paged scheduler, chunked prefill and Metal decode path require
the engine's own decoder. Qwen2.5 uses the `qwen2` model type, so one
architecture adapter covers both generations of dense text checkpoints.

### Try an instruction-tuned model

From the repository root with the environment activated, run the following
on Apple Silicon. Add `--offline` after downloading the weights. The CPU
version uses the same command without the device, precision and attention
options.

```sh
inference-serve --model Qwen/Qwen2.5-0.5B-Instruct \
  --device mps --precision fp16 --attention metal-decode --prefix-cache
```

Use the default alias `local` in a second terminal. The server applies the
tokenizer's chat template and avoids inserting special tokens twice.

```python
from openai import OpenAI

client = OpenAI(base_url="http://127.0.0.1:8000/v1", api_key="local")
reply = client.chat.completions.create(
    model="local", temperature=0, max_tokens=24,
    messages=[{"role": "user", "content": "What is the capital of France? Give only the city name."}],
)
print(reply.choices[0].message.content)
```

On the test machine, both FP16 and INT8 returned Paris and stopped. Both
also summarized the [local airport lookup](examples/tool_calling.py) correctly
after receiving its result. Each server process still hosts one checkpoint.

### What changes between model families

[Architecture dispatch](src/inference_engine/architectures.py) reads the
checkpoint's `model_type` and validates it before allocating layers. The
[loader](src/inference_engine/llama_weights.py) constructs the selected
shapes on the meta device, then strictly assigns checkpoint tensors.
A missing bias or an incompatible output head fails at load time.
Existing imports of `LlamaDecoder`, `LlamaSpec` and `load_llama` still work.

[vLLM's Qwen2 implementation](https://docs.vllm.ai/en/v0.10.2/api/vllm/model_executor/models/qwen2.html)
and [SGLang's Qwen2 implementation](https://github.com/sgl-project/sglang/blob/main/python/sglang/srt/models/qwen2.py)
use biased QKV projections and a bias-free output projection. We retain
the separate Q, K and V matrices from the checkpoint. The shared
[attention layer](src/inference_engine/llama_layers.py) computes each
projection as `x @ W.T + b` for Qwen2. Dropping the query or key bias
changes the vectors before rotary embedding and therefore the attention
scores. Llama keeps its original bias-free projections. Both share
RMSNorm, SwiGLU, grouped attention, rotary tables and cache management.

[INT8 conversion](src/inference_engine/quantization.py) keeps the biases
in FP16 and adds them once after the packed matmul. The fallback uses
the bias argument of the linear operator. The embedding and output head
keep the checkpoint's tying convention.

The [tested configuration](https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct/blob/main/config.json)
has 24 layers, 14 query heads, two KV heads and a head dimension of 64.
Each KV head serves seven query heads. FP16 KV storage per token is
`24 × 2 × 2 × 64 × 2 = 12,288` bytes. Its rotary base is 1,000,000.
A window size is present but windowing is explicitly disabled.
The [runner](src/inference_engine/torch_runner.py) reads the optional
generation configuration for stop IDs, including both 151645 and 151643
on this checkpoint. Sampling settings remain controlled by each request.

Supported checkpoints use dense full attention, standard split-half RoPE,
SiLU and either single-file or indexed safetensors. Active sliding windows,
scaled RoPE, MoE and multimodal variants remain outside this loader.
[Section 34](#34-native-qwen3) extends Metal attention to 128-wide heads alongside 64. Use PyTorch
attention for other supported head dimensions.

### Correctness

```sh
HF_HUB_OFFLINE=1 python -m unittest discover -s tests
python examples/verify_llama.py --model Qwen/Qwen2.5-0.5B-Instruct --offline --preallocate --max-tokens 12 --json
```

[Offline tests](tests/test_qwen2.py) use small independent Transformers
models with deliberately nonzero biases, tied and untied heads, static and
paged KV, compact precision and unsupported configuration checks.
The [pretrained verification](benchmarks/qwen2_parity_m4.json) used revision
`7ae557604adf67be50417f59c2c2f167def9a775` on CPU in FP32. It compares
every block and logit tensor on three prompts, then cached native logits
against full-prefix Hugging Face recomputation. The reference uses greedy
decoding with repetition penalty 1.0 so both sides select raw argmax.

All 36 token IDs and decoded text matched. Maximum absolute differences
were 0.0000878 across block outputs, 0.0000693 on prefill logits and
0.000167 on cached logits. The original SmolLM2 verifier also passed
on three prompts with six greedy steps each.

### Performance on Apple M4

```sh
python examples/benchmark_architectures.py --offline --device cpu
python examples/benchmark_architectures.py --offline --device mps
python examples/benchmark_tools.py --offline --model Qwen/Qwen2.5-0.5B-Instruct --device mps --precision fp16 --attention metal-decode
```

The [benchmark](examples/benchmark_architectures.py) measures a 64-token
prefill followed by 16 greedy decode steps. It alternates execution order
over six measured pairs after a warm-up pair. Rates below are medians for
the entire batch, excluding loading, tokenization and HTTP.

| Device and path | Batch 1 prefill ms | Batch 1 tok/s | Batch 4 prefill ms | Batch 4 tok/s |
| --- | ---: | ---: | ---: | ---: |
| CPU FP32, Hugging Face Qwen | 78.7 | 29.7 | 169.7 | 68.1 |
| CPU FP32, native Qwen | 79.3 | 29.1 | 174.3 | 66.5 |
| MPS FP16, native SmolLM2-135M | 12.3 | 162.8 | 31.2 | 571.3 |
| MPS FP16, native Qwen2.5-0.5B-Instruct | 27.3 | 73.1 | 77.9 | 271.6 |

The [CPU comparison](benchmarks/qwen2_cpu_m4.json) uses identical Qwen
weights and verifies the same generated IDs. The native paged path was
about 2.3% slower at batch four than the existing Transformers cache path.
The [MPS comparison](benchmarks/qwen2_mps_m4.json) holds the native paged
Metal decode path constant and changes models. The checkpoints differ in
size, vocabulary and tokenizer, so the gap cannot isolate architectural cost.

On the previous four repeated [tool tasks](examples/benchmark_tools.py),
[Qwen](benchmarks/tools_qwen2_m4.json) matched the requested name and code
40/40 times versus 10/40 for [SmolLM2](benchmarks/tools_smollm2_m4.json).
Both returned 40 schema-valid calls. Median four-request SDK latency
increased from 219.6 to 360.7 ms. This is a small instruction-following
check. Model size, training, chat formatting and token counts all changed.

## 29. Groupwise INT4 weights

When decoding one token, the engine reads every projection matrix for very
little arithmetic per weight. Reducing bytes per weight can help when those
reads limit throughput. Processing a prompt reuses each matrix across many
tokens, so packed kernel efficiency matters more. We measure both phases.

### What happens at load time

1. `llama_weights.py` loads the ordinary floating-point safetensors checkpoint.
   `quantization.py` replaces Q, K, V, output, gate, up and down projections
   in every Llama or Qwen2 block. Embeddings, output head, norms, biases,
   activations and KV stay FP16. Rotary frequencies stay FP32.
2. `int4.py` divides each output row into groups of 32 input channels.
   Local ranges reduce the impact of an outlier on unrelated weights.
   Pad a partial group with zeros, then trim it during reconstruction.
3. For each group store FP16 scale `s ≈ (max - min) / 15` and center
   `c ≈ min + 8s`. Floor the scale at the smallest positive FP16 value
   and use the value itself as the center for constant groups. Quantize
   with the rounded metadata that the kernel will actually read.
   `q = clamp(round((w - c) / s), -8, 7) + 8`, so
   `w_hat = (q - 8) * s + c`. Even indices occupy the low four bits.
4. Each aligned group takes 16 bytes of codes plus 4 bytes of metadata.
   That is **5 effective bits per projection weight**, down from 16.
   The large uncompressed vocabulary matrices reduce whole-model savings.
   KV allocation is identical to FP16 and INT8.

On MPS, a cached check compares the installed PyTorch converter's output
against our byte layout for each aligned shape. A match lets us view the
same bytes as the packed matrix for `_weight_int4pack_mm`. The model holds
no second copy of the projection. CPU, CUDA and incompatible layouts use
a portable fallback that temporarily reconstructs each FP16 matrix for
`F.linear`. This costs workspace and time. Qwen biases are added once.

The [vLLM AWQ layer](https://docs.vllm.ai/en/v0.9.0/api/vllm/model_executor/layers/quantization/awq.html)
informed the grouped metadata and packing checks. [SGLang's AWQ dispatch](https://github.com/sgl-project/sglang/blob/main/python/sglang/srt/layers/quantization/awq/awq.py)
informed the separation of layer selection and backend support. Our format
uses direct round-to-nearest quantization without calibration. Prequantized
AWQ and GPTQ files are unsupported.

### Apple M4 measurements

PyTorch 2.16.0, MPS, paged KV, Metal decode attention, 64 prompt tokens
per request and 16 decode steps. One warm-up per mode and batch, then
four timed runs with rotated order. Medians below. Decode is aggregate
tokens/s. MiB counts model parameters and buffers only, excluding KV,
temporary allocations, loading and allocator overhead.

| Model | Mode | MiB | Prefill ms B1 | Decode B1 | Prefill ms B4 | Decode B4 | Top-1 vs FP32 | NLL nats |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| SmolLM2-135M | FP32 | 513.13 | 13.38 | 123.39 | 34.45 | 454.75 | 100% | 1.972 |
| | FP16 | 256.57 | 11.73 | 177.73 | 29.78 | 618.50 | 100% | 1.972 |
| | INT8 | 155.61 | 14.17 | 179.09 | 33.42 | 693.89 | 95.8% | 2.060 |
| | INT4 | 117.35 | 32.93 | 171.65 | 120.51 | 680.43 | 74.6% | 2.418 |
| Qwen2.5-0.5B-Instruct | FP32 | 1884.59 | 34.07 | 44.63 | 94.89 | 168.41 | 100% | 2.022 |
| | FP16 | 942.29 | 25.54 | 80.70 | 74.39 | 302.09 | 100% | 2.022 |
| | INT8 | 601.62 | 27.54 | 112.83 | 78.14 | 350.96 | 94.9% | 2.017 |
| | INT4 | 473.07 | 89.41 | 126.73 | 350.14 | 344.01 | 82.9% | 2.342 |

INT4 saved 128.55 MiB over INT8 on Qwen and raised single-stream decode
by 12.3%. Its additional 61.87 ms of prompt time would take roughly 64
generated tokens to recover if these rates held. For SmolLM2 the main
gain was the 38.26 MiB saved. INT8 had faster median batch-four decode
on both. Small timing differences can be noise.

Top-1 agreement compares argmax at identical teacher-forced prefixes.
NLL measures the probability assigned to the actual next token. Both
diagnostics cover only four texts (118 SmolLM2 and 117 Qwen positions).
Higher INT4 NLL on both warrants testing the desired task before deployment.

Raw [SmolLM2](benchmarks/int4_smollm2_m4.json) and
[Qwen](benchmarks/int4_qwen2_m4.json) results include KL, KV bytes,
individual samples and packed Metal eligibility (210/210 and 168/168).

```sh
python examples/benchmark_precision.py --offline --device mps --attention metal-decode --length 64 --steps 16 --repeats 4
python examples/benchmark_precision.py --offline --device mps --attention metal-decode --length 64 --steps 16 --repeats 4 --model Qwen/Qwen2.5-0.5B-Instruct
```

## 30. AWQ calibration for INT4

The original groupwise INT4 packer sees weights alone. In a linear layer,
the output error is `X (W_hat - W)^T`. A small rounding error in a column
with large input activations can dominate that sum. AWQ uses representative
inputs to give those columns a finer effective quantization step.

### How the offline search works

1. `examples/calibrate_awq.py` tokenizes UTF-8 text without special tokens,
   takes up to eight non-overlapping 64-token windows by default and drops
   any incomplete tail. A shorter input becomes one short window. Choose
   `--samples` and `--length` to fit your CPU memory. For production use
   representative prompts in the same chat format as inference.
2. `awq.py` runs an FP32 CPU decoder block by block without computing
   vocabulary logits. At each projection input it measures the channel
   statistic `a = mean(abs(X), tokens)` with a small positive floor.
3. For each exponent in `[0, .2, .4, .6, .8, 1]`, form `s = a ** exponent`,
   normalize by the geometric mean of its extremes and bound to [0.01, 100].
   Multiply weight columns by `s`, run the real 32-weight INT4 packer,
   unpack and divide by `s`. Choose the candidate minimizing the sum of
   squared output errors across the projections sharing that input.
   Zero reproduces the unscaled candidate. The search is local, so it
   cannot guarantee lower end-to-end error on new text.
4. `awq_file.py` saves three FP32 vectors per block in safetensors.
   SHA-256 digests of the config and weight file plus a format version and
   group size prevent accidental reuse across checkpoints. Verification
   reads the full weight file at load time. The file contains no prompt text.
5. `llama_weights.py` validates the scales and packs one block at a time.
   For diagonal `D = diag(s)`, the identity `(X D^-1) (W D)^T = X W^T`
   holds before quantization. Fold the inverse into each producer so the
   existing Metal and portable kernels run unchanged.

| Scaled columns | Where the inverse goes |
|---|---|
| Q, K, V together | Input RMSNorm gain |
| Gate and up together | Post-attention RMSNorm gain |
| Down | Up projection output rows, since the other branch passes through SiLU |

Qwen QKV biases stay unchanged. Attention output projections still use
plain INT4. This section covers scale-only calibration.
Section 31 adds optional clipping. Third-party AWQ checkpoint import remains
unsupported. A separate speculative
draft keeps its original precision settings without the target's scales.

The [vLLM LLM Compressor AWQ example](https://docs.vllm.ai/projects/llm-compressor/en/0.8.0/examples/awq/)
informed the offline workflow and layer mappings. [SGLang's AWQ implementation](https://github.com/sgl-project/sglang/blob/main/python/sglang/srt/layers/quantization/awq/awq.py)
informed separating packed layer execution from calibration. The
[original AWQ scale search](https://github.com/mit-han-lab/llm-awq/blob/main/awq/quantize/auto_scale.py)
informed exponent search and inverse folding.

### M4 results

Calibration used [this sample](examples/awq_calibration.txt) with the default
settings. SmolLM2 used 512 tokens in 2.16 s and produced 329,176 bytes.
Qwen used 448 tokens in 7.30 s and produced 644,328 bytes. These times cover
the FP32 activation pass and search, excluding loading, hashing and saving.

PyTorch 2.16.0 on Apple M4, MPS with paged KV and Metal decode attention.
One warm-up and six rotated timed runs per batch size with 64 prompt tokens
and 16 decode steps. Timing columns show median prefill ms and aggregate
decode tokens/s. MiB counts model tensors only. The four separate evaluation
texts cover 118 SmolLM2 and 117 Qwen teacher-forced positions.

| Model | Mode | MiB | Top-1 vs FP32 | KL from FP32 | NLL | B1 ms / tok/s | B4 ms / tok/s |
|---|---|---:|---:|---:|---:|---:|---:|
| SmolLM2-135M | INT4 | 117.35 | 74.6% | 0.4221 | 2.418 | 33.2 / 166.1 | 125.0 / 672.6 |
| | INT4 + AWQ | 117.35 | 89.0% | 0.1125 | 2.116 | 33.3 / 169.2 | 122.5 / 668.0 |
| Qwen2.5-0.5B-Instruct | INT4 | 473.07 | 82.9% | 0.3717 | 2.342 | 93.2 / 121.8 | 369.9 / 333.9 |
| | INT4 + AWQ | 473.07 | 82.9% | 0.1139 | 2.077 | 91.6 / 121.9 | 360.5 / 332.3 |

KL and NLL are mean nats per position. Lower is better. Qwen illustrates
why argmax alone misses changes in probability mass. The hit count stayed
the same while the model assigned more probability to the observed text on
average. FP32 NLL was 1.972 for SmolLM2 and 2.022 for Qwen. These small
samples do not establish task accuracy or a throughput advantage.

See raw [SmolLM2](benchmarks/awq_smollm2_m4.json) and
[Qwen](benchmarks/awq_qwen2_m4.json) samples. To reproduce with cached
models, use fresh output paths. The calibration command refuses to overwrite
an existing scale file.

```sh
python examples/calibrate_awq.py --offline --text examples/awq_calibration.txt --output smol.awq.safetensors
python examples/benchmark_precision.py --offline --device mps --attention metal-decode --length 64 --steps 16 --repeats 6 --awq-scales smol.awq.safetensors
python examples/calibrate_awq.py --offline --model Qwen/Qwen2.5-0.5B-Instruct --text examples/awq_calibration.txt --output qwen.awq.safetensors
python examples/benchmark_precision.py --offline --model Qwen/Qwen2.5-0.5B-Instruct --device mps --attention metal-decode --length 64 --steps 16 --repeats 6 --awq-scales qwen.awq.safetensors
```

## 31. AWQ clipping search

After AWQ channel scaling, a single extreme weight can still stretch the
range shared by 32 weights. Clipping sacrifices some accuracy on that
outlier to give the other weights finer spacing between INT4 levels.
Whether this helps depends on which inputs activate those weights.

### Search and execution

- `examples/calibrate_awq.py --clip` runs the existing scale search on FP32
  activations. It also searches value, attention output, gate, up and down
  projections. Query and key keep their AWQ scaling. Independent clipping
  of those two projections ignores their joint effect on attention scores.
- `awq.py` supplies the inputs and weights in their folded coordinates.
  For example, up projection columns receive the gate/up scale, and its
  rows receive the inverse down scale. A temporary hook captures the
  attention output projection input before the residual addition.
- `awq_clip.py` tests ten symmetric bounds per output row and input group,
  from 100% through 55% of the group's maximum absolute weight in 5%
  steps. It clamps the weights, packs and unpacks with the native affine
  INT4 code and compares against the **original scaled weights**. A tie
  keeps the wider range. The first candidate preserves scale-only AWQ.
- For group activations `X` and weight error `d`, the squared error in
  the group's output is `||X d||² = dᵀ (Xᵀ X) d`. Compute the 32 by 32
  Gram matrix once per input group and evaluate up to 256 output rows
  together. This avoids allocating a token-by-row tensor for every group.
  The objective ignores cross-group cancellation and downstream nonlinear
  effects, so individual improvements need not improve every prediction.
- `awq_file.py` stores each shrink percentage in one byte alongside the
  scales in a native v2 file. The loader still accepts v1 scale-only files.
  It validates the checkpoint, keys, shapes, dtypes and grid before
  folding, clipping and packing one layer at a time. The percentages are
  discarded after loading. No extra inference kernels or KV memory are needed.

The [vLLM LLM Compressor workflow](https://docs.vllm.ai/projects/llm-compressor/en/stable/examples/awq/)
informed calibration and layer mappings. [SGLang's AWQ Marlin scheme](https://github.com/sgl-project/sglang/blob/main/python/sglang/srt/layers/quantization/awq/schemes/awq_marlin.py)
informed the separation between offline choices and packed execution.
The grid and projection exclusions follow [MIT's AWQ clipping search](https://github.com/mit-han-lab/llm-awq/blob/main/awq/quantize/auto_clip.py).
The engine retains its own INT4 format and Apple Metal execution path.

### Matched comparison on Apple M4

PyTorch 2.16.0, paged KV and Metal decode attention. Each mode ran one
warm-up and eight timed trials with rotated order, 64 prompt tokens and 16
decode steps. Medians report aggregate tokens/s. The benchmark checked
exact equality of all scale vectors between the two AWQ files. Four
held-out texts supplied 118 SmolLM2 and 117 Qwen teacher-forced positions.
KL measures divergence from the FP32 distribution. NLL scores the actual
next token. Both are in nats per position and lower is better.

| Model | AWQ | Top-1 vs FP32 | KL | NLL | B1 prefill ms | B1 tok/s | B4 tok/s |
|---|---|---:|---:|---:|---:|---:|---:|
| SmolLM2-135M | Scales | 89.0% | 0.11246 | 2.1161 | 32.44 | 171.97 | 654.21 |
| | Scales + clipping | 88.1% | 0.09657 | 2.0582 | 33.47 | 173.76 | 644.70 |
| Qwen2.5-0.5B-Instruct | Scales | 82.9% | 0.11394 | 2.0767 | 92.68 | 119.32 | 348.62 |
| | Scales + clipping | 87.2% | 0.06743 | 2.0545 | 91.48 | 122.02 | 331.84 |

Model tensors stayed at 117.35 MiB and 473.07 MiB respectively. KL fell
14.1% and 40.8%. SmolLM2 matched one fewer FP32 top prediction and Qwen
matched five more. Batch-four throughput was lower in both runs. These
measurements support testing clipping on representative requests before
selecting a default. They establish neither a speedup nor general accuracy.

| Model | Calibration tokens | Groups narrowed / searched | Scale-only time | With clipping | New file bytes |
|---|---:|---:|---:|---:|---:|
| SmolLM2 | 512 | 1,506,135 / 2,903,040 | 2.16 s | 6.02 s | 3,243,912 |
| Qwen | 448 | 5,381,417 / 10,493,952 | 7.30 s | 19.39 s | 11,147,736 |

Scale-only calibration times come from section 30. Both timings exclude
loading, hashing and saving. Raw [SmolLM2](benchmarks/awq_clip_smollm2_m4.json)
and [Qwen](benchmarks/awq_clip_qwen2_m4.json) samples include FP32 and
plain INT4 controls. To reproduce, use fresh output names. For Qwen add
`--model Qwen/Qwen2.5-0.5B-Instruct` to every command.

```sh
python examples/calibrate_awq.py --offline --text examples/awq_calibration.txt --output scales.safetensors
python examples/calibrate_awq.py --offline --text examples/awq_calibration.txt --clip --output clipped.safetensors
python examples/benchmark_precision.py --offline --device mps --attention metal-decode --length 64 --steps 16 --repeats 8 --awq-scales scales.safetensors --awq-clip clipped.safetensors
python examples/pytorch.py --offline --device mps --scratch --preallocate --precision int4 --awq-scales clipped.safetensors "The planets are"
```

## 32. Prequantized INT4 checkpoints

A calibration file stores instructions for adjusting floating-point weights.
A packed checkpoint stores the result. Previously every process opening a
clipped AWQ model read the source weights, verified the scale file against
the source, folded the channel scales, clipped the weights and packed all
seven projections per block. Exporting once moves that work out of startup.

### What is saved

- `examples/export_int4.py` loads the existing CPU scratch path, optionally
  with scale-only or clipped AWQ. `save_int4` in `int4_checkpoint.py` also
  accepts an already packed decoder. Pass the tokenizer for a runnable
  bundle. The CLI always does so. It saves the attached generation config
  when present, preserving Qwen's multiple stop IDs.
- `config.json` contains the native architecture fields and a versioned
  `native_int4` descriptor. The original Transformers version guides local
  tokenizer detection. A config digest in the safetensors header catches
  mismatched config files. It does not authenticate the weight payload.
- `model.safetensors` stores the actual packed bytes, FP16 scale and center
  pairs, biases and remaining floating-point weights. For output width N
  and input width K, the packed matrix is [N, ceil(K/32) × 16] with even
  indices in the low nibble. Metadata is [ceil(K/32), N, 2]. A tied output
  head reuses the embedding. FP32 rotary frequencies are derived from config.
- The writer validates the tensor layout, stages the files in a temporary
  sibling directory and renames it after saving. Choose a new destination.
  Keep the floating-point source if you plan to recalibrate or change format.

### What is loaded

`llama_weights.py` detects the descriptor. Use `--precision int4` and omit
`--awq-scales` to avoid applying calibration twice. `Int4Linear.checkpoint_shell`
creates shape-only projection buffers on the meta device. The loader checks
the format, tensor keys, shapes, dtypes, finite floating-point data and
positive scales before assigning the safetensors tensors directly. The
runtime still uses the existing Metal or portable path. No source model or
scale file is needed at startup. The native exporter writes one weight file. Section 33 adds indexed loading.
External AWQ, GPTQ and compressed-tensors imports remain unsupported.

The [vLLM LLM Compressor one-shot workflow](https://docs.vllm.ai/projects/llm-compressor/en/latest/guides/entrypoints/oneshot/)
informed the separation between offline quantization and loading.
[SGLang's AWQ Marlin scheme](https://github.com/sgl-project/sglang/blob/main/python/sglang/srt/layers/quantization/awq/schemes/awq_marlin.py)
informed declaring packed weight and metadata shapes before assignment.

### Apple M4 benchmark

PyTorch 2.16.0 on MPS. Both paths used the same clipped AWQ weights.
`examples/benchmark_int4_load.py` compared every state tensor with zero
tolerance, checked prompt tokenization, chat template and stop IDs, then
compared logits for prefill and seven cached steps. All 482 SmolLM2 and
458 Qwen tensors matched, as did all eight logit vectors per model.

Each trial created a fresh runner in the same process with a warm filesystem
cache. One warm-up per mode preceded four measured runs with alternating
order. Median load includes tokenizer setup, model loading, validation and
synchronized device transfer. Start to token also includes greedy generation
of the first token. These timings exclude Python startup, downloads and
one-time export. They measure startup savings, not steady-state decode speed.

| Model | Pack on load | Prepacked | Load speedup | Start to token, before → after |
|---|---:|---:|---:|---:|
| SmolLM2-135M | 508 ms | 181 ms | 2.80× | 517 → 190 ms |
| Qwen2.5-0.5B-Instruct | 1,506 ms | 353 ms | 4.26× | 1,527 → 373 ms |

SmolLM2 went from 256.60 MiB of source weights plus 3.09 MiB of calibration
to 117.40 MiB of packed weights. Qwen went from 942.32 + 10.63 MiB to
473.12 MiB. These figures exclude tokenizer and config files. The final
resident model tensors are the same size for both loading paths.

Raw [SmolLM2](benchmarks/int4_load_smollm2_m4.json) and
[Qwen](benchmarks/int4_load_qwen2_m4.json) samples include exact byte counts.
To repeat with a clipped file from section 31, use the same source model
for both commands. Add `--model Qwen/Qwen2.5-0.5B-Instruct` to both for Qwen.

```sh
python examples/export_int4.py --offline --awq-scales clipped.safetensors --output build/packed
python examples/benchmark_int4_load.py --offline --device mps --awq-scales clipped.safetensors --packed build/packed
inference-serve --offline --model build/packed --precision int4 --device mps --attention metal-decode
```

## 33. Streaming sharded safetensors

A Hugging Face checkpoint can distribute named tensors across several files.
The index `model.safetensors.index.json` maps each tensor to one shard.
File boundaries need not match decoder blocks. Concatenating all the state
dictionaries would keep source tensors alive during quantization. That can
make startup exceed the memory budget even when the final INT4 model fits.

### Loading order

1. `checkpoint_files.py` resolves the config first. For Hub snapshots it
   pins subsequent weight lookups to the resolved revision and honors
   offline mode. A present index takes precedence over a monolith.
   Without an index the existing `model.safetensors` path remains available.
2. The reader accepts flat shard filenames, reads only listed shards, and
   checks each header against the index. Duplicate JSON keys, missing
   files, unsafe names and mismatched tensor sets fail before assignment.
   Hub loading caches all required files on disk before materializing
   blocks. Streaming here describes CPU weight processing.
3. `stream_weights.py` compares normalized names against the meta model.
   It loads the embedding, each decoder block, the final norm and any
   untied head. Each unit groups its requested keys by file. A block can
   span shards and a shard can be reopened for multiple blocks. Redundant
   tied heads must agree with the original embedding before conversion.
4. After strict assignment the loader converts the current block to its
   final precision. INT8 and INT4 replace projections immediately. AWQ
   validates all scales first, then folds and optionally clips each block
   before packing. Source projections can be released before the next
   block. Large FP16 finite checks use chunks of at most 1,048,576 values.
5. Native prepacked shards bypass quantization and must preserve the
   native format metadata in each shard. The exporter still writes one
   weight file. AWQ calibration binds to ordered shard names and contents.
   After resharding, regenerate the calibration file for the new layout.

The final CPU model, current conversion workspace and large individual
tensors still need memory. A single embedding can exceed the target shard
size. File-backed pages, allocator reuse and the later device transfer also
affect process memory. This feature does not partition execution over GPUs.

The [vLLM weight utilities](https://docs.vllm.ai/en/latest/api/vllm/model_executor/model_loader/weight_utils/)
informed index-based file selection. [SGLang's model loader](https://github.com/sgl-project/sglang/blob/main/python/sglang/srt/model_loader/loader.py)
informed separating checkpoint discovery from tensor iteration. The
block-at-a-time schedule lets this engine reuse its existing AWQ and INT4
code with interleaved shards.

### Running and measuring

Use the same directory or Hub ID as for a single-file checkpoint. For
example, with the config, tokenizer, index and shards in a local directory,
run the first command below. The two benchmarks use cached single-file
sources and create temporary shards themselves.

```sh
python examples/pytorch.py --model /path/to/checkpoint --scratch --offline --precision int4 --device mps "The planets are"
python examples/benchmark_shards.py --offline
python examples/benchmark_shards.py --offline --model Qwen/Qwen2.5-0.5B-Instruct
```

The comparison uses the same floating-point tensors on both paths. The
benchmark writes Hugging Face shards with a 64 MiB target and compares
plain INT4 CPU loads on Apple M4. Each trial starts a fresh Python process.
One warm-up per path precedes four measured trials in alternating order.
Median load time excludes imports, resharding, tokenizer setup, transfer
to MPS and decoding. Peak RSS is the whole process high-water mark through
load completion, including the Python and PyTorch runtime. The benchmark
hashes all state tensors and prefill and cached decode logits afterwards,
outside the timing and memory measurement.

| Model | Shards | Single peak MiB | Indexed peak MiB | Reduction | Single ms | Indexed ms |
|---|---:|---:|---:|---:|---:|---:|
| SmolLM2-135M | 5 | 661.7 | 400.6 | 39.5% | 331.4 | 330.8 |
| Qwen2.5-0.5B-Instruct | 13 | 1,762.6 | 848.7 | 51.8% | 843.9 | 835.6 |

Both paths produced identical tensor and logit digests in all trials.
A separate MPS check matched 12 greedy tokens on Qwen. The measured
benefit is lower CPU peak memory. Timing differences were small and
changed direction across runs. These are locally resharded models with
warm filesystem caches. Hub download time and larger models were not
measured. Raw [SmolLM2](benchmarks/shards_smollm2_m4.json) and
[Qwen](benchmarks/shards_qwen2_m4.json) samples include pre-load peaks.

## 34. Native Qwen3

The existing decoder already implements grouped-query attention, SwiGLU,
RoPE and pre-norm residual blocks. Dense Qwen3 changes the projection
geometry and adds learned query and key normalization. The engine selects
`Qwen3Spec` from `model_type=qwen3`. Transformers supplies the tokenizer,
generation settings and an independent test oracle. The forward pass uses
the project's PyTorch layers.

### Inside one block

For the [Qwen3-0.6B configuration](https://huggingface.co/Qwen/Qwen3-0.6B/blob/main/config.json)
the residual stream is 1,024 channels. There are 16 query heads, eight KV
heads and 128 channels per head. Computing head width as 1,024 / 16
would give 64, silently halving the intended attention width.

1. After the input RMSNorm, bias-free Q, K and V projections produce
   widths 2,048, 1,024 and 1,024 respectively. Each KV head serves two
   query heads.
2. Normalize each query and key over its own 128 channels. Each projection
   has one learned 128-element gain shared across heads. Use FP32 for the
   mean square, then apply the gain in model precision. Leave V unchanged.
3. Apply RoPE after normalization. A learned gain can differ across the
   two components of a rotation pair, so swapping the order changes logits.
   Cache the rotated K and unmodified V. Score attention with
   `Q Kᵀ / sqrt(128)`. The output projection maps 2,048 channels back to
   1,024 for residual addition.
4. Preserve Qwen2's projection biases and Llama's original path. The new
   RMSNorm gains stay floating point in INT8, INT4 and AWQ. The checkpoint
   loader and native packed format reconstruct them from the model type.

The [vLLM Qwen3 implementation](https://github.com/vllm-project/vllm/blob/main/vllm/model_executor/models/qwen3.py)
informed explicit attention widths and per-head gains. [SGLang's Qwen3 implementation](https://github.com/sgl-project/sglang/blob/main/python/sglang/srt/models/qwen3.py)
informed the normalization and rotary ordering. Our Metal kernels specialize
by dtype and head width. Each of 32 SIMD lanes handles two channels for
width 64 or four for width 128. Both use FP32 accumulation and the
corresponding inverse square root. Other supported head widths use
`--attention torch`.

At FP16, one token's KV costs 28 layers × 2 tensors × 8 heads × 128
channels × 2 bytes = 112 KiB. A 4,096-token page pool reserves 448 MiB
for KV alone. Weight-only INT4 leaves that budget unchanged.

### Scope and verification

This path supports dense, bias-free full attention and standard split-half
RoPE. Qwen3 MoE, multimodal variants, scaled RoPE and sliding attention
remain unsupported. The server uses the checkpoint's chat template and
normal text stream. It does not split reasoning into a separate API field.

The [offline tests](tests/test_qwen3.py) exercise deliberately different
query and key gains, wider attention, tied and untied sharded checkpoints,
prefix hits with ragged batches, cached decode, quantization, clipping and
packed reloads. [Metal tests](tests/test_metal.py) cover partial pages and
both FP16 and FP32 with 128-wide heads.

On the [public 0.6B checkpoint](https://huggingface.co/Qwen/Qwen3-0.6B/tree/c1899de289a04d12100db370d81485cdf75e47ca),
the [CPU FP32 comparison](benchmarks/qwen3_parity.json) checked 28 block
outputs on each of three prompts. All 36 greedy token IDs and decoded text
matched Transformers. The largest absolute block error was 0.000580.
Prefill and cached logits each differed by at most 0.000054.

The local FP16 Metal chat smoke test returned HTTP 200 with
`finish_reason="stop"` after 14 generated tokens. The runner loaded both
stop IDs, 151645 and 151643, from the checkpoint generation config.

### M4 benchmark

PyTorch 2.16.0 and Transformers 4.57.6. One warm-up and four alternating
timed runs per batch size with 64 prompt tokens and 16 greedy decode
steps. Medians show prefill milliseconds and aggregate decode tokens/s.
Timing includes token selection and excludes model loading and tokenization.

| Path | B1 prefill ms | B1 tok/s | B4 prefill ms | B4 tok/s |
|---|---:|---:|---:|---:|
| CPU FP32 Transformers Qwen3-0.6B | 107.1 | 24.9 | 244.9 | 46.2 |
| CPU FP32 native Qwen3-0.6B | 113.2 | 23.3 | 238.4 | 39.2 |
| MPS FP16 native Qwen2.5-0.5B-Instruct | 26.3 | 77.8 | 75.4 | 292.5 |
| MPS FP16 native Qwen3-0.6B | 35.4 | 64.3 | 109.2 | 234.5 |

The [CPU comparison](benchmarks/qwen3_cpu_m4.json) uses identical weights
with Transformers' own cache versus native paged KV. The native decoder
trailed Transformers by 6% on single-stream decode and 15% at batch four.
The [MPS comparison](benchmarks/qwen3_mps_m4.json) uses PyTorch prefill and
fused Metal decode for both models. It shows the cost of switching models
in this engine. Their sizes, head widths and KV geometry differ, so it
cannot isolate the cost of query and key normalization.

```sh
python examples/verify_llama.py --offline --model Qwen/Qwen3-0.6B --preallocate --max-tokens 12 --json
python examples/benchmark_architectures.py --offline --model Qwen/Qwen3-0.6B --device cpu --repeats 4
python examples/benchmark_architectures.py --offline --model Qwen/Qwen3-0.6B --device mps --baseline Qwen/Qwen2.5-0.5B-Instruct --repeats 4
```

## 35. INT8 KV cache

Weight quantization reduces the fixed cost of loading a model. KV storage
grows with live tokens across requests and with retained prefix pages.
For Qwen3-0.6B, a single 4,096-token FP16 pool needs 448 MiB even when
the projections have already been packed to INT4. This makes cache precision
an independent capacity decision.

### Storage and computation

- `--kv-cache-dtype auto` preserves the activation dtype. `int8` selects
  signed codes for both keys and values. Set `kv_cache_dtype="int8"` on
  `TorchRunner.load` with `scratch=True, preallocate=True`, or directly on
  `StaticKVCache` or `PagePool`. The server already preallocates pages.
  The legacy concatenating tuple cache stays floating point.
- After rotary embedding, quantize each key vector independently. Quantize
  each value separately. For every layer, token, KV head and K/V choice,
  compute `s = max(max(abs(x)) / 127, 1e-30)`. Store one FP32 scale and
  signed codes `clamp(round(x / s), -127, 127)`. Read back `float(q) * s`.
  No calibration data is required. One outlier can reduce precision within
  its vector but cannot change scales on a shared or earlier token.
- The static cache owns two code buffers and two scale buffers per layer.
  Repacking copies both and zeros padding. Truncation moves the logical end,
  so speculative rollback overwrites stale codes and scales on the next write.
  The static path temporarily reconstructs each layer's active history.
- The paged cache indexes codes and scales with the same physical slots.
  Prefix reuse, admission, retirement and preemption operate on page IDs.
  Moving a request never requires recomputing its scales. PyTorch prefill
  gathers the active context, including the current chunk. PyTorch decode
  dequantizes bounded tiles and clears invalid tails before attention.
- On Metal, one SIMD group quantizes one head vector and writes directly
  to its physical slot. Both 64- and 128-wide attention kernels multiply
  signed codes by their scale as they read each vector. Scores, softmax
  statistics and value accumulation remain FP32. `metal-decode` uses
  PyTorch prefill and the Metal write and attention kernels during decode.
  `metal` uses both kernels in both phases.

The [vLLM quantized cache guide](https://docs.vllm.ai/en/stable/features/quantization/quantized_kvcache/)
informed independent cache precision and scale granularity. [SGLang's quantized KV guide](https://github.com/sgl-project/sglang/blob/main/docs/docs/advanced_features/quantized_kv_cache.mdx)
informed accounting for stored scales and measuring prediction changes.
This implementation uses dynamic signed INT8 with one FP32 scale per vector.
It does not require FP8 hardware.

### Memory budget

For L layers, H KV heads and D channels, FP16 needs `2 L H (2 D)` bytes
per token. INT8 needs `2 L H (D + 4)` including scale metadata. Physical
page allocation still rounds up to whole pages. Increasing capacity requires
raising the token budget explicitly within the supported context length.

| Model | FP16 bytes/token | INT8 bytes/token | FP16 → INT8 at 4,096 slots | Saved |
|---|---:|---:|---:|---:|
| Qwen2.5-0.5B-Instruct | 12,288 | 6,528 | 48 → 25.5 MiB | 46.9% |
| Qwen3-0.6B | 114,688 | 59,136 | 448 → 231 MiB | 48.4% |

The table counts reserved cache tensors. Total process memory also includes
weights, activations, temporary reconstructions and allocator overhead.

### Matched M4 measurements

PyTorch 2.16.0 with FP16 model weights, 16-token pages and Metal decode.
The same runner processes both caches. Teacher forcing keeps the input
sequence identical even when predictions diverge. Each length and batch
size gets a warm-up followed by four alternating trials of 16 decode steps.
Values below are median prefill milliseconds and aggregate decode tokens/s.

| Model | Prompt | Batch | FP16 prefill | INT8 prefill | FP16 tok/s | INT8 tok/s |
|---|---:|---:|---:|---:|---:|---:|
| Qwen2.5 | 128 | 1 | 44.56 | 45.45 | 77.68 | 76.71 |
| Qwen2.5 | 128 | 4 | 152.77 | 151.31 | 288.03 | 280.19 |
| Qwen2.5 | 512 | 1 | 161.48 | 163.64 | 74.24 | 73.55 |
| Qwen2.5 | 512 | 4 | 637.34 | 652.24 | 262.98 | 253.13 |
| Qwen3 | 128 | 1 | 62.48 | 65.12 | 62.56 | 64.82 |
| Qwen3 | 128 | 4 | 220.37 | 237.76 | 217.94 | 223.11 |
| Qwen3 | 512 | 1 | 249.09 | 247.34 | 58.69 | 61.31 |
| Qwen3 | 512 | 4 | 954.35 | 1041.20 | 209.30 | 202.56 |

The separate quality check prefills eight tokens and scores the remaining
cached next-token predictions on four short texts. Both models had 85
positions. Relative to FP16 cache, Qwen2.5 agreed on 80 top choices
(94.1%, mean KL 0.0225 nats). Qwen3 agreed on 77 (90.6%, mean KL
0.0246 nats). These small samples cannot establish task accuracy. Timings
varied between runs, including the direction of Qwen3 single-stream changes.
At 512 tokens and batch four both models lost some throughput. Prefer INT8
when cache capacity is limiting and check the target workload first.

The [Qwen3 samples](benchmarks/kv_int8_qwen3_m4.json) and
[Qwen2.5 samples](benchmarks/kv_int8_qwen2_m4.json) include raw timings
and mean next-token loss. The local Qwen3 server also returned identical
12-token completions on repeated 73-token prompts with prefix caching,
chunked prefill and preemption enabled.

```sh
python examples/benchmark_kv_int8.py --offline --device mps --attention metal-decode
python examples/benchmark_kv_int8.py --offline --device mps --attention metal-decode --model Qwen/Qwen2.5-0.5B-Instruct
python examples/pytorch.py --scratch --preallocate --offline --model Qwen/Qwen3-0.6B --device mps --precision fp16 --kv-cache-dtype int8 "The planets are"
```

## 36. INT4 prefill on Apple Silicon

The original W4A16 projection used PyTorch's packed ATen operator for
every row count. Decode usually supplies one token per sequence. Prefill
can supply hundreds, all multiplying the same weights. A block of tokens
can share the work of unpacking those weights.

### Dispatch

`Int4Linear.forward` keeps the existing packed layout, including the
32-channel groups, low nibble first, and FP16 scale and center. This works
for direct INT4, scale-only AWQ, clipped AWQ and saved native checkpoints.
The optional Qwen2 projection bias is added once after the matrix product.

Let M be the total input rows across the batch, K the input channels and
N the output channels. On a compatible Apple GPU with the existing ATen
layout and runtime shader compilation, the new kernels require K and N to
be multiples of 32. The dispatch policy is tuned for the tested M4.

| Input | Projection path |
|---|---|
| Single-token sequence steps or M below 16 | Previous packed operator |
| M from 16 through 127 | Tiled Metal matrix multiply |
| M at least 128 and 2 × N × K at most 16 MiB | Metal unpack followed by FP16 linear |
| M at least 128 and a larger projection | Tiled Metal matrix multiply |

The [dispatcher](src/inference_engine/int4_prefill.py) checks strides,
storage offsets, shapes and index bounds. Unsupported layouts and missing
shader support use the previous path. The portable fallback remains
available. Shader compilation is cached in the process. For A/B tests set
`use_metal_prefill = False` on each `Int4Linear` instance.

### Two kernels

1. **Tiled multiplication.** One 128-thread group computes a 32 × 32
   output tile. Each thread reads a word containing eight INT4 codes and
   looks up the affine parameters for its group. The threads reconstruct
   a shared 32 × 32 FP16 weight tile. Four SIMD groups each own a 16 × 16
   output quadrant and accumulate 8 × 8 matrix products in FP32. Only the
   final output is narrowed to FP16. Partial row tiles get zero padding
   and are sliced back to the original shape.
2. **Unpack and multiply.** A vectorized Metal kernel expands eight
   weights per thread. It reconstructs `(code - 8) * scale + center` in
   FP32 and writes FP16. PyTorch's dense linear operation can reuse this
   weight matrix across all rows. No floating-point copy is retained in
   the module. The 16 MiB limit applies to the explicit weight temporary
   per projection. It does not bound allocator caches or total workspace.

In exploratory runs on the M4, a 896-input, 4,864-output projection at
32 rows took about 201 µs tiled and 255 µs with unpack and multiply.
At 128 rows the order reversed, about 584 versus 509 µs. Kernel choice
depends on the hardware and projection shape. The threshold is a heuristic.

The [vLLM AWQ implementation](https://docs.vllm.ai/en/v0.9.0/api/vllm/model_executor/layers/quantization/awq.html)
informed switching between packed multiplication and dequantizing before
a dense multiply. [SGLang's AWQ scheme](https://github.com/sgl-project/sglang/blob/main/python/sglang/srt/layers/quantization/awq/schemes/awq_linear.py)
informed separating kernel selection from weight loading. Our
[Metal kernels](src/inference_engine/int4_prefill.metal) consume this
engine's own checkpoint format.

### Matched full-model benchmark

The benchmark toggles only the projection dispatch on one resident model.
Both modes use the same weights, FP16 paged KV, PyTorch attention prefill,
Metal attention decode and teacher-forced input IDs. Prefill includes the
last-token vocabulary projection. Timing uses MPS synchronization, one
warm-up per mode and four alternating trials, each with eight decode
steps. The reported medians exclude loading and initial shader compilation.
Batch four uses four offsets into the same text. A separate forward pass
compares the next-token distributions at every prompt position.

Apple M4, PyTorch 2.16.0. Each cell shows previous → optimized median
prefill in milliseconds, followed by speedup.

| Batch × tokens | Qwen3-0.6B INT4 | Qwen2.5-0.5B-Instruct clipped AWQ |
|---|---:|---:|
| 1 × 32 | 62.88 → 28.71 (2.19×) | 49.37 → 22.61 (2.18×) |
| 1 × 64 | 117.84 → 46.06 (2.56×) | 94.43 → 34.88 (2.71×) |
| 1 × 128 | 231.41 → 73.68 (3.14×) | 180.94 → 53.70 (3.37×) |
| 1 × 256 | 462.56 → 129.71 (3.57×) | 361.69 → 92.19 (3.92×) |
| 1 × 512 | 927.37 → 251.16 (3.69×) | 727.85 → 171.11 (4.25×) |
| 4 × 64 | 458.08 → 127.37 (3.60×) | 360.86 → 89.54 (4.03×) |

The previous top prediction matched at 1,248/1,248 positions on Qwen3 and
1,247/1,248 on Qwen2.5. The positions include repeated text. Floating-point
rounding and accumulation order can change close predictions. This check
compares implementations using identical quantized weights, without
establishing general model accuracy.

Decode still uses the previous operator. After a 512-token prompt the
Qwen3 median moved from 97.45 to 92.43 tokens/s and Qwen2.5 from 114.44
to 118.29 tokens/s. Short decode measurements varied across runs. The
speedup figures above apply only to prompt processing.

See the [Qwen3 samples](benchmarks/int4_prefill_qwen3_m4.json) and
[Qwen2.5 samples](benchmarks/int4_prefill_qwen2_m4.json). For the second
command, use a Qwen2.5 bundle exported with clipped AWQ as in sections
31 and 32. The Qwen3 run packs the cached floating-point checkpoint at load.

```sh
python examples/benchmark_int4_prefill.py --offline --model Qwen/Qwen3-0.6B
python examples/benchmark_int4_prefill.py --offline --model build/int4-v1/qwen2
```

## 37. Fused Metal decoder operations

After accelerating INT4 projections, we still launched multiple GPU operations
per layer for normalization, rotary embeddings and gating. During single-token
decode the tensors are small. Dispatching each step and writing intermediate
tensors can cost a significant fraction of the work.

[decoder.metal](src/inference_engine/decoder.metal) implements three kernels.

- **RMSNorm** assigns one 32-lane SIMD group to each row. Lanes read four
  channels at a time and reduce squares in FP32. Each lane applies the shared
  inverse RMS, rounds to FP16 and multiplies by the learned gain.
- **Q/K rotation** maps each SIMD group to a token and a query or key head.
  Qwen3 first normalizes each head with its own projection's shared gain.
  Llama and Qwen2 skip that step. The kernel pairs channel i with i + D/2,
  selects the token's cosine and sine, and writes directly in [B,H,T,D]
  order. A shared table uses t. Unequal prompt lengths need the table for
  (batch row, t) because the same storage slot can have different positions.
  Keys enter the KV cache after rotation, so cached keys are never rotated twice.
- **SwiGLU** consumes the separate gate and up projections, evaluates SiLU
  using FP32 arithmetic and multiplies its FP16 result by the up value.
  The down projection now reads the gated tensor without a separate SiLU buffer.

The fusion boundaries follow [SGLang's Qwen3 Q/K normalization and RoPE](https://github.com/sgl-project/sglang/blob/main/python/sglang/srt/models/qwen3.py)
and [vLLM's SiLU and multiply](https://github.com/vllm-project/vllm/blob/main/vllm/model_executor/layers/activation.py).
Our kernels use the existing projection layout and PyTorch's MPS shader API.
[Dispatch](src/inference_engine/metal_decoder.py) requires FP16 inference on
Apple Silicon with compatible contiguous buffers and zero storage offsets.
Rotation handles 64- and 128-channel heads. Each operation can independently
fall back to [PyTorch](src/inference_engine/llama_layers.py).

### Measurements

Apple M4 MacBook Air, PyTorch 2.16, FP16 weights and KV, 16-token pages,
Metal decode attention. Same resident model, 128 prompt tokens per row and
24 fixed decode steps. One warmup per mode, then six alternating trials per
mode with MPS synchronization. Medians below compare eager → fused. Throughput
counts tokens across the whole batch.

| Model | Batch | Prefill ms | Decode tokens/s | Decode gain |
| --- | ---: | ---: | ---: | ---: |
| Qwen3-0.6B | 1 | 60.4 → 51.9 | 68.7 → 75.3 | 9.7% |
| Qwen3-0.6B | 4 | 205.0 → 172.2 | 246.9 → 272.8 | 10.5% |
| Qwen2.5-0.5B-Instruct | 1 | 41.9 → 39.7 | 82.7 → 87.6 | 6.0% |
| Qwen2.5-0.5B-Instruct | 4 | 142.4 → 133.9 | 309.6 → 326.8 | 5.6% |

The separate batch-one check matched top-1 at 24/24 positions per model.
Mean KL(eager ‖ fused) was 5.02e-7 nats for [Qwen3](benchmarks/fused_ops_qwen3_m4.json)
and 1.06e-6 for [Qwen2.5](benchmarks/fused_ops_qwen2_m4.json). Floating-point
reduction order can change logits. These short teacher-forced checks cannot
guarantee identical free-running generations or speedups on other hardware.

```sh
python examples/benchmark_fused_ops.py --offline --model Qwen/Qwen3-0.6B
python examples/benchmark_fused_ops.py --offline --model Qwen/Qwen2.5-0.5B-Instruct
```

## 38. Batched INT4 decode on Apple Silicon

During decode each active request contributes one activation vector per
projection. PyTorch's existing MPS operator already accepts packed weights.
The opportunity is to unpack each word once and reuse it across the batch.

[vLLM AutoAWQ](https://docs.vllm.ai/en/v0.34.0/api/vllm/model_executor/layers/quantization/auto_awq/)
uses a token-count heuristic to select a matrix multiplication path.
[SGLang's AWQ implementation](https://github.com/sgl-project/sglang/blob/v0.5.6/python/sglang/srt/layers/quantization/awq.py)
illustrates backend-specific selection, including Marlin repacking and
a dequantize-then-matmul path. Our Metal code keeps the native INT4 v1
layout, including previously calibrated and clipped weights.

### How the projection works

For X shaped [B,1,K] and weights [N,K], one 32-lane SIMD group produces
two output columns for all B requests. Each lane loads eight activations
per request and a 32-bit word per output column. The low nibble comes first.
Four adjacent lanes use the same scale and center for 32 channels.

1. Extract eight codes and reconstruct each weight in FP32 as
   `clamp((code - 8) * scale + center, -65504, 65504)`.
2. Reuse these values across B dot products. Reuse each activation across
   the two output columns. No full FP16 weight matrix is allocated.
3. Reduce FP32 partial sums across lanes, store FP16 outputs and let
   Int4Linear add the optional bias once.

The [Metal source](src/inference_engine/int4_decode.metal) specializes B
from 2 through 8 so the compiler knows the accumulator count. The
[launcher](src/inference_engine/int4_decode.py) checks layout, device,
gradient mode and SIMD width. [Int4Linear](src/inference_engine/int4.py)
selects this path for single-token batches with at least 524,288 weights
per projection. The cutoff is an M4 heuristic. Small projections and B=1
showed little benefit or regressions in isolated tests. Larger batches,
prompts and unsupported layouts retain the previous paths. Set
`layer.use_metal_decode = False` on each Int4Linear to reproduce the old
behavior. No checkpoint changes are required.

### Full-model measurements

M4 MacBook Air, PyTorch 2.16, Metal decode attention, FP16 paged KV.
Each comparison keeps the same resident weights and prefill code, runs
64 prompt tokens per row and times 16 teacher-forced steps with MPS
synchronization. One warmup and six timed runs per mode, alternating
order. Values are median aggregate tokens per second, excluding prefill.

| Model | Batch | Packed ATen | Automatic | Change | Top-1 matches |
| --- | ---: | ---: | ---: | ---: | ---: |
| Qwen3-0.6B | 1 | 128.4 | 127.1 | −1.0% | 16/16 |
| | 2 | 219.3 | 253.0 | +15.4% | 32/32 |
| | 4 | 326.5 | 456.5 | +39.8% | 63/64 |
| | 8 | 411.3 | 672.5 | +63.5% | 127/128 |
| Qwen2.5-0.5B-Instruct | 1 | 146.1 | 147.4 | +0.9% | 16/16 |
| | 2 | 251.8 | 267.5 | +6.2% | 32/32 |
| | 4 | 383.4 | 509.8 | +33.0% | 63/64 |
| | 8 | 499.5 | 798.5 | +59.9% | 127/128 |

Batch one is a control with zero custom calls. In the untimed quality
pass, each batched step used Metal for 196/196 Qwen3 projections and
120/168 Qwen2.5 projections. The smaller Qwen2.5 K/V projections stayed
on ATen. Across the batched runs 444/448 top predictions agreed, with
mean KL(ATen ‖ auto) below 0.000015 nats per configuration. FP32 affine
arithmetic and reduction order can change near ties. Generated text may
therefore depend on batch size. The positions include overlapping text
and this short test does not estimate general model quality.

Raw samples and dispatch counts for [Qwen3](benchmarks/int4_decode_qwen3_m4.json)
and [Qwen2.5](benchmarks/int4_decode_qwen2_m4.json). The first command
packs the cached model at load. The second uses the saved native INT4
bundle from the earlier AWQ work.

```sh
python examples/benchmark_int4_decode.py --offline --model Qwen/Qwen3-0.6B
python examples/benchmark_int4_decode.py --offline --model build/int4-v1/qwen2
```

## 39. FlashAttention-style prefill on Apple Silicon

Prefill processes several queries at once. Our PyTorch path already limits
each chunk to 128 queries, but it writes FP32 scores and probabilities for
every visible key in that chunk. At 2,048 tokens and 16 query heads, the
last score tensor alone takes 16 MiB for one request. This traffic repeats
in every layer.

The [Metal kernel](src/inference_engine/flash_prefill.metal) computes
causal attention in 64-query by 32-key tiles. A group of 256 threads
cooperatively stages K and V in 8 KiB of shared memory for 64-wide heads
or 16 KiB for 128-wide heads. Eight SIMD groups each handle eight queries.
They reuse the same K/V tile and multiply 8×8 matrix fragments. Each query
head indexes its own KV group, so GQA needs no replicated heads.

### Why online softmax works

For one query, keep a running maximum m, denominator l and weighted value
vector a. Initialize them to negative infinity, zero and zero. For a new
tile of scaled, masked scores s, compute the following updates.

```text
m_new = max(m, max(s))
c     = exp(m - m_new)
p     = exp(s - m_new)
l     = c * l + sum(p)
a     = c * a + p @ V_tile
m     = m_new
```

The factor c expresses all earlier contributions relative to the new
maximum. Divide a by l once at the end. Entirely masked rows produce zero
without evaluating infinity minus infinity. The maximum, sums and matrix
accumulators use FP32. The second matrix multiply consumes FP16 weights,
so small differences from the FP32 reference are expected. Attention still
does quadratic arithmetic. The kernel avoids global score and probability
buffers. Contiguous layout conversions and gathering an existing paged
prefix can still allocate linear workspace.

### Dispatch and cache behavior

[GroupedAttention](src/inference_engine/llama_layers.py) writes KV before
selecting the attention path. For Q new tokens and K total tokens, query i
can see keys through K − Q + i, excluding left padding. This also handles
a chunk following a cached prefix. Decode with one query keeps its existing
path. The [launcher](src/inference_engine/flash_prefill.py) supports
inference with FP16 Q/K/V on Apple Silicon and head widths 64 or 128.

- Dense and static caches automatically try tiled prefill from 16 query
  tokens. Set `use_flash_prefill = False` on each GroupedAttention to opt out.
- With paged KV, select `--attention metal-decode`. The `torch` backend
  retains PyTorch attention and `metal` keeps its existing direct page reads.
  INT8 KV contexts dequantized to FP32 use the reference prefill path.
- Unsupported shapes or unavailable shaders fall back to chunked PyTorch.

The backend split draws on [vLLM's FlashAttention backend](https://github.com/vllm-project/vllm/blob/main/vllm/v1/attention/backends/flash_attn.py)
and [SGLang's prefill and cache dispatch](https://github.com/sgl-project/sglang/blob/main/python/sglang/srt/layers/attention/flashattention_backend.py).
[MLX's matrix helpers](https://github.com/ml-explore/mlx/blob/main/mlx/backend/metal/kernels/steel/gemm/mma.h)
document how Apple SIMD lanes map to fragment coordinates.

### M4 measurements

The [benchmark](examples/benchmark_flash_prefill.py) compares the previous
chunked attention and the new kernel on one resident FP16 model with
16-token KV pages and `metal-decode`. Timings cover the full prompt forward
including KV writes and the final logit projection, excluding model loading,
tokenization and decode. Each mode gets one warmup and four synchronized
trials in alternating order. Values are medians on an M4 MacBook Air with
PyTorch 2.16.

| Model | Batch × tokens | Chunked ms | Tiled ms | Speedup |
| --- | ---: | ---: | ---: | ---: |
| Qwen3-0.6B | 1 × 64 | 29.4 | 28.5 | 1.03× |
| | 1 × 256 | 97.5 | 90.6 | 1.08× |
| | 1 × 1,024 | 430.5 | 369.1 | 1.17× |
| | 1 × 2,048 | 1,113.7 | 862.3 | 1.29× |
| | 4 × 256 | 368.3 | 331.0 | 1.11× |
| Qwen2.5-0.5B-Instruct | 1 × 64 | 24.2 | 23.6 | 1.02× |
| | 1 × 256 | 73.9 | 68.4 | 1.08× |
| | 1 × 1,024 | 318.6 | 261.4 | 1.22× |
| | 1 × 2,048 | 749.4 | 548.1 | 1.37× |
| | 4 × 256 | 274.7 | 251.6 | 1.09× |

An independent dense forward checked dispatch in every layer and compared
the final 16 prompt positions per row. Top predictions agreed at 256/256
positions and mean KL(chunked ‖ tiled) stayed below 1.3e-5 nats in every
configuration. The prompts repeat short texts. These checks do not guarantee
identical generation. Small timing differences on short prompts may be noise.

Raw samples for [Qwen3](benchmarks/flash_prefill_qwen3_m4.json) and
[Qwen2.5](benchmarks/flash_prefill_qwen2_m4.json) are included.

```sh
python examples/benchmark_flash_prefill.py --offline --model Qwen/Qwen3-0.6B
python examples/benchmark_flash_prefill.py --offline --model Qwen/Qwen2.5-0.5B-Instruct
```

## 40. Fused QKV and gate/up projections

A decoder block originally made seven linear calls. Query, key and value
consume the same normalized input X. Gate and up consume another shared input
Z. Stacking output rows changes these five calls into two wider ones. Attention
output and MLP down still run separately, leaving four linear calls per block.

```text
[Q | K | V]   = X @ stack_rows(Wq, Wk, Wv).T + [bq | bk | bv]
[gate | up]   = Z @ stack_rows(Wgate, Wup).T
MLP output    = down(SiLU(gate) * up)
```

Fewer launches can help when each decode step handles only a few tokens.
The number of learned weights and multiply-adds is unchanged. For Qwen3-0.6B,
28 blocks save 84 linear calls per forward. A linear call can itself run
several GPU kernels.

The design follows the projection grouping in [vLLM's Llama](https://github.com/vllm-project/vllm/blob/main/vllm/model_executor/models/llama.py)
and [SGLang's Qwen2](https://github.com/sgl-project/sglang/blob/main/python/sglang/srt/models/qwen2.py).
Both use QKVParallelLinear and MergedColumnParallelLinear. Our version runs
on one device. It keeps Qwen2 biases and splits QKV by actual head counts
times head width. Equal thirds would misassign channels under grouped-query
attention. Qwen3 still normalizes Q and K separately before rotation.

### Loading and storage

Enable `--fuse-projections` on the server or native CLI, or pass
`scratch=True, fuse_projections=True` to TorchRunner.load. The default
retains separate projections. [Packing](src/inference_engine/projections.py)
runs once on the loaded native model before device transfer, after any
streaming, calibration folding and quantization. Each group temporarily
coexists with its replacement. The old modules are then released. This
adds startup work and can turn memory-mapped weights into owned allocations.

- FP32 and FP16 stack weight rows and optional biases. INT8 stacks codes
  and per-output scales. INT4 joins packed bytes along dimension 0 and
  [group, output, scale/center] metadata along dimension 1. No new rounding
  or calibration is required.
- The fused runtime state uses qkv_proj and gate_up_proj. The native INT4
  exporter restores the original tensor names and shapes for strict reload.
  Use the separate model for calibration and training.
- [Metal RoPE and SwiGLU](src/inference_engine/decoder.metal) index the
  combined projection storage directly. The tuple cache copies V once to
  avoid retaining the entire QKV allocation. Static and paged caches already
  write their own K/V storage.

### M4 measurements

The [benchmark](examples/benchmark_projections.py) loads the same checkpoint
twice, once per layout, with FP16 activations, 16-token KV pages and
`metal-decode`. Each run prefills 128 tokens per request and decodes 16
fixed tokens. One warmup and six alternating measurements per mode use MPS
synchronization. Medians exclude loading and packing. Decode counts tokens
across the batch. Both layouts had equal state tensor bytes for each model.

| Model | Batch | Prefill ms, separate → fused | Decode tokens/s, separate → fused | Decode gain |
| --- | ---: | ---: | ---: | ---: |
| Qwen3-0.6B FP16 | 1 | 50.0 → 47.8 | 73.0 → 75.0 | 2.8% |
| | 4 | 162.9 → 161.4 | 262.5 → 266.4 | 1.5% |
| Qwen2.5-0.5B FP16 | 1 | 38.6 → 37.1 | 87.2 → 88.6 | 1.6% |
| | 4 | 128.2 → 126.8 | 315.1 → 332.1 | 5.4% |
| Qwen2.5-0.5B AWQ INT4 | 1 | 46.3 → 46.6 | 148.1 → 154.0 | 3.9% |
| | 4 | 136.2 → 136.7 | 510.4 → 525.2 | 2.9% |

In an initial run, Qwen2.5 INT4 batch-four prefill slowed by 22.6%.
The combined 9,728 × 896 gate/up matrix takes 16.625 MiB to expand to
FP16, pushing the projection past the 16 MiB unpack threshold into a slower
tiled kernel. Fused projections now allow up to 17 MiB for this temporary.
Separate projections retain the 16 MiB limit. INT4 prefill was still
0.4–0.5% slower in the final run. Small changes may be timing noise.

Top predictions matched at all 255 sampled positions across both batches
and all three configurations, including the last prompt position per row.
The largest mean KL divergence was 6.65e-7 nats. Wider quantized matrices
can change kernel selection and rounding, so free-running outputs can differ.

Raw samples for [Qwen3 FP16](benchmarks/projections_qwen3_m4.json),
[Qwen2.5 FP16](benchmarks/projections_qwen2_m4.json) and
[Qwen2.5 AWQ INT4](benchmarks/projections_qwen2_int4_m4.json).

```sh
python examples/benchmark_projections.py --offline --model Qwen/Qwen3-0.6B
python examples/benchmark_projections.py --offline --model Qwen/Qwen2.5-0.5B-Instruct
python examples/benchmark_projections.py --offline --model build/int4-v1/qwen2 --precision int4
```

## 41. Sliding-window attention

For a window W, query i attends to positions max(0, i − W + 1) through i.
A window of five at position 12 therefore admits keys 8 through 12.
Each local layer can extend the effective receptive field by another
W − 1 positions through the previous layer's hidden states. This differs
from deleting the prompt prefix and restarting the model on the suffix.

[Checkpoint parsing](src/inference_engine/architectures.py) reads the window
and explicit layer types. For Qwen configs with no layer list, the first
max_window_layers blocks are full when that field is present, following
the installed Transformers 4.57 implementation. A disabled window stays
disabled even if a size is serialized. Dense Mistral uses the same projection
layout with a nullable window. The native loader supports standard split-half
RoPE and dense SiLU blocks. Position limits still apply.

### What changes inside the decoder

- [PyTorch attention](src/inference_engine/llama_layers.py) slices the key
  range for each query chunk, then masks both edges of the causal band.
  [Tiled Metal prefill](src/inference_engine/flash_prefill.metal) skips
  expired key tiles and checks the lower bound separately for each query.
  The dominant attention work for long prompts scales as O(TW) per head
  at fixed head width, with additional work at tile boundaries.
- [Paged KV](src/inference_engine/paged_cache.py) keeps logical lengths
  absolute for RoPE, scheduling and position limits. With uniform local
  layers and private pages, logical token i maps to physical slot i mod W.
  Only the last W real tokens from a long prompt are stored. Chunked
  prefill reads up to W − 1 earlier pairs before overwriting those slots.
  The current chunk remains available to compute every query in it.
- One-token decode can read the ring in physical order. Its K and V rows
  are permuted together, keys are already rotated, and all live slots
  are visible. A partial final page is masked. At most ceil(W / page_size)
  pages are charged per stream. Admission and preemption use this bound.
  For a fixed server pool, unused pages become available to other requests.
  To reduce reserved memory, lower the pool's `--batch-tokens` setting.
  Use `--step-tokens` to bound prompt work separately.
- Mixed layers and prefix sharing retain full tables. Global layers and
  other requests can still reference older pages. [PyTorch page reads](src/inference_engine/paged_attention.py)
  skip expired pages and mask the first partial page. [Direct Metal attention](src/inference_engine/attention.metal)
  starts at the first visible key. For private ring prefill, both Metal
  modes use the current chunk and saved history, with tiled FP16 attention
  when eligible. Tuple and static caches keep full history for position
  tracking, repacking and speculative rollback. Their attention is local.

[vLLM's KV manager](https://github.com/vllm-project/vllm/blob/main/vllm/v1/core/single_type_kv_cache_manager.py)
informed the distinction between live history and new query positions.
[SGLang's SWA pool](https://github.com/sgl-project/sglang/blob/main/python/sglang/srt/mem_cache/swa_memory_pool.py)
separates local and global pools. Our shared page IDs require the more
conservative retention policy for hybrid models.

### Verification and performance

The [CPU tests](tests/test_sliding_window.py) compare small random Qwen2,
Qwen3 and Mistral checkpoints with Hugging Face, including mixed Qwen layers.
They cover W=1, non-aligned windows, multiple wraps in one chunk, prefix
reuse, row moves and INT8 KV. [Metal tests](tests/test_sliding_window_metal.py)
compare against an explicit band mask, including padding and cached offsets.

The [benchmark](examples/benchmark_sliding_window.py) intentionally overrides
two full-attention checkpoints with W=256 to isolate the effect of limiting
history. Apple M4 MacBook Air, FP16, Metal decode, 16-token pages, one row,
16 fixed decode steps. Each mode runs one warmup and four alternating
synchronized trials. Median timings exclude model loading. KV sizes are
right-sized pool allocations for prompt plus decode, excluding weights,
activations and allocator overhead.

| Model | Prompt | Prefill ms, full → local | Decode tokens/s, full → local | KV MiB, full → local | Top-1 matches |
| --- | ---: | ---: | ---: | ---: | ---: |
| Qwen3-0.6B | 512 | 175.6 → 173.5 | 69.4 → 71.5 | 57.75 → 28 | 14/16 |
| | 2,048 | 868.3 → 705.6 | 56.8 → 66.6 | 225.75 → 28 | 16/16 |
| Qwen2.5-0.5B-Instruct | 512 | 135.2 → 136.1 | 80.0 → 80.4 | 6.19 → 3 | 9/16 |
| | 2,048 | 567.1 → 514.0 | 68.2 → 80.7 | 24.19 → 3 | 16/16 |

At 2,048 prompt tokens, peak page use fell from 129 to 16. The gains were
smaller at 512 and Qwen2.5 prefill took 0.7% longer. Repeated snippets and
short teacher-forced comparisons do not measure long-range recall. Overriding
a full-attention model can remove information it needs. Prefer checkpoint
defaults for normal serving. The optional `--sliding-window` argument on the
native CLI and server replaces the policy in **every** layer.

Raw results for [Qwen3](benchmarks/sliding_window_qwen3_m4.json) and
[Qwen2.5](benchmarks/sliding_window_qwen2_m4.json).

```sh
python examples/benchmark_sliding_window.py --offline --model Qwen/Qwen3-0.6B
python examples/benchmark_sliding_window.py --offline --model Qwen/Qwen2.5-0.5B-Instruct
```

## 42. Mixture of experts

A dense decoder applies the same SwiGLU to every token. A sparse block
learns E SwiGLUs and a router. For token x, compute the router logits,
take an FP32 softmax, and keep the k largest probabilities. If the checkpoint
requests renormalization, divide the retained weights by their sum.

```text
p = softmax(router(x))
S = top_k_indices(p)
y = sum(weight[i] * expert[i](x) for i in S)
```

The residual connection, attention and KV layout stay the same. Increasing E
at fixed k adds capacity without a proportional increase in active MLP
arithmetic per token. All experts still occupy memory. Different tokens can
choose different subsets, so a batch may activate every expert.

### From a checkpoint to the forward pass

- [Architecture parsing](src/inference_engine/architectures.py) supports
  Qwen3-MoE and Mixtral. Qwen3-MoE can interleave dense layers using
  decoder_sparse_step and mlp_only_layers. Mixtral renormalizes the selected
  probabilities. Its w1, w2 and w3 map to gate, down and up respectively.
  The router gate and each expert's SwiGLU gate perform different operations.
- [Indexed loading](src/inference_engine/stream_weights.py) assigns and
  finishes one expert at a time. INT8 and INT4 weight conversion covers
  attention and each expert while retaining floating-point routers. Native
  INT4 export restores separate projection names, including fused experts.
  Dense AWQ calibration does not cover MoE. Use per-expert safetensors
  in the supported Hugging Face layout or the native INT4 format.
- [Portable dispatch](src/inference_engine/moe.py) sorts the T × k assignments
  by expert. Assignment a belongs to token floor(a / k). Each active expert
  runs once per routing chunk on its own rows. An inverse scatter restores
  assignment order before FP32 weighted reduction. No tokens are dropped.
  A chunk targets at most 4,194,304 elements per expanded hidden tensor.
  One-token dispatch skips sorting. Both paths need a host read of routing
  information to issue the selected PyTorch calls.
- [Indexed Metal execution](src/inference_engine/metal_moe.py) activates for
  eligible MPS FP16 weights with projection fusion and 1–8 routed token rows.
  A bank stacks each layer's fused gate/up weights and down weights by expert.
  [Two kernels](src/inference_engine/moe.metal) read the top-k IDs directly.
  The first projects selected rows and applies SwiGLU. The second performs
  down projection and sums the selected outputs with FP32 router weights.
  Prefill uses grouped matrix multiplies for larger chunks. Grouped dispatch
  also handles quantized experts. All execution is single-device. There is
  no expert offload, cross-device dispatch or shared-expert branch.

The design draws on [vLLM's Qwen3-MoE implementation](https://github.com/vllm-project/vllm/blob/main/vllm/model_executor/models/qwen3_moe.py)
for separating router and expert computation and [SGLang's Qwen3-MoE implementation](https://github.com/sgl-project/sglang/blob/main/python/sglang/srt/models/qwen3_moe.py)
for explicit top-k selection and checkpoint-dependent renormalization.

### M4 benchmark

The [benchmark](examples/benchmark_moe.py) uses seeded random weights and
token IDs. It requires no model download. Each decoder has eight layers,
hidden width 512, eight query heads, two KV heads and a 4,096-token vocabulary.
The sparse model selects two of eight width-512 experts. Compare two dense
SwiGLU widths to separate active compute from total capacity.

- Width 1,024 matches the sum of the two active expert widths.
- Width 4,096 matches all eight expert widths. The sparse model adds
  32,768 router parameters.
- Exhaustive MoE uses the same router and weights as sparse MoE. It evaluates
  all eight experts on every token before selecting the top two results.
  Only the MoE variants are expected to agree numerically.

Apple M4 MacBook Air, FP16, fused projections, 16-token paged KV and Metal
decode. One warmup, then six synchronized runs in alternating order. Each
run prefills 128 tokens per row and decodes 16 fixed steps. Values are
medians. Throughput counts tokens across the batch.

| Decoder | Parameters | Prefill ms B=1 / B=4 | Decode tokens/s B=1 / B=4 |
| --- | ---: | ---: | ---: |
| Dense, matched active width | 22.03M | 2.87 / 8.05 | 696.8 / 2,502.2 |
| Dense, matched total width | 59.78M | 6.34 / 22.16 | 451.4 / 1,632.5 |
| Exhaustive MoE | 59.81M | 10.06 / 30.22 | 357.6 / 1,193.0 |
| Portable sparse MoE | 59.81M | 7.59 / 14.98 | 261.3 / 824.2 |
| Sparse MoE with indexed Metal decode | 59.81M | 7.60 / 14.94 | 657.4 / 1,990.8 |

The portable dispatch saved prefill work but was slower than exhaustive
decode on this small model. Avoiding the host routing round trip raised
decode throughput by 2.52× at B=1 and 2.42× at B=4 over portable routing.
The smaller dense model remained fastest. At comparable total capacity,
indexed decode was 45.6% and 21.9% faster than dense, while single-request
prefill took longer. These timings cannot predict a large pretrained model's
throughput or quality.

[Raw samples](benchmarks/moe_m4.json) include the dispatch counts and a
separate cached-logit check. Portable routing matched 720/720 exhaustive
top predictions and indexed Metal matched 719/720. The largest absolute
logit difference was 0.001953125. FP16 reduction order can change near ties.
[Checkpoint tests](tests/test_moe.py) use small randomly initialized Hugging
Face models to verify logits, sparse execution, caches and INT4 round trips.
[Metal tests](tests/test_metal_moe.py) cover device indexing and fallback.

```sh
python examples/benchmark_moe.py --device mps
python examples/benchmark_moe.py --device cpu --repeats 2
inference-serve --model /path/to/local-moe --offline --device mps --precision fp16 --fuse-projections
```

## 43. LoRA adapter serving

A separate merged checkpoint per fine-tune duplicates almost all of the
weights. It also splits traffic into smaller batches. We now load one native
decoder, one tokenizer and a set of local adapters at startup. Each request
selects one adapter or the base. All rows share the continuous scheduler.

The public interface follows [vLLM's named LoRA modules](https://docs.vllm.ai/en/latest/features/lora/).
[SGLang's LoRA manager](https://github.com/sgl-project/sglang/blob/main/python/sglang/srt/lora/lora_manager.py)
informed the separation between resident factors and batch-specific routing.
Our implementation uses ordinary PyTorch operations on contiguous runs of
rows. Disjoint runs for the same adapter incur additional kernel launches.

### Try it

Use adapters trained for the exact checkpoint and tokenizer you serve. Each
directory must contain `adapter_config.json` and `adapter_model.safetensors`.
Replace the example names and local directories with your own.

```sh
inference-serve --model Qwen/Qwen3-0.6B --device mps --precision fp16 \
  --attention metal-decode --fuse-projections --prefix-cache \
  --lora-modules math=./adapters/math code=./adapters/code

# In another terminal
curl http://127.0.0.1:8000/v1/models
curl http://127.0.0.1:8000/v1/completions -H 'Content-Type: application/json' \
  -d '{"model":"math","prompt":"The derivative of x squared is","max_tokens":16}'
```

Use `local` for the base unless you set `--served-model-name`. The same
aliases work in streaming and chat requests. Clients can only choose a
registered name. For live changes, see [milestone 44](#44-dynamic-lora-loading-and-unloading). The Python path is
`TorchRunner.load(name, scratch=True, lora_adapters={"math": path})`
followed by `runner.tokens(prompt, 16, adapter="math")`.

### From a request to a projection

1. [The loader](src/inference_engine/lora.py) checks the declared base ID
   when present, rank, alpha, projection sizes, finite values and A/B pairs.
   It maps logical targets onto the live modules after packing and places
   factors alongside the model using its activation dtype.
2. [BatchDecoder](src/inference_engine/batch_decoder.py) builds a row plan.
   A projection computes the base output for everyone. For the selected
   rows it adds `s (X Aᵀ) Bᵀ`, with A shaped [r, in], B shaped [out, r],
   and s equal to alpha/r or alpha/sqrt(r) for rsLoRA. This avoids writing
   shared parameters or allocating a dense weight delta. A packed V update
   starts after Q and K, whose widths can differ under grouped-query attention.
3. [Paged KV](src/inference_engine/paged_cache.py) moves the adapter ID with
   each row. Compaction rebuilds the plan and preemption replays the original
   request with its adapter. A mismatch fails before a KV write.
4. [Prefix matching](src/inference_engine/prefix_cache.py) starts at a
   distinct trie root for each alias, including during scheduling probes.
   Even a change to the first MLP can alter later layers' keys and values
   for the same text. Sharing those pages would silently corrupt predictions.

Supported targets are attention Q/K/V/O and dense SwiGLU gate/up/down.
Adapters can have different ranks, each uniform internally. FP32, FP16 and
on-load INT8/INT4 bases are supported. AWQ folding changes the projection
basis and exported INT4 files lack the metadata to undo that transformation.
Those paths, expert weights, DoRA, saved extra modules, adapter-specific
tokenizers and speculative decoding are outside this implementation. All
adapters must fit in memory. Adapter training remains external.

### M4 benchmark

[Raw samples](benchmarks/lora_qwen3_m4.json) use the pretrained Qwen3-0.6B
FP16 decoder, fused projections and paged Metal decode. The two synthetic
rank-8 adapters target Q and V in all layers. Each adds 2.19 MiB of factor
tensors to 1,137 MiB of base tensors. These counts exclude KV, temporary
activations and allocator overhead.

| Four requests | Prefill ms | Aggregate decode tokens/s |
| --- | ---: | ---: |
| Existing base path | 159.29 | 273.21 |
| A, A, A, A | 163.38 | 264.25 |
| Base, A, B, A together | 162.41 | 258.15 |
| Same mix grouped into three sequential batches | 184.48 | 98.23 |

Each row uses 128 prompt tokens and 16 teacher-forced decode steps.
Times are medians over five runs after warmup, alternating execution order.
The separate case sums the three batch times per trial. Mixed decode was
5.5% below base-only throughput and 2.63× as fast as separate execution.
Mixed and separate runs agreed on 68/68 next-token argmaxes, including
prefill. Maximum absolute logit difference was 0.0625. These are decoder
measurements with synthetic adapters. They exclude startup, HTTP and queue
latency and say nothing about fine-tuning quality.

[Projection tests](tests/test_lora.py) compare against independently
merged weights. [Serving tests](tests/test_lora_server.py) check actual
localhost requests, cold and warm prefixes, streaming and forced preemption.

```sh
python -m unittest discover -s tests -p 'test_lora*.py'
python examples/benchmark_lora.py --offline
```

## 44. Dynamic LoRA loading and unloading

Previously, adding one adapter meant rebuilding the worker, loading all base
weights and losing warm KV pages. A live worker now accepts a new adapter,
replaces one under its current name, or retires it while other requests run.

The load and unload routes and `load_inplace` flag follow
[vLLM's runtime LoRA API](https://docs.vllm.ai/en/latest/features/lora/).
[SGLang's HTTP server](https://github.com/sgl-project/sglang/blob/main/python/sglang/srt/entrypoints/http_server.py)
also separates management operations from inference. This engine uses a
single local worker and assigns each successful load a new generation.

### Try it locally

Use a trusted directory containing PEFT subdirectories for the exact base.
Only the operator should be able to change these files. Set a separate
administrator key in the shell where you launch the server. The example
runs the worker in the background so the same shell can make admin calls.

```sh
export INFERENCE_LORA_ADMIN_KEY="$(openssl rand -hex 32)"
inference-serve --model Qwen/Qwen3-0.6B --device mps --precision fp16 \
  --fuse-projections --prefix-cache --lora-root ./adapters &
```

Once the server is ready, substitute your own adapter directories for
`math-v1` and `math-v2`. Each needs `adapter_config.json` and
`adapter_model.safetensors`. Paths resolve under the configured root.

```sh
admin_lora() {
  curl -sS "http://127.0.0.1:8000/v1/$1" \
    -H "Authorization: Bearer $INFERENCE_LORA_ADMIN_KEY" \
    -H 'Content-Type: application/json' -d "$2"
}
admin_lora load_lora_adapter '{"lora_name":"math","lora_path":"math-v1"}'
curl http://127.0.0.1:8000/v1/models
curl http://127.0.0.1:8000/v1/completions -H 'Content-Type: application/json' \
  -d '{"model":"math","prompt":"The derivative of x squared is","max_tokens":16}'
admin_lora load_lora_adapter '{"lora_name":"math","lora_path":"math-v2","load_inplace":true}'
admin_lora unload_lora_adapter '{"lora_name":"math"}'
```

If `INFERENCE_API_KEY` is configured, use it as a bearer token for discovery
and inference. The admin key only authorizes management. Without
`--lora-root` the two management routes are absent. The Python equivalents
are `await engine.lora_runtime.load("math", "math-v1")`,
`await engine.lora_runtime.load("math", "math-v2", load_inplace=True)`
and `await engine.lora_runtime.unload("math")` on the serving event loop.

### Why requests stay consistent

- [LoRARuntime](src/inference_engine/lora_runtime.py) serializes writers.
  Loading and validation happen on a thread. The old alias remains available
  until the new snapshot is published without yielding the event loop.
  Invalid weights or cancellation during staging preserve the old mapping.
  Duplicate names require explicit replacement. The base is protected.
- [HTTP handling](src/inference_engine/http_api.py) checks the live registry.
  A change during prompt parsing returns 409 so the caller can retry.
  After resolution, even a queued request holds the original snapshot.
  [Batch rows](src/inference_engine/batch_decoder.py) carry the factors
  through chunking, compaction and replay. The base weights never change.
- Prefix roots use a generation string such as `math#2`. Overwriting the
  same directory and reloading cannot hit pages from `math#1`. Old pages
  age out through normal eviction and hold no references to adapter tensors.
- Unloading removes discovery and future access immediately. Existing work
  keeps its factors until its last reference disappears. Allocators may
  retain freed storage. Plan for both generations during replacement.
  There is no automatic weight eviction or persistence across restarts.
  Use `--lora-modules` for aliases that should return on startup.

### M4 benchmark

[Benchmark script](examples/benchmark_dynamic_lora.py) and
[raw timings](benchmarks/dynamic_lora_qwen3_m4.json) use cached Qwen3-0.6B,
FP16, fused projections, Metal decode and two synthetic rank-8 Q/V adapters.
Medians cover five trials after warmup with alternating mode order.
The startup baseline rebuilds the engine in the same process. Timings
exclude process launch, teardown, downloads and HTTP. Live operations
start with an already loaded base. Each timed boundary synchronizes MPS.

| Operation | Startup-only worker | Live worker |
| --- | ---: | ---: |
| Add A | 596.78 ms | 24.69 ms |
| Change A to B | 637.98 ms | 23.05 ms |
| Remove alias | Requires rebuild | 0.046 ms |
| Warm generation after B, up to 16 tokens | 237.17 ms | 236.57 ms |

Rebuilding took **27.7× as long** as live replacement. Warm generation was similar.
All 10 measured greedy completions matched across modes. This tests
serving consistency with synthetic factors. It does not evaluate accuracy
of a trained adapter or latency under sustained traffic. Unload measures
alias removal, with no active requests, and does not measure physical
device memory reclamation.

```sh
python -m unittest discover -s tests -p 'test_lora*.py'
python examples/benchmark_dynamic_lora.py
```

## 45. Public engine benchmarks

The decoder benchmark isolates GPU execution. For an agent waiting on
a local tool or completion, time to first visible text and full request
latency also depend on scheduling and response buffering. We now measure
both layers separately.

[The streaming suite](benchmarks/README.md) exercises the native engine,
MLX LM, llama.cpp and Ollama using the same generated prompts. It rejects
unequal token budgets, saves request timings and output hashes, and
supports comparisons against previous runs. The first M4 measurements
show why server order matters when interpreting small differences.
Native throughput at four simultaneous requests ranged from 166.74 to
192.74 tokens/s. MLX LM led one run and native led the other.

```sh
bash examples/prepare_public.sh
bash examples/run_public.sh
```

## 46. Hierarchical KV caching and CPU offloading

Previously, recycling a device page discarded its KV. Two alternating
documents that each fit separately could force a full prefill every time.
Preempting a request also meant replaying its prompt and generated history.
The new CPU tier can avoid both computations within a fixed tensor budget.

The design draws on [vLLM's KV offloading guide](https://docs.vllm.ai/en/latest/features/kv_offloading_usage/)
for whole-block recovery and [SGLang HiCache](https://www.sglang.io/blog/hicache)
for write-through prefix caching. Our copies are synchronous, coalescing
adjacent source and destination pages. The worker must finish the transfer
before either page ID can be reused. This version has no background DMA
pipeline, remote storage or disk tier.

### Page ownership

[HostKV](src/inference_engine/host_kv.py) preallocates a CPU tensor per
layer, plus FP32 scales for INT8 KV. Every host ID addresses the same page
across all layers. A slot is free, indexed by the CPU prefix trie, or
reserved privately for one paused request. Both uses share the same cap.

1. **Write through.** After successful prompt computation, the
   [paged cache](src/inference_engine/paged_cache.py) backs up missing
   complete pages from the root down. An independent CPU trie uses exact
   token tuples and adapter-generation roots. Device page reuse cannot
   change the CPU keys. A smaller host pool preserves a leading subset.
2. **Promote.** Pin matching device pages. If the CPU path is longer,
   allocate device pages only for the difference, restore data and scales,
   then publish the completed path for sharing. Always leave at least one
   input token to compute logits. Longest-prefix scheduling probes both
   tiers without moving data or modifying eviction order.
3. **Pause.** Before dropping a victim's device references, the
   [scheduler](src/inference_engine/providers/preemption.py) tries to save
   its entire physical table privately, including the partially filled tail.
   It can evict idle CPU prefixes, leaf first. If other private reservations
   leave too little room, the victim uses the original replay path.
4. **Resume.** Restore the saved table with its logical length. The latest
   sampled token still needs a forward pass, so feed it exactly once.
   Generated history never enters the shared trie. Completion, cancellation
   and failure release private reservations. Releasing a page makes it
   reusable within the pool, without shrinking the preallocated tensors.

### Running locally

```sh
inference-serve --offline --model Qwen/Qwen3-0.6B --device mps --precision fp16 \
  --attention metal-decode --fuse-projections --batch-tokens 2048 --page-size 16 \
  --cpu-kv-tokens 4096 --prefix-cache --step-tokens 256 --preempt --enable-metrics
curl -s http://127.0.0.1:8000/metrics | grep inference_cpu_kv
python examples/benchmark_host_kv.py --offline
```

The Python provider takes `cpu_kv_tokens`. Zero disables the tier. Use a
multiple of the page size. Enable just prefix caching for document reuse
or just preemption for private snapshots without proactive prefix writes.
As with device prefix caching, keep a shared cache inside one trust boundary.
The device pool must still fit each active request. Host slots do not
extend the model's context window.

For dense FP16 KV the tensor cost per token is
`layers × 2 × KV heads × head dimension × 2 bytes`. Qwen3-0.6B uses
112 KiB per token, so the example reserves 448 MiB of additional CPU KV.
For INT8, each K or V head vector costs `head dimension + 4` bytes including
its FP32 scale. The budget covers tensors. Metadata and temporary operations
also use memory. Prometheus exposes reserved bytes, prefix and private
occupancy, transferred pages, host hits, evictions, snapshots, resumes and
capacity fallbacks.

### Apple M4 results

[Raw samples](benchmarks/host_kv_qwen3_m4.json) use Qwen3-0.6B, FP16,
fused projections, Metal decode and 16-token pages. Each cell is the median
total time in milliseconds across six measured trials after warmup,
rotating execution order. Lower is better.

| Workload | Device only | Device + CPU | Larger device only |
| --- | ---: | ---: | ---: |
| Same prompt six times | 193.43 | 204.99 | 197.70 |
| Two alternating prompts, six requests | 635.83 | 339.45 | 284.14 |
| Six distinct prompts | 648.02 | 694.62 | 645.34 |
| Two competing generation requests | 1058.16 | 1097.80 | 658.16 |

The first three rows time prompt matching through synchronized final logits.
Each prompt has 257 tokens. The device holds 272 tokens (29.75 MiB), the
optional CPU tier adds 512 tokens (56 MiB), and the larger device holds
784 tokens (85.75 MiB). On alternating prompts, four CPU hits restored
1,024 tokens, reducing total time by 46.6%. The median later request fell
from 106.48 to 29.11 ms. With six misses, backup added 7.2% to total time.

The last row times two concurrent 65-token prompts with 40 greedy output
tokens each, including scheduling. The fixed 160-token device pool forced
one preemption. Adding 160 host tokens avoided 80 replayed tokens but took
3.7% longer overall. A 320-token device pool avoided preemption entirely.
The script checks top predictions for prefix trials and decoded outputs
for preemption across all three configurations.

**Practical choice on M4.** Both pools consume unified memory. Prefer a
larger device pool when possible. The CPU tier helps when the device
budget is fixed and valuable prefixes would otherwise be discarded.
A discrete GPU has different transfer and memory economics. These timings
do not establish a CUDA speedup.

### INT8 KV check

[INT8 samples](benchmarks/host_kv_int8_qwen3_m4.json) use three trials
with `--kv-cache-dtype int8 --repeats 3`. Alternating prefixes took 663.42 ms
with the original pool, 382.44 ms with CPU backing and 296.73 ms with the
larger device pool. In the pressure test, offloading matched recomputation
on **6/6 completions**. The larger pool matched **3/6**. It keeps both
requests batched throughout, changing the execution path. A diagnostic
compared codes and FP32 scales across all 28 layers on each transfer
and found exact copies. This rules out corruption in those transfers,
without establishing the numerical cause of the output difference.
The benchmark requires equality between both preempting paths and
reports the larger-pool comparison separately. FP16 passed the original
stricter three-way check.

## 47. Asynchronous KV transfers and selective offloading

Milestone 46 copied every complete prefix to CPU before returning from
prefill. That work pays off only if the page is reused after device eviction.
This milestone separates **when to copy** from **which pages to keep**.
The previous synchronous, always-back-up configuration remains the default.

[vLLM's KV offloading guide](https://docs.vllm.ai/en/latest/features/kv_offloading_usage/)
describes asynchronous copies and a store threshold based on prior lookups.
[SGLang HiCache](https://www.sglang.io/blog/hicache) illustrates consuming
one layer while the next loads. Here a single background thread per enabled
pool runs blocking PyTorch copies. We overlap host-side work and allow
the decoder to advance once its inputs arrive. Hardware copy and compute
overlap depends on the backend. The tests exercise CPU and MPS.

### Ownership and synchronization

- [TransferQueue](src/inference_engine/kv_transfers.py) records a producer
  event on accelerators and reserves at most four pending prefix writes.
  The scheduler owns both tries. It publishes a CPU path only after
  successful completion. If the queue is full it skips an optional backup.
  A failed copy releases its slots without publishing partial data.
- Device pages remain readable during backup. Before the allocator
  overwrites a recycled page, it waits through the last queued copy that
  reads that page. This preserves admission capacity without treating every
  in-flight page as a pinned request. The provider drains its writes at
  batch completion. Direct pool users can call `pool.host.drain()` to
  publish completed writes and `pool.host.close()` when finished.
- [PagedKVCache](src/inference_engine/paged_cache.py) holds CPU source
  paths for the duration of restoration. A single task copies the requested
  pages across rows in layer order. Each layer signals readiness after K,
  V and any INT8 scales arrive. [The decoder](src/inference_engine/llama.py)
  waits at the corresponding layer. Failed reads abort the request.
  Closing the cache joins outstanding reads before releasing the slots.
- Private preemption snapshots use the same pipelined restore path.
  The initial spill still finishes before the scheduler releases its
  source pages, since other sequences need those slots immediately.

### Choosing the policy

`--async-kv` enables the queue and layer waits. It works with either policy.
`--offload-policy always` admits the first occurrence. Use it for valuable
documents with predictable recurrence. `--offload-policy reuse` waits for
a second recent observation of each complete leading page. This filters
one-off traffic but can lose the first hit after device eviction.

[OffloadPolicy](src/inference_engine/kv_policy.py) keeps at most four
rolling fingerprints per host page of capacity in a least-recently-used
history. Adapter generation and preceding tokens influence the fingerprint.
Collisions can influence admission only. Both tries still require exact token
and adapter matches. The history is process-local and independent of the
KV tensor budget.

With preemption, `--min-spill-tokens N` replays histories shorter than N.
The comparison uses valid cached positions, excluding the pending token
and unused page space. Zero preserves the previous capacity-based decision.
Tune N for the actual device and workload. The example uses 128 to exercise
both policies, without claiming an optimal crossover.

```sh
inference-serve --offline --model Qwen/Qwen3-0.6B --device mps --precision fp16 \
  --attention metal-decode --fuse-projections --prefix-cache --cpu-kv-tokens 4096 \
  --async-kv --offload-policy reuse --preempt --step-tokens 256 \
  --min-spill-tokens 128 --enable-metrics
python examples/benchmark_async_kv.py --offline
python examples/benchmark_async_kv.py --offline --kv-cache-dtype int8
```

Python provider settings are `async_kv`, `offload_policy` and
`min_spill_tokens`. Metrics under `inference_cpu_kv_` expose pending
pages, submissions, failures, stalls, dropped backups, skipped pages and
skipped snapshots. A stall counts a wait for an unfinished write, including
the final drain. It does not measure time blocked.

### M4 measurements

The [benchmark](examples/benchmark_async_kv.py) reuses milestone 46's
Qwen3-0.6B workloads. Both [FP16 KV](benchmarks/async_kv_qwen3_m4.json)
and [INT8 KV](benchmarks/async_kv_int8_qwen3_m4.json) use FP16 weights.
The four columns isolate asynchronous transfer and the selective policy
bundle (second observation for prefixes, 128-token snapshot threshold).
Each cell is the median elapsed time in ms over four rotating trials after
warmup. Lower is better. Prompt rows report `drained_ms`, including the
final queue drain and logits readback. Preemption reports `total_ms`
through worker completion. Model and pool initialization are excluded.

| KV | Workload | Sync | Async | Selective | Both |
| --- | --- | ---: | ---: | ---: | ---: |
| FP16 | Repeated | 210.21 | 209.29 | 204.20 | 204.70 |
| FP16 | Alternating | 358.91 | 350.13 | 502.17 | 496.87 |
| FP16 | Unique | 725.57 | 700.83 | 647.30 | 643.95 |
| FP16 | Preemption | 1022.55 | 1051.30 | 1022.18 | 1031.94 |
| INT8 | Repeated | 230.51 | 227.19 | 223.94 | 229.06 |
| INT8 | Alternating | 410.72 | 428.35 | 578.94 | 577.99 |
| INT8 | Unique | 789.60 | 778.51 | 690.92 | 703.18 |
| INT8 | Preemption | 1067.36 | 1081.31 | 1012.14 | 974.04 |

Six unique 257-token prompts avoided all 96 prefix writes under selective
admission. With both settings enabled this reduced time by 11.2% for FP16.
Alternating two documents cut host hits from four to two because each
needed a second observation. With both settings FP16 time rose 38.4%.
The short preemption case replays 80 positions when selective and zero
otherwise. All four modes agreed on prefix top predictions and greedy
preemption outputs for each KV format. Timing differences from four trials
are workload observations, not a universal speedup. The safest starting
point for alternating documents is still first-use admission.

## 48. Adaptive KV offloading

A CPU backup only pays for itself if a later request needs the pages after
device eviction and restoring them costs less than prefill. The same tradeoff
applies to a preempted request, except we expect it to resume. A fixed token
cutoff cannot see the current cost of moving KV.

[vLLM's offloading guide](https://docs.vllm.ai/en/latest/features/kv_offloading_usage/)
describes a lookup threshold for storing blocks.
[SGLang HiCache](https://www.sglang.io/blog/hicache) describes write-through,
selective write-through and write-back. We keep the existing write-through
path and add our own online cost model for admission, restore and preemption.

```bash
inference-serve --prefix-cache --cpu-kv-tokens 4096 --async-kv \
  --offload-policy adaptive --preempt --step-tokens 256 --enable-metrics
```

### How the controller learns

Each pool owns a [KVFeedback](src/inference_engine/kv_feedback.py) instance
in adaptive mode. Three exponentially weighted averages track milliseconds
per page for cold prefill, backup and restore. Each new observation gets 25%
weight. We poll up to eight pending GPU event pairs without waiting on the
device for timing. Copy workers report elapsed wall time through a bounded
queue. For pipelined reads we sum time spent copying layers. These are
estimates of work, and overlap can hide some of it from request latency.

1. **Estimate demand.** For each eligible prompt, count repeated leading
   pages beyond the device hit and divide by eligible pages. Give this sample
   35% weight. A repeated prompt entirely on device contributes zero.
   Bounded hashes guide admission. Exact tokens and adapter generation
   still determine cache identity.
2. **Choose backups.** Allow the first two prompts if free slots suffice.
   Later, consider unseen prefixes at demand of 25% or higher with free room.
   A repeated device miss gives reuse probability a floor of 75%. Admit when
   probability times the difference between prefill and read cost exceeds
   write cost multiplied by one plus the estimated fraction needing eviction.
   With incomplete timing data rely on reuse and capacity.
3. **Choose restores.** If reads cost as much as prefill, recompute the
   missing suffix. Longest-prefix scheduling discounts those CPU matches
   without changing the controller state.
4. **Handle preemption.** Compare the round trip for physical pages plus
   estimated lost reuse from evictions against replay of valid tokens.
   Before the first read, use write cost for both directions. The configured
   minimum spill length remains binding. Under a half-full copy queue or
   higher, skip new backups and replay preempted histories.

Each action probes on its eighth consecutive cost rejection. This lets
estimates recover when transfer costs fall. Pool recreation resets history.
With metrics enabled, inspect `inference_cpu_kv_adaptive_` gauges ending in
`prefill_ms`, `write_ms`, `read_ms`, `demand` and counters ending in
`probes_total` and `bypassed_total`. Zero timing means no sample yet.

### Local comparison

```bash
python examples/benchmark_adaptive_kv.py --offline
python examples/benchmark_adaptive_kv.py --offline --kv-cache-dtype int8
```

Qwen3-0.6B on Apple M4, FP16 weights, PyTorch 2.16, 16-token pages and
asynchronous transfers in all modes. Median elapsed milliseconds over three
trials after one warmup, rotating policy order. Each trial starts with an
empty pool. Prefix times include draining pending writes. Preemption uses
two concurrent 65-token prompts generating 40 tokens each with 160 tokens
per tier. Only the reuse baseline sets a 128-token spill floor, so its
preemption result measures that configuration as a whole.

| KV | Workload | Always | Reuse | Adaptive |
|---|---|---:|---:|---:|
| FP16 | Hot | 195 | 193 | 194 |
| FP16 | Alternating | 336 | 484 | 338 |
| FP16 | Unique | 667 | 619 | 637 |
| FP16 | Changing | 1313 | 1375 | 1388 |
| FP16 | Preemption | 999 | 964 | 995 |
| INT8 | Hot | 215 | 215 | 214 |
| INT8 | Alternating | 408 | 550 | 407 |
| INT8 | Unique | 769 | 692 | 719 |
| INT8 | Changing | 1543 | 1554 | 1574 |
| INT8 | Preemption | 1050 | 975 | 1010 |

Six unique 257-token prompts wrote 32 pages with adaptive admission,
96 with always and zero with reuse. Alternating two documents retained all
four CPU hits under adaptive admission. The changing trace runs four unique
prompts, eight alternating requests for two new documents, then four more
unique prompts in one pool. Adaptive wrote 64 pages versus 160 with always
but missed early reuse in the middle phase and took 5.8% longer with FP16.
On preemption, median adaptive replay was zero tokens with FP16 and 80 with
INT8. These short trials favor keeping always as the default. For a known
stream of unique prompts, reuse avoided even the calibration writes.

All policies agreed on prefix argmax tokens and greedy preemption text
within each format. The benchmark checks finite logits and completed
transfers. See the raw [FP16](benchmarks/adaptive_kv_qwen3_m4.json) and
[INT8](benchmarks/adaptive_kv_int8_qwen3_m4.json) samples.

## 49. Disk-backed KV caching and SSD offloading

Consider a device that holds one document and a CPU cache that holds two.
Cycle through A, B, C three times. Each new document evicts the one about
to be requested. A third tier on SSD can keep all three and replace six
expensive prefills with file reads and CPU-to-device copies.

The [vLLM offloading guide](https://docs.vllm.ai/en/stable/features/kv_offloading_usage/)
describes filesystem storage behind CPU memory with promotion deferred until
a request commits to loading. [SGLang HiCache](https://docs.sglang.io/docs/advanced_features/hicache_design)
tracks residency across device, host and external storage and can prefetch
into host memory. Our implementation does on-demand I/O in a single worker.
The scheduler can probe all three tries without touching the file.

### Page lifecycle

- [DiskKV](src/inference_engine/disk_kv.py) creates a private temporary file
  per pool. One offset holds one physical page across all layers, followed
  by the INT8 scales when present. A single page-sized CPU buffer handles
  both directions. The offset is the slot index times the page size in bytes.
  File capacity in bytes equals the token budget divided by tokens per page,
  multiplied by bytes per page. The file grows on demand. Slot metadata,
  checksums and exact prefix keys stay in RAM.
- [HostKV](src/inference_engine/host_kv.py) writes through newly backed-up
  CPU prefixes after their device copies finish. Only complete admitted
  pages are eligible. Disk has an independent leaf-first eviction queue.
  Matching requires the entire token path and the same adapter generation.
  Each path is limited by the CPU admission budget. SSD adds room for more
  documents, while the device context limit stays the same.
- On a miss, pin the existing CPU prefix, read its missing suffix into CPU
  slots and check every page before indexing the extension. Restore to the
  device through the existing transfer path. A corrupt prefix read clears
  the disk prefix index conservatively and preserves private snapshots.
  A failed write leaves the CPU copy usable.
- When an eligible preemption snapshot exceeds available CPU capacity,
  stage it directly to private disk slots one page at a time. These slots
  cannot be evicted or matched as prefixes. The [decoder](src/inference_engine/batch_decoder.py)
  discards a partial restore and replays from tokens on an I/O failure.
  Resume, cancellation and teardown release the reservation. If neither
  tier has room, replay remains available.

### Running locally

```bash
inference-serve --offline --model Qwen/Qwen3-0.6B --device mps --precision fp16 \
  --attention metal-decode --fuse-projections --page-size 16 --prefix-cache \
  --cpu-kv-tokens 512 --disk-kv-tokens 1024 --disk-kv-dir /private/tmp \
  --async-kv --step-tokens 256 --preempt --enable-metrics
```

Use an existing writable directory on the intended SSD. Omitting the
directory uses the system temporary location, which may be RAM-backed.
Both budgets must be page aligned. Disk is disabled by default. The worker
closes its temporary file at shutdown. Treat KV as sensitive data. Pages
are unencrypted at the application layer and CRC32 detects accidental
corruption only. There is no cross-process or restart reuse.

`--async-kv` pipelines device and CPU transfers. File operations are
synchronous and can delay the next scheduler step. The adaptive policy
still estimates CPU transfer costs and has no separate SSD latency model.
Watch `inference_disk_kv_hits_total`, `pages_read_total`, `pages_written_total`,
`resumes_total`, `evictions_total` and `errors_total` under the same prefix
in Prometheus. Persistent writes without hits waste time and SSD endurance.

### Benchmark on Apple M4

```bash
python examples/benchmark_disk_kv.py --offline --disk-dir /private/tmp
python examples/benchmark_disk_kv.py --offline --disk-dir /private/tmp --kv-cache-dtype int8
```

Qwen3-0.6B, FP16 weights, PyTorch 2.16, 16-token pages. Both configurations
use asynchronous CPU transfers and the default always policy. The disk
variant adds 1,024 tokens of file capacity, 112 MiB for FP16 or 57.75 MiB
for INT8 including scales. macOS accepted the F_NOCACHE hint. These are
end-to-end engine timings with temporary files and no durability flush.
We did not measure raw drive bandwidth.

Median elapsed milliseconds over three measured trials after one warmup,
alternating execution order and starting each trial with an empty pool.
Prefix trials include draining queued backups.

| Workload | FP16 CPU | FP16 + SSD | INT8 CPU | INT8 + SSD |
|---|---:|---:|---:|---:|
| Two documents fit | 327.0 | 358.9 | 396.7 | 403.9 |
| Three documents overflow | 972.7 | 639.2 | 1110.2 | 671.5 |
| Six unique prompts | 646.9 | 710.8 | 735.6 | 770.3 |
| Preemption | 956.7 | 998.9 | 984.8 | 1074.7 |

Each prefix prompt has 257 tokens. The device holds 272 tokens and CPU
holds 512. Cycling through three documents recovered 96 pages across six
disk hits, reducing elapsed time by 34.3% for FP16 and 39.5% for INT8.
When two documents fit or all prompts were unique, disk had zero hits
and added 1.8–9.9% overhead. For preemption, two 65-token prompts generated
40 tokens each with a 160-token device and 64-token CPU budget. Restoring
five pages prevented 80 tokens of replay but was slower for this short
history. Enable disk when the working set repeatedly exceeds CPU capacity.

Prefix top predictions and greedy preemption text matched within each
format. All trials reported zero disk errors. Raw trials and counters
are in [FP16](benchmarks/disk_kv_qwen3_m4.json) and
[INT8](benchmarks/disk_kv_int8_qwen3_m4.json).

## 50. Asynchronous disk transfers and KV prefetching

Section 49 made a third document fit. Its reads and writes still occupied
the scheduler while other requests had useful work to do. We can overlap
a completed prompt's backup with the next forward pass. If a waiting
request has a disk prefix, we can also start reading it during the current
prefill or decode step.

The [vLLM offloading guide](https://docs.vllm.ai/en/stable/features/kv_offloading_usage/)
describes asynchronous filesystem lookup and CPU staging for secondary
tiers. [SGLang HiCache](https://docs.sglang.io/docs/advanced_features/hicache_design)
describes prefetching from storage into host memory. Our index stays in
memory. We use one queued request as the signal to move actual KV bytes
early and leave ordinary scheduling probes free of I/O.

### Ownership and handoff

1. **Backup.** After a device-to-CPU copy completes, the scheduler pins
   its CPU source and reserves unpublished disk slots.
   [DiskTransfers](src/inference_engine/disk_transfers.py) serializes file
   operations on a dedicated thread. At most four background prefix jobs
   are outstanding per pool. A full queue skips optional backups. The
   scheduler indexes successful writes and returns failed slots.
2. **Lookahead.** During prefill the current batch claims its pages first.
   During decode the scheduler can start the next waiting prompt's read
   before launching the forward pass. Both continuous and chunked batching
   pass the exact token sequence and adapter generation. At most one
   speculative read is pending. The device match, adaptive read preference
   and available CPU slots can rule it out.
3. **Handoff.** [DiskKV](src/inference_engine/disk_kv.py) pins the disk path
   and reads only the missing CPU suffix. No new CPU entry becomes visible
   until every page passes its checksum. The scheduler holds the completed
   path through the next lookup or drain so a competing backup cannot
   immediately evict it. A matching request arriving early joins its read.
   A cold demand read still waits for the disk worker. An abandoned prefetch
   can finish as an ordinary cache entry.
4. **Preemption.** Private snapshots use a one-page pipeline. While the
   worker writes page i, the scheduler can stage page i+1. Restore overlaps
   the next file read with the current host-to-device copy. One extra page
   of scratch space keeps the buffers independent. The scheduler fences
   the final operation before recycling slots. A bad restore triggers replay.

The worker retains the temporary file and capacity limits from section 49.
Pinning can temporarily prevent another backup. Speculative reads can also
displace useful idle CPU entries. A single file worker can queue a demand
read behind older writes. Both features are opt-in.

### Local usage

```bash
inference-serve --offline --model Qwen/Qwen3-0.6B --device mps --precision fp16 \
  --prefix-cache --cpu-kv-tokens 512 --disk-kv-tokens 1024 --disk-kv-dir /private/tmp \
  --async-kv --async-disk --kv-prefetch --enable-metrics

python examples/benchmark_async_disk.py --offline --disk-dir /private/tmp
python examples/benchmark_async_disk.py --offline --disk-dir /private/tmp --kv-cache-dtype int8
```

Use `--async-disk` alone with a disk budget to queue transfers. Adding
`--kv-prefetch` requires prefix caching. The existing `--async-kv` separately
controls device and CPU copies. Watch `inference_disk_kv_pending_pages`
and the `inference_disk_kv_io_` counters for submitted, dropped and failed
jobs, prefetches, completions and waits. A completed prefetch can go unused.
The disk hit counter measures on-demand promotions. Successful lookahead
usually shifts those promotions into CPU hits.

### Equal-capacity comparison

Qwen3-0.6B on Apple M4 with FP16 weights, PyTorch 2.16 and 16-token pages.
All modes use asynchronous CPU copies, always admission and 1,024 disk
tokens. The prefix benchmark uses 272 device tokens and 512 CPU tokens.
It exposes exactly one future prompt after matching the current one.
Live serving requires an actual waiting request. Preemption uses two
65-token prompts with 40 output tokens each, 160 device tokens and 64 CPU
tokens. Median elapsed milliseconds from three rotated trials after one
warmup, including final queue drains for prefix workloads.

| KV | Workload | Synchronous SSD | Async SSD | Async + prefetch |
|---|---|---:|---:|---:|
| FP16 | Two documents fit | 353.8 | 332.0 | 336.8 |
| FP16 | Three documents overflow | 608.3 | 577.9 | 516.5 |
| FP16 | Six unique prompts | 891.2 | 655.3 | 657.9 |
| FP16 | Preemption | 3048.0 | 2794.2 | 2882.7 |
| INT8 | Two documents fit | 999.5 | 1055.6 | 1008.8 |
| INT8 | Three documents overflow | 1557.1 | 1531.4 | 1497.9 |
| INT8 | Six unique prompts | 2362.1 | 2225.4 | 2221.0 |
| INT8 | Preemption | 2814.9 | 2947.5 | 2870.1 |

Only the overflow workload issued speculative reads. Across nine prompts
all modes wrote 48 pages and read 96. Lookahead moved four of six reads
ahead of demand, leaving two on-demand promotions. Median elapsed time fell
15.1% for FP16 and 3.8% for INT8 relative to synchronous SSD. Compared with
async writes and demand reads alone, the reductions were 10.6% and 2.2%.

Timing varied substantially. The INT8 overflow ranges overlap, and the
FP16 unique synchronous trials ranged from 744 to 1,241 ms. Treat the small
differences as inconclusive. No prefetch benefit can be inferred from the
other three workloads. All modes agreed on prefix top predictions and
greedy preemption text within each KV format. A separate local HTTP check
confirmed one completed prefetch, four pages read and no second demand read.
See the [FP16 trials](benchmarks/async_disk_qwen3_m4.json) and
[INT8 trials](benchmarks/async_disk_int8_qwen3_m4.json).

## 51. Persistent disk-backed KV caching across restarts

A restart used to discard the worker's entire cache. If users returned to
the same documents after a deployment, the engine had to prefill them again.
With persistence enabled, a new process can discover complete base-model
prefixes, load the requested pages and compute the remaining prompt suffix.

[vLLM's filesystem tier](https://docs.vllm.ai/en/stable/features/kv_offloading_usage/)
uses content-based block names to discover KV from earlier runs.
[SGLang HiCache](https://docs.sglang.io/docs/advanced_features/hicache_design)
separates storage metadata from GPU and CPU residency. We use a local
file with fixed slots, rebuild the disk trie on open and leave both faster
tiers empty until demand or lookahead.

### Enable and inspect

```bash
mkdir -p -m 700 "$HOME/.cache/inference-engine/kv"
inference-serve --offline --model Qwen/Qwen3-0.6B --device mps --precision fp16 \
  --attention metal-decode --fuse-projections --prefix-cache --cpu-kv-tokens 512 \
  --disk-kv-tokens 3072 --disk-kv-dir "$HOME/.cache/inference-engine/kv" \
  --persist-kv --async-kv --async-disk --kv-prefetch --enable-metrics
```

Send a prompt longer than a page, wait for queued writes to drain and
restart with the same settings. Check `inference_disk_kv_recovered_pages`
and `inference_disk_kv_rejected_pages` at `/metrics`. Recovery counts
indexed pages. Repeating the prompt should increase
`inference_disk_kv_pages_read_total`. The final token always runs through
the decoder to produce the next logits.

### What survives

- [PersistentKV](src/inference_engine/persistent_kv.py) computes a versioned
  SHA-256 namespace over the decoder configuration, module types, actual
  parameter and buffer bytes, attention and KV settings, device type,
  PyTorch version, page size and disk budget. This also covers quantized
  weights and scales. Changing weights under an unchanged model name gives
  a cold namespace. Bump the format version for incompatible decoder changes.
- Each metadata record contains a parent digest, exact token IDs, payload
  checksum and record digest. The first parent is the namespace. The next
  parent includes the preceding page's identity. Overwriting a slot cannot
  silently attach its old children to another document.
- [DiskKV](src/inference_engine/disk_kv.py) writes each payload before its
  header and calls fsync after the prefix backup. A restart scans headers,
  rejects incomplete, damaged or unreachable records and reconstructs
  descendant-first eviction order. Historical access recency resets.
  Reads verify the payload before CPU publication. An interrupted write
  can cost a hit. The engine can recompute the lost suffix from tokens.
- LoRA generation names can be reused across processes, so adapter KV and
  private preemption snapshots stay in the temporary file. Only cached
  prefixes survive. Active generations and sampler state end at shutdown.

**Storage and privacy.** Use a trusted private local directory. The POSIX
implementation locks one file per namespace and requires owner-only access.
Concurrent workers cannot open the same namespace. Token IDs and KV are
unencrypted. Checksums detect corruption and provide no authentication.
The per-namespace file bound is the disk page budget plus the aligned header
table. Temporary spills can separately consume up to another disk budget.
Old namespaces stay on disk. With the worker stopped, remove an obsolete
`kv-v1-*.bin` file to retire that cache. Persistence is off by default.

### Measuring restart reuse on Apple M4

```bash
python examples/benchmark_persistent_kv.py --offline --disk-dir /private/tmp
python examples/benchmark_persistent_kv.py --offline --disk-dir /private/tmp --kv-cache-dtype int8
```

Add `--documents 12` to both commands for the larger workload. Each of
three trials starts a process that writes the persistent cache and a second
process that reopens it. Both also run the previous temporary SSD path in
rotating order. Each process loads Qwen3-0.6B with FP16 weights on MPS
and warms the kernels on unrelated input. All modes use async copies and
one-prompt lookahead, a 272-token device pool, 512 CPU tokens, 16-token
pages and disk capacity for every 256-token prefix. The prompts contain
257 tokens each and differ from the first token onward.

Median milliseconds for cache initialization plus the request sequence,
including queue drain and close. Model loading, imports and kernel warmup
are excluded. The final column isolates warm request processing after
pool initialization. Each column uses its own median.

| KV | Documents | Temporary total | Persistent cold total | Persistent warm total | Warm requests only |
|---|---:|---:|---:|---:|---:|
| FP16 | 6 | 672 | 1,257 | 797 | 236 |
| INT8 | 6 | 741 | 1,293 | 800 | 255 |
| FP16 | 12 | 1,348 | 1,916 | 994 | 447 |
| INT8 | 12 | 1,500 | 2,041 | 1,078 | 538 |

Hashing weights and opening the warm pool took 524–558 ms. With six
documents that cost outweighed the prefill savings. With twelve, total
time after restart fell 26.3% for FP16 and 28.2% for INT8. The first
persistent run still costs more. These results assume exact repeated
prefixes after restart. Changed documents and infrequent reuse reduce
the benefit.

All warm runs recovered 96 or 192 pages, reused 1,536 or 3,072 tokens
and wrote zero pages. Top predictions matched the temporary baseline.
A separate local HTTP check exited without cleanup after a completed
backup. A new server recovered four pages and generated identical text.

Raw measurements for six documents are in [FP16](benchmarks/persistent_kv_qwen3_m4.json)
and [INT8](benchmarks/persistent_kv_int8_qwen3_m4.json).
The larger runs are in [FP16](benchmarks/persistent_kv_12docs_qwen3_m4.json)
and [INT8](benchmarks/persistent_kv_int8_12docs_qwen3_m4.json).

## 52. Layer-wise inference profiler

A token rate tells us how long generation took. It leaves open whether to
optimize attention, the feed-forward network or another part of the decoder.
[LayerProfiler](src/inference_engine/layer_profiler.py) times each native
transformer block in prefill and decode separately.

The [vLLM profiling guide](https://docs.vllm.ai/en/latest/contributing/profiling/)
informed the opt-in capture and trace export.
[SGLang's profiling guide](https://github.com/sgl-project/sglang/blob/main/docs/docs/developer_guide/benchmark_and_profiling.mdx)
informed the bounded capture window and workload metadata. This implementation
uses explicit decoder boundaries and PyTorch device events.

### Capture a run

```bash
python examples/benchmark_profiler.py --offline --output /private/tmp/profiles
python examples/benchmark_profiler.py --offline --batch 4 --length 512 --output /private/tmp/profiles
```

To profile the server, add `--profile-dir /private/tmp/profiles --profile-steps 8
--profile-skip 1 --profile-every 4` and shut it down gracefully after traffic.
Each phase independently skips its first forward and then selects every
fourth forward up to eight samples. Use zero skip for a single prompt.
A chunked prompt can contribute several prefill forwards. Failed attempts
consume a selection but produce no partial spans. Profiling stays off by
default. The server exports on shutdown and has no remote profiling endpoint.

For a native TorchRunner in Python, scope the capture around a single worker.
Finish its work before exiting the context.

```python
from inference_engine.layer_profiler import LayerProfiler
from inference_engine.profile_report import export

with LayerProfiler(runner.model, steps=8, every=2) as capture:
    tokens = list(runner.tokens("Explain the water cycle.", 32))

print(export(capture.report, "/private/tmp/profiles"))
```

Each fresh report directory contains an interactive `index.html`, raw
`profile.json`, aggregate `summary.json` and a Chrome-compatible host
timeline in `trace.json`. No input text, token IDs or activations are
recorded. Samples include batch size, input width, longest prior context,
KV allocation where available and end-of-forward accelerator allocation.
The latter covers the PyTorch allocator across the device and is neither
a peak nor an allocation attributed to a specific layer. Paged token
counts exclude padding. Static batch counts include padded positions.

### Reading a profile

- **Host** measures elapsed wall time between Python boundaries. This
  includes dispatch and any blocking. **Device** measures intervals on
  the MPS or CUDA stream. The clocks overlap and must never be added.
  GPU events are recorded during inference and resolved at context exit
  after the last event of each sample completes. There is no per-layer
  synchronization. Device intervals can include gaps waiting on the host.
- **Setup** includes cache preparation, position handling and embedding.
  The output head includes final normalization and vocabulary projection.
  A separate commit span accounts for cache publication. A layer waiting
  for a staged CPU restore has a transfer wait span.
- Each block records input normalization, QKV projections and RoPE,
  KV update where applicable, attention including output projection,
  residual plus normalization, and MLP or MoE plus residual. Fused reads
  stay inside attention. Static INT8 update includes dequantization.
- All bars show mean elapsed milliseconds per sampled forward. The summary
  also provides a median and nearest-rank p95 for whole forwards. Small
  captures give weak tail estimates. These measurements exclude request
  queueing, sampling and HTTP. Use a hardware profiler for individual
  kernels, bandwidth counters or launch latency.

### Overhead on Apple M4

Qwen3-0.6B, PyTorch 2.16, FP16 fused projections, 16-token pages and
Metal decode. Each run includes one prompt forward and 16 greedy decode
steps with delivery to CPU after every step. Six measured trials per
mode rotate order after a discarded warmup. Sampled mode records one
prefill and two decode steps. Full mode records all 17 forwards.
Generated tokens matched in all modes.

| Batch × prompt length | Off | Every eighth | Full | Sampled overhead | Full overhead |
|---|---:|---:|---:|---:|---:|
| 1 × 128 | 271.7 ms | 274.6 ms | 276.2 ms | 1.07% | 1.67% |
| 4 × 512 | 959.8 ms | 964.1 ms | 968.0 ms | 0.45% | 0.86% |

Medians exclude event resolution and file export. Full resolution added
1.26 and 1.33 ms respectively. A separate six-trial comparison against
the unmodified decoder at `6d84347` measured 270.7 versus 272.2 ms and
963.9 versus 962.5 ms with capture disabled. Differences this small are
within the observed timing spread.

The [single-request report](benchmarks/profiler_qwen3_m4.html) and
[batch-four report](benchmarks/profiler_b4_qwen3_m4.html) each use the
full trial closest to median generation time. The MLP and final residual
accounted for 52.0% and 50.8% of sampled prefill device time and 39.3%
and 32.8% of decode. Decode attention rose from 11.0% to 23.5%.
Both batch size and prompt length changed. Vary one at a time before
attributing that shift to either. Next, isolate the gate/up and down
projections and test whether tuning them improves unprofiled generation.

Raw trial times and aggregate layer breakdowns are in the
[single-request JSON](benchmarks/profiler_qwen3_m4.json) and
[batch-four JSON](benchmarks/profiler_b4_qwen3_m4.json).

## 53. Apple Silicon MLP kernels

A dense decoder block computes a residual `r = x + attention`, then
`h = RMSNorm(r)` and `r + down(silu(gate(h)) * up(h))`. The previous
packed FP16 implementation already runs gate and up as one linear layer
and SiLU plus multiplication as one Metal kernel. That still writes two
full intermediate vectors to memory before reading them back.

The design follows the projection boundaries in
[vLLM Qwen3](https://github.com/vllm-project/vllm/blob/main/vllm/model_executor/models/qwen3.py#L71-L107)
and [SGLang Qwen2MLP](https://github.com/sgl-project/sglang/blob/main/python/sglang/srt/models/qwen2.py#L79-L111).
The Metal implementation is local to this engine.

- [mlp.metal](src/inference_engine/mlp.metal) adds the attention result
  and normalizes it in one dispatch. The rounded FP16 sum remains available
  for the skip connection.
- For 1–8 rows (batch × tokens per forward), each group of 32 GPU lanes
  splits a dot product across lanes. It loads four FP16 elements at a time,
  reuses each weight across the rows and reduces in FP32. The gate kernel
  writes just the activated product. The down kernel adds the residual before
  storing. At Qwen3-0.6B width 3072 that avoids a 12 KiB gate/up buffer per
  row per layer and a separate down output. Weight traffic is unchanged.
- At exactly 32 rows, each SIMD group computes paired 32 × 16 tiles using
  8 × 8 matrix operations. PyTorch still handles the down projection.
  Other row counts use the existing projections and can still fuse residual
  normalization. Larger tiled prefills were slower in initial experiments.
- [metal_mlp.py](src/inference_engine/metal_mlp.py) checks device, dtype,
  layout, dimensions and shader support. Fused projections require bias-free
  dense linear layers with both widths divisible by 32. Gradient tracking,
  active adapters and sparse experts bypass the new kernels. The switch
  enables projection packing and separates persistent KV cache identities.
  The profiler distinguishes `gate_up` and `swiglu` from fused `gate_swiglu`,
  followed by `down_residual`.

### M4 benchmark

Use the same resident FP16 weights and paged Metal decode for both modes.
The baseline is the packed path from bc72e1e with the flag off. Alternate
order after one warmup per mode and take eight paired trial medians.
The isolated test times 32 calls per trial on a middle layer, with a
random input and residual. It excludes normalization. Generation includes
greedy selection and host delivery from prefill through 16 decode steps.
Separate profiler runs compare logits at prefill and three decode steps
using the baseline history. These are local model timings without HTTP.

| Model and raw trials | Batch × prompt | Prefill ms, packed → Metal | Decode ms/step, packed → Metal | Output tokens/s, packed → Metal |
|---|---:|---:|---:|---:|
| [SmolLM2-135M](benchmarks/mlp_smollm2_m4.json) | 1 × 32 | 7.20 → 6.67 | 4.69 → 4.67 | 207.06 → 208.46 |
| SmolLM2 | 1 × 128 | 14.17 → 14.15 | 4.80 → 4.76 | 187.48 → 188.62 |
| SmolLM2 | 4 × 128 | 44.10 → 44.26 | 5.07 → 5.12 | 543.26 → 539.29 |
| [Qwen2.5-0.5B-Instruct](benchmarks/mlp_qwen25_m4.json) | 1 × 32 | 16.48 → 16.07 | 11.62 → 11.73 | 84.04 → 83.45 |
| Qwen2.5 | 1 × 128 | 37.66 → 37.78 | 11.79 → 11.96 | 75.03 → 74.00 |
| Qwen2.5 | 4 × 128 | 131.33 → 129.99 | 13.04 → 12.91 | 200.45 → 202.66 |
| [Qwen3-0.6B](benchmarks/mlp_qwen3_m4.json) | 1 × 32 | 20.19 → 20.01 | 13.58 → 13.81 | 71.71 → 70.64 |
| Qwen3 | 1 × 128 | 49.20 → 49.52 | 14.07 → 14.45 | 61.98 → 60.56 |
| Qwen3 | 4 × 128 | 163.23 → 164.22 | 15.24 → 15.36 | 166.99 → 165.83 |

The isolated SmolLM2 one-row MLP fell from 64.79 to 55.36 µs. In a full
model each layer reads different weights, and attention and the vocabulary
projection still run. End-to-end changes ranged from −2.3% to +1.1% in
throughput. Small differences may be noise. Keep the feature opt-in.
All 306 final-trial token positions matched across the nine cases. Maximum
relative L2 logit error across cases was 0.245%. These short prompts
cannot establish general output equivalence.

```sh
python examples/pytorch.py --scratch --preallocate --device mps --precision fp16 --metal-mlp --model Qwen/Qwen3-0.6B "The planets are"
python examples/benchmark_mlp.py --offline --model Qwen/Qwen3-0.6B
python -m unittest discover -s tests -p test_metal_mlp.py
```

Omit `--offline` for an uncached model. To compare manually, replace
`--metal-mlp` with `--fuse-projections` so both runs pack the same weights.

## 54. Fused INT4 MLP kernels

INT4 already reduces the bytes spent reading weights. The remaining
opportunity is to avoid sending intermediate FP16 activations to memory
between operations. The previous packed path computed gate and up together,
wrote both vectors, read them for SwiGLU, then wrote the down projection
before a separate residual add.

The new path uses two projection launches per eligible MLP. For example,
a Qwen3-0.6B decode step with four active requests works as follows.

1. [Gate and activation](src/inference_engine/int4_mlp.metal) read the
   normalized input of shape `[4, 1, 1024]`. Each SIMD group computes one
   matching gate/up pair from opposite halves of the packed matrix. Each
   lane reads eight codes per word, low nibble first. For each group of 32
   input channels, the weight is `(code - 8) * scale + center`. Lanes reuse
   those weights across the four requests and reduce dot products in FP32.
   The kernel writes only `silu(gate) * up` of shape `[4, 1, 3072]`.
2. The down kernel reads this activated tensor, computes adjacent pairs of
   output channels and adds the residual before writing `[4, 1, 1024]`.
   The skipped gate/up and down buffers total 56 KiB per layer in this
   example. This is logical intermediate storage, not measured peak memory.

[Dispatch](src/inference_engine/int4_mlp.py) specializes 1–8 flattened rows
for decode. For 32, 64 or 96 rows, [tiled prefill](src/inference_engine/int4_prefill.metal)
shares the existing matrix multiply. A gate tile holds 16 gate and 16 up
channels together in threadgroup memory. A down tile adds the skip before
the store. Other sizes retain the packed projection path. The flag can
still fuse residual normalization independently on those sizes.

Use the native group-32 INT4 layout, including previously folded AWQ
weights. There is no new checkpoint format. The fused path requires FP16
activations, compatible contiguous buffers, widths divisible by 32 and
bias-free dense projections. Unsupported layouts, missing shaders,
gradient tracking, active LoRA adapters and sparse experts retain the
existing projection code.

The references were [vLLM's AWQ dispatch](https://docs.vllm.ai/en/v0.10.2/api/vllm/model_executor/layers/quantization/awq.html)
for choosing a packed or expanded strategy by row count and
[SGLang's Qwen2MLP](https://github.com/sgl-project/sglang/blob/main/python/sglang/srt/models/qwen2.py#L79-L115)
for the merged gate/up, SiLU and down projection boundaries. The Metal
implementations and shape choices are specific to this engine.

### M4 benchmark

Use `--precision int4 --fuse-projections` as the baseline from 9d755c1.
Switch the MLP path on the same resident model. Both paths use the same
INT4 weights, paged KV and Metal decode attention. Alternate order for
eight measured trials after warming both modes. Each generation trial
delivers the first greedy token and 16 more decode steps to the host.
These are median tokens/s, including prefill, without HTTP.

| Model and raw samples | 1 × 32 packed → fused | 1 × 128 packed → fused | 4 × 128 packed → fused |
|---|---:|---:|---:|
| [SmolLM2-135M](benchmarks/int4_mlp_smollm2_m4.json) | 241.83 → 259.93 | 215.75 → 225.09 | 609.70 → 604.03 |
| [Qwen2.5-0.5B-Instruct](benchmarks/int4_mlp_qwen25_m4.json) | 129.71 → 132.14 | 106.05 → 107.60 | 244.90 → 246.90 |
| [Qwen3-0.6B](benchmarks/int4_mlp_qwen3_m4.json) | 112.27 → 114.52 | 88.32 → 89.80 | 206.68 → 206.10 |

Single-request throughput rose 1.5–7.5% in these runs. Batch four ranged
from −0.9% to +0.8%. Small deltas may be measurement noise. Keep this
opt-in. The generation results include the residual normalization fusion
from milestone 53, so they cannot isolate the projection kernels' benefit.

The separate middle-layer benchmark excludes normalization and times 32
calls per trial. Decode uses `[batch, 1, hidden]` so the baseline dispatches
its existing small-batch kernel where eligible. The fused four-row Qwen3
MLP regressed from 84.69 to 88.51 µs. At 64 prefill rows it improved from
682.50 to 672.46 µs. Fewer intermediate writes alone do not guarantee
lower latency.

All 306 final-trial greedy token positions matched. Separate profiler
runs checked kernel dispatch and compared logits on identical token
histories at prefill and three decode steps. The highest relative L2 error
was 0.193%. This is a short numerical check, not a model quality evaluation.

```sh
python examples/pytorch.py --scratch --preallocate --device mps --precision int4 --metal-mlp --model Qwen/Qwen3-0.6B "The planets are"
python examples/benchmark_mlp.py --offline --precision int4 --model Qwen/Qwen3-0.6B
python -m unittest discover -s tests -p test_int4_mlp.py
```

The server accepts the same `--device mps --precision int4 --metal-mlp`
options. Omit `--offline` to download an uncached model.

## 55. Hardware-aware MLP autotuning

The last two milestones showed that fusion can help one shape and slow
another down. A server can also move between batch sizes at each decode
step. With `--autotune-mlp DIR`, the native MPS runner measures three ways
to execute the dense FP16 or INT4 feed-forward block before accepting work.

| Choice | Attention residual and RMSNorm | Gate/up, SwiGLU and down projection |
|---|---|---|
| `packed` | Existing separate add and normalization | Existing packed path |
| `norm` | Fused add and normalization | Existing packed path |
| `fused` | Fused add and normalization | Fused activation and down residual |

This targets the MLP part of dense layers. The switch implies projection
packing. Attention kernels and MoE expert kernels keep their existing
dispatch. Active LoRA projections bypass the tuned path. An entirely
sparse model has no dense layer to tune.

### How the decision works

1. [Startup calibration](src/inference_engine/mlp_tuning.py) uses real
   weights from the first, middle and last dense layers. Synthetic FP16
   activations come from a private CPU generator. No user prompts enter the
   cache. The grid covers decode batches 1–8 with one token each and
   single-request prefill lengths 32, 64, 96 and 128.
2. Reject missing kernels, silent fallbacks, nonfinite candidate outputs
   and relative L2 errors above 0.5% against packed on any sampled layer.
   Warm the GPU before collecting samples. Adjust the decode repetition
   count to target about 2 ms per sample, bounded at 24 passes.
3. Rotate candidate order for six synchronized rounds. A challenger must
   beat packed in at least four rounds and lower its median latency by
   more than 2%. Among qualifying choices, use the lowest median. This
   margin is a heuristic for noisy measurements.
4. [Each decoder block](src/inference_engine/llama_layers.py) looks up the
   exact (batch, tokens per request) shape in memory. For example, 4 × 1
   and 1 × 4 have equal row counts but can use different packed kernels.
   The latter is unmeasured and defaults to packed. No calibration, GPU
   synchronization for timing or file I/O happens in the request path.

The approach draws on [vLLM's device-specific configuration lookup](https://github.com/vllm-project/vllm/blob/main/vllm/model_executor/layers/fused_moe/fused_moe.py#L1346-L1398)
and [SGLang's batch-size tuning loop](https://github.com/sgl-project/sglang/blob/main/benchmark/kernels/fused_moe_triton/tuning_fused_moe_triton.py#L380-L444).
Those examples tune MoE kernels. Here the choices are existing Apple
GPU implementations, with exact shape matching to respect kernel limits.

### Cache and reproducibility

A local JSON file stores timings and choices keyed by GPU name and core
count, macOS, PyTorch, MPS math settings, decoder configuration, precision
and a hash of the relevant source files. Checkpoints with identical
configuration share a plan. The cache has no copy of the weights.
Incompatible or corrupt records trigger calibration. Writes use atomic
replacement. Missing GPU identification or failed writes leave an
in-memory plan. Use a fresh directory to retune after changing power or
thermal conditions. The selected plan also enters the persistent KV
namespace so numerically different execution paths stay separate.

```sh
python examples/pytorch.py --scratch --preallocate --device mps --precision int4 \
  --autotune-mlp ~/.cache/inference-engine/mlp --model Qwen/Qwen3-0.6B "The planets are"
python examples/benchmark_autotune.py --offline --model Qwen/Qwen3-0.6B --precision int4
python -m unittest discover -s tests -p test_mlp_tuning.py
```

The generation CLI prints the selected modes and cache status to stderr.
The server accepts the same tuning flag. In Python, pass `autotune_mlp=directory`
to `TorchRunner.load` and inspect `runner.mlp_tuning`. The forced
`--metal-mlp` and automatic modes are mutually exclusive.

### M4 benchmark

[Benchmark script](examples/benchmark_autotune.py) uses one resident model
per precision and paged Metal decode. Compare the packed and forced
Metal modes from 065c4fd with automatic dispatch. Warm all three modes,
then run all six order permutations. Measure median output tokens/s from
prefill through 16 additional greedy steps including host token delivery.
Calibration is separate from generation. Reload measures reading and
installing the plan in the same process, excluding model loading.

| Model and trials | Cold ms | Reload ms | Decode batches using norm | Decode batches using fused |
|---|---:|---:|---|---|
| [Qwen3-0.6B INT4](benchmarks/autotune_qwen3_int4_m4.json) | 613.91 | 0.68 | — | 1, 2 |
| [Qwen3-0.6B FP16](benchmarks/autotune_qwen3_fp16_m4.json) | 610.42 | 0.65 | — | 5, 6 |
| [SmolLM2-135M INT4](benchmarks/autotune_smollm2_int4_m4.json) | 382.71 | 0.66 | 1, 3, 5 | — |
| [SmolLM2-135M FP16](benchmarks/autotune_smollm2_fp16_m4.json) | 403.35 | 0.70 | — | — |

Other decode batches used packed. Qwen3 INT4 also chose fused for the
32- and 96-token prefill shapes. All other measured prefills chose packed.

| Model | Batch × prompt | Packed | Forced Metal | Auto |
|---|---:|---:|---:|---:|
| Qwen3 INT4 | 1 × 32 | 111.10 | 113.79 | 113.53 |
| Qwen3 INT4 | 1 × 128 | 88.84 | 90.12 | 89.48 |
| Qwen3 INT4 | 4 × 128 | 205.62 | 206.76 | 206.68 |
| Qwen3 FP16 | 1 × 32 | 70.50 | 69.90 | 70.93 |
| Qwen3 FP16 | 1 × 128 | 61.92 | 61.47 | 62.21 |
| Qwen3 FP16 | 4 × 128 | 165.95 | 164.51 | 165.73 |
| SmolLM2 INT4 | 1 × 32 | 243.33 | 258.57 | 247.12 |
| SmolLM2 INT4 | 1 × 128 | 214.37 | 223.72 | 214.45 |
| SmolLM2 INT4 | 4 × 128 | 603.92 | 608.35 | 598.17 |
| SmolLM2 FP16 | 1 × 32 | 208.27 | 208.23 | 208.86 |
| SmolLM2 FP16 | 1 × 128 | 185.55 | 187.83 | 187.81 |
| SmolLM2 FP16 | 4 × 128 | 544.71 | 536.03 | 542.59 |

Auto matched all 408 final-trial greedy token positions against packed.
At prefill and three teacher-forced decode steps the worst relative L2
logit error was 0.215% or less. The prompts are short and repeated within
a batch. These checks do not establish general output equivalence.

Auto throughput varied from −0.95% to +2.18% versus packed. Some small
differences occurred even when both modes executed the same kernels.
In particular, for SmolLM2 INT4 at 1 × 32 the normalization-only choice
trailed forced fusion by 4.43%. Timing selected layers cannot capture all
launch, memory and scheduling effects across a whole model. Keep the
feature opt-in and benchmark the intended workload before deploying it.

A separate cold CLI run chose norm for Qwen3 INT4 batch one, where the
benchmark had chosen fused. A second CLI process reloaded that exact CLI
plan and produced identical text. Cache reuse makes the decision repeatable
across launches even when fresh measurements vary.

## 56. End-to-end execution plan autotuning

Layer timing can miss queueing, padding, attention, sampling and GPU
launch costs. The [offline tuner](examples/tune_execution.py) replays
concurrent greedy requests through the actual engine and continuous batch
provider. It measures tokenization through terminal delivery. The timed
region excludes HTTP transport, checkpoint loading and KV pool allocation.
A separate loopback check exercised the HTTP endpoint with each saved plan.

The design draws on [vLLM parameter sweeps](https://docs.vllm.ai/en/v0.13.0/benchmarking/sweeps/)
and [SGLang serving benchmarks](https://github.com/sgl-project/sglang/blob/main/python/sglang/bench_serving.py).
The search space here is specific to the Apple GPU backend.

### Selection and correctness

1. Load one dense FP16 or INT4 model, pack projections and run milestone
   55 calibration once. Keep the model, KV precision and token capacity fixed.
2. [Sweep](src/inference_engine/execution_tuning.py) all nine pairs of
   attention (Torch, Metal decode, full Metal) and MLP (packed, previous
   autotuner, forced fusion). Around the winning pair, try the batch cap
   and half that cap, 16- and 32-token KV pages and whole, 64- or 128-token
   prefill budgets. The default grid visits 20 distinct plans. This staged
   search can miss interactions outside the winning kernel pair.
3. The default reference is Torch attention with packed projections.
   Use `--reference mlp` to preserve the previous Metal decode plus tuned
   MLP output instead. Reject candidates that change any prompt's greedy
   token IDs, text, usage or stop reason. Check the pool releases every
   page. A mismatch on the independent validation prompts prevents export.
4. Warm each candidate and rotate order for three timed rounds by default.
   TTFT measures time from wave submission to the first token published by
   the scheduler. ITL measures gaps between published tokens per request,
   including tokens that emit no visible text. Each trial uses nearest-rank
   p95 across first tokens and across gaps, then the sweep takes medians.
   Four prompts make p95 TTFT the slowest request. These short bursts are
   insufficient for production tail-latency claims.
5. Minimize a balanced cost of 50% inverse throughput, 25% TTFT and 25%
   ITL, each relative to the reference. Require over 2% cost improvement
   to switch. `--goal throughput` uses just inverse throughput. Replay the
   two references and selected plan in all six order permutations on a
   separate workload. The independent validation reports performance
   without using it to select another plan.

### Reproduce and serve

```sh
python examples/tune_execution.py --offline --model Qwen/Qwen3-0.6B --precision int4 \
  --reference mlp --output /tmp/qwen-plan.json > /tmp/qwen-sweep.json
inference-serve --offline --model Qwen/Qwen3-0.6B --device mps --precision int4 \
  --execution-plan /tmp/qwen-plan.json
```

Provide `--workload train.json --validation check.json` to replace the
two built-in bursts. Each file is a JSON array of 1–32 nonempty prompt
strings submitted together. Set `--tokens` for the completion limit and
`--rounds` for the sweep. Use a fresh output path. The report records
prompt lengths and aggregate metrics, without prompt or completion text.

The [plan loader](src/inference_engine/execution_plan.py) checks the GPU,
software, source hashes, checkpoint name, configuration, AWQ scale file
digest, precision, KV dtype, batch cap and KV token budget. Keep
`--batch-size` and `--batch-tokens` identical when serving. The plan may
reduce the actual batch cap. It embeds any chosen MLP table and never
retunes on live requests. Do not combine it with forced kernels, a
separate MLP calibration, preemption or custom attention, page or step
settings. Retune after replacing weights under the same model name or
changing the workload. The fingerprint does not hash every weight.
Prefix reuse, offload and adapter traffic are outside the measured bursts.

### Apple M4 results

Four simultaneous requests with unequal prompt lengths and eight output
tokens each. Every row uses its own resident model and calibration. These
are median output tokens/s on the validation prompts. The last two
columns are selected-plan latency in milliseconds.

| Model and exact-output reference | Packed | Previous MLP tuner | Selected | p95 TTFT | p95 ITL |
|---|---:|---:|---:|---:|---:|
| [Qwen3 INT4, packed](benchmarks/execution_qwen3_int4_m4.json) | 92.43 | 134.08 | 92.39 | 176.20 | 25.87 |
| [Qwen3 INT4, MLP](benchmarks/execution_qwen3_mlp_int4_m4.json) | 93.54 | 140.56 | 140.35 | 161.78 | 9.77 |
| [SmolLM2 INT4, packed](benchmarks/execution_smollm2_int4_m4.json) | 306.59 | 428.99 | 435.90 | 43.68 | 4.72 |
| [SmolLM2 FP16, packed](benchmarks/execution_smollm2_fp16_m4.json) | 286.83 | 412.29 | 413.55 | 40.82 | 5.78 |

SmolLM2 chose full Metal attention, forced fused MLPs, batch four,
32-token pages and whole prefill. It gained 1.61% for INT4 and 0.31% for
FP16 versus the previous tuner. Small differences may be noise. Both
Qwen3 sweeps kept their respective references. The packed reference
rejected 16 of 20 plans because a calibration prompt continued differently
after “The sky is blue.” The MLP reference rejected four. All selected
plans matched their selected reference on the validation burst. The
large throughput difference between the two Qwen3 baselines comes from
different execution paths already available before this milestone.

## 57. Load testing and SLO-aware scheduling

A service level objective (SLO) is a target for a metric a user experiences.
A high token rate can coexist with a long wait for the first visible text.
Here **goodput** is completed requests meeting both the first-text target
and every subsequent visible text gap target, divided by elapsed seconds
including drain time. A failed, cancelled, shed or empty stream contributes
zero. There are no retries.

The design draws on [vLLM's benchmark rate and goodput controls](https://docs.vllm.ai/en/latest/cli/bench/serve/)
and [SGLang's priority scheduler](https://github.com/sgl-project/sglang/blob/main/python/sglang/srt/managers/scheduler.py).
This implementation sets priorities on the server using request size and
time already spent waiting. Clients cannot submit arbitrary priorities.

### Admission and feedback

- [Targets](src/inference_engine/slo.py) default to 500 ms for a prompt
  plus requested completion of at most 128 tokens, 2000 ms otherwise,
  and a 100 ms gap. Configure both server and client with the same
  `--slo-short-tokens`, `--slo-ttft-ms`, `--slo-bulk-ttft-ms` and
  `--slo-gap-ms` flags. These are soft targets. Existing hard timeouts,
  queue limits and HTTP 429 responses still apply.
- The engine records a monotonic timestamp before waiting for a slot.
  [Deadline admission](src/inference_engine/providers/slo_policy.py) adds
  the first-token target to that timestamp after tokenization. At initial
  admission and refill, inspect up to 16 pending jobs for the earliest
  deadline that fits the page budget and costs no more pages than the
  head. Preserve ties. An expired job or one skipped four times blocks
  further overtaking. Already running rows keep their KV pages.
- The outer engine semaphore stays FIFO. Keep more `--slots` than
  `--batch-size` so the provider has waiting work to choose from. The
  policy requires paging and is an alternative to longest-prefix matching.
  Prefix caching itself remains usable. FIFO remains the default.
- With `--step-tokens`, decode goes first. When the worst observed token
  gap in a publication exceeds its target, halve the concurrent prefill
  cap. Below 80% of target, add back one sixteenth of the configured step
  budget, at least one token. The floor is half the configured step,
  clamped between 1 and 32. The remaining hard step budget always wins.
  An early stress test showed that repeated halving down to single-token
  chunks amplified launch overhead. Without chunking only admission changes.
- Prometheus exposes `inference_slo_promotions_total`, `inference_slo_first_total`,
  `inference_slo_first_misses_total`, `inference_slo_gaps_total`,
  `inference_slo_gap_misses_total`, `inference_slo_reductions_total` and the
  current `inference_slo_prefill_budget` when chunking is enabled. These
  measure scheduler token publication. A client can observe different
  timings because of text buffering, transport and the event loop.

### Run a load test

```sh
inference-serve --model Qwen/Qwen3-0.6B --offline --device mps --precision int4 \
  --fuse-projections --attention metal-decode --batch-size 4 --slots 16 \
  --batch-tokens 1024 --step-tokens 64 --schedule-policy slo --enable-metrics

# In another terminal
python examples/load_test.py --pattern poisson --requests 100 --rate 12 --seed 57 > load.json
python examples/load_test.py --pattern burst --requests 48 --rate 48 --cancel-every 7
```

The [client](src/inference_engine/load_test.py) submits fixed-rate, seeded
Poisson or 12-request burst arrivals independently of completion times.
It defaults to the local `/v1/completions` endpoint. Use `--url` for the full
endpoint, `--model` for its served alias and `--api-key-env INFERENCE_API_KEY`
for authentication. For trace replay use `--trace arrivals.jsonl` with
ordered millisecond offsets from the beginning of the run.

```json
{"at_ms":0,"prompt":"List four primes.","max_tokens":12}
{"at_ms":25,"prompt":"Describe the planets.","max_tokens":32,"cancel_ms":50}
```

The client reports launch lag separately from latency measured since the
actual send. Above `--concurrency` it records client shedding instead of
delaying arrivals. Reports contain per-request measurements and text hashes
without raw prompts, responses or keys. Validate completion with a finish
reason, usage and the SSE end marker. HTTP failures, broken streams,
transport errors, timeouts and deliberate cancellations have distinct
statuses. Use `--min-goodput` for a nonzero exit below a target. Zero
successful requests always fails. Check launch lag and client shedding
before attributing overload to the server. Reports are held in memory,
so split long traces into bounded runs.

### Apple M4 results

[Paired benchmark](examples/benchmark_slo.py) on Qwen3-0.6B INT4 with
packed projections and Metal decode. One warmup per policy, then four
alternating paired trials with identical arrival traces. Each trial
creates a fresh loopback HTTP server and KV pool on the same resident
model. The regular workload offers 36 requests at 12 requests/s, with
8-token short and 24-token bulk completions. Numbers below are medians
of trial statistics. TTFT is client time to first visible text in ms.

| Traffic | Policy | Good requests/s | Short p95 TTFT | Bulk p95 TTFT | Output tokens/s |
|---|---|---:|---:|---:|---:|
| Poisson | FIFO | 9.07 | 625.5 | 646.7 | 144.11 |
| Poisson | SLO | 10.63 | 380.3 | 764.8 | 141.68 |
| Burst | FIFO | 7.73 | 1077.7 | 974.3 | 148.35 |
| Burst | SLO | 10.35 | 642.6 | 961.5 | 149.49 |
| Overload | FIFO | 1.78 | 1058.0 | 1012.9 | 132.68 |
| Overload | SLO | 1.85 | 823.5 | 1397.3 | 124.19 |

[Regular trials](benchmarks/slo_qwen3_int4_m4.json) met both objectives on
277/288 SLO requests versus 224/288 FIFO. All 288 paired outputs matched.
Goodput rose 17.2% for Poisson traffic and 33.9% for bursts. Bulk Poisson
latency increased. Burst short p95 remained above 500 ms.

[Overload trials](benchmarks/slo_pressure_qwen3_int4_m4.json) used 48
requests at 48 requests/s, eight slots, four queued requests, 512 KV tokens,
a 40 ms gap target and a 50 ms cancellation timer for every seventh request.
Across four trials SLO completed 81 requests, rejected 102 with HTTP 429
and observed nine cancellations. FIFO completed 76, rejected 107 and
observed nine cancellations. All 65 requests completed by both matched.
Only 19 SLO requests and 14 FIFO requests met both targets. Total output
throughput fell under SLO. This server needs lower offered load or more
capacity to sustain those targets. All trials drained jobs and KV pages.

```sh
python examples/benchmark_slo.py --offline
python examples/benchmark_slo.py --offline --patterns burst --requests 48 --rate 48 \
  --queue 4 --slots 8 --capacity 512 --cancel-every 7 --slo-gap-ms 40
```

These are short single-machine comparisons, not production capacity
estimates. Regenerate older milestone 56 execution plans because the
scheduler source fingerprint changed.

## 58. Predictive admission control and overload protection

Milestone 57 chooses who runs next. A queue can have free slots even when
every slot in the next decode batch is occupied for another second. A new
request with a 500 ms first-token target may then spend time waiting, miss
its deadline and consume resources needed by other requests.

The design draws on [vLLM's KV headroom check](https://github.com/vllm-project/vllm/blob/main/vllm/v1/core/kv_cache_manager.py)
and [SGLang JAX's PrefillAdder budgets](https://github.com/sgl-project/sglang-jax/blob/main/docs/architecture/03-scheduler.md).
The timing forecast and its error correction are specific to this engine.

### Follow one request

1. The engine keeps its existing concurrency and queue limits. After acquiring
   a slot and tokenizing, [batched.py](src/inference_engine/providers/batched.py)
   calls [Admission.consider](src/inference_engine/providers/admission.py)
   before scheduler enqueue or allocation. Time already spent waiting counts.
2. Estimate page demand with the pool's own sizing rule for prompt length
   plus maximum output minus one. The final sampled token needs no further
   forward. These are accounting estimates. The allocator still checks actual
   capacity. Early stops and shared prefixes can make the estimates conservative.
3. Preview the SLO ordering on copies when the candidate fits in the scheduler's
   lookahead. Otherwise use arrival order. Charge the remaining prefill work
   serially. A min-heap tracks when concurrent rows release their slot and pages
   in units of batched decode steps. Advance to the next release until the
   candidate fits. For example, with both slots busy for 8 and 20 more steps
   at 10 ms per step, a job fitting after the first release waits 80 ms.
   If both releases are needed it waits 200 ms. Add elapsed time and prefill.
4. [Continuous](src/inference_engine/providers/continuous.py) and
   [chunked](src/inference_engine/providers/chunked.py) execution update
   prefill cost per token and decode cost per step with 20% weight on the
   latest observation, clipped at four times the previous rate. Starting
   estimates are 0.5 ms/token and 10 ms/step, plus up to 6 ms per prefill
   launch. After eight observed first tokens per tier, add the positive
   part of the 80th percentile of the last 64 actual-minus-predicted errors,
   capped at a quarter of the target. `--admission-min-success` sets that
   quantile. It provides no probability guarantee.
5. Reject an already expired request, or one that would push outstanding
   demand above `--admission-kv-waves` times device capacity (default 2).
   Under slot or page pressure also reject if forecast plus margin exceeds
   the target. Idle workers can learn from unexpired requests. Completion
   and cancellation remove the job from accounting. Each worker learns
   independently and loses its timing history on restart.

### Try shadow mode first

```sh
inference-serve --model Qwen/Qwen3-0.6B --offline --device mps --precision int4 \
  --fuse-projections --attention metal-decode --schedule-policy slo --step-tokens 64 \
  --slots 16 --batch-tokens 1024 --admission-control shadow --enable-metrics
```

Use `python examples/load_test.py --pattern burst --rate 12` from another
terminal. Check `inference_admission_decisions_total` by action and reason
on `/metrics`. In shadow mode flagged requests proceed. Among flagged
requests with a first token, `inference_admission_shadow_hits_total` counts
those that met the target (potential false rejections) and
`inference_admission_shadow_misses_total` counts those that missed it.
The controller measures the first model token. The client measures visible
text and inter-chunk gaps, which can yield different results.

Change `shadow` to `enforce` for HTTP 429 with `admission_expired`,
`admission_kv_pressure` or `admission_deadline` before streaming headers.
The engine records these as `shed`. The outer queue still returns
`server_busy`. Respect the whole-second `Retry-After` estimate and use
bounded retries with jitter. The default is `off`. Regenerate cached
execution plans because the provider source fingerprint changed.

### Paired HTTP replay on Apple M4

Qwen3-0.6B INT4, fused projections, Metal decode, batch size 4, 64-token
steps. Both arms used SLO scheduling with the same seeded arrivals, a warmup,
alternating order, fresh providers and no retries. Four trials per arm.
Good requests meet both the visible first-token target (500 ms for up to 128
total requested tokens, otherwise 2 s) and every gap target. Counts are
pooled. Rates and p95 times are medians across trials, off → enforce.

| Traffic | Good / offered | Completed | HTTP 429 | Good/s | Completed p95 TTFT (ms) |
| --- | --- | --- | --- | --- | --- |
| [Poisson 12/s](benchmarks/admission_qwen3_int4_m4.json) | 144 → 144 / 144 | 144 → 144 | 0 → 0 | 10.45 → 10.50 | 802 → 749 |
| [Burst 12/s](benchmarks/admission_qwen3_int4_m4.json) | 126 → 121 / 144 | 144 → 129 | 0 → 15 | 9.62 → 9.19 | 1055 → 916 |
| [Overload 48/s](benchmarks/admission_pressure_qwen3_int4_m4.json) | 18 → 26 / 192 | 79 → 70 | 104 → 112 | 2.48 → 3.90 | 1221 → 971 |

Overload used a smaller pool and queue, a 40 ms gap target instead of
100 ms and periodic cancellation (9 → 10 observed). Of 112 refusals,
19 were predicted deadline misses, 14 exceeded the KV budget and 79 hit
the outer queue. Shedding changes the completed population and drain time.
The moderate burst lost five good requests despite a lower p95. Across
327 requests completed in both arms, all output hashes matched.

In a separate [three-trial shadow replay](benchmarks/admission_shadow_qwen3_int4_m4.json)
of moderate bursts, 9 of 10 flagged requests missed their first-token target,
one met it and four additional misses went unflagged. Enforcing changes
subsequent scheduling. Shadow accuracy alone cannot predict goodput.
These short single-device runs support a workload-specific decision.

```sh
python examples/benchmark_admission.py --offline
python examples/benchmark_admission.py --offline --patterns burst --requests 48 --rate 48 \
  --queue 4 --slots 8 --capacity 512 --cancel-every 7 --slo-gap-ms 40
python examples/benchmark_admission.py --offline --mode shadow --patterns burst --repeats 3
```

## 59. Adaptive concurrency control

A wider batch shares each weight read across more sequences. Each decode
step also has more attention work and more live KV pages. A server can
produce many tokens per second while a single user waits too long between
tokens. Milestone 58 predicts whether to accept a request. This controller
decides how many accepted requests can make progress together.

The [vLLM scheduler configuration](https://docs.vllm.ai/en/latest/api/vllm/config/scheduler/)
separates runner capacity, running requests and queued work.
[SGLang's Qwen3 serving guide](https://docs.sglang.io/cookbook/autoregressive/Qwen/Qwen3)
uses `--max-running-requests` to bound live sequences. The feedback policy
below is local to this engine. Both benchmark arms run our own code.

### Control loop

- `--slots` still bounds provider calls, and `--queue` bounds the outer wait.
  `--batch-size` sets the maximum running rows, also capped in adaptive
  serving by slots and the token budget per step. `--adaptive-min-rows`
  enables the controller and sets its floor. Fewer rows can actually run
  when requests or KV pages are scarce.
- [SLOPolicy](src/inference_engine/providers/slo_policy.py) supplies the
  worst observed model-token gap in a forward. The existing prefill loop
  can still reduce the next prompt chunk immediately. The slower
  [concurrency controller](src/inference_engine/providers/concurrency.py)
  takes one vote per eligible forward, regardless of batch width. It skips
  initial tokens, oversized draining batches and solitary work without a
  backlog or new preemptions.
- Every eight samples, reduce the cap by a quarter rounded up if there
  was a preemption, or if free plus evictable KV pages were at most 10%
  for four samples. Also reduce for four late steps in one window, or
  at least two late steps in each of two consecutive windows. Requiring
  confirmation lets the prefill policy handle isolated stalls.
- Increase by one when the window saw queued work at the limit, no
  misses, and at least seven steps with gaps at most 80% of target and
  at least 20% writable KV headroom. Between thresholds, hold steady.
  These thresholds are heuristics. State lasts for the provider lifetime.
- [ContinuousBatchProvider](src/inference_engine/providers/continuous.py)
  applies the cap to initial selection and refills, including chunked
  prefill. If eight rows are live when the cap falls to six, the scheduler
  waits until five remain before adding one. The reduction itself never
  evicts a running request. The admission forecast picks up the new cap,
  so enforced mode can also change the number of HTTP 429 responses.

### Run locally

```sh
inference-serve --model Qwen/Qwen3-0.6B --offline --device mps --precision int4 \
  --fuse-projections --attention metal-decode --schedule-policy slo --step-tokens 64 \
  --slots 16 --batch-size 8 --batch-tokens 1024 --adaptive-min-rows 2 \
  --slo-gap-ms 25 --admission-control shadow --enable-metrics
```

In another terminal, run `python examples/load_test.py --pattern burst --rate 18 --slo-gap-ms 25`.
Inspect `inference_concurrency_limit`, `inference_concurrency_lowest`,
`inference_concurrency_windows_total` and `inference_concurrency_changes_total`
by reason on `/metrics`. Shadow applies to predictive admission only.
Omit `--adaptive-min-rows` to restore fixed concurrency. Regenerate saved
execution plans because the provider source fingerprint changed.

### Paired benchmark on Apple M4

Qwen3-0.6B INT4, fused projections, Metal decode, 64-token steps.
Each pair used the same seeded HTTP arrivals, fresh providers and the
same predictive admission mode. After warmup, four trials alternated
order. Rates and p95 times are medians of trial summaries. Counts are
pooled across trials. Good requests met the 500 ms short or 2 s bulk
first-visible-text objective and every visible chunk gap objective.
Numbers run from fixed to adaptive with a two-row floor.

| Enforced admission | Good requests / offered | Completed | HTTP 429 | Good/s | p95 first text (ms) |
| --- | --- | --- | --- | --- | --- |
| [Poisson 12/s, 100 ms](benchmarks/concurrency_qwen3_int4_m4.json) | 143 → 143 / 144 | 143 → 143 | 1 → 1 | 10.47 → 10.44 | 746 → 683 |
| [Burst 12/s, 100 ms](benchmarks/concurrency_qwen3_int4_m4.json) | 132 → 138 / 144 | 140 → 141 | 4 → 3 | 10.66 → 11.06 | 871 → 884 |
| [Burst 48/s, 40 ms](benchmarks/concurrency_pressure_qwen3_int4_m4.json) | 22 → 28 / 192 | 74 → 72 | 105 → 105 | 2.85 → 3.89 | 956 → 973 |
| [Burst 18/s, 25 ms](benchmarks/concurrency_tight_qwen3_int4_m4.json) | 4 → 11 / 240 | 165 → 128 | 75 → 112 | 0.25 → 0.53 | 1305 → 1866 |

The first three workloads stayed at the four-row ceiling. Timing noise
and different admission decisions can shift the numbers even without a
single resize. The 48/s case included 13 → 15 cancellations, a smaller
KV pool and a four-entry queue.

The 25 ms case started at eight rows and reached two in every trial.
Across four trials there were 30 gap-driven cuts and 16 recoveries.
The number meeting both targets rose, but only 11 of 240 succeeded
within target. Output throughput fell from 145.64 to 115.56 tokens/s.
The median of each request's worst visible gap rose from 36.60 to
42.14 ms (median across trials). Model token gaps and HTTP chunk gaps
can differ, and changing the cap changes which requests get through.

A shorter [shadow replay](benchmarks/concurrency_shadow_qwen3_int4_m4.json)
at 18/s and 25 ms let both arms complete all 144 requests. Neither arm
met both objectives for any request. Median peak occupied pages fell
from 53.5 to 45 (the preallocated pool size stayed fixed), and median
worst gap moved from 36.11 to 34.76 ms. Throughput fell from 152.64
to 127.85 tokens/s and p95 first text rose from 1587 to 2270 ms.
Across all five workloads, all 590 paired completions had matching
output hashes. Keep fixed concurrency as the baseline. These short
trials show a cost to throttling and provide little evidence for
enabling it by default.

Reproduce with a cached model on MPS. Omitting the adaptive flag from
this benchmark returns to milestone 58's admission comparison.

```sh
python examples/benchmark_admission.py --offline --adaptive-min-rows 2
python examples/benchmark_admission.py --offline --adaptive-min-rows 2 --patterns burst \
  --requests 48 --rate 48 --queue 4 --slots 8 --capacity 512 --cancel-every 7 --slo-gap-ms 40
python examples/benchmark_admission.py --offline --adaptive-min-rows 2 --patterns burst \
  --batch 8 --requests 60 --rate 18 --slo-gap-ms 25
python examples/benchmark_admission.py --offline --adaptive-min-rows 2 --patterns burst \
  --batch 8 --mode shadow --requests 36 --rate 18 --slo-gap-ms 25
```

## 60. Workload-aware scheduling

A 16-token prompt requesting eight tokens and the same prompt requesting
48 tokens both have a 500 ms first-token target. When they arrive together,
earliest-deadline ordering generally starts the older one. Running the
shorter generation first can free a decode row sooner. A long prompt has
a different cost because its prefill can stall other streams.

[vLLM's scheduler](https://docs.vllm.ai/en/latest/api/vllm/config/scheduler/)
distinguishes long prefills using a token threshold.
[SGLang JAX's scheduler](https://github.com/sgl-project/sglang-jax/blob/main/docs/architecture/03-scheduler.md)
describes output-length ordering and separate prefill and decode load
estimates. Our policy uses both lengths to adjust deadline order locally.
The priority weights below are heuristics chosen for this engine.

### How selection works

[WorkloadPolicy](src/inference_engine/providers/workload.py) classifies
tokenized input and requested generation limits. A long prompt exceeds
half the short-token SLO threshold or one prefill step, whichever is
smaller. A long output exceeds a quarter of the short-token threshold.
Each cutoff is at least one. With the default 128-token threshold and
64-token step, the classes are as follows.

| Class | Prompt tokens | Requested output | Ranking penalty |
| --- | --- | --- | --- |
| Interactive | ≤64 | ≤32 | zero |
| Decode | ≤64 | >32 | one third of allowance |
| Prefill | >64 | ≤32 | two thirds of allowance |
| Bulk | >64 | >32 | full allowance |

The allowance is the smaller of 25% of the first-token target and two
gap targets. Add the penalty to the deadline for sorting only. In the
example above, the 48-token generation gets a 41.7 ms penalty. The
eight-token job can pass it if it arrives 5 ms later and both are still
waiting. A 100 ms head start would preserve the older request's lead.
Within one gap target of expiry the penalty disappears. The real SLO
tier still depends on total requested length. A workload class called
bulk and the SLO tier called bulk can contain different requests.

The [shared selection loop](src/inference_engine/providers/slo_policy.py)
looks at up to 16 waiting rows, respects expiry and blocks further
overtakes after four bypasses. A promotion must fit the available KV
budget and cost no more pages than the queue head. Scheduling affects
initial batches and refills. It never interrupts active decode solely
to promote a shorter job. Admission previews run the same ranking on
copies. The existing adaptive row limit and prefill budget still apply.

Output limits can overstate actual generation and repeated prefixes can
make long prompts cheap. The heuristic uses neither future EOS nor
cache-hit predictions. Inspect per-class first tokens and misses via
`inference_workload_first_total` and `inference_workload_first_misses_total`
with the `workload` label on `/metrics`. These counters measure the first
model token. The HTTP benchmark measures the first visible text.

```sh
inference-serve --model Qwen/Qwen3-0.6B --offline --device mps --precision int4 \
  --fuse-projections --attention metal-decode --schedule-policy workload \
  --slots 16 --batch-size 4 --batch-tokens 1024 --step-tokens 64 --enable-metrics
```

The server still defaults to FIFO. Regenerate saved execution plans
because the continuous provider source fingerprint changed.

### Paired HTTP results on Apple M4

The [benchmark](examples/benchmark_workload.py) runs the same Qwen3-0.6B
INT4 model and settings above in both arms. Each group of 12 mixed
requests has six interactive and two each of decode, prefill and bulk,
shuffled with a fixed seed. The output budgets are 8 and 48 tokens.
A warmup precedes four paired trials with alternating order, fresh
providers, identical arrival traces and no retries. Counts are pooled.
Rates and percentiles are medians across trials. Good requests meet
both first-text and every visible chunk gap target. Numbers run from
`slo` to `workload`.

| Traffic | Good requests / offered | Completed | Good/s | p95 first text (ms) |
| --- | --- | --- | --- | --- |
| [Mixed Poisson 8/s](benchmarks/workload_qwen3_int4_m4.json) | 96 → 96 / 96 | 96 → 96 | 6.47 → 6.46 | 207 → 191 |
| [Mixed burst 8/s](benchmarks/workload_qwen3_int4_m4.json) | 83 → 91 / 96 | 96 → 96 | 7.61 → 8.41 | 751 → 692 |
| [Original burst 12/s](benchmarks/workload_original_qwen3_int4_m4.json) | 129 → 130 / 144 | 144 → 144 | 10.16 → 10.16 | 970 → 939 |
| [Mixed burst 16/s under pressure](benchmarks/workload_pressure_qwen3_int4_m4.json) | 21 → 31 / 96 | 63 → 61 | 3.12 → 4.22 | 1021 → 806 |

The first three comparisons use fixed concurrency and no predictive
shedding. In mixed bursts at 8/s, throughput moved from 189.40 to
190.73 output tokens/s. The main effect was redistributing wait time.

| Mixed burst 8/s | Median first text (ms) | p95 first text (ms) | Good requests |
| --- | --- | --- | --- |
| Interactive | 121 → 76 | 583 → 378 | 43 → 47 of 48 |
| Decode | 195 → 243 | 456 → 378 | 12 → 14 of 16 |
| Prefill | 292 → 309 | 540 → 568 | 12 → 14 of 16 |
| Bulk | 633 → 605 | 787 → 736 | 16 → 16 of 16 |

The pressure run enabled adaptive rows and enforced predictive admission
in both arms with a 40 ms gap target instead of 100 ms. HTTP 429 counts
rose from 33 to 35. Interactive successes rose from 13 to 25, while
prefill and bulk each lost one and neither arm served any decode-class
request within both targets. This run measures interacting policies.
Compare per-class outcomes before adopting them. These are short local
measurements. All 392 requests completed by both arms had matching
output hashes across the four workloads.

```sh
python examples/benchmark_workload.py --offline
python examples/benchmark_workload.py --offline --patterns burst --original --requests 36 --rate 12 --seed 57
python examples/benchmark_workload.py --offline --patterns burst --mode enforce \
  --adaptive-min-rows 2 --rate 16 --slo-gap-ms 40
```

## 61. Cache-aware workload scheduling

Milestone 60 uses prompt length as a proxy for prefill work. Consider
two 100-token prompts with the same requested output. If the first 80
tokens of one prompt are already on the device, only 20 need a new
forward. Both requests still need attention over their contexts and
room for future KV pages. Running the cheaper prefill first can let
more users see their first token before their deadlines.

[vLLM's KV manager](https://docs.vllm.ai/en/latest/api/vllm/v1/core/kv_cache_manager/)
bounds reusable computed blocks. [SGLang JAX's scheduler](https://github.com/sgl-project/sglang-jax/blob/main/docs/architecture/03-scheduler.md)
describes longest-prefix matching and the remaining input length.
Our [cache-aware policy](src/inference_engine/providers/cache_workload.py)
uses these ideas inside the existing deadline and workload ordering.
The weights and fairness rules below are specific to this engine.

### What changes in the queue

1. Inspect up to 16 waiting rows. Probe exact, adapter-specific paths
   in the device, CPU and disk prefix tries. Only complete pages before
   the final prompt token qualify. Probing never pins a page, changes
   eviction order, starts I/O or records a real cache hit.
2. Count overlapping prefixes once, preferring the closest tier.
   Respect the adaptive CPU read gate and bound disk reuse by CPU
   staging space after pinning the matched CPU path. Estimate work in
   equivalent uncached tokens. Each uncached token costs 1, a device
   hit 1/16, a CPU hit 1/2 and a disk hit 7/8. Disk restoration also
   charges 3/8 for each missing CPU token behind an existing device
   hit that must be staged again. Round up and cap at prompt length.
   The weights are heuristics for transfer and attention costs. In the
   example, 20 + 80/16 gives 25 units of estimated work.
3. Keep the real deadline, original workload class and output penalty.
   Discount the long-prompt penalty by the estimated fraction saved.
   Give small remaining jobs an additional preference bounded by half
   a gap target. An urgent job within one gap of expiry receives its
   original deadline rank. A miss preserves milestone 60's rank.
4. The scheduler stops overtakes at expired jobs or after four bypasses.
   A cached job needing more pages than the head can only pass when
   the current page budget covers both. There is no page discount.
   Existing preemption settings still govern reservation and growth.
5. Predictive admission uses the estimate for the new prompt and keeps
   the full requested page demand. Its ordering preview uses copies.
   The estimate can go stale during a wait. The decoder checks the trie
   again at execution and computes any missing suffix. The adaptive
   concurrency controller and decode-first chunking remain available.

### Local use

```sh
inference-serve --model Qwen/Qwen3-0.6B --offline --device mps --precision int4 \
  --fuse-projections --attention metal-decode --schedule-policy cache-workload \
  --prefix-cache --slots 16 --batch-size 4 --batch-tokens 1024 --step-tokens 64 \
  --enable-metrics
```

Compare `inference_cache_rank_discounts_total` (including repeated scans)
with actual `inference_prefix_hits_total` and `inference_prefix_reused_tokens_total`.
A discount does not guarantee a promotion. Use `--schedule-policy workload`
with the same cache settings to disable the preference. FIFO remains
the default. Regenerate execution plans because the provider fingerprint changed.

### Paired HTTP benchmarks

Apple M4, Qwen3-0.6B INT4, same settings as above. Each arm used a
fresh provider with caching enabled and 16-token pages. After warmup,
four trials alternated order with identical seeded arrivals. Each
trial offered 24 prompts requesting eight output tokens. Shared traces
primed both arms outside the timed interval and used the shared prefix
for half the requests. Unique traces had no reusable pages. Counts are
pooled, rates and percentiles are medians across trials. Good requests
met both the first-text target and every visible chunk gap target.

| Workload → cache-workload | Good / offered | Completed | Good/s | p95 first text (ms) |
| --- | --- | --- | --- | --- |
| [Shared burst 8/s](benchmarks/cache_workload_shared_qwen3_int4_m4.json) | 49 → 60 / 96 | 96 → 96 | 4.99 → 6.15 | 876 → 818 |
| [Shared Poisson 8/s](benchmarks/cache_workload_shared_qwen3_int4_m4.json) | 96 → 96 / 96 | 96 → 96 | 7.38 → 7.40 | 209 → 206 |
| [Unique burst 8/s](benchmarks/cache_workload_unique_qwen3_int4_m4.json) | 40 → 35 / 96 | 96 → 96 | 3.65 → 3.21 | 1158 → 1194 |
| [Shared burst 16/s with admission and adaptive rows](benchmarks/cache_workload_pressure_qwen3_int4_m4.json) | 43 → 56 / 96 | 44 → 66 | 8.66 → 11.32 | 436 → 618 |

In the shared burst at 8/s both arms reused 3,840 tokens across 48 hits.
Median first text for shared requests fell from 468 to 149 ms, while
unique requests rose from 432 to 530 ms. Shared successes rose from 25
to 41 and unique successes fell from 24 to 19. Output throughput changed
from 77.16 to 78.66 tokens/s. The all-unique control had zero discounts
and lower goodput. These short measurements cannot separate probe overhead
from timing variation.

With enforced admission and adaptive rows, HTTP 429 counts fell from 52
to 30 but p95 first text rose. The completed populations differ. All
326 paired completions across the four workloads matched by output hash.
These benchmarks measure device reuse. CPU and disk estimates have
correctness tests only. Keep this opt-in and check cold-request latency.

```sh
python examples/benchmark_workload.py --offline --cache-trace shared --patterns burst poisson
python examples/benchmark_workload.py --offline --cache-trace unique --patterns burst
python examples/benchmark_workload.py --offline --cache-trace shared --patterns burst \
  --mode enforce --adaptive-min-rows 2 --rate 16
```

## 62. Hardware-calibrated scheduling cost models

The previous scheduler charges a device hit 1/16 of a cold token and
a CPU hit half a token. The same fractions apply across very different
devices. An actual forward also has launch overhead, padding, different
kernel shapes and a cost for attending over cached context. This makes
the time saved by a prefix dependent on the model and execution settings.

[vLLM's tuning guide](https://docs.vllm.ai/en/latest/configuration/optimization/)
describes the interaction between prefill token budgets and decode latency.
[SGLang's dynamic chunking guide](https://sgl-project.github.io/advanced_features/pipeline_parallelism.html)
uses runtime estimates to size work as prefix length grows. This engine
uses a local timing table on one worker. There is no pipeline-parallel
execution in this feature.

### Startup and runtime

1. [Calibration](src/inference_engine/calibration.py) uses the loaded
   runner, current attention backend, KV dtype and page size. It creates
   a separate scratch pool before allocating the serving pool. It uses
   synthetic token IDs and an anonymous temporary file for disk probes.
   No calibration prompts or timings persist in the serving KV cache.
   Every calibrated server start measures again.
2. Probe batch widths 1, 2 and 4 up to the configured maximum and
   lengths 8 through 256 in powers of two, clipped to fit scratch
   capacity and model context. Discard the first pass per shape. Take
   the median of three wall-clock samples separately for prefill and
   one decode step. Greedy token readback completes each timed forward.
3. Compare a small suffix with and without a cached prefix to estimate
   extra milliseconds per context token. Clamp noisy negative differences
   to zero. Measure read-only trie lookup and, for enabled tiers, the cost
   of one CPU-to-device page and one disk-to-CPU page. Disk timing includes
   checksum and staging. One-page probes cannot model file fragmentation,
   contention or overlap with asynchronous transfers.
4. [SchedulingCost](src/inference_engine/scheduling_cost.py) interpolates
   between sampled lengths and widths. Below the grid it uses the first
   sample. Above it, growth uses a bounded slope from the last two samples.
   The prompt estimate sums chunk costs, attention over prior context,
   one lookup and any page restores. Cache ranking uses the ratio of that
   estimate to an equivalent cold prompt. The physical page budget is
   unchanged. A costly restore can eliminate a ranking discount.
5. [Admission](src/inference_engine/providers/admission.py) prices virtual
   decode steps at the active width and longest projected context up to
   each row release. It tracks two local corrections for single-row
   prefill, one for hits and one for misses. Each completed first token
   contributes 25% weight to the corresponding scale using observed
   prefill time divided by the startup estimate, clipped to 0.5–2.
   Queue time and multi-row forwards are excluded from that correction.
6. [Chunked prefill](src/inference_engine/providers/chunked.py) subtracts
   predicted decode time from the gap target, then checks candidate
   prefill budgets against both single-row and grouped timings. The
   existing token and SLO caps still apply. Even if no candidate fits,
   the scheduler makes bounded progress. These estimates cannot guarantee
   deadlines.

### Try it

```sh
inference-serve --model Qwen/Qwen3-0.6B --offline --device mps --precision int4 \
  --fuse-projections --attention metal-decode --schedule-policy cache-workload \
  --prefix-cache --step-tokens 64 --slots 16 --batch-size 4 --batch-tokens 1024 \
  --calibrate-scheduler --admission-control shadow --enable-metrics
```

Inspect `inference_calibration_forward_ms` by phase, batch and tokens,
`inference_calibration_startup_ms` and `inference_calibration_prefill_scale`.
Divide interval increases in `inference_workload_absolute_error_ms_total`
by `inference_workload_predictions_total` for mean absolute first-token
prediction error by workload class. Skip intervals with zero observations.
The server measures the first model token. The HTTP client measures
visible output. Omit `--calibrate-scheduler` to return to milestone 61.
Regenerate execution plans because the provider fingerprint changed.

### Paired measurements on Apple M4

Qwen3-0.6B INT4 with the serving settings above. Both arms used
`cache-workload` and prefix caching. Each benchmark invocation calibrated
once and reused the timing grid across fresh providers. Each traffic
pattern had a warmup plus four alternating paired trials with the same
seeded HTTP arrivals. Startup cost and prefix priming were outside the
timed replay. Shadow admission kept the first four workloads free of
predictive rejections. The final case enabled enforced admission and
adaptive rows on both arms.

Each row shows the heuristic baseline → calibrated policy. Counts are
pooled over 96 offered requests. Good requests met the first visible
text and every visible gap target. Rates, p95 and model first-token mean
absolute error (MAE) are medians of trial summaries. Lower MAE is better.

| Workload | Good | Good/s | p95 first text (ms) | MAE (ms) |
| --- | --- | --- | --- | --- |
| [Mixed burst 8/s](benchmarks/calibration_mixed_qwen3_int4_m4.json) | 92 → 92 | 8.71 → 8.68 | 668 → 689 | 98.94 → 74.13 |
| [Shared burst 8/s](benchmarks/calibration_shared_qwen3_int4_m4.json) | 60 → 59 | 6.19 → 6.21 | 817 → 821 | 140.20 → 159.83 |
| [Shared Poisson 8/s](benchmarks/calibration_shared_qwen3_int4_m4.json) | 96 → 96 | 7.41 → 7.42 | 200 → 203 | 19.02 → 30.15 |
| [Shared burst 8/s, 40 ms gap](benchmarks/calibration_tight_qwen3_int4_m4.json) | 15 → 43 | 1.34 → 4.08 | 981 → 980 | 198.59 → 239.57 |
| [Shared burst 16/s, enforced](benchmarks/calibration_pressure_qwen3_int4_m4.json) | 64 → 58 | 11.64 → 10.07 | 626 → 639 | 100.73 → 137.90 |

The other four cases used a 100 ms gap target. Under the 40 ms target,
the calibrated scheduler used more partial prefills and improved good
request counts in every pair. Median worst visible gap per request fell
from about 45.9 to 34.4 ms across trial medians. Output throughput was
73.75 → 73.95 tokens/s. Under enforcement, completions rose from 76 to
79 and HTTP 429s fell from 20 to 17, but fewer requests met both targets.
All 454 paired completions had matching output hashes.

Calibration took 5.54–5.93 seconds. In a separate 12-request server
check with both offload tiers enabled, a 16-token CPU-to-device page
took 4.98 ms and disk-to-CPU staging took 0.77 ms. All 64 device pages
were available after the run. The paired benchmarks used device caching
only. Neither these transfer samples nor the short replay establish
capacity on a different model or machine.

Start with shadow mode. The grid helped chunk selection under a tight
gap target. Forecast accuracy improved on the mixed trace and regressed
on shared prompts. The virtual queue still serializes prompt work and
cannot fully predict row packing, arrivals during a forward, eviction or
early stopping. Keep the heuristic baseline for enforced admission unless
your own paired tests support switching.

```sh
python examples/benchmark_workload.py --offline --calibrate --cache-trace shared --patterns burst poisson --mode shadow
python examples/benchmark_workload.py --offline --calibrate --patterns burst --mode shadow
python examples/benchmark_workload.py --offline --calibrate --cache-trace shared --patterns burst --slo-gap-ms 40 --mode shadow
python examples/benchmark_workload.py --offline --calibrate --cache-trace shared --patterns burst --mode enforce --adaptive-min-rows 2 --rate 16
```

## 63. Batch-aware execution simulation

Milestone 62 times prefill and decode forwards on the local model.
Its queue forecast adds prompt latencies serially. If two prompts fit
one padded forward, that overcounts launches. Conversely, a 100-token
prompt split over two steps may wait for decode twice. Summing isolated
prefill costs can miss those delays.

The [vLLM chunked prefill guide](https://docs.vllm.ai/en/latest/configuration/optimization/)
describes prioritizing decode and using the remaining token budget for
prefill. [SGLang JAX's PrefillAdder](https://github.com/sgl-project/sglang-jax/blob/main/docs/architecture/03-scheduler.md)
accounts for chunk limits and future generation demand. The simulator
previews this engine's own scheduling loop. Decode and prefill are
separate forwards within the same iteration here.

### Predicting one arrival

- [Admission](src/inference_engine/providers/admission.py) takes a
  snapshot after tokenization. Active rows keep their position, context,
  partial prefill progress and remaining output. The new request joins
  copies of pending jobs. The virtual clock starts at the admission check.
- [The simulator](src/inference_engine/providers/simulation.py) reruns
  deadline ordering at virtual refill times, using copies of bypass
  counters and the current row cap. It reserves pages for the full
  requested length. Rows leaving the virtual batch free both slots
  and pages. When only decode can run, advance to the next release
  using the calibrated rate at the midpoint context.
- With waiting prompts, charge one decode step first, then apply the
  remaining token budget, current SLO cap and calibrated chunk cap.
  The [shared packing rule](src/inference_engine/providers/packing.py)
  charges the longest prompt times the number of rows. If the first
  prompt cannot fit, advance it alone by one chunk. Cost the actual
  suffix width using the measured batch table.
- For example, at an eight-token budget, lengths three and four fit
  together (two rows padded to four). If the measured two-row cost is
  6 ms and single-row costs are 3 and 4 ms, both first tokens are due
  after 6 ms. Lengths seven and ten require separate forwards. At
  1 ms per prompt token and 2 ms per decode step, the second request
  takes 7 + 2 + 7 + 2 + 3 = 21 ms if the first row keeps decoding.
- Existing prefix probes remain read-only. A temporary trie records
  complete prompt pages after each virtual prefill finishes. A later
  forward may reuse those pages under the same adapter. Rows in one
  forward cannot reuse each other's newly computed pages. No simulated
  page is inserted into the serving cache.
- For each workload class, start with the requested output limit. After
  eight observed finishes, use the moving average of the fraction
  generated, giving the latest observation 20% weight. Keep at least one
  remaining step for a running sequence below its limit. This changes
  estimated retirement time only. It never truncates real generations.

The preview ends at the candidate's first token. The admission controller
adds time already spent in the engine, then applies its usual margin and
KV pressure checks. With shadow admission the simulator also scores the
previous predictor against the very same first token. Enforced admission
uses the simulated forecast directly. The feature is off by default.

### Limits and monitoring

At most 32 rows including the arrival, 32,768 aggregate input tokens and
128 simulated rounds are allowed. Exceeding a limit falls back to the
calibrated forecast. A decode-only jump counts as one round. Preview
state lasts one admission decision. Only aggregate counters and output
fractions persist. The model assumes no further arrivals, fixed adaptive
limits within the preview and no eviction of predicted prefixes. It
does not fully account for a forward already in flight, cancellations,
future changes in service time or unexpected stop tokens. Preemption
and replay are unsupported with simulation enabled.

```sh
inference-serve --model Qwen/Qwen3-0.6B --offline --device mps --precision int4 \
  --fuse-projections --attention metal-decode --schedule-policy cache-workload \
  --prefix-cache --step-tokens 64 --slots 16 --batch-size 4 --batch-tokens 1024 \
  --calibrate-scheduler --simulate-batches --admission-control shadow --enable-metrics
```

On `/metrics`, check `inference_simulation_calls_total` and
`inference_simulation_fallbacks_total`. The `rounds`, `packed` and
`reused` counters cover successful previews. Packed counts additional
rows sharing a forward. Reused counts additional tokens from virtual
publications. These may count the same live work across several previews.
For shadow mode, divide the interval increases of
`inference_simulation_baseline_error_ms_total` and
`inference_admission_absolute_error_ms_total` separately by the increase
in `inference_admission_predictions_total` when positive. Regenerate
saved execution plans because the provider fingerprint changed.

### Paired HTTP replay on Apple M4

Qwen3-0.6B INT4, fused projections, Metal decode, 64-token steps,
four running rows and a 1,024-token KV pool. Each invocation calibrated
once, warmed up and then alternated arm order over four paired trials
of 24 requests each. Both arms used the same timing grid, arrival trace,
prefix caching and workload scheduler. The first replay showed large
runtime swings across arms. For the final shadow runs, both predictors
also scored the same live snapshot in the simulated arm. That comparison
isolates prediction error from changes in request timing across runs.

Each cell below is the median across trials of the mean absolute
prediction error in milliseconds. Lower is better. Shadow admission
kept all 96 requests in each workload. Neither prediction determined
whether these requests ran.

| Same first-token observations | Calibrated | Simulation |
| --- | ---: | ---: |
| [Mixed bursts](benchmarks/simulation_mixed_qwen3_int4_m4.json) | 102.23 | 107.58 |
| [Primed shared bursts](benchmarks/simulation_shared_qwen3_int4_m4.json) | 176.54 | 150.28 |
| [Primed shared Poisson](benchmarks/simulation_shared_qwen3_int4_m4.json) | 30.70 | 19.26 |
| [Primed bursts with a 40 ms gap](benchmarks/simulation_tight_qwen3_int4_m4.json) | 223.07 | 126.72 |
| [Shared bursts starting cold](benchmarks/simulation_unprimed_qwen3_int4_m4.json) | 162.71 | 158.62 |

All shadow workloads used 8 offered requests/s and a 100 ms gap target
except the indicated 40 ms case. The mixed trace packed 232 additional
virtual rows across previews, yet forecast error rose. The unprimed
trace predicted 8,080 tokens of reuse across repeated previews.
The other shared traces had already primed the common prefix.

The separate [enforced overload run](benchmarks/simulation_pressure_qwen3_int4_m4.json)
used 16 offered requests/s and adaptive rows with a floor of two.
Admission now affected which jobs ran, so the two arms have different
completed populations.

| Out of 96 offered | Calibrated | Simulation |
| --- | ---: | ---: |
| Completed | 82 | 76 |
| HTTP 429 | 14 | 20 |
| Met first-text and all gap targets | 58 | 59 |
| Median good requests/s | 10.34 | 10.71 |
| Median trial p95 first text (ms) | 671.94 | 653.49 |

Across all six workloads, the simulator averaged 0.263 ms per preview
over 576 calls with no fallbacks. This excludes the extra baseline
comparison in shadow mode. All 549 paired completions had identical
output hashes. One additional good request under pressure alongside six
fewer completions is weak evidence for changing admission defaults.
Check both prediction error and refusals on your own trace.

```sh
python examples/benchmark_workload.py --offline --calibrate --simulate --patterns burst --mode shadow
python examples/benchmark_workload.py --offline --calibrate --simulate --cache-trace shared --patterns burst poisson --mode shadow
python examples/benchmark_workload.py --offline --calibrate --simulate --cache-trace shared --patterns burst --slo-gap-ms 40 --mode shadow
python examples/benchmark_workload.py --offline --calibrate --simulate --cache-trace unprimed --patterns burst --mode shadow
python examples/benchmark_workload.py --offline --calibrate --simulate --cache-trace shared --patterns burst --mode enforce --adaptive-min-rows 2 --rate 16
```

## 64. CUDA execution and GPU portability

The runner could already move weights to CUDA. The paged decoder still
computed attention scores and softmax explicitly on that device. This
left the GPU doing separate operations and moving intermediate tensors
through memory. PyTorch's scaled dot product attention (SDPA) can fuse
these operations when the hardware, dtype and tensor shapes permit.

[Device selection](src/inference_engine/devices.py) resolves a single
visible GPU before weight loading. Bare `cuda` pins the current ordinal
so another worker thread uses the same GPU. `cuda:1` selects the second
GPU visible to the process. Only `auto` falls back from CUDA to MPS to
CPU. Explicit requests fail early if unavailable. The server defaults
to CPU. Direct PyTorch generation also accepts these devices, while
the attention switch belongs to paged serving.

### How a request executes

1. The [server](src/inference_engine/server.py) picks SDPA on CUDA
   unless you override it. The [pool](src/inference_engine/paged_cache.py)
   passes this choice into each layer. KV ownership, prefix reuse,
   batching and preemption stay with the existing engine.
2. During [prefill](src/inference_engine/sdpa.py), a plain prompt can use
   the causal flag directly. CUDA gets grouped query attention with
   separate query and KV head counts. CPU and MPS explicitly repeat KV
   heads for compatibility. Beyond 1,024 queries the full square call
   requires a positive CUDA FlashAttention eligibility check. Other
   long prompts use blocks of 128 queries to limit temporary scores.
3. If four tokens are cached and two arrive, the first new query sees
   keys 0 through 4 and the second sees 0 through 5. A top-left causal
   mask would expose only one and two keys. The explicit mask aligns the
   queries to the right, removes padding and applies any sliding window.
4. [Decode](src/inference_engine/paged_attention.py) gathers one group
   of pages, dequantizes INT8 KV if needed and clears invalid slots before
   SDPA. For multiple groups the existing online softmax combines tiles
   without assembling the full history. With 16-token pages the first
   group holds 128 tokens. This remains a PyTorch implementation with
   page gathers. It does not include a custom CUDA page-table kernel,
   tensor parallelism or CUDA graphs.

The design follows [vLLM's backend selection](https://docs.vllm.ai/en/latest/design/attention_backends/)
and [SGLang's hardware and model support matrix](https://docs.sglang.io/docs/advanced_features/attention_backend).
[PyTorch SDPA](https://docs.pytorch.org/docs/main/generated/torch.nn.functional.scaled_dot_product_attention.html)
chooses the actual kernel. An SDPA run alone does not establish that
FlashAttention ran.

### Reproduce the comparison

Install the PyTorch extra with a CUDA-enabled PyTorch build on NVIDIA.
Run from the repository root. The benchmark downloads Qwen3 on first use.

```sh
python -m unittest discover -s tests -p 'test_sdpa.py' -v
python examples/benchmark_portability.py --device cuda:0
python examples/benchmark_portability.py --device mps --offline
python examples/benchmark_portability.py --device cpu --model HuggingFaceTB/SmolLM2-135M --precision fp32 --steps 4 --repeats 3 --offline
```

The [benchmark](examples/benchmark_portability.py) holds one model in
memory with fused projections, batch size two and separate equal page
pools. It warms each path once, alternates order, synchronizes the device
and reports medians. First-token time includes page assignment, prefill
and greedy selection. Decode throughput counts both rows over a fixed
number of additional steps, continuing through EOS. Tokenization, weight
loading, queueing and HTTP are excluded. On CUDA, peak extra bytes measure
PyTorch allocations above the resident model and pools during a trial.

Apple M4 with PyTorch 2.16.0. Qwen3-0.6B used FP16 on MPS with five
repeats and eight decode steps. SmolLM2-135M used FP32 on CPU with
three repeats and four steps. Compare within each row.

| Device | Prompt tokens | torch first ms | SDPA first ms | torch decode tok/s | SDPA decode tok/s |
|---|---:|---:|---:|---:|---:|
| MPS | 64 | 49.61 | 47.71 | 107.56 | 109.04 |
| MPS | 256 | 180.93 | 163.50 | 67.01 | 67.04 |
| CPU | 64 | 46.47 | 45.68 | 80.21 | 83.11 |
| CPU | 256 | 130.69 | 123.20 | 59.28 | 58.89 |

All 32 paired greedy sequences matched. The largest observed change
was 9.6% lower median first-token time for 256 tokens on MPS. Both
backends used the same multi-tile decode there. Small timing changes
need more runs to distinguish from noise. These measurements compare
the portable PyTorch paths. Metal-specific attention was disabled.
This Mac had no CUDA runtime or NVIDIA GPU, so CUDA accuracy, kernel
selection, memory and throughput remain to be measured on hardware.

## 65. Triton PagedAttention for NVIDIA GPUs

### Why change decode?

Suppose a request's logical pages live at physical IDs `[8, 3, 9]`.
With 16 tokens per page, token 18 lives on page 3 at offset 2.
Our existing [PyTorch path](src/inference_engine/paged_attention.py)
uses `index_select` to gather pages into a temporary tensor, clears
invalid slots and computes attention. Long contexts repeat this for
each tile in every layer. The [Triton kernel](src/inference_engine/triton_kernels.py)
resolves that address inside the attention computation. It avoids
the explicit gathered tensor and the separate dequantization pass.

This follows the block table and segmented reduction design in
[vLLM unified attention](https://github.com/vllm-project/vllm/blob/main/vllm/v1/attention/ops/triton_unified_attention.py)
and the split-KV scheduling idea in
[SGLang decode attention](https://github.com/sgl-project/sglang/blob/main/python/sglang/kernels/ops/attention/decode_attention.py).
Our implementation uses the engine's existing interleaved layout
`[page, slot, K_or_V, kv_head, head_dim]`.

### Follow one token

1. [PagedKVCache](src/inference_engine/paged_cache.py) reserves the next
   slot. It builds a [TritonPlan](src/inference_engine/triton_attention.py)
   per distinct window, shared across matching layers. Each row records
   the visible length, offset into the first page and physical page IDs.
   Expired whole pages are omitted. A wrapped private ring can be read
   in physical order because keys already encode positions.
2. The layer writes the new K and V using the existing cache writer.
   One `decode_pages` program handles a row, query head and KV partition.
   It maps the query head to its shared KV head and reads 32 positions
   at a time. Masked loads skip stale slots. INT8 uses separate per-token,
   per-head scales for keys and values.
3. Each program tracks FP32 maximum score m, sum of exponential weights z
   and weighted value sum a. When a larger score arrives, it rescales
   both sums by exp(old m − new m). This avoids materializing all scores.
4. Up to 512 visible tokens, the kernel writes a / z directly. Longer
   batches use 2, 4 or 8 partitions based on the longest visible row.
   `merge_pages` rescales each partition by exp(m − global maximum),
   then divides the combined numerator by the combined mass. Averaging
   partition outputs would give a low-probability partition too much weight.
   Empty partitions contribute zero. Scratch space is
   `4 × batch × query_heads × splits × (head_dim + 2)` bytes for split decode.

The split thresholds are starting heuristics. One program per query
head can reread shared KV heads. Actual speed depends on memory traffic,
occupancy and launch overhead. Prefill still uses SDPA. CUDA defaults
to SDPA until NVIDIA measurements justify a change.

### Running and measuring

Use Linux with an NVIDIA SM80 or newer GPU, CUDA PyTorch and a matching
Triton installation. Supported head dimensions are 32, 64, 128 and 256.
Run the server separately from the benchmarks. The first launch can
include JIT compilation for a new shape.

```sh
python -m unittest discover -s tests -p 'test_triton_attention.py' -v
python examples/benchmark_triton.py --device cuda:0
python examples/benchmark_triton.py --device cuda:0 --int8
python examples/benchmark_portability.py --device cuda:0 --backends sdpa triton --lengths 64 512 2048 --steps 16
inference-serve --model Qwen/Qwen3-0.6B --device cuda:0 --attention triton --precision fp16 --fuse-projections
```

The [layer benchmark](examples/benchmark_triton.py) uses identical
randomly permuted physical pages, 8 query heads, 2 KV heads, head
dimension 64 and page size 16. It checks numerical agreement before
timing, warms both paths, alternates order and synchronizes each call.
Metadata construction and KV writes are excluded. The
[model benchmark](examples/benchmark_portability.py) includes both
and reports greedy token agreement, latency, throughput and peak extra
CUDA allocations. The SDPA baseline uses tiled PyTorch attention beyond
one 128-token group.

### Local verification without NVIDIA hardware

On the M4, a Linux ARM64 container ran CPU PyTorch 2.9.1, Triton 3.5.1
and NumPy 1.26.4. Triton's interpreter required the older NumPy scalar
conversion behavior here. [Offline compilation](examples/compile_triton.py)
produced 12 CUDA binaries across SM80 and SM90. The interpreter ran
both kernels including shared pages, mixed lengths, poisoned tails,
noncontiguous queries, ring wrap and INT8. To repeat in Linux with
the source package installed and the versions above, run

```sh
python examples/compile_triton.py
export TRITON_INTERPRET=1 OMP_NUM_THREADS=1
python -m unittest discover -s tests -p 'test_triton_attention.py' -v
python examples/benchmark_triton.py --device cpu --batch 1 --lengths 64 512 1024 --repeats 5
python examples/benchmark_triton.py --device cpu --batch 1 --lengths 64 512 1024 --repeats 5 --int8
unset TRITON_INTERPRET OMP_NUM_THREADS
```

These medians measure native CPU PyTorch against Python interpretation
of Triton operations. They show the cost of the diagnostic run only.
No NVIDIA hardware was available to measure compiled execution.

| KV | Tokens | PyTorch CPU ms | Interpreter ms | Max absolute error |
|---|---:|---:|---:|---:|
| FP16 | 64 | 0.050 | 33.67 | 0.0002442 |
| FP16 | 512 | 0.348 | 211.06 | 0 |
| FP16 | 1024 | 0.674 | 436.47 | 0 |
| INT8 | 64 | 0.062 | 37.98 | 0.0002442 |
| INT8 | 512 | 0.481 | 237.53 | 0.0000611 |
| INT8 | 1024 | 0.771 | 489.27 | 0 |

## 66. CUDA Graphs for decode

### What gets faster?

Generating one token runs embeddings, RoPE, hundreds of layer operations
and an output projection. In eager execution the CPU submits the GPU
operations individually for each step. At small batch sizes the GPU can
finish a kernel before the CPU submits the next one. A CUDA Graph records
a fixed sequence of operations and lets the CPU submit it again with one
replay call. The model still reads KV and performs the same attention and
MLP computation. Workloads dominated by memory bandwidth may gain little.

The design uses [vLLM's decode-only capture and eager fallback](https://docs.vllm.ai/en/latest/design/cuda_graphs/)
and [SGLang's selection of capture batch sizes](https://github.com/sgl-project/sglang/blob/main/python/sglang/srt/model_executor/runner/base_cuda_graph_runner.py)
as references. The [PyTorch CUDA Graph rules](https://docs.pytorch.org/docs/main/notes/cuda.html#cuda-graphs)
explain why we warm up on a side stream and retain the same tensor addresses.

### Follow a batch of two

1. Start the server with `--cuda-graphs 1 2 4`. Before serving any
   requests, each [page pool](src/inference_engine/paged_cache.py)
   creates its own [recordings](src/inference_engine/cuda_graphs.py).
   Warmup uses unused pages, runs three iterations per shape on a side
   stream and completes before recording. Startup costs time and GPU
   memory. Keep the list short and choose frequently observed batch sizes.
2. The scheduler picks two sequences with 15 and 7 cached tokens.
   The host allocates slots, computes their physical indices, and copies
   token IDs, positions `[15, 7]`, slot IDs and attention metadata into
   buffers owned by the two-row recording. The weights and KV pool stay
   resident. When the first sequence crosses a page boundary, the page
   IDs change while the graph's buffer addresses remain fixed.
3. Replay runs the same [decoder layers](src/inference_engine/llama.py)
   as eager execution, from embedding through logits, including in-place
   KV writes. The result is cloned so the next replay cannot overwrite a
   previous caller's logits. The cache commits lengths once. Scheduling,
   page allocation, metadata preparation, sampling and HTTP stay outside.
4. If one sequence finishes, the next step selects the one-row recording.
   If three rows are active, the ordinary eager path handles all three.
   Exact sizes avoid dummy writes into another request's pages.

### Coverage and safeguards

- The feature is opt-in for dense CUDA decoders. The server's normal
  attention selection still applies. Profiling and MoE are unsupported
  for capture. Construct a new pool when replacing model weights.
- SDPA records one through four groups of pages, bounded by pool size.
  Each group holds 128 tokens with the default 16-token pages. Unused
  slots are masked. More than four groups use eager execution.
- Triton keys recordings by the same 1, 2, 4 or 8 KV partitions used in
  eager mode. The active length masks unused page table columns. This
  covers long histories without unrolling a graph per page count.
- Prefill and its final one-token chunk remain eager. Decode with LoRA,
  pending restoration, a different stream, autocast or an uncaptured
  shape also runs eagerly. Capture failures surface at setup. We never
  retry a failed replay against a potentially modified KV cache.
- The pool has a single worker. With `--enable-metrics`, watch
  `inference_cuda_graphs`, `inference_cuda_graph_replays_total` and
  `inference_cuda_graph_fallbacks_total`. Calibration uses the requested
  capture sizes that fit its isolated probe pool.

### Measure on NVIDIA

Run the tests and benchmarks separately from the server. The Triton
case requires the hardware described in section 65.

```sh
python -m unittest discover -s tests -p 'test_cuda_graphs.py' -v
python examples/benchmark_portability.py --device cuda:0 --graph-compare sdpa --lengths 64 256 --steps 32 --repeats 10
python examples/benchmark_portability.py --device cuda:0 --graph-compare triton --lengths 64 512 2048 --steps 32 --repeats 10
inference-serve --model Qwen/Qwen3-0.6B --device cuda:0 --precision fp16 --fuse-projections --cuda-graphs 1 2 4 --enable-metrics
```

The [paired benchmark](examples/benchmark_portability.py) keeps the
model, attention backend and token counts fixed. Compare median step
time and aggregate decode tokens per second. Check matching sequences,
replays and fallbacks before interpreting the result. The benchmark
rejects a comparison with no graph steps. It reports setup time and
the change in allocated CUDA bytes separately from per-trial peaks.
First-token latency mostly measures prefill. The graph targets later
tokens.

### Local staging diagnostic

This M4 has no CUDA runtime. The following commands exercise the same
static input buffers and padded attention layouts with eager tensor
operations. They cannot measure CUDA launch savings or validate replay.

```sh
python examples/benchmark_portability.py --device mps --offline --graph-compare sdpa --stage-only --lengths 64 256 --repeats 5
python examples/benchmark_portability.py --device cpu --model HuggingFaceTB/SmolLM2-135M --precision fp32 --offline --graph-compare sdpa --stage-only --lengths 64 256 --repeats 3 --steps 4
```

PyTorch 2.16.0, batch two. Qwen3-0.6B used FP16 and eight decode steps.
SmolLM2 used FP32 and four. All 32 paired greedy sequences matched.
There were 104 measured staged steps, zero fallbacks and zero CUDA replays.

| Device | Prompt tokens | Eager ms/step | Staged ms/step |
|---|---:|---:|---:|
| MPS | 64 | 18.993 | 21.564 |
| MPS | 256 | 30.565 | 35.933 |
| CPU | 64 | 26.315 | 29.097 |
| CPU | 256 | 35.939 | 39.757 |

Staging was slower in all four cases. It adds copies and padding while
the CPU still dispatches each operation. Only a run on NVIDIA can show
whether replay saves more time than those costs.

## 67. Triton kernel autotuning

The original paged decoder uses 32 tokens per tile and four warps per
program. It picks 1, 2, 4 or 8 KV partitions from the longest visible
history. A wider tile can reduce loop iterations but use more registers.
Splitting a long history can keep more GPU units busy at small batch sizes,
but requires extra workspace and a second kernel to merge results. More
warps can help process a tile or leave fewer resources for other programs.

The [tuner](src/inference_engine/triton_tuning.py) borrows the bounded
configuration search and saved measurements approach from
[vLLM's Triton kernel benchmark](https://github.com/vllm-project/vllm/blob/main/benchmarks/kernels/benchmark_moe.py).
[SGLang's decode implementation](https://github.com/sgl-project/sglang/blob/main/python/sglang/kernels/ops/attention/decode_attention.py)
informed the choice to vary KV partitioning and launch geometry by batch.
This implementation targets our interleaved paged KV layout.

### What runs at startup

1. Enable `--attention triton --autotune-triton DIR` on NVIDIA SM80 or
   newer. Without tuning, every launch retains its original settings.
   Probe batches include 1, 2, 4, the configured maximum and requested
   graph sizes within budget. Context targets are 256, 1024, 2048 and
   4096 tokens, clipped to the model, window and page budget. One sample
   represents each reachable length range for equal-sized rows. Actual
   batches outside the measured table use the fixed launch.
2. Generate synthetic queries, scattered KV pages and varying row lengths
   in scratch storage. The [candidate list](src/inference_engine/triton_attention.py)
   includes the baseline, 16 tokens with two warps, 32 with eight, and 64
   with four for head dimensions up to 128. Also try neighboring partition
   counts with the original tile and warps. The merge kernel uses four
   warps throughout.
3. Compare each output with tiled PyTorch attention at absolute and
   relative tolerance 0.002. Reject alternatives that fail comparison,
   compilation or Triton resource checks. A failing baseline stops setup.
4. Warm valid launches three times. Rotate execution order for seven rounds
   and time eight calls per sample with CUDA events, including any merge.
   An alternative needs a median latency more than 3% lower and must beat
   the baseline in at least five rounds. Pick the fastest qualifying median.
   This margin is a noise guard, not a guarantee on real traffic.
5. Save raw times via atomic JSON replacement. The key includes GPU model,
   SM version, multiprocessor count, memory size, software versions, kernel
   and tuner source hashes, head layout, page size, activation and KV modes,
   and probe shapes. Malformed records are remeasured. A cache hit skips
   the sweep. Delete the cache file to retune after changes in GPU load
   or power policy.
6. Reuse the selection in scheduler calibration, live page plans and CUDA
   Graph recording. Graph dispatch still uses the original context range.
   For example, the 512-token and 513-token ranges could both choose one
   partition but require different tile widths. Keeping separate recordings
   prevents accidentally replaying the wrong launch. There is no timing,
   disk access or search in the per-token path.

### Reproduce on NVIDIA

Run the [layer benchmark](examples/benchmark_triton.py) and the
[resident-model benchmark](examples/benchmark_portability.py) with
the server stopped. Repeat the same command to check cache reuse.

```sh
python -m unittest discover -s tests -p 'test_triton_tuning.py' -v
python examples/benchmark_triton.py --device cuda:0 --autotune-triton build/triton --batch 4 --lengths 64 512 2048
python examples/benchmark_triton.py --device cuda:0 --autotune-triton build/triton --int8
python examples/benchmark_portability.py --device cuda:0 --autotune-triton build/triton --lengths 64 512 2048 --steps 32 --repeats 10
inference-serve --model Qwen/Qwen3-0.6B --device cuda:0 --precision fp16 --attention triton --autotune-triton build/triton --cuda-graphs 1 2 4
```

The layer report compares `triton` (fixed) and `tuned` on the same tensors.
The model comparison uses separate pools and one set of weights. Check
matching greedy sequences, batch step latency and throughput. Setup time
and launch choices appear separately. The tuner measures eager launches.
Graph replay and real request distributions can change which choice wins.

### Local results and limits

The M4 had no CUDA runtime. Linux ARM64, PyTorch 2.9.1 CPU, Triton 3.5.1
and NumPy 1.26.4 were used for diagnostics. Offline compilation emitted
54 binaries across SM80 and SM90. The interpreter checked 22 launch cases
against PyTorch. Maximum absolute error was 0.00024415. Selected medians
below compare the old launch with one wider tile at the same split count.

| KV | Tokens | Fixed 32-token tile, ms | 64-token tile, ms |
|---|---:|---:|---:|
| FP16 | 64 | 35.64 | 22.64 |
| FP16 | 545 | 261.32 | 147.69 |
| INT8 | 64 | 37.35 | 23.49 |
| INT8 | 545 | 288.87 | 159.29 |

These are **CPU interpreter timings**. A larger tile saves Python loop
iterations. The interpreter cannot measure warp scheduling or GPU memory
pressure. No timings from this run were saved as tuning decisions.
CUDA timing, hardware selection and end-to-end speedup remain unverified.

```sh
python examples/compile_triton.py
TRITON_INTERPRET=1 OMP_NUM_THREADS=1 python examples/benchmark_triton.py --device cpu --batch 1 --lengths 64 545 --repeats 3 --sweep
TRITON_INTERPRET=1 OMP_NUM_THREADS=1 python examples/benchmark_triton.py --device cpu --batch 1 --lengths 64 545 --repeats 3 --sweep --int8
```
