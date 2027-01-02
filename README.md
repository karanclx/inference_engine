# Inference Engine

A PyTorch inference engine with native Llama, Mistral, Mixtral and Qwen decoders. Follow a prompt from
an async request queue through the transformer to streamed tokens, then
measure how batching and KV cache layout affect throughput.

[Technical walkthrough](NOTES.md) · [Examples](examples/) · [Public benchmarks](benchmarks/README.md) · [MIT license](LICENSE)

Compare streaming performance with MLX LM, llama.cpp and Ollama on Apple Silicon.
After [one-time setup](benchmarks/README.md), run `bash examples/run_public.sh`.

## Run a model

From the repository root, use Python 3.11 or newer.

```sh
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -e '.[pytorch]'
python examples/pytorch.py --scratch --preallocate "The first five prime numbers are"
```

The first run downloads [SmolLM2-135M](https://huggingface.co/HuggingFaceTB/SmolLM2-135M).
Add `--offline` to reuse cached weights. CPU is the default. Use `--device mps`
on Apple Silicon or `--device cuda:0` with a CUDA-enabled PyTorch build.
`--device auto` tries CUDA, MPS, then CPU. Each process uses one device.

With `--scratch`, Transformers supplies the tokenizer and this project runs
the decoder. Omit the flag to run the Hugging Face model instead. The custom
loader supports dense Llama, Mistral, Qwen2, Qwen2.5 and Qwen3 checkpoints
with standard RoPE and full, sliding or mixed attention. It detects a single safetensors file or a
[sharded checkpoint](NOTES.md#33-streaming-sharded-safetensors) automatically.
Pass the model directory or Hub ID to `--model`. Indexed INT4 loads pack
one decoder block or routed expert at a time to reduce peak CPU memory.

[Mixture of experts](NOTES.md#42-mixture-of-experts) supports Qwen3-MoE
and Mixtral safetensors with separate expert weights. The router activates
only the selected experts per token. All weights must fit on one device.
For FP16 on Apple Silicon, add `--fuse-projections` to enable GPU expert
selection during decode. Try `python examples/benchmark_moe.py` on an M4
with generated weights and no model download.

### Serve the model locally

```sh
python -m pip install -e '.[pytorch,server,client]'
inference-serve --offline --device mps --precision fp16 --attention metal-decode
```

On NVIDIA, verify that PyTorch sees the GPU, then run the paged server or
[compare attention backends](NOTES.md#64-cuda-execution-and-gpu-portability).

```sh
python -c "import torch; print(torch.cuda.get_device_name(0))"
inference-serve --model Qwen/Qwen3-0.6B --device cuda:0 --precision fp16 --fuse-projections
# Run separately with the server stopped
python examples/benchmark_portability.py --device cuda:0
```

The server selects PyTorch SDPA on CUDA. Use `--attention torch` to
reproduce the previous path. CPU and MPS keep their original defaults.

On NVIDIA SM80 or newer with Triton installed, try
[`--attention triton`](NOTES.md#65-triton-pagedattention-for-nvidia-gpus)
for experimental direct paged decode with SDPA prefill. Compare it with
the CUDA default using
`python examples/benchmark_portability.py --device cuda:0 --backends sdpa triton`.
GPU performance remains unverified.

With Triton enabled, [`--autotune-triton build/triton`](NOTES.md#67-triton-kernel-autotuning)
benchmarks tile sizes, warp counts and KV splits at startup and caches
the measurements. Compare against fixed settings with
`python examples/benchmark_portability.py --device cuda:0 --autotune-triton build/triton`.

For dense CUDA models, add [`--cuda-graphs 1 2 4`](NOTES.md#66-cuda-graphs-for-decode)
to record decode for those exact batch sizes at startup. Other batches
run eagerly. Compare replay with eager execution on NVIDIA using
`python examples/benchmark_portability.py --device cuda:0 --graph-compare sdpa`.
CUDA replay and speedup still need hardware verification.

For [dense Qwen3](NOTES.md#34-native-qwen3), use the same server with
128-wide Metal attention. The first run downloads the model and tokenizer.

```sh
inference-serve --model Qwen/Qwen3-0.6B --device mps --precision fp16 --attention metal-decode
```

To serve [Qwen2.5-0.5B-Instruct](https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct),
add `--model Qwen/Qwen2.5-0.5B-Instruct` and omit `--offline` for the first
download. [Chat example, parity and benchmarks](NOTES.md#28-native-qwen2-and-qwen25).

To serve [LoRA adapters](NOTES.md#43-lora-adapter-serving) on one base,
add `--lora-modules math=./adapters/math code=./adapters/code` to the
matching model command. Use `model="math"` or `model="code"` in the client.
`model="local"` keeps the base weights. Each directory needs a PEFT config
and adapter safetensors.

To [load, replace or unload LoRA adapters without restarting](NOTES.md#44-dynamic-lora-loading-and-unloading),
set a separate `INFERENCE_LORA_ADMIN_KEY` and add `--lora-root ./adapters`.
Management endpoints are disabled by default.

For CPU, run `inference-serve --offline`. In another terminal using the same
environment, try streaming with the OpenAI Python client.

```python
from openai import OpenAI

client = OpenAI(base_url="http://127.0.0.1:8000/v1", api_key="local")
for chunk in client.completions.create(
    model="local", prompt="The first five prime numbers are", max_tokens=24, stream=True
):
    print(chunk.choices[0].text, end="", flush=True)
```

For repeatable sampling, pass `temperature=0.8, seed=42, top_p=0.9` and
optionally `extra_body={"top_k": 50}` to the client call.
[Sampling order](NOTES.md#23-per-request-sampling) · [Faster top-p sampling](NOTES.md#24-lossless-top-p-sorting)

The engine automatically accelerates full-vocabulary top-p sorting when
the scores fit exactly in FP16. To try it, use `top_p=0.9` with positive
temperature and omit `top_k`.

For classification, pass `extra_body={"structured_outputs": {"choice": ["yes", "no"]}}`
to restrict the answer to one label. [Constrained decoding and routing results](NOTES.md#25-constrained-choice-decoding).

For typed JSON, pass `extra_body={"structured_outputs": {"json": schema}}`.
Check for `finish_reason="stop"` before parsing.
[JSON Schema example, supported keywords and benchmarks](NOTES.md#26-json-schema-constrained-decoding).

For function calling, run `python examples/tool_calling.py` against the local
server. The client executes an allowlisted airport lookup and sends the
result back. [Tool selection, streaming and benchmarks](NOTES.md#27-tool-calling).

Add `--enable-metrics` to expose queue, latency, token and KV cache metrics
at `http://127.0.0.1:8000/metrics`. [Prometheus queries and overhead](NOTES.md#21-serving-metrics).

[Chat, API limits and serving benchmarks](NOTES.md#20-openai-compatible-inference-server)

### Choose precision

The scratch decoder defaults to FP32. Try `--precision fp16` on Apple
Silicon to halve KV storage. [INT8](NOTES.md#18-fp16-execution-and-int8-weights)
and [INT4](NOTES.md#29-groupwise-int4-weights) also compress projection
weights at load time. INT4 uses the least model memory and can change
predictions. On Apple Silicon, [optimized INT4 prefill](NOTES.md#36-int4-prefill-on-apple-silicon)
and [batched INT4 decode](NOTES.md#38-batched-int4-decode-on-apple-silicon)
run automatically for eligible inputs. Decode shares weights across 2–8
active requests. The decoder also [fuses RMSNorm,
RoPE and SwiGLU](NOTES.md#37-fused-metal-decoder-operations) on supported
FP16 inputs. No checkpoint conversion is needed.

Add `--fuse-projections` to the server or scratch CLI to combine
[QKV and gate/up projections](NOTES.md#40-fused-qkv-and-gateup-projections)
at load time. This is optional for all four weight precisions.

On Apple Silicon, add `--device mps --metal-mlp` with `--precision fp16`
or `--precision int4` for experimental fused dense MLPs. This also enables
packing. See [FP16](NOTES.md#53-apple-silicon-mlp-kernels) and
[INT4 benchmarks](NOTES.md#54-fused-int4-mlp-kernels) before enabling it for a workload.

For [hardware-aware MLP selection](NOTES.md#55-hardware-aware-mlp-autotuning),
replace `--metal-mlp` with `--autotune-mlp ~/.cache/inference-engine/mlp`.
The first launch measures eligible kernels. Later launches reuse the local
plan when the GPU, model configuration, precision and software match.

To tune the whole paged server, run the [execution plan sweep](NOTES.md#56-end-to-end-execution-plan-autotuning)
offline. It compares attention, MLP execution, batch limits, KV page sizes
and prefill chunking. The server validates the saved plan at startup.

```sh
python examples/tune_execution.py --model Qwen/Qwen3-0.6B --precision int4 --reference mlp --output /tmp/qwen-plan.json
inference-serve --model Qwen/Qwen3-0.6B --device mps --precision int4 --execution-plan /tmp/qwen-plan.json
```

```sh
python examples/pytorch.py --scratch --preallocate --offline --device mps --precision int4 "The planets are"
python examples/benchmark_precision.py --offline --device mps --attention metal-decode
```

For dense models, [AWQ calibration](NOTES.md#30-awq-calibration-for-int4) uses representative
text to reduce INT4 prediction error. Calibrate once per checkpoint, then
reuse the scale file with generation or `inference-serve`. Add `--clip`
during calibration for [groupwise clipping search](NOTES.md#31-awq-clipping-search).
Both file types use the same `--awq-scales` flag at inference.

```sh
python examples/calibrate_awq.py --offline --text examples/awq_calibration.txt --output smol.awq.safetensors
python examples/pytorch.py --scratch --offline --device mps --precision int4 --awq-scales smol.awq.safetensors "The planets are"
```

### Reduce KV memory

Use [INT8 KV storage](NOTES.md#35-int8-kv-cache) independently of model
precision. A 4,096-token Qwen3-0.6B pool uses 231 MiB instead of 448 MiB
with FP16. Predictions can change. The default `auto` keeps the model's
activation dtype.

```sh
inference-serve --model Qwen/Qwen3-0.6B --device mps --precision fp16 --kv-cache-dtype int8 --attention metal-decode
```

### Save a prequantized model

[Export INT4 once](NOTES.md#32-prequantized-int4-checkpoints) to skip packing
on every restart. The new directory includes the tokenizer. Omit
`--awq-scales` at export for plain INT4. At inference, use only the bundle.

```sh
python examples/export_int4.py --offline --awq-scales smol.awq.safetensors --output build/smol-int4
python examples/pytorch.py --model build/smol-int4 --scratch --precision int4 --offline --device mps "The planets are"
```

### Verify several draft tokens at once

Use `--speculative-tokens 4` for request-local n-gram proposals. Add
`--draft-model PATH` to use a compatible smaller Llama instead. This path
uses a single preallocated stream. [Algorithm and tradeoffs](NOTES.md#19-speculative-decoding).

```sh
python examples/pytorch.py --scratch --preallocate --offline --speculative-tokens 4 "Item 1: check the logs. Item 2: check the logs. Item"
python examples/benchmark_speculative.py --offline --device mps
```

## How it works

| Component | What it does |
| --- | --- |
| [Request handling](src/inference_engine/engine.py) | Routes models, bounds concurrency and queue depth, and handles deadlines, cancellation and streaming. |
| [Shared decoder](src/inference_engine/llama_layers.py) | Implements RMSNorm, rotary embeddings, grouped-query attention and SwiGLU. |
| [Generation](src/inference_engine/torch_runner.py) | Runs prompt prefill and token-by-token decoding with greedy or temperature sampling. |
| [KV cache](src/inference_engine/kv_cache.py) | Reuses keys and values in growing tensors or writes them in place with `--preallocate`. |
| [Dynamic batching](src/inference_engine/providers/batched.py) | Groups queued prompts under row and token limits. |
| [Continuous batching](src/inference_engine/providers/continuous.py) | Admits new requests between decode steps as rows finish. |
| [PagedAttention](src/inference_engine/paged_attention.py) | Reads [KV pages](src/inference_engine/paged_cache.py) in tiles and combines softmax statistics across tiles. |

## Try continuous batching

These examples submit two more prompts while a longer request is generating.
Both check all four responses against independent decoding.

```sh
python examples/continuous.py --offline
python examples/continuous.py --offline --page-size 16 --batch-tokens 256
```

The first run uses dense storage. The second reserves 16 pages of 16 tokens
each. When requests finish, the scheduler recycles their pages and keeps
the remaining requests' KV data in place. Choose a token budget divisible
by the page size.

### Sliding-window attention

The native decoder follows the checkpoint's [attention windows](NOTES.md#41-sliding-window-attention).
With a uniform local window and prefix caching off, paged serving recycles
old KV slots. Mixed layers and shared prefixes retain full storage.
Use `--sliding-window 256` only to experiment with overriding every layer.
It changes what the model can see and can change its answers.

### Accelerate attention on Apple Silicon

For paged inference, `--attention metal-decode` combines
[FlashAttention-style prefill](NOTES.md#39-flashattention-style-prefill-on-apple-silicon)
on eligible FP16 prompts with fused Metal decode. Choose `metal` for
[direct paged Metal attention](NOTES.md#17-fused-metal-attention) in both
stages. The default paged backend is `torch`.

```sh
python examples/continuous.py --offline --device mps --page-size 16 --batch-tokens 256 --attention metal-decode
python examples/benchmark_metal.py --offline
```

### Keep active streams moving

Add `--step-tokens 64` to the paged example to split long prompts across
iterations. Active streams decode first. Smaller budgets can reduce pauses
while increasing time to first text for new requests.
[Scheduling and results](NOTES.md#15-chunked-prefill-and-token-budgets).

```sh
python examples/benchmark_chunked.py --offline --step-tokens 64
```

### Reuse shared prompts

Set `prefix_cache=True` on `ContinuousBatchProvider` with a `page_size` to
reuse complete KV pages across requests. This speeds up prefill when prompts
share a system message or document. Keep each provider within one trust
boundary because it retains prompt state. [Design and results](NOTES.md#14-prefix-caching).

```sh
python examples/benchmark_prefix.py --offline
```

For interleaved document requests, try `inference-serve --prefix-cache --schedule-policy lpm`.
The scheduler can move cache hits ahead of misses. FIFO remains the default.
[Fairness and benchmarks](NOTES.md#22-cache-aware-scheduling).

For mixed short and long requests, use `--schedule-policy slo --step-tokens 64`
with `--enable-metrics`. Run `python examples/load_test.py --pattern poisson --rate 12`
against the local server to measure the rate of requests meeting latency targets.
See [SLOs, trace replay and FIFO comparisons](NOTES.md#57-load-testing-and-slo-aware-scheduling).

For mixed prompt and output lengths, try `--schedule-policy workload --step-tokens 64`.
It gives shorter jobs a bounded preference when deadlines are close.
See [request classes and paired benchmarks](NOTES.md#60-workload-aware-scheduling).

For recurring system prompts or documents, try `--prefix-cache --schedule-policy cache-workload`.
It considers reusable KV pages when ordering requests. Check the
[shared and unique prompt results](NOTES.md#61-cache-aware-workload-scheduling)
before enabling it for mixed traffic.

With `cache-workload`, add `--calibrate-scheduler` to measure local prefill,
decode, prefix and enabled KV restore costs before serving. Start with
`--admission-control shadow` and compare [prediction errors and goodput](NOTES.md#62-hardware-calibrated-scheduling-cost-models).

To predict first-token delay by replaying future batches, add `--simulate-batches`
to calibrated `cache-workload` serving with `--step-tokens 64 --admission-control shadow`.
See [batch simulation and prediction accuracy](NOTES.md#63-batch-aware-execution-simulation).

With any deadline policy, add `--admission-control shadow` to measure which requests
would be rejected under pressure. Switch to `enforce` to return HTTP 429 with
`Retry-After` before allocating KV pages. The default is `off`.
See [admission forecasts and the overload benchmark](NOTES.md#58-predictive-admission-control-and-overload-protection).

For a variable running batch, try `--schedule-policy slo --batch-size 8 --adaptive-min-rows 2`.
This lets the scheduler run between two and eight rows when demand and KV space permit.
The default stays fixed. See [when adaptive concurrency helps](NOTES.md#59-adaptive-concurrency-control).

### Handle KV memory pressure

Add `--cpu-kv-tokens 4096` to keep a bounded [CPU KV tier](NOTES.md#46-hierarchical-kv-caching-and-cpu-offloading).
With `--prefix-cache` it retains complete prompt pages. With `--preempt` it
can save paused requests. Both features share the budget. Leave it off
by default on Apple Silicon, where expanding the device pool can make
better use of the same unified memory.

```sh
inference-serve --prefix-cache --cpu-kv-tokens 4096 --step-tokens 256 --preempt --enable-metrics
```

For [asynchronous KV transfers](NOTES.md#47-asynchronous-kv-transfers-and-selective-offloading),
add `--async-kv`. With mostly unique prompts, try `--offload-policy reuse`
to defer CPU backups until the second observation. Keep the default
`always` for alternating documents. With preemption, `--min-spill-tokens 128`
replays shorter histories. Benchmark locally with
`python examples/benchmark_async_kv.py --offline`.

For changing workloads, `--offload-policy adaptive` uses measured prefill
and transfer times, recent device misses and CPU pressure to decide when
to copy or recompute. [See the tradeoffs and benchmarks](NOTES.md#48-adaptive-kv-offloading).

If reused documents exceed CPU capacity, add `--disk-kv-tokens 8192`
and optionally `--disk-kv-dir /private/tmp` to the CPU configuration.
By default the worker uses a temporary file for prefixes and overflow snapshots.
[SSD benchmarks and limitations](NOTES.md#49-disk-backed-kv-caching-and-ssd-offloading).

Add `--async-disk` to queue SSD transfers. With prefix caching enabled,
`--kv-prefetch` reads the next queued prompt’s missing pages into CPU
memory during inference. [How it works and when it helps](NOTES.md#50-asynchronous-disk-transfers-and-kv-prefetching).

To [reuse base-model prefixes across restarts](NOTES.md#51-persistent-disk-backed-kv-caching-across-restarts),
add `--persist-kv` with prefix caching and an explicit private `--disk-kv-dir`.
The file stores unencrypted token IDs and KV. LoRA prefixes and preemption
snapshots stay temporary.

Set `preempt=True` with `page_size` and `max_step_tokens` to admit requests
based on prompt size. If KV fills up, the scheduler can pause a stream and
rebuild its history later. This can shorten the initial wait but cause a
visible pause mid-response. [Policy and benchmarks](NOTES.md#16-request-preemption-and-recomputation).

```sh
python examples/benchmark_preemption.py --offline
```

## Profile the native decoder

Run `python examples/benchmark_profiler.py --offline --output /private/tmp/profiles`
with Qwen3-0.6B cached on your Mac. Open the generated `index.html` to
compare prefill and decode across layers. For server traffic, add
`--profile-dir /private/tmp/profiles --profile-steps 8 --profile-every 4`.
Reports are written on graceful shutdown.
[Timing guide and measurements](NOTES.md#52-layer-wise-inference-profiler)

## Verify and benchmark

```sh
python -m unittest discover -s tests
python examples/verify_llama.py --offline --preallocate
python examples/benchmark_continuous.py --offline --page-size 16 --batch-tokens 256 --wait-ms 10
```

The verifier compares layer outputs, logits, greedy token IDs and text
against Hugging Face. The benchmark compares dense and paged continuous
batching on identical requests and checks that the generated text matches.

**Paging trades copying for extra computation.** On Apple M4 with SmolLM2-135M,
paging improved throughput by 6.5% on the interleaved MPS workload but reduced
it by 10.4% with longer prompts. Dense storage remains the default.
[See the measurements and methodology](NOTES.md#13-paged-kv-cache-and-pagedattention).

## More examples

- **Offline Echo** — Install the dependency-free core with `python -m pip install -e .` and run `python examples/basic.py`. See [streaming](examples/stream.py) and [queue overload](examples/load.py).
- **Ollama** — Install `python -m pip install -e '.[ollama]'` and run `python examples/local.py --model llama3 "Hello"` with a running server and an installed model. This extra also enables the mock HTTP tests.
- **Python API** — Use [`engine.infer()`](examples/basic.py) for a complete response or [`engine.stream()`](examples/pytorch.py) for incremental text, timing and token usage.
- **Performance** — Compare [KV allocation](examples/benchmark_kv.py), [dynamic batching](examples/benchmark_batch.py) or [streaming latency and goodput](examples/benchmark.py).
