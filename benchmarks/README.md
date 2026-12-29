# Public engine benchmarks

Run the same local streaming workload through the native engine, MLX LM,
llama.cpp and Ollama. This measures what a client sees, including server
scheduling, tokenization, prefill, decoding and delivery. For the cost of
decoder operations alone, use [the MLX microbenchmark](../examples/benchmark_mlx.py).

## Run on Apple Silicon

The reference setup uses Python 3.12, macOS 26, Xcode command line tools,
CMake, Ollama 0.17.4 on PATH and a project checkout. Allow several GB of
free space. From the repository root, run the setup once.

```sh
python3.12 -m venv .venv
.venv/bin/python -m pip install -e '.[pytorch,server]'
bash examples/prepare_public.sh
```

The [setup script](../examples/prepare_public.sh) downloads the pinned
Qwen3-0.6B snapshot, prepares MLX FP16 and F16 GGUF versions and builds
llama.cpp b6500 with Metal. The conversion tools, MLX packages and derived
artifacts stay under `.venv/public-bench`. Use the pinned configuration
in the script for a fresh setup. A previous setup reuses existing exports.

```sh
# Run offline and save a timestamped file under .venv/public-bench
bash examples/run_public.sh

# Specify a fresh output path and vary the workload
bash examples/run_public.sh /tmp/long.json --length 512 --steps 32 --concurrency 1 4 --repeats 10

# Run just the native server against the checked-in workload
bash examples/run_public.sh /tmp/native.json --engines native
.venv/bin/python examples/report_public.py /tmp/native.json --baseline benchmarks/public_qwen3_m4.json

# Inspect a saved file without launching any servers
.venv/bin/python examples/report_public.py benchmarks/public_qwen3_m4.json
```

Use `--max-drop 10` with the report's `--baseline` to exit nonzero if
any measured throughput drops by more than 10%. Choose a threshold after
measuring run-to-run noise. The report checks the chip, weights, prompt
hash, trial count and workload before comparing. It permits software
updates. Review version metadata and power conditions before drawing conclusions.
Custom paths and a different server order are supported through
`.venv/bin/python examples/benchmark_public.py --help`. The direct CLI
requires MLX packages on PYTHONPATH when selecting MLX. Use corresponding
exports from the same source checkpoint. File hashes identify artifacts
across runs and cannot establish common provenance on their own.

## Measurement contract

- One server runs at a time on an ephemeral loopback port. The launcher
  stops its own process group on exit. Ollama imports the same GGUF used
  by llama.cpp into a temporary model store, leaving existing models alone.
- Native, MLX and llama.cpp stream raw text completions over OpenAI SSE.
  Ollama streams newline-delimited JSON via `/api/generate` with `raw=true`.
  The launcher disables the native prefix cache and requests uncached
  llama.cpp execution. Each prompt has a distinct first token to prevent
  cross-request reuse. Requests use temperature zero.
- Each concurrency level gets one discarded warmup wave. Subsequent
  waves issue C simultaneous requests and wait for all streams to finish.
  The client rejects incomplete streams, missing text, reported prefix
  hits and wrong prompt or output counts. Early EOS fails the run.
  Long generations may need a different generation cue.
- **Output tokens/s** is the median of C × generated tokens per request
  divided by the wall time of each measured wave. It includes prefill.
  **First text** measures time until a nonempty text fragment reaches the
  client. Buffering can make this later than the first model token.
  **Total latency** ends at stream completion. The report gives medians
  and nearest-rank p95 over requests. Startup and warmup are excluded.
- **Exact** counts responses matching native text byte for byte.
  **Adjusted** removes at most one initial ASCII space from each response
  before comparison. Both SHA-256 digests are recorded. Neither metric
  establishes logit parity or evaluates language quality.
- [Client](../src/inference_engine/public_benchmark.py) ·
  [Server lifecycle](../examples/public_servers.py) ·
  [Runner](../examples/benchmark_public.py) ·
  [Report](../examples/report_public.py)

## Apple M4 reference runs

Qwen3-0.6B, 128 prompt tokens and 32 generated tokens per request.
Each value is a separate run's median aggregate output tokens/s over
five waves. We tested both [native first](public_qwen3_m4_forward.json)
and [native last](public_qwen3_m4.json). Each run includes 100 measured
requests across all servers.

| Server | C=1 forward | C=1 reverse | C=4 forward | C=4 reverse |
| --- | ---: | ---: | ---: | ---: |
| Native, PyTorch 2.16 | 64.17 | 67.33 | 192.74 | 166.74 |
| MLX LM 0.32.2 | 55.64 | 53.32 | 176.54 | 175.85 |
| llama.cpp b6500 | 62.18 | 62.06 | 171.53 | 167.31 |
| Ollama 0.17.4 | 53.83 | 50.59 | 152.34 | 146.79 |

Native had the lowest median time to first text at both concurrency levels
in both runs. At four requests, the throughput leader changed between
runs. The 15.6% variation in native throughput warrants longer measurements
before tuning the scheduler. The sample is too small for reliable tail
latency estimates. Neither server order nor thermal conditions were
isolated as a cause.

Across both runs, llama.cpp and Ollama each matched all 50 native
completions exactly. MLX matched 0/50 exactly and 50/50 after the one-space
adjustment. A direct stream probe showed MLX omitted the initial space
before the first animal name. The common GGUF stores a separate output
matrix and some FP32 tensors. Runtime kernels, cache layouts, default
batching policies and detokenization can differ even with the same source.
