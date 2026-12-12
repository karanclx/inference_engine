# Inference Engine

A small, provider-agnostic foundation for serving model inference. The core is
an async Python library with no runtime dependencies. HTTP serving, persistence,
vendor SDKs, and deployment are intentionally outside the core so they can be
added behind stable interfaces as the product grows.

## Run the local example

Requires Python 3.11 or newer.

```sh
python -m pip install -e .
python examples/basic.py
```

The example uses `EchoProvider`, which is deterministic and makes no network
calls. A production provider implements the `Provider` protocol and returns a
normalized `ProviderResult`.

## Core flow

`InferenceRequest` → `InferenceEngine` → `ModelRegistry` → provider adapter →
`InferenceResponse`

The engine centralizes model lookup, token-limit checks, concurrency bounds,
timeouts, provider error normalization, request IDs, and latency measurement.
It does not retry automatically: retry safety and policy depend on provider
semantics and should be added deliberately.

## Design boundaries

- Callers use logical model names; the registry maps them to provider IDs.
- Provider SDKs belong in adapter modules, not in the engine core.
- The engine is async so adapters can use non-blocking network clients.
- Errors are stable engine types; provider exception details stay chained for
  internal diagnosis but are not exposed in the public message.
- The in-memory registry and process-local concurrency limit are suitable for a
  single process. Multi-process quotas, durable config, auth, streaming, and
  HTTP serving can be added as separate layers.
