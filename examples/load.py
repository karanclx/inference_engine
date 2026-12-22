"""Exercise admission with a fixed burst and simulated provider latency."""

import asyncio
from statistics import median

from inference_engine import InferenceEngine, InferenceRequest, ModelRegistry, ModelSpec
from inference_engine.errors import EngineBusyError
from inference_engine.provider import ProviderResult


class DelayedProvider:
    def __init__(self) -> None:
        self.active = self.peak = 0

    async def generate(self, request: InferenceRequest, model: ModelSpec) -> ProviderResult:
        self.active += 1
        self.peak = max(self.peak, self.active)
        try:
            await asyncio.sleep(0.025)
            return ProviderResult("ok")
        finally:
            self.active -= 1


async def main() -> None:
    provider = DelayedProvider()
    engine = InferenceEngine(
        ModelRegistry([ModelSpec("demo", "local", "simulated")]),
        {"local": provider},
        max_concurrency=8,
        max_queue_size=24,
    )

    async def submit():
        try:
            return await engine.infer(InferenceRequest("demo", "ping"))
        except EngineBusyError:
            return None

    results = await asyncio.gather(*(submit() for _ in range(1000)))
    completed = [r for r in results if r is not None]
    print(f"completed={len(completed)} rejected={len(results)-len(completed)} peak={provider.peak}")
    print(f"median queue={median(r.queue_ms for r in completed):.1f} ms")
    print(f"median total={median(r.latency_ms for r in completed):.1f} ms")
    assert len(completed) == 32 and provider.peak == 8 and provider.active == 0
    assert all(0 <= r.queue_ms <= r.latency_ms for r in completed)


if __name__ == "__main__":
    asyncio.run(main())
