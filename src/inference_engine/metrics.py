"""Process-local metrics for one resident engine, with a private Prometheus registry."""

from prometheus_client import CollectorRegistry, Counter, Gauge, Histogram, generate_latest
from prometheus_client.core import CounterMetricFamily, GaugeMetricFamily


class ServingMetrics:
    def __init__(self, provider=None):
        self.registry = CollectorRegistry()
        options = dict(registry=self.registry, namespace="inference")
        self.waiting = Gauge("requests_waiting", "Waiting for an engine slot.", **options)
        self.active = Gauge("requests_active", "Holding an engine slot.", **options)
        self.requests = Counter("requests", "Engine attempts by outcome.", ["outcome"], **options)
        for outcome in ("success", "busy", "shed", "timeout", "cancelled", "invalid", "error"):
            self.requests.labels(outcome)
        self.prompt = Counter("prompt_tokens", "Prompt tokens in completed requests.", **options)
        self.output = Counter("generated_tokens", "Sampled tokens in completed requests.", **options)
        buckets = (.0001, .0005, .001, .002, .005, .01, .02, .05, .1, .2, .5, 1, 2, 5, 10, 30, 60, 120)
        self.queue = Histogram("queue_seconds", "Wait for an acquired engine slot.",
                               buckets=buckets, **options)
        self.duration = Histogram("request_seconds", "Successful engine latency including queue.",
                                  buckets=buckets, **options)
        self.first = Histogram("first_text_seconds", "First nonempty stream delta including queue.",
                               buckets=buckets, **options)
        if getattr(provider, "pool", None) is not None:
            self.registry.register(_Scheduler(provider))

    def completed(self, usage):
        self.prompt.inc(usage.get("prompt_tokens", 0))
        self.output.inc(usage.get("completion_tokens", 0))

    def render(self):
        return generate_latest(self.registry)


class _Scheduler:
    """Read existing host counters at scrape time without synchronizing the GPU."""

    def __init__(self, provider):
        self.provider = provider

    def collect(self):
        p = self.provider
        pool = p.pool
        yield GaugeMetricFamily("inference_kv_pages", "Physical KV pages.", value=pool.count)
        yield GaugeMetricFamily("inference_kv_available_pages", "Free or evictable pages.",
                                value=pool.available)
        yield GaugeMetricFamily("inference_kv_reserved_bytes", "Preallocated KV bytes.",
                                value=pool.reserved_bytes)
        if (graphs := getattr(pool, "graphs", None)) and graphs.stream is not None:
            yield GaugeMetricFamily("inference_cuda_graphs", "Captured decode graphs.", value=len(graphs.shapes))
            yield CounterMetricFamily("inference_cuda_graph_replays", "Replayed decode batches.",
                                      value=graphs.replays)
            yield CounterMetricFamily("inference_cuda_graph_fallbacks", "Eager decode batches.",
                                      value=graphs.fallbacks)
        yield CounterMetricFamily("inference_preemptions", "Decode preemptions.", value=p.preemptions)
        yield CounterMetricFamily("inference_recomputed_tokens", "Replayed tokens.",
                                  value=p.recomputed_tokens)
        if slo := getattr(p, "slo", None):
            for name in ("promotions", "first", "first_misses", "gaps", "gap_misses", "reductions"):
                yield CounterMetricFamily("inference_slo_" + name, "SLO scheduler " + name,
                                          value=getattr(slo, name))
            if hasattr(slo, "discounts"):
                yield CounterMetricFamily("inference_cache_rank_discounts",
                                          "Scheduler rank discounts including repeated queue scans.",
                                          value=slo.discounts)
            if hasattr(slo, "started_by_class"):
                for name, counts in (("first", slo.started_by_class), ("first_misses", slo.missed_by_class)):
                    family = CounterMetricFamily("inference_workload_" + name, "Model first-token " + name,
                                                 labels=["workload"])
                    for label in ("interactive", "prefill", "decode", "bulk"):
                        family.add_metric([label], counts[label])
                    yield family
            if slo.budget is not None:
                yield GaugeMetricFamily("inference_slo_prefill_budget", "Prefill cap during decode.",
                                        value=slo.budget)
        if control := getattr(p, "concurrency", None):
            for name in ("floor", "ceiling", "limit", "lowest"):
                yield GaugeMetricFamily("inference_concurrency_" + name, "Running rows " + name,
                                        value=getattr(control, name))
            yield CounterMetricFamily("inference_concurrency_windows", "Completed decode windows.",
                                      value=control.windows)
            changes = CounterMetricFamily("inference_concurrency_changes", "Running row limit changes.",
                                          labels=["reason"])
            for reason in ("preemption", "kv_pressure", "gap", "recovery"):
                changes.add_metric([reason], control.changes[reason])
            yield changes
        if costs := getattr(p, "scheduling_cost", None):
            for name in ("startup_ms", "context_ms", "lookup_ms", "host_ms", "disk_ms"):
                yield GaugeMetricFamily("inference_calibration_" + name, "Scheduler " + name,
                                        value=getattr(costs, name))
            timing = GaugeMetricFamily("inference_calibration_forward_ms", "Measured median forward time.",
                                       labels=["phase", "batch", "tokens"])
            for phase in ("prefill", "decode"):
                for width, curve in getattr(costs, phase).items():
                    for length, ms in curve.items():
                        timing.add_metric([phase, str(width), str(length)], ms)
            yield timing
        if gate := getattr(p, "admission", None):
            for name, values in (("predictions", gate.class_counts), ("absolute_error_ms", gate.class_errors)):
                counts = CounterMetricFamily("inference_workload_" + name, "First-token " + name,
                                             labels=["workload"])
                for label, value in values.items():
                    counts.add_metric([label], value)
                yield counts
            if sim := gate.simulator:
                for name in ("calls", "fallbacks", "rounds", "packed", "reused", "elapsed_ms", "baseline_error_ms"):
                    yield CounterMetricFamily("inference_simulation_" + name, "Batch preview " + name,
                                              value=getattr(sim, name))
                fractions = GaugeMetricFamily("inference_simulation_output_fraction",
                                              "Learned fraction of the requested output budget.",
                                              labels=["workload"])
                for label, value in sim.fractions.items():
                    fractions.add_metric([label], value)
                yield fractions
            if gate.costs:
                scales = GaugeMetricFamily("inference_calibration_prefill_scale",
                                           "Live single-row prefill adjustment.", labels=["prefix"])
                for cached, scale in gate.prefill_scale.items():
                    scales.add_metric(["hit" if cached else "miss"], scale)
                yield scales
            decisions = CounterMetricFamily("inference_admission_decisions", "Pre-enqueue decisions.",
                                            labels=["action", "reason"])
            for (action, reason), count in gate.decisions.items():
                decisions.add_metric([action, reason], count)
            yield decisions
            for name in ("pages", "prefill_ms", "decode_ms", "last_ttft_ms", "last_wait_ms",
                         "last_margin_ms"):
                yield GaugeMetricFamily("inference_admission_" + name, "Admission " + name,
                                        value=getattr(gate, name))
            for name in ("predictions", "misses", "shadow_hits", "shadow_misses", "absolute_error_ms"):
                yield CounterMetricFamily("inference_admission_" + name, "Admission " + name,
                                          value=getattr(gate, name))
        host = getattr(pool, "host", None)
        if host is not None:
            queue = getattr(host, "transfers", None)
            if queue:
                yield GaugeMetricFamily("inference_cpu_kv_pending_pages", "Pending backup pages.",
                                        value=queue.pending_pages)
                for name in ("submitted", "failed", "stalls", "dropped"):
                    yield CounterMetricFamily(f"inference_cpu_kv_backup_{name}",
                                              f"KV backup {name}.", value=getattr(queue, name))
            if policy := getattr(host, "policy", None):
                if feedback := getattr(policy, "feedback", None):
                    for name in ("prefill_ms", "write_ms", "read_ms", "demand"):
                        yield GaugeMetricFamily(f"inference_cpu_kv_adaptive_{name}",
                                                f"Adaptive KV estimate {name}.", value=getattr(feedback, name))
                    for name in ("probes", "bypassed"):
                        yield CounterMetricFamily(f"inference_cpu_kv_adaptive_{name}",
                                                  f"Adaptive KV {name}.", value=getattr(feedback, name))
                for name in ("skipped_pages", "skipped_snapshots"):
                    yield CounterMetricFamily(f"inference_cpu_kv_{name}", f"Policy {name}.",
                                              value=getattr(policy, name))
            if disk := getattr(host, "disk", None):
                if durable := getattr(disk, "persistent", None):
                    for name in ("recovered", "rejected"):
                        yield GaugeMetricFamily(f"inference_disk_kv_{name}_pages",
                                                f"Disk pages {name} at startup.", value=getattr(durable, name))
                if io := getattr(disk, "queue", None):
                    yield GaugeMetricFamily("inference_disk_kv_pending_pages", "Queued disk pages.",
                                            value=io.pending_pages)
                    for name in ("submitted", "dropped", "failed", "prefetches", "completed", "waits"):
                        yield CounterMetricFamily(f"inference_disk_kv_io_{name}",
                                                  f"Disk queue {name}.", value=getattr(io, name))
                for name, value in (
                    ("capacity_bytes", disk.count * disk.page_bytes),
                    ("prefix_pages", len(disk.prefix.edges)),
                    ("private_pages", disk.private_pages),
                ):
                    yield GaugeMetricFamily(f"inference_disk_kv_{name}", f"Disk KV {name}.", value=value)
                for name, value in (
                    ("pages_written", disk.written), ("pages_read", disk.read), ("hits", disk.hits),
                    ("snapshots", disk.snapshots), ("resumes", disk.resumes),
                    ("errors", disk.errors), ("evictions", disk.prefix.evictions),
                ):
                    yield CounterMetricFamily(f"inference_disk_kv_{name}", f"Disk KV {name}.", value=value)
            yield GaugeMetricFamily("inference_cpu_kv_reserved_bytes", "CPU KV tensor bytes.",
                                    value=host.reserved_bytes)
            yield GaugeMetricFamily("inference_cpu_kv_prefix_pages", "Cached CPU prefix pages.",
                                    value=len(host.prefix.edges))
            yield GaugeMetricFamily("inference_cpu_kv_private_pages", "Preempted CPU pages.",
                                    value=host.count - len(host.free) - len(host.prefix.edges)
                                    - (queue.pending_pages if queue else 0)
                                    - (host.io.read_pages if getattr(host, "io", None) else 0))
            for name, value in (
                ("pages_written", host.written), ("pages_restored", host.restored),
                ("prefix_hits", host.hits), ("evictions", host.prefix.evictions),
                ("snapshots", host.snapshots), ("resumes", host.resumes),
                ("fallbacks", host.fallbacks),
            ):
                yield CounterMetricFamily(f"inference_cpu_kv_{name}", f"CPU KV {name}.", value=value)
        prefix = pool.prefix
        if prefix is not None:
            yield CounterMetricFamily("inference_prefix_promotions", "Jobs moved ahead for prefix reuse.",
                                      value=p.prefix_promotions)
            yield CounterMetricFamily("inference_prefix_lookups", "Prefix lookups.", value=prefix.requests)
            yield CounterMetricFamily("inference_prefix_hits", "Lookups reusing at least one page.",
                                      value=prefix.hits)
            yield CounterMetricFamily("inference_prefix_reused_tokens", "Cached prompt tokens reused.",
                                      value=prefix.reused_tokens)
            yield CounterMetricFamily("inference_prefix_evictions", "Evicted cached pages.",
                                      value=prefix.evictions)
