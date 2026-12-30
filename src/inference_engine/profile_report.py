"""Aggregate disjoint native decoder spans. All reported durations use milliseconds."""

from collections import defaultdict
import json
from math import ceil
from pathlib import Path
from statistics import fmean, median


def summarize(report):
    result = {}
    for phase in ("prefill", "decode"):
        rows = [r for r in report["samples"] if r["phase"] == phase]
        if not rows:
            continue
        result[phase] = {}
        for clock in ("host_ms", "device_ms"):
            if clock not in rows[0]["spans"][0]:
                continue
            totals = []
            layers = [defaultdict(float) for _ in range(report["layers"])]
            components = defaultdict(float)
            for row in rows:
                totals.append(sum(span[clock] for span in row["spans"]))
                for span in row["spans"]:
                    cost = span[clock] / len(rows)
                    components[span["name"]] += cost
                    if span["layer"] is not None:
                        layers[span["layer"]][span["name"]] += cost
            result[phase][clock] = dict(
                count=len(rows), mean=fmean(totals), median=median(totals),
                p95=sorted(totals)[ceil(.95 * len(totals)) - 1],
                components=dict(components), layers=[dict(layer) for layer in layers],
            )
    return result


def host_trace(report):
    """Emit Chrome complete events. Device durations have no shared CPU time origin."""
    for step in report["samples"]:
        start = step["start_us"]
        for span in step["spans"]:
            duration = span["host_ms"] * 1000
            yield dict(ph="X", ts=start, dur=duration, pid=1, tid=1, cat=step["phase"],
                       name=span["name"], args=dict(layer=span["layer"], step=step["index"],
                                                   tokens=step["tokens"], batch=step["batch"]))
            start += duration


def export(report, directory):
    """Create a new run directory so captures never overwrite one another."""
    from tempfile import mkdtemp

    root = Path(directory)
    root.mkdir(parents=True, exist_ok=True)
    path = Path(mkdtemp(prefix="profile-", dir=root))
    summary = summarize(report)
    for name, data in (("profile", report), ("summary", summary),
                       ("trace", {"traceEvents": list(host_trace(report))})):
        (path / f"{name}.json").write_text(json.dumps(data, allow_nan=False), encoding="utf-8")
    from inference_engine.profile_html import render

    (path / "index.html").write_text(render(report, summary), encoding="utf-8")
    return path
