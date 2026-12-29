"""Client-side streaming measurements shared by four local inference servers."""

import asyncio
from hashlib import sha256
import json
from math import ceil
from statistics import median
from time import perf_counter


def prompts(tokenizer, length, count):
    """Unique first tokens prevent automatic server prompt reuse across trials."""
    suffix = "\nWrite a numbered list of 100 animals.\n1. Lion\n2. Tiger\n3."
    tail = tokenizer.encode(suffix, add_special_tokens=False)
    if length < len(tail) + 1:
        raise ValueError("increase prompt length to fit the fixed generation cue")
    context = " The forest is home to birds, mammals, insects and many other species."
    body = tokenizer.encode(context, add_special_tokens=False)
    fill = (body * (1 + length // len(body)))[:length - len(tail) - 1]
    if fill:  # Keep final punctuation from merging with the newline in the cue.
        fill[-1], = tokenizer.encode(" animals", add_special_tokens=False)
    result = []
    for token in range(tokenizer.vocab_size):
        label = tokenizer.decode([token])
        if not label.isalpha() or not label.isascii():
            continue
        ids = [token, *fill, *tail]
        text = tokenizer.decode(ids)
        if tokenizer.encode(text, add_special_tokens=False) == ids:
            result.append(text)
            if len(result) == count:
                return result
    raise ValueError("insufficient unique first tokens")


def payload(engine, prompt, steps):
    if engine == "ollama":
        return "/api/generate", dict(model="ie-bench", prompt=prompt, stream=True, raw=True,
                                     options=dict(temperature=0, num_predict=steps, repeat_penalty=1.0))
    body = dict(model="default_model" if engine == "mlx" else "local",
                prompt=prompt, stream=True, temperature=0, max_tokens=steps,
                stream_options={"include_usage": True})
    if engine == "llama":
        body["cache_prompt"] = False
    return "/v1/completions", body


async def measure(client, engine, prompt, length, steps):
    path, body = payload(engine, prompt, steps)
    started = perf_counter()
    first = usage = None
    finished = False
    parts = []
    async with client.post(path, json=body) as response:
        if response.status != 200:
            raise RuntimeError(f"{engine} HTTP {response.status}: {(await response.text())[:300]}")
        async for line in response.content:
            line = line.strip()
            if not line or line.startswith(b":"):
                continue
            if engine == "ollama":
                item = json.loads(line)
                chunk = item.get("response", "")
                if item.get("done"):
                    usage = (item.get("prompt_eval_count"), item.get("eval_count"))
                    finished = True
            else:
                if not line.startswith(b"data:"):
                    raise ValueError("invalid SSE frame")
                data = line[5:].strip()
                if data == b"[DONE]":
                    finished = True
                    break
                item = json.loads(data)
                choices = item.get("choices") or []
                chunk = choices[0].get("text", "") if choices else ""
                if counts := item.get("usage"):
                    if (counts.get("prompt_tokens_details") or {}).get("cached_tokens", 0):
                        raise ValueError("unexpected prefix reuse")
                    usage = counts.get("prompt_tokens"), counts.get("completion_tokens")
            if item.get("error"):
                raise RuntimeError(str(item["error"])[:300])
            if chunk:
                if first is None:
                    first = perf_counter()
                parts.append(chunk)
            if finished:
                break
    end = perf_counter()
    if not finished or first is None or usage != (length, steps):
        raise ValueError(f"{engine}: expected complete {length}/{steps} stream, got {usage}, "
                         f"finished={finished}, text={bool(parts)}")
    text = "".join(parts)
    return dict(first_text_ms=(first - started) * 1000, latency_ms=(end - started) * 1000,
                output_sha256=sha256(text.encode()).hexdigest(),
                without_initial_space_sha256=sha256(text.removeprefix(" ").encode()).hexdigest())


def summarize(rounds, steps):
    samples = [sample for row in rounds for sample in row["requests"]]
    result = {"requests": len(samples), "output_tps": median(
        len(row["requests"]) * steps / row["seconds"] for row in rounds)}
    for key in ("first_text_ms", "latency_ms"):
        values = sorted(sample[key] for sample in samples)
        result[key] = dict(median=median(values), p95=values[ceil(.95 * len(values)) - 1])
    return result


async def scenario(client, engine, texts, length, steps, concurrency, repeats):
    trials = []
    for index in range(repeats + 1):
        batch = texts[index * concurrency:(index + 1) * concurrency]
        if len(batch) != concurrency:
            raise ValueError("incomplete workload")
        start = perf_counter()
        requests = await asyncio.gather(*(measure(client, engine, text, length, steps)
                                          for text in batch))
        elapsed = perf_counter() - start
        if index:
            trials.append(dict(seconds=elapsed, requests=requests))
    return dict(summary=summarize(trials, steps), trials=trials)


def comparison(report, baseline=None):
    """Validate paired workloads before comparing throughput and output hashes."""
    if baseline:
        for key in ("schema", "chip", "length", "steps", "prompts_sha256", "repeats", "concurrency"):
            if baseline[key] != report[key]:
                raise ValueError(f"baseline mismatch for {key}")
        for key, value in report["artifacts_sha256"].items():
            if baseline["artifacts_sha256"].get(key) != value:
                raise ValueError(f"baseline weights differ for {key}")

    def signatures(case, key):
        return [request[key] for trial in case["trials"] for request in trial["requests"]]

    engines = report["engines"]
    for count in map(str, report["concurrency"]):
        for name, engine in engines.items():
            case = engine["cases"][count]
            trials = case["trials"]
            if (len(trials) != report["repeats"]
                    or any(len(t["requests"]) != int(count) for t in trials)):
                raise ValueError(f"incomplete trials for {name}")
            stats = summarize(trials, report["steps"])
            row = dict(engine=name, concurrency=int(count), **stats)
            if "native" in engines:
                reference = engines["native"]["cases"][count]
                for key in ("output_sha256", "without_initial_space_sha256"):
                    row[key] = sum(x == y for x, y in zip(signatures(reference, key),
                                                           signatures(case, key), strict=True))
            if baseline:
                if name not in baseline["engines"]:
                    raise ValueError(f"missing baseline for {name}")
                previous = baseline["engines"][name]["cases"][count]
                old = summarize(previous["trials"], baseline["steps"])
                row["change_pct"] = 100 * (stats["output_tps"] / old["output_tps"] - 1)
            yield row
