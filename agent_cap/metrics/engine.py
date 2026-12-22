"""Sample a vLLM or SGLang engine's /metrics during a run; summarise memory pressure and compute use.

Both expose Prometheus metrics at ``<engine>/metrics``; SGLang only when started
with ``--enable-metrics``. The ones read from vLLM:

=====================================  =========================================================
``vllm:kv_cache_usage_perc``           fraction of KV-cache blocks held by running requests (0-1)
``vllm:num_requests_running/waiting``  requests in the batch / queued
``vllm:num_preemptions``               requests evicted from the batch for lack of KV memory
``vllm:prefix_cache_queries/hits``     prompt tokens looked up in / found in the prefix cache
``vllm:prompt_tokens``                 prompt tokens processed (``prompt_tokens_cached``: of
                                       which served from cache)
``vllm:generation_tokens``             tokens generated
``vllm:estimated_flops_per_gpu``       FLOPs per GPU, with ``--enable-mfu-metrics``
``vllm:estimated_read_bytes_per_gpu``  memory reads per GPU, with ``--enable-mfu-metrics``
``vllm:cache_config_info``             labels ``num_gpu_blocks`` and ``block_size``: KV capacity
=====================================  =========================================================

And from SGLang (names of v1.0.0):

=====================================  =========================================================
``sglang:token_usage``                 fraction of the KV pool held by running requests (0-1)
``sglang:num_running/queue_reqs``      requests in the batch / queued
``sglang:num_retracted_requests``      requests taken out of the batch for lack of KV memory
``sglang:prompt_tokens``               prompt tokens of finished requests
``sglang:cached_tokens``               of which found in the prefix cache, by ``cache_source``
``sglang:generation_tokens``           tokens generated
``sglang:estimated_*_per_gpu``         as in vLLM, with ``--enable-mfu-metrics``
``sglang:max_total_num_tokens``        KV capacity
=====================================  =========================================================

Older vLLM names (``gpu_cache_usage_perc``, ``gpu_prefix_cache_*``) are read too.
Missing metrics are simply absent from the summary.
"""

from __future__ import annotations

import json
import math
import re
import sys
import threading
import time
import urllib.request
from pathlib import Path
from typing import Any, Dict, Iterable, List, Mapping, Optional

from agent_cap.utils.records import quantile, read_jsonl

def engine_root(url: str) -> str:
    """http://host:30000/v1 -> http://host:30000 (/metrics is at the root)."""
    url = url.rstrip("/")
    return url[: -len("/v1")] if url.endswith("/v1") else url


# field -> candidate metric names (first present wins)
FIELDS = {
    "kv_usage": ("vllm:kv_cache_usage_perc", "vllm:gpu_cache_usage_perc", "sglang:token_usage"),
    "running": ("vllm:num_requests_running", "sglang:num_running_reqs"),
    "waiting": ("vllm:num_requests_waiting", "sglang:num_queue_reqs"),
    "preemptions": ("vllm:num_preemptions_total", "vllm:num_preemptions", "sglang:num_retracted_requests_total"),
    "prefix_queries": ("vllm:prefix_cache_queries_total", "vllm:gpu_prefix_cache_queries_total",
                       "sglang:prompt_tokens_total"),
    "prefix_hits": ("vllm:prefix_cache_hits_total", "vllm:gpu_prefix_cache_hits_total", "sglang:cached_tokens_total"),
    "prompt_tokens": ("vllm:prompt_tokens_total", "sglang:prompt_tokens_total"),
    "prompt_tokens_cached": ("vllm:prompt_tokens_cached_total", "sglang:cached_tokens_total"),
    "generation_tokens": ("vllm:generation_tokens_total", "sglang:generation_tokens_total"),
    "flops_per_gpu": ("vllm:estimated_flops_per_gpu_total", "sglang:estimated_flops_per_gpu_total"),
    "read_bytes_per_gpu": ("vllm:estimated_read_bytes_per_gpu_total", "sglang:estimated_read_bytes_per_gpu_total"),
}
AVERAGED = ("kv_usage",)  # fractions: averaged over the engine's series, everything else is summed
COUNTERS = ("preemptions", "prefix_queries", "prefix_hits", "prompt_tokens", "prompt_tokens_cached",
            "generation_tokens", "flops_per_gpu", "read_bytes_per_gpu")
_LINE = re.compile(r'^([A-Za-z_:][A-Za-z0-9_:]*)(\{([^}]*)\})?\s+(\S+)')
_LABEL = re.compile(r'([A-Za-z_][A-Za-z0-9_]*)="((?:[^"\\]|\\.)*)"')


def parse_prometheus(text: str) -> Dict[str, List[tuple]]:
    """name -> [(labels dict, value)] for every sample line."""
    out: Dict[str, List[tuple]] = {}
    for line in text.splitlines():
        if not line or line.startswith("#"):
            continue
        m = _LINE.match(line)
        if not m:
            continue
        try:
            value = float(m.group(4))
        except ValueError:
            continue
        labels = dict(_LABEL.findall(m.group(3) or ""))
        out.setdefault(m.group(1), []).append((labels, value))
    return out


def snapshot(text: str, t_ms: float) -> Dict[str, Any]:
    """One sample: the FIELDS over the engine's series, plus KV capacity."""
    metrics = parse_prometheus(text)
    row: Dict[str, Any] = {"t_ms": round(t_ms, 1)}
    for field, names in FIELDS.items():
        for name in names:
            series = metrics.get(name)
            if series:
                values = [v for _, v in series if not math.isnan(v)]
                if values:
                    row[field] = sum(values) / len(values) if field in AVERAGED else sum(values)
                break
    for labels, _ in metrics.get("vllm:cache_config_info", []):
        try:
            row["kv_capacity_tokens"] = int(labels["num_gpu_blocks"]) * int(labels["block_size"])
            break
        except (KeyError, ValueError):
            continue
    if capacity := metrics.get("sglang:max_total_num_tokens"):
        row["kv_capacity_tokens"] = int(sum(v for _, v in capacity))
    return row


class EngineSampler:
    """Polls ``<engine>/metrics`` every ``interval_s`` in a thread; one JSON line per sample."""

    def __init__(self, url: str, out: Path, interval_s: float = 2.0):
        self.url = engine_root(url) + "/metrics"
        self.out = Path(out)
        self.interval_s = float(interval_s)
        self.samples = 0
        self.errors = 0
        self._stop = threading.Event()
        self._thread: Optional[threading.Thread] = None

    def start(self) -> "EngineSampler":
        self.out.parent.mkdir(parents=True, exist_ok=True)
        self._thread = threading.Thread(target=self._run, name="engine-metrics", daemon=True)
        self._thread.start()
        return self

    def stop(self) -> None:
        self._stop.set()
        if self._thread:
            self._thread.join(timeout=self.interval_s + 10)

    def _run(self) -> None:
        with self.out.open("a", encoding="utf-8") as f:
            while not self._stop.is_set():
                try:
                    with urllib.request.urlopen(self.url, timeout=10) as resp:
                        text = resp.read().decode("utf-8", "replace")
                    f.write(json.dumps(snapshot(text, time.time() * 1000.0)) + "\n")
                    f.flush()
                    self.samples += 1
                except Exception as e:
                    self.errors += 1
                    if self.errors == 1:  # say it while the run can still be fixed
                        print(f"engine metrics: {self.url}: {e} (SGLang serves /metrics only with --enable-metrics)",
                              file=sys.stderr)
                self._stop.wait(self.interval_s)


def load_samples(path: Path) -> List[Dict[str, Any]]:
    path = Path(path)
    if not path.exists():
        return []
    rows, damaged = read_jsonl(path)
    if damaged:  # a sampler killed mid-line; one sample less does not change a time average
        print(f"{path}: skipped {len(damaged)} unreadable line(s), first {damaged[0]}", file=sys.stderr)
    return rows


def _delta(samples: List[Mapping[str, Any]], key: str) -> Optional[float]:
    vals = [s[key] for s in samples if key in s]
    if vals and key not in samples[0]:
        vals.insert(0, 0.0)  # a counter's series appears with its first event, e.g. the first cache hit
    if len(vals) < 2:
        return None
    # counters only go up; a restart resets them, so add the increases
    return sum(max(0.0, b - a) for a, b in zip(vals, vals[1:]))


def summarize(
    samples: List[Mapping[str, Any]],
    *,
    gpus: Optional[int] = None,
    peak_tflops: Optional[float] = None,
    peak_tbps: Optional[float] = None,
    full_threshold: float = 0.95,
) -> Dict[str, Any]:
    """Memory pressure and compute use over the sampled period (see docs/metrics.md section 6).

    KV-cache usage statistics cover the samples with at least one request running.
    """
    if len(samples) < 2:
        return {"samples": len(samples)}
    span_s = (samples[-1]["t_ms"] - samples[0]["t_ms"]) / 1000.0
    busy = [s for s in samples if (s.get("running") or 0) > 0]
    # KV usage while the engine serves: idle stretches (all agents in tools) would dilute it
    kv = [float(s["kv_usage"]) for s in (busy or samples) if "kv_usage" in s]
    out: Dict[str, Any] = {
        "samples": len(samples),
        "span_s": round(span_s, 1),
        "kv_capacity_tokens": next((s["kv_capacity_tokens"] for s in samples if "kv_capacity_tokens" in s), None),
        "kv_usage_mean": round(sum(kv) / len(kv), 4) if kv else None,
        "kv_usage_p95": quantile(kv, 0.95),
        "kv_full_fraction": round(sum(v >= full_threshold for v in kv) / len(kv), 4) if kv else None,
        "running_mean": round(sum(float(s.get("running") or 0) for s in samples) / len(samples), 2),
        "waiting_mean": round(sum(float(s.get("waiting") or 0) for s in samples) / len(samples), 2),
        "engine_busy_fraction": round(len(busy) / len(samples), 4),
    }
    d = {k: _delta(list(samples), k) for k in COUNTERS}
    out["preemptions"] = d["preemptions"]
    if d["prefix_queries"]:
        out["prefix_hit_rate"] = round((d["prefix_hits"] or 0.0) / d["prefix_queries"], 4)
    if d["prompt_tokens"] is not None:
        out["prompt_tokens"] = d["prompt_tokens"]
        cached = d["prompt_tokens_cached"] if d["prompt_tokens_cached"] is not None else d["prefix_hits"]
        if cached is not None:
            out["prefill_tokens_computed"] = max(0.0, d["prompt_tokens"] - cached)
    out["generation_tokens"] = d["generation_tokens"]
    if d["flops_per_gpu"] is not None and span_s > 0:
        tflops = d["flops_per_gpu"] / span_s / 1e12
        out["achieved_tflops_per_gpu"] = round(tflops, 2)
        if peak_tflops:
            out["mfu"] = round(tflops / peak_tflops, 4)
    if d["read_bytes_per_gpu"] is not None and span_s > 0:
        tbps = d["read_bytes_per_gpu"] / span_s / 1e12
        out["achieved_read_tbps_per_gpu"] = round(tbps, 3)
        if peak_tbps:
            out["mbu"] = round(tbps / peak_tbps, 4)
    out["inputs"] = {"gpus": gpus, "peak_tflops": peak_tflops, "peak_tbps": peak_tbps}
    return {k: v for k, v in out.items() if v is not None}


__all__ = ["EngineSampler", "FIELDS", "engine_root", "load_samples", "parse_prometheus", "snapshot", "summarize"]
