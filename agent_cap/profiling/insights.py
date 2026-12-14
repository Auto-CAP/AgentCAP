"""Is a self-hosted agent team memory-bound? The evidence, from AgentCAP results.

The claim (docs/metrics.md section 6): the GPU of a self-hosted agent team is
mostly idle, yet how many tasks it serves, and so the cost per task, is set by
the KV cache the agents need kept while they wait for tools; a team multiplies
that need. Three pieces of evidence and a conclusion:

1. compute is idle: GPU duty cycle, engine busy fraction, MFU;
2. memory fills first: KV-cache usage, preemptions, prefix-cache hit rate and
   recomputed prefill (from the engine's /metrics, ``engine_metrics.jsonl``);
3. a team needs more KV: KV demand per task (context tokens x time held), the
   part held while waiting for tools, and the job's peak demand against the
   engine's KV capacity;
4. conclusion: GPU-hours per solved task, against the single agent.

Inputs: ``results.jsonl`` (request times and tokens in ``turn_stats``), and
optionally ``engine_metrics.jsonl`` and ``kernels_summary.json`` beside it.
Job-level values are ratios of sums over tasks, so long tasks weigh more, as
they do on the hardware.
"""

from __future__ import annotations

import json
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

from agent_cap.profiling.attribute import merge, request_timings


def _ratio(a: Optional[float], b: Optional[float], digits: int = 4) -> Optional[float]:
    return round(a / b, digits) if a is not None and b else None


def _requests(row: Mapping[str, Any]) -> List[Dict[str, Any]]:
    """The row's timed requests: role, start/end (ms), tokens (proxy times when metered)."""
    out = []
    for timing, target in request_timings(row)[0]:
        start, latency = timing.get("start_ms"), float(timing.get("latency_s") or 0.0)
        if not start or latency <= 0:
            continue
        out.append({
            "role": str(target.get("role") or timing.get("role") or "agent"),
            "start": float(start),
            "end": float(start) + latency * 1000.0,
            "input": int(timing.get("input_tokens") or 0),
            "cached": int(timing.get("cached_tokens") or 0),
            "output": int(timing.get("output_tokens") or 0),
        })
    return out


def _intervals_ms(row: Mapping[str, Any]) -> List[tuple]:
    return [(r["start"], r["end"]) for r in _requests(row)]


def _task_mode(row: Mapping[str, Any]) -> bool:
    card = row.get("agentcard") or {}
    return bool((card.get("kernel_window") or {}).get("started")) and bool(card.get("kernels"))


def kv_holds(row: Mapping[str, Any]) -> List[Tuple[str, float, float, int, bool]]:
    """KV demand of one task as intervals: (role, from_ms, to_ms, context tokens, waiting).

    An agent (one role) needs its context, ``input + output`` tokens of its
    latest request, kept from that request's start until its next request
    starts, so that the next call does not recompute it. The part between a
    request's end and the next start is time spent waiting (tools, other
    agents). After its last request the agent needs nothing kept.
    """
    by_role: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    for r in _requests(row):
        by_role[r["role"]].append(r)
    holds = []
    for role, reqs in by_role.items():
        reqs.sort(key=lambda r: r["start"])
        for i, r in enumerate(reqs):
            ctx = r["input"] + r["output"]
            if i + 1 < len(reqs):
                nxt = reqs[i + 1]["start"]
                holds.append((role, r["start"], min(r["end"], nxt), ctx, False))
                if nxt > r["end"]:
                    holds.append((role, r["end"], nxt, ctx, True))
            else:
                holds.append((role, r["start"], r["end"], ctx, False))
    return holds


def kv_demand(row: Mapping[str, Any]) -> Dict[str, Any]:
    """KV demand of one task in token-seconds, in total, while waiting, and per role."""
    total = waiting = 0.0
    roles: Dict[str, Dict[str, float]] = defaultdict(lambda: defaultdict(float))
    peak = 0
    for role, a, b, ctx, wait in kv_holds(row):
        ts = ctx * max(0.0, b - a) / 1000.0
        total += ts
        roles[role]["token_s"] += ts
        if wait:
            waiting += ts
            roles[role]["waiting_token_s"] += ts
        peak = max(peak, ctx)
    return {"token_s": total, "waiting_token_s": waiting, "peak_context": peak,
            "by_role": {r: dict(v) for r, v in roles.items()}}


def demand_curve(rows: Sequence[Mapping[str, Any]], capacity_tokens: Optional[int] = None) -> Dict[str, Any]:
    """KV demand of all tasks together over time: peak, time-weighted mean, time above capacity."""
    events: List[Tuple[float, int]] = []
    for row in rows:
        for _, a, b, ctx, _ in kv_holds(row):
            if b > a:
                events += [(a, ctx), (b, -ctx)]
    if not events:
        return {}
    events.sort()
    level = peak = 0
    area = over = 0.0
    t0, last = events[0][0], events[0][0]
    for t, d in events:
        area += level * (t - last)
        if capacity_tokens and level > capacity_tokens:
            over += t - last
        last = t
        level += d
        peak = max(peak, level)
    span = last - t0
    out = {"peak_tokens": peak, "mean_tokens": round(area / span) if span else None}
    if capacity_tokens:
        out.update(capacity_tokens=capacity_tokens, peak_over_capacity=round(peak / capacity_tokens, 3),
                   time_over_capacity=round(over / span, 4) if span else None)
    return out


def task_metrics(row: Mapping[str, Any]) -> Dict[str, Any]:
    """Per-task wall-clock values: request duty, parallelism, GPU duty (task mode)."""
    iv = _intervals_ms(row)
    union_ms = sum(b - a for a, b in merge(iv))
    sum_ms = sum(b - a for a, b in iv)
    e2e_ms = float(row.get("e2e_latency_s") or 0.0) * 1000.0
    if e2e_ms < union_ms:  # no end-to-end time: the requests' span
        e2e_ms = (max(b for _, b in iv) - min(a for a, _ in iv)) if iv else 0.0
    k = (row.get("agentcard") or {}).get("kernels") or {}
    return {
        "request_duty": _ratio(union_ms, e2e_ms),
        "parallelism": _ratio(sum_ms, union_ms, 2),
        "gpu_duty": _ratio(k.get("gpu_busy_s") or 0.0, k.get("window_s") or 0.0) if _task_mode(row) else None,
    }


def job_metrics(
    rows: Sequence[Mapping[str, Any]],
    *,
    wall_time_s: Optional[float] = None,
    gpus: Optional[int] = None,
    engine: Optional[Mapping[str, Any]] = None,
    kv_capacity_tokens: Optional[int] = None,
    kv_bytes_per_token: Optional[float] = None,
) -> Dict[str, Any]:
    """The evidence for one job (one configuration at one concurrency)."""
    engine = dict(engine or {})
    tok: Dict[str, Dict[str, int]] = defaultdict(lambda: defaultdict(int))
    union_ms = sum_ms = e2e_ms = 0.0
    busy = window = 0.0
    kern: Dict[str, Dict[str, float]] = defaultdict(lambda: defaultdict(float))
    shared = kernel_total = kernel_task_mode = 0.0
    kv_total = kv_wait = 0.0
    kv_role: Dict[str, Dict[str, float]] = defaultdict(lambda: defaultdict(float))
    passed = 0
    for row in rows:
        passed += bool(row.get("eval_passed"))
        reqs = _requests(row)
        for r in reqs:
            tok[r["role"]]["input_tokens"] += r["input"]
            tok[r["role"]]["cached_tokens"] += r["cached"]
            tok[r["role"]]["output_tokens"] += r["output"]
            tok[r["role"]]["requests"] += 1
        iv = [(r["start"], r["end"]) for r in reqs]
        u = sum(b - a for a, b in merge(iv))
        union_ms += u
        sum_ms += sum(b - a for a, b in iv)
        e = float(row.get("e2e_latency_s") or 0.0) * 1000.0
        e2e_ms += e if e >= u else ((max(b for _, b in iv) - min(a for a, _ in iv)) if iv else 0.0)
        d = kv_demand(row)
        kv_total += d["token_s"]
        kv_wait += d["waiting_token_s"]
        for role, v in d["by_role"].items():
            for key, val in v.items():
                kv_role[role][key] += val
        k = (row.get("agentcard") or {}).get("kernels") or {}
        if not k:
            continue
        shared += float(k.get("shared_s") or 0.0)
        kernel_total += float(k.get("kernel_time_s") or 0.0)
        for role, v in (k.get("by_role") or {}).items():
            kern[role]["kernel"] += float(v.get("kernel_time_s") or 0.0)
            kern[role]["prefill"] += float(v.get("prefill_s") or 0.0)
        if _task_mode(row):
            busy += float(k.get("gpu_busy_s") or 0.0)
            window += float(k.get("window_s") or 0.0)
            kernel_task_mode += float(k.get("kernel_time_s") or 0.0)

    n = len(rows)
    roles = sorted(set(tok) | set(kern) | set(kv_role))
    all_in = sum(t["input_tokens"] for t in tok.values())
    all_cached = sum(t["cached_tokens"] for t in tok.values())
    all_out = sum(t["output_tokens"] for t in tok.values())
    prefill_total = sum(v["prefill"] for v in kern.values())
    reserved_h = wall_time_s * gpus / 3600.0 if wall_time_s and gpus else None
    capacity = kv_capacity_tokens or engine.get("kv_capacity_tokens")
    gb = (lambda token_s: round(token_s * kv_bytes_per_token / 1e9, 1)) if kv_bytes_per_token else (lambda _: None)
    recompute = engine.get("prefill_tokens_computed")
    return {
        "tasks": n,
        "passed": passed,
        "accuracy": _ratio(passed, n),
        # Evidence 1: compute is idle
        "gpu_duty": _ratio(busy, window),
        "request_duty": _ratio(union_ms, e2e_ms),
        "engine_busy_fraction": engine.get("engine_busy_fraction"),
        "mfu": engine.get("mfu"),
        "achieved_tflops_per_gpu": engine.get("achieved_tflops_per_gpu"),
        "mbu": engine.get("mbu"),
        # Evidence 2: memory fills first
        "kv_usage_mean": engine.get("kv_usage_mean"),
        "kv_usage_p95": engine.get("kv_usage_p95"),
        "kv_full_fraction": engine.get("kv_full_fraction"),
        "preemptions_per_task": _ratio(engine.get("preemptions"), n, 2),
        "engine_prefix_hit_rate": engine.get("prefix_hit_rate"),
        "cache_hit": _ratio(all_cached, all_in),
        "recomputed_prefill_per_solved": _ratio(recompute, passed, 0),
        "waiting_requests_mean": engine.get("waiting_mean"),
        # Evidence 3: a team needs more KV
        "kv_token_s_per_task": _ratio(kv_total, n, 0),
        "kv_gb_s_per_task": gb(kv_total / n) if n else None,
        "kv_waiting_share": _ratio(kv_wait, kv_total),
        "kv_demand": demand_curve(rows, capacity),
        "io_ratio": _ratio(all_in, all_out, 1),
        # Conclusion: cost per solved task
        "gpu_hours_per_solved": _ratio(reserved_h, passed) if reserved_h is not None else None,
        "solved_per_gpu_hour": _ratio(passed, reserved_h, 2) if reserved_h else None,
        "tasks_per_gpu_hour": _ratio(n, reserved_h, 2) if reserved_h else None,
        "busy_gpu_hours_per_solved": _ratio(kernel_task_mode / 3600.0, passed, 6) if kernel_task_mode else None,
        "gpu_hours_per_task": _ratio(reserved_h, n, 6) if reserved_h is not None else None,
        "tokens_per_task": _ratio(all_in + all_out, n, 0),
        # Not part of the claim (docs/metrics.md, appendix to section 6)
        "prefill_share": _ratio(prefill_total, kernel_total),
        "parallelism": _ratio(sum_ms, union_ms, 2),
        "shared_fraction": _ratio(shared, kernel_total),
        "by_role": {
            role: {
                "requests": tok[role]["requests"],
                "cache_hit": _ratio(tok[role]["cached_tokens"], tok[role]["input_tokens"]),
                "io_ratio": _ratio(tok[role]["input_tokens"], tok[role]["output_tokens"], 1),
                "kv_token_s_per_task": _ratio(kv_role[role]["token_s"], n, 0),
                "kv_share": _ratio(kv_role[role]["token_s"], kv_total),
                "kv_waiting_share": _ratio(kv_role[role]["waiting_token_s"], kv_role[role]["token_s"]),
                "gpu_share": _ratio(kern[role]["kernel"], kernel_total) if role in kern else None,
                "prefill_share": _ratio(kern[role]["prefill"], kern[role]["kernel"]) if role in kern else None,
            }
            for role in roles
        },
        "inputs": {"wall_time_s": wall_time_s, "gpus": gpus, "kv_capacity_tokens": capacity,
                   "kv_bytes_per_token": kv_bytes_per_token, "engine_samples": engine.get("samples")},
    }


def compare(team: Mapping[str, Any], baseline: Mapping[str, Any]) -> Dict[str, Any]:
    """A team against the single agent on the same tasks and hardware."""
    def rel(key: str) -> Optional[float]:
        a, b = team.get(key), baseline.get(key)
        return round(a / b - 1.0, 4) if a is not None and b else None

    acc_t, acc_b = team.get("accuracy"), baseline.get("accuracy")
    return {
        "accuracy_delta": round(acc_t - acc_b, 4) if acc_t is not None and acc_b is not None else None,
        "kv_token_s_per_task_change": rel("kv_token_s_per_task"),
        "gpu_hours_per_task_overhead": rel("gpu_hours_per_task"),
        "tokens_per_task_overhead": rel("tokens_per_task"),
        "gpu_hours_per_solved_change": rel("gpu_hours_per_solved"),
    }


# --------------------------------------------------------------------------- #
# Reading a results directory
# --------------------------------------------------------------------------- #

def load_rows(results: Path) -> List[Dict[str, Any]]:
    return [json.loads(line) for line in Path(results).read_text(encoding="utf-8").splitlines() if line.strip()]


def wall_time_from_teas(results: Path) -> Optional[float]:
    """Job wall time (s) from the TEAS metrics file next to results.jsonl."""
    for path in reversed(sorted(Path(results).parent.glob("metrics_*.json"))):
        try:
            return float(json.loads(path.read_text(encoding="utf-8"))["performance"]["total_wall_time_min"]) * 60.0
        except (OSError, ValueError, KeyError, TypeError):
            continue
    return None


def gpus_from_summary(results: Path) -> Optional[int]:
    try:
        devices = json.loads((Path(results).parent / "kernels_summary.json").read_text(encoding="utf-8")).get("devices")
    except (OSError, ValueError):
        return None
    return len(devices or []) or None


def job_from_results(
    results: Path,
    *,
    gpus: Optional[int] = None,
    wall_time_s: Optional[float] = None,
    peak_tflops: Optional[float] = None,
    peak_tbps: Optional[float] = None,
    kv_capacity_tokens: Optional[int] = None,
    kv_bytes_per_token: Optional[float] = None,
) -> Dict[str, Any]:
    from agent_cap.profiling.engine_metrics import load_samples, summarize

    results = Path(results)
    gpus = gpus or gpus_from_summary(results)
    samples = load_samples(results.parent / "engine_metrics.jsonl")
    engine = summarize(samples, gpus=gpus, peak_tflops=peak_tflops, peak_tbps=peak_tbps) if samples else {}
    job = job_metrics(
        load_rows(results),
        wall_time_s=wall_time_s if wall_time_s is not None else wall_time_from_teas(results),
        gpus=gpus, engine=engine, kv_capacity_tokens=kv_capacity_tokens, kv_bytes_per_token=kv_bytes_per_token,
    )
    job["engine"] = engine
    return job


def _fmt(v: Any, kind: str = "") -> str:
    if v is None:
        return "-"
    if kind == "pct":
        return f"{v:.1%}"
    if kind == "int":
        return f"{v:,.0f}"
    return f"{v:g}" if isinstance(v, (int, float)) else str(v)


REPORT = [
    ("accuracy", "accuracy", "pct"),
    ("1. Compute is idle", None, ""),
    ("   GPU duty cycle (task mode)", "gpu_duty", "pct"),
    ("   request duty", "request_duty", "pct"),
    ("   engine busy (requests running)", "engine_busy_fraction", "pct"),
    ("   MFU", "mfu", "pct"),
    ("   achieved TFLOPS per GPU", "achieved_tflops_per_gpu", ""),
    ("2. Memory fills first", None, ""),
    ("   KV-cache usage, mean", "kv_usage_mean", "pct"),
    ("   KV-cache usage, p95", "kv_usage_p95", "pct"),
    ("   time with KV cache >= 95% full", "kv_full_fraction", "pct"),
    ("   preemptions per task", "preemptions_per_task", ""),
    ("   prefix-cache hit rate (engine)", "engine_prefix_hit_rate", "pct"),
    ("   recomputed prefill tokens / solved", "recomputed_prefill_per_solved", "int"),
    ("3. A team needs more KV", None, ""),
    ("   KV demand per task (token-s)", "kv_token_s_per_task", "int"),
    ("   KV demand per task (GB-s)", "kv_gb_s_per_task", ""),
    ("   of which while waiting", "kv_waiting_share", "pct"),
    ("   input:output tokens", "io_ratio", ""),
    ("Conclusion", None, ""),
    ("   GPU-hours per solved task", "gpu_hours_per_solved", ""),
    ("   solved tasks per GPU-hour", "solved_per_gpu_hour", ""),
    ("   tokens per task", "tokens_per_task", "int"),
]


def format_report(job: Mapping[str, Any], base: Optional[Mapping[str, Any]] = None,
                  cmp: Optional[Mapping[str, Any]] = None) -> str:
    cols = [("this job", job)] + ([("baseline", base)] if base else [])
    lines = [f"{'':38s}" + "".join(f"{name:>14s}" for name, _ in cols)]
    for label, key, kind in REPORT:
        if key is None:
            lines.append(label)
            continue
        lines.append(f"{label:38s}" + "".join(f"{_fmt(d.get(key), kind):>14s}" for _, d in cols))
    for name, d in cols:
        demand = d.get("kv_demand") or {}
        if demand.get("capacity_tokens"):
            lines.append(f"   {name}: peak KV demand {demand['peak_tokens']:,} tokens = "
                         f"{demand['peak_over_capacity']:.2f}x capacity; above capacity "
                         f"{demand['time_over_capacity']:.1%} of the time")
    lines.append("per role (this job): requests, KV share, KV waiting share, cache hit, input:output")
    for role, v in job["by_role"].items():
        lines.append(f"  {role:16s} {v['requests']:>6d} {_fmt(v['kv_share'], 'pct'):>8s} "
                     f"{_fmt(v['kv_waiting_share'], 'pct'):>8s} {_fmt(v['cache_hit'], 'pct'):>8s} {_fmt(v['io_ratio']):>8s}")
    if cmp:
        d = cmp.get("accuracy_delta")
        parts = [f"accuracy {d * 100:+.1f} pp" if d is not None else "accuracy -"]
        for key, label in (("kv_token_s_per_task_change", "KV demand per task"),
                           ("gpu_hours_per_task_overhead", "GPU-hours per task"),
                           ("tokens_per_task_overhead", "tokens per task"),
                           ("gpu_hours_per_solved_change", "GPU-hours per solved task")):
            v = cmp.get(key)
            parts.append(f"{label} {v:+.0%}" if v is not None else f"{label} -")
        lines.append("this job vs baseline: " + "; ".join(parts))
    return "\n".join(lines)


__all__ = ["compare", "demand_curve", "format_report", "job_from_results", "job_metrics", "kv_demand",
           "kv_holds", "load_rows", "task_metrics"]
