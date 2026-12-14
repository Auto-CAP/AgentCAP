"""Five multi-agent metrics that tie an agent team's behaviour to hardware.

Definitions, what each one decides and the references behind them:
docs/metrics.md §6. Inputs are AgentCAP result rows (``results.jsonl``); the GPU
metrics also need ``agentcard.kernels`` (``python -m agent_cap.profiling
attribute``).

Job-level values are ratios of sums over tasks (not means of per-task ratios),
so long tasks weigh more, as they do on the hardware.
"""

from __future__ import annotations

import json
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence

from agent_cap.profiling.attribute import merge, request_timings


def _ratio(a: float, b: float, digits: int = 4) -> Optional[float]:
    return round(a / b, digits) if b else None


def _intervals_ms(row: Mapping[str, Any]) -> List[tuple]:
    out = []
    for timing, _ in request_timings(row)[0]:
        start, latency = timing.get("start_ms"), float(timing.get("latency_s") or 0.0)
        if start and latency > 0:
            out.append((float(start), float(start) + latency * 1000.0))
    return out


def _task_mode(row: Mapping[str, Any]) -> bool:
    card = row.get("agentcard") or {}
    return bool((card.get("kernel_window") or {}).get("started")) and bool(card.get("kernels"))


def task_metrics(row: Mapping[str, Any]) -> Dict[str, Any]:
    """Per-task values of the wall-clock metrics (1 and 5 of docs/metrics.md §6)."""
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
) -> Dict[str, Any]:
    """The five metrics for one job (one configuration: e.g. single agent, or a 2-teammate team)."""
    tok: Dict[str, Dict[str, int]] = defaultdict(lambda: defaultdict(int))
    union_ms = sum_ms = e2e_ms = 0.0
    busy = window = 0.0
    kern: Dict[str, Dict[str, float]] = defaultdict(lambda: defaultdict(float))
    shared = kernel_total = kernel_task_mode = 0.0
    passed = 0
    for row in rows:
        passed += bool(row.get("eval_passed"))
        for timing, target in request_timings(row)[0]:
            role = str(target.get("role") or timing.get("role") or "agent")
            for key in ("input_tokens", "cached_tokens", "output_tokens"):
                tok[role][key] += int(timing.get(key) or 0)
            tok[role]["requests"] += 1
        iv = _intervals_ms(row)
        u = sum(b - a for a, b in merge(iv))
        union_ms += u
        sum_ms += sum(b - a for a, b in iv)
        e = float(row.get("e2e_latency_s") or 0.0) * 1000.0
        e2e_ms += e if e >= u else ((max(b for _, b in iv) - min(a for a, _ in iv)) if iv else 0.0)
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
    roles = sorted(set(tok) | set(kern))
    all_in = sum(t["input_tokens"] for t in tok.values())
    all_cached = sum(t["cached_tokens"] for t in tok.values())
    all_out = sum(t["output_tokens"] for t in tok.values())
    prefill_total = sum(v["prefill"] for v in kern.values())
    reserved_h = wall_time_s * gpus / 3600.0 if wall_time_s and gpus else None
    return {
        "tasks": n,
        "passed": passed,
        "accuracy": _ratio(passed, n),
        # 1. GPU duty cycle
        "gpu_duty": _ratio(busy, window),
        "request_duty": _ratio(union_ms, e2e_ms),
        # 2. prefix-cache hit rate and input:output ratio
        "cache_hit": _ratio(all_cached, all_in),
        "io_ratio": _ratio(all_in, all_out, 1),
        # 3. prefill share of GPU time
        "prefill_share": _ratio(prefill_total, kernel_total),
        # 4. GPU-hours per solved task
        "gpu_hours_per_solved": _ratio(reserved_h, passed) if reserved_h is not None else None,
        "busy_gpu_hours_per_solved": _ratio(kernel_task_mode / 3600.0, passed, 6) if kernel_task_mode else None,
        "tokens_per_task": _ratio(all_in + all_out, n, 0),
        "gpu_hours_per_task": _ratio(reserved_h, n, 6) if reserved_h is not None else None,
        # 5. parallelism and batch sharing
        "parallelism": _ratio(sum_ms, union_ms, 2),
        "shared_fraction": _ratio(shared, kernel_total),
        "by_role": {
            role: {
                "requests": tok[role]["requests"],
                "cache_hit": _ratio(tok[role]["cached_tokens"], tok[role]["input_tokens"]),
                "io_ratio": _ratio(tok[role]["input_tokens"], tok[role]["output_tokens"], 1),
                "gpu_share": _ratio(kern[role]["kernel"], kernel_total) if role in kern else None,
                "prefill_share": _ratio(kern[role]["prefill"], kern[role]["kernel"]) if role in kern else None,
            }
            for role in roles
        },
        "inputs": {"wall_time_s": wall_time_s, "gpus": gpus},
    }


def compare(team: Mapping[str, Any], baseline: Mapping[str, Any]) -> Dict[str, Any]:
    """A team configuration against its single-agent baseline (same tasks, same hardware)."""
    def rel(key: str) -> Optional[float]:
        a, b = team.get(key), baseline.get(key)
        return round(a / b - 1.0, 4) if a is not None and b else None

    acc_t, acc_b = team.get("accuracy"), baseline.get("accuracy")
    return {
        "accuracy_delta": round(acc_t - acc_b, 4) if acc_t is not None and acc_b is not None else None,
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
    files = sorted(Path(results).parent.glob("metrics_*.json"))
    for path in reversed(files):
        try:
            minutes = json.loads(path.read_text(encoding="utf-8"))["performance"]["total_wall_time_min"]
            return float(minutes) * 60.0
        except (OSError, ValueError, KeyError, TypeError):
            continue
    return None


def gpus_from_summary(results: Path) -> Optional[int]:
    path = Path(results).parent / "kernels_summary.json"
    try:
        devices = json.loads(path.read_text(encoding="utf-8")).get("devices") or []
    except (OSError, ValueError):
        return None
    return len(devices) or None


def job_from_results(results: Path, *, gpus: Optional[int] = None, wall_time_s: Optional[float] = None) -> Dict[str, Any]:
    results = Path(results)
    return job_metrics(
        load_rows(results),
        wall_time_s=wall_time_s if wall_time_s is not None else wall_time_from_teas(results),
        gpus=gpus or gpus_from_summary(results),
    )


def _fmt(v: Any, pct: bool = False) -> str:
    if v is None:
        return "-"
    return f"{v:.1%}" if pct else (f"{v:g}" if isinstance(v, (int, float)) else str(v))


def format_report(job: Mapping[str, Any], base: Optional[Mapping[str, Any]] = None,
                  cmp: Optional[Mapping[str, Any]] = None) -> str:
    cols = [("", job)] + ([("baseline", base)] if base else [])
    lines = []
    head = f"{'metric':34s}" + "".join(f"{name or 'this job':>14s}" for name, _ in cols)
    lines.append(head)
    rows = [
        ("accuracy", "accuracy", True),
        ("1. GPU duty cycle", "gpu_duty", True),
        ("   request duty (wall)", "request_duty", True),
        ("2. prefix-cache hit rate", "cache_hit", True),
        ("   input:output tokens", "io_ratio", False),
        ("3. prefill share of GPU time", "prefill_share", True),
        ("4. GPU-hours per solved task", "gpu_hours_per_solved", False),
        ("   busy GPU-hours per solved task", "busy_gpu_hours_per_solved", False),
        ("   tokens per task", "tokens_per_task", False),
        ("5. parallelism (requests in flight)", "parallelism", False),
        ("   shared-batch fraction", "shared_fraction", True),
    ]
    for label, key, pct in rows:
        lines.append(f"{label:34s}" + "".join(f"{_fmt(d.get(key), pct):>14s}" for _, d in cols))
    lines.append("per role (this job): requests, cache hit, input:output, GPU share, prefill share")
    for role, v in job["by_role"].items():
        lines.append(f"  {role:16s} {v['requests']:>6d} {_fmt(v['cache_hit'], True):>8s} {_fmt(v['io_ratio']):>8s} "
                     f"{_fmt(v['gpu_share'], True):>8s} {_fmt(v['prefill_share'], True):>8s}")
    if cmp:
        d = cmp.get("accuracy_delta")
        parts = [f"accuracy {d * 100:+.1f} pp" if d is not None else "accuracy -"]
        for key, label in (("gpu_hours_per_task_overhead", "GPU-hours per task"),
                           ("tokens_per_task_overhead", "tokens per task"),
                           ("gpu_hours_per_solved_change", "GPU-hours per solved task")):
            v = cmp.get(key)
            parts.append(f"{label} {v:+.0%}" if v is not None else f"{label} -")
        lines.append("this job vs baseline: " + "; ".join(parts))
    return "\n".join(lines)


__all__ = ["task_metrics", "job_metrics", "compare", "job_from_results", "format_report", "load_rows"]
