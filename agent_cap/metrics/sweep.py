"""Concurrency sweep: where does throughput stop growing, and what is full at that point?

Given the results of one configuration (e.g. a single agent, or a team of 2) run
at increasing ``--concurrency``, this finds the **saturation point**: the lowest
concurrency whose tasks per GPU-hour reach 90% of the configuration's best. At
that point it reads what is exhausted and gives a verdict:

* **memory-bound**: KV cache p95 usage >= 0.9 (or preemptions occur) while MFU
  is below 0.5 (or, without MFU, the engine still has idle time);
* **compute-bound**: MFU >= 0.5 and KV cache p95 usage < 0.9;
* **bound elsewhere**: neither, i.e. throughput stops growing with memory and
  compute to spare (tools, sandbox CPU/memory, the harness);
* **not saturated**: throughput still grows at the highest concurrency run.

The thresholds are choices, reported with the numbers so they can be checked.
See docs/metrics.md section 5.
"""

from __future__ import annotations

import csv
import re
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

from agent_cap.metrics.team import job_from_results

COLUMNS = [
    "config", "concurrency", "tasks", "accuracy", "tasks_per_gpu_hour", "solved_per_gpu_hour",
    "gpu_hours_per_solved", "tokens_per_task", "request_duty", "engine_busy_fraction", "mfu", "achieved_tflops_per_gpu",
    "kv_usage_p95", "kv_full_fraction", "preemptions_per_task", "engine_prefix_hit_rate",
    "recomputed_prefill_per_solved", "kv_token_s_per_task", "kv_token_s_per_solved", "kv_waiting_share",
    "kv_waiting_agents_share", "parallelism", "resume_hit", "recomputed_after_wait_per_task",
    "peak_over_capacity", "time_over_capacity",
]
_NAME = re.compile(r"^(?:sweep-)?(?P<config>.+?)-c(?P<c>\d+)(?:-|$)")


def label(results: Path) -> tuple:
    """(config, concurrency) from a job directory named like ``sweep-<config>-c<N>-<stamp>``."""
    m = _NAME.match(Path(results).parent.name)
    return (m.group("config"), int(m.group("c"))) if m else (Path(results).parent.name, None)


def sweep_rows(results: Sequence[Path], **opts: Any) -> List[Dict[str, Any]]:
    rows = []
    for path in results:
        config, conc = label(path)
        job = job_from_results(Path(path), **opts)
        demand = job.get("kv_demand") or {}
        row = {"config": config, "concurrency": conc, **{k: job.get(k) for k in COLUMNS if k in job},
               "peak_over_capacity": demand.get("peak_over_capacity"),
               "time_over_capacity": demand.get("time_over_capacity"),
               "resume_hit": (job.get("cache_reuse") or {}).get("resume_hit"),
               "recomputed_after_wait_per_task": (job.get("cache_reuse") or {}).get("recomputed_after_wait_per_task"),
               "by_role": job.get("by_role") or {}}
        rows.append(row)
    rows.sort(key=lambda r: (r["config"], r["concurrency"] if r["concurrency"] is not None else 1 << 30))
    return rows


def verdict(rows: Sequence[Dict[str, Any]]) -> Dict[str, Dict[str, Any]]:
    """Saturation point and what limits it, per configuration."""
    by_cfg: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    for r in rows:
        if r.get("tasks_per_gpu_hour") is not None and r.get("concurrency") is not None:
            by_cfg[r["config"]].append(r)
    out = {}
    for cfg, rs in by_cfg.items():
        best = max(r["tasks_per_gpu_hour"] for r in rs)
        sat = min((r for r in rs if r["tasks_per_gpu_hour"] >= 0.9 * best), key=lambda r: r["concurrency"])
        kv, mfu = sat.get("kv_usage_p95"), sat.get("mfu")
        idle = sat.get("engine_busy_fraction")
        memory_full = (kv is not None and kv >= 0.9) or bool(sat.get("preemptions_per_task"))
        compute_spare = (mfu < 0.5) if mfu is not None else (idle is not None and idle < 0.95)
        top = max(r["concurrency"] for r in rs)
        if sat["concurrency"] == top and len(rs) > 1:
            kind = "not saturated: throughput still grows at the highest concurrency; run higher"
        elif memory_full and compute_spare:
            kind = "memory-bound"
        elif mfu is not None and mfu >= 0.5 and not memory_full:
            kind = "compute-bound"
        elif kv is None and mfu is None:
            kind = "unknown (no engine metrics)"
        else:
            kind = "bound elsewhere"
        out[cfg] = {"saturation_concurrency": sat["concurrency"], "tasks_per_gpu_hour": sat["tasks_per_gpu_hour"],
                    "kv_usage_p95": kv, "preemptions_per_task": sat.get("preemptions_per_task"), "mfu": mfu,
                    "engine_busy_fraction": idle, "verdict": kind,
                    "max_concurrency_run": top}
    return out


def write_csv(rows: Sequence[Dict[str, Any]], path: Path) -> Path:
    path = Path(path)
    with path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=COLUMNS, extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)
    return path


def format_sweep(rows: Sequence[Dict[str, Any]], verdicts: Dict[str, Dict[str, Any]]) -> str:
    def f(v: Any, pct: bool = False) -> str:
        if v is None:
            return "-"
        return f"{v:.0%}" if pct else f"{v:g}"

    head = f"{'config':12s} {'c':>3s} {'acc':>5s} {'tasks/GPU-h':>11s} {'GPU-h/solved':>12s} {'KV p95':>7s} " \
           f"{'preempt/task':>12s} {'prefix hit':>10s} {'MFU':>5s} {'KV demand/cap':>13s}"
    lines = [head]
    for r in rows:
        lines.append(f"{r['config']:12s} {f(r['concurrency']):>3s} {f(r.get('accuracy'), True):>5s} "
                     f"{f(r.get('tasks_per_gpu_hour')):>11s} {f(r.get('gpu_hours_per_solved')):>12s} "
                     f"{f(r.get('kv_usage_p95'), True):>7s} {f(r.get('preemptions_per_task')):>12s} "
                     f"{f(r.get('engine_prefix_hit_rate'), True):>10s} {f(r.get('mfu'), True):>5s} "
                     f"{f(r.get('peak_over_capacity')):>13s}")
    for cfg, v in verdicts.items():
        lines.append(f"{cfg}: 90% of best throughput at concurrency {v['saturation_concurrency']} "
                     f"(highest run {v['max_concurrency_run']}); there KV p95 {f(v['kv_usage_p95'], True)}, "
                     f"preemptions/task {f(v['preemptions_per_task'])}, MFU {f(v['mfu'], True)} -> {v['verdict']}")
    return "\n".join(lines)


__all__ = ["COLUMNS", "format_sweep", "label", "sweep_rows", "verdict", "write_csv"]
