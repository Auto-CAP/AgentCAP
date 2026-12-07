"""Read GPU kernels from engine traces: Nsight Systems and the PyTorch profiler.

* **nsys**: ``.sqlite`` exports (``nsys export --type sqlite``), or ``.nsys-rep``
  reports, exported on the fly when ``nsys`` is on PATH. Kernels come from
  ``CUPTI_ACTIVITY_KIND_KERNEL`` (demangled names), plus memcpy/memset. Times are
  session-relative; ``TARGET_INFO_SESSION_START_TIME.utcEpochNs`` makes them absolute.
* **torch**: Chrome/Kineto traces (``*.pt.trace.json[.gz]``, as vLLM's torch
  profiler writes one per worker rank). Events with ``cat`` ``kernel``,
  ``gpu_memcpy`` and ``gpu_memset``; ``ts`` is in microseconds, relative to
  ``baseTimeNanoseconds`` when the trace has it.

A trace whose clock cannot be made absolute is read with ``clock="relative"``;
:mod:`agent_cap.profiling.attribute` then aligns it to the request timeline.
"""

from __future__ import annotations

import gzip
import json
import shutil
import sqlite3
import subprocess
from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterable, List, Optional, Tuple

from agent_cap.profiling.kernels import Kernel, categorize

TORCH_PATTERNS = ("*.pt.trace.json", "*.pt.trace.json.gz", "*.trace.json", "*.trace.json.gz")
EPOCH_US_MIN = 1e15  # ~2001-09 in microseconds: larger ts values are epoch-based


@dataclass
class Trace:
    source: str
    backend: str  # "nsys" | "torch"
    clock: str  # "utc" | "relative"
    kernels: List[Kernel] = field(default_factory=list)


def read_nsys_sqlite(path: Path) -> Trace:
    path = Path(path)
    con = sqlite3.connect(f"file:{path}?mode=ro", uri=True)
    try:
        tables = {r[0] for r in con.execute("SELECT name FROM sqlite_master WHERE type='table'")}
        base, clock = 0, "relative"
        if "TARGET_INFO_SESSION_START_TIME" in tables:
            row = con.execute("SELECT utcEpochNs FROM TARGET_INFO_SESSION_START_TIME LIMIT 1").fetchone()
            if row and row[0]:
                base, clock = int(row[0]), "utc"
        kernels: List[Kernel] = []
        if "CUPTI_ACTIVITY_KIND_KERNEL" in tables:
            cols = {r[1] for r in con.execute("PRAGMA table_info(CUPTI_ACTIVITY_KIND_KERNEL)")}
            name_col = "demangledName" if "demangledName" in cols else "shortName"
            query = (
                f"SELECT k.start, k.end, k.deviceId, s.value FROM CUPTI_ACTIVITY_KIND_KERNEL k "
                f"LEFT JOIN StringIds s ON s.id = k.{name_col}"
                if "StringIds" in tables
                else "SELECT start, end, deviceId, NULL FROM CUPTI_ACTIVITY_KIND_KERNEL"
            )
            for start, end, device, name in con.execute(query):
                name = name or "<unnamed kernel>"
                kernels.append(Kernel(base + int(start), base + int(end), int(device or 0), name, categorize(name)))
        for table, cat in (("CUPTI_ACTIVITY_KIND_MEMCPY", "memcpy"), ("CUPTI_ACTIVITY_KIND_MEMSET", "memset")):
            if table in tables:
                for start, end, device in con.execute(f"SELECT start, end, deviceId FROM {table}"):
                    kernels.append(Kernel(base + int(start), base + int(end), int(device or 0), f"[{cat}]", cat))
    finally:
        con.close()
    return Trace(str(path), "nsys", clock, kernels)


def read_torch_trace(path: Path) -> Trace:
    path = Path(path)
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "rt", encoding="utf-8") as f:
        data = json.load(f)
    events = data.get("traceEvents", []) if isinstance(data, dict) else data
    base = data.get("baseTimeNanoseconds") if isinstance(data, dict) else None
    gpu = [e for e in events if isinstance(e, dict) and e.get("cat") in ("kernel", "gpu_memcpy", "gpu_memset")]
    if base:
        clock, base_ns = "utc", int(base)
    elif gpu and float(gpu[0].get("ts") or 0) > EPOCH_US_MIN:
        clock, base_ns = "utc", 0
    else:
        clock, base_ns = "relative", 0
    kernels: List[Kernel] = []
    for e in gpu:
        ts, dur = float(e.get("ts") or 0.0), float(e.get("dur") or 0.0)
        start = base_ns + int(round(ts * 1000.0))
        end = start + int(round(dur * 1000.0))
        args = e.get("args") or {}
        device = args.get("device", e.get("pid", 0))
        try:
            device = int(device)
        except (TypeError, ValueError):
            device = 0
        cat = e.get("cat")
        if cat == "kernel":
            name = str(e.get("name") or "<unnamed kernel>")
            kernels.append(Kernel(start, end, device, name, categorize(name)))
        else:
            label = "memcpy" if cat == "gpu_memcpy" else "memset"
            kernels.append(Kernel(start, end, device, f"[{label}]", label))
    return Trace(str(path), "torch", clock, kernels)


def export_nsys_rep(rep: Path, nsys: str = "nsys") -> Path:
    """``nsys export --type sqlite`` next to the report; returns the .sqlite path."""
    rep = Path(rep)
    out = rep.with_suffix(".sqlite")
    exe = shutil.which(nsys)
    if not exe:
        raise FileNotFoundError(f"{rep.name}: needs `{nsys} export` to read; install Nsight Systems or export it to .sqlite")
    subprocess.run([exe, "export", "--type", "sqlite", "--force-overwrite", "true", "--output", str(out), str(rep)],
                   check=True, capture_output=True, text=True)
    return out


def _is_torch_trace(path: Path) -> bool:
    name = path.name
    return name.endswith((".json", ".json.gz")) and ("trace" in name)


def find_trace_files(paths: Iterable[Path]) -> List[Path]:
    """Trace files under the given files/directories (an .nsys-rep with a .sqlite beside it counts once)."""
    found: List[Path] = []
    for p in paths:
        p = Path(p)
        if p.is_dir():
            cands = sorted(set(p.rglob("*.sqlite")) | set(p.rglob("*.nsys-rep"))
                           | {q for pat in TORCH_PATTERNS for q in p.rglob(pat)})
        elif p.exists():
            cands = [p]
        else:
            raise FileNotFoundError(p)
        found.extend(cands)
    sqlite_stems = {q.with_suffix("") for q in found if q.suffix == ".sqlite"}
    out, seen = [], set()
    for q in found:
        if q.suffix == ".nsys-rep" and q.with_suffix("") in sqlite_stems:
            continue
        if q not in seen:
            seen.add(q)
            out.append(q)
    return out


def load_traces(paths: Iterable[Path], nsys: str = "nsys") -> Tuple[List[Trace], List[str]]:
    """All traces under ``paths``; returns ``(traces, warnings)``."""
    traces: List[Trace] = []
    warnings: List[str] = []
    for path in find_trace_files(paths):
        try:
            if path.suffix == ".nsys-rep":
                traces.append(read_nsys_sqlite(export_nsys_rep(path, nsys)))
            elif path.suffix == ".sqlite":
                traces.append(read_nsys_sqlite(path))
            elif _is_torch_trace(path):
                traces.append(read_torch_trace(path))
        except Exception as exc:  # one unreadable file should not hide the rest
            warnings.append(f"{path}: {type(exc).__name__}: {exc}"[:400])
    return traces, warnings


def trace_span(trace: Trace) -> Optional[Tuple[int, int]]:
    if not trace.kernels:
        return None
    return min(k.start_ns for k in trace.kernels), max(k.end_ns for k in trace.kernels)


__all__ = ["Trace", "read_nsys_sqlite", "read_torch_trace", "export_nsys_rep", "find_trace_files", "load_traces", "trace_span"]
