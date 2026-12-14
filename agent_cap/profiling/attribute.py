"""Attribute GPU kernels to AgentCAP tasks, roles, requests and prefill/decode.

Inputs are result rows (``results.jsonl``: one row per task, each with
``turn_stats`` holding every model request's ``start_ms``, ``latency_s``,
``ttft_s`` and ``role``) and the engine's kernel traces. A kernel belongs to the
request whose ``[start, start + latency]`` window contains its midpoint; before
``start + ttft`` it is prefill, after it decode. When several requests are in
flight at once (parallel teammates, ``--concurrency`` > 1) the kernel's time is
split evenly between them and also counted as ``shared_s``: the engine batches
them together and the trace alone cannot say whose work a kernel did.

Clocks: request times come from the client (or the metering proxy), kernel
times from the trace. Traces with an absolute clock are used as they are when at
least ``threshold`` of their GPU-busy time falls inside request windows;
otherwise (and for traces with a relative clock) the offset that maximises that
fraction is searched within ``search_ms``; since kernels rarely fill a request
window, a range of offsets fits equally well and its middle is used. Each
trace's offset, that range and the fraction are reported, so a bad alignment is
visible.

Times in the output are seconds. ``kernel_time_s`` and the breakdowns are summed
over devices (device-seconds: with tensor parallelism every rank's kernels
count); ``gpu_busy_s`` is wall time during which any device ran a kernel.
"""

from __future__ import annotations

from bisect import bisect_right
from collections import defaultdict
from dataclasses import dataclass, field
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

from agent_cap.profiling.kernels import CATEGORIES, Kernel, short_name
from agent_cap.profiling.traces import Trace

NS = 1_000_000_000
PHASES = ("prefill", "decode", "unknown")


def _s(ns: float) -> float:
    return round(ns / NS, 6)


def _cats(d: Mapping[str, float]) -> Dict[str, float]:
    order = {c: i for i, c in enumerate(CATEGORIES)}
    return {k: _s(v) for k, v in sorted(d.items(), key=lambda kv: (order.get(kv[0], 99), kv[0])) if v > 0}


@dataclass
class Request:
    row: int
    stat: Optional[Dict[str, Any]]  # the turn_stats entry that receives this request's GPU times
    role: str
    model: Optional[str]
    start: int
    first: Optional[int]  # first token (start + ttft), None if unknown
    end: int
    kernel: float = 0.0
    shared: float = 0.0
    phase: Dict[str, float] = field(default_factory=lambda: defaultdict(float))
    cats: Dict[str, float] = field(default_factory=lambda: defaultdict(float))


def request_timings(row: Mapping[str, Any]) -> Tuple[List[Tuple[Dict[str, Any], Dict[str, Any]]], str]:
    """``(timing, target)`` pairs for a row's requests, and where the times come from.

    The times are the row's ``turn_stats``, unless the metering proxy also saw
    the requests (``agentcard.meter``, e.g. DSH behind ``--meter``). The proxy
    times them on the host, next to the engine, while a harness's own logs can be
    coarse (DSH logs whole milliseconds and often no first-token time). Each
    proxy record is then paired with the harness's entry for the same request
    (same output tokens and the same input tokens, with or without the cached
    ones; else the same output tokens and a start within 1 s; nearest start
    wins), which keeps the harness's role and receives the GPU times.
    """
    own = [st for st in (row.get("turn_stats") or []) if isinstance(st, dict)]
    meter = (((row.get("agentcard") or {}).get("meter") or {}).get("turn_stats")) or []
    if not meter:
        return [(st, st) for st in own], "turn_stats"
    unused = list(own)
    pairs: List[Tuple[Dict[str, Any], Dict[str, Any]]] = []
    for rec in sorted((m for m in meter if isinstance(m, dict)), key=lambda m: float(m.get("start_ms") or 0)):
        t = float(rec.get("start_ms") or 0)
        same = [st for st in unused if _same_tokens(st, rec)]
        if not same:  # token counts disagree (another usage convention): same output, started within 1 s
            same = [st for st in unused if st.get("output_tokens") == rec.get("output_tokens")
                    and abs(float(st.get("start_ms") or 0) - t) <= 1000]
        if same:
            match = min(same, key=lambda st: abs(float(st.get("start_ms") or 0) - t))
            unused.remove(match)
            pairs.append((rec, match))
        else:
            pairs.append((rec, rec))
    return pairs, "meter-proxy"


def _same_tokens(own: Mapping[str, Any], rec: Mapping[str, Any]) -> bool:
    """Same request by token counts. The proxy's input includes cached tokens (OpenAI usage);
    a harness may count its input without them."""
    if own.get("output_tokens") != rec.get("output_tokens"):
        return False
    mine, theirs = int(own.get("input_tokens") or 0), int(rec.get("input_tokens") or 0)
    return mine in (theirs, theirs - int(rec.get("cached_tokens") or 0)) or \
        mine + int(own.get("cached_tokens") or 0) == theirs


def requests_from_rows(rows: Sequence[Mapping[str, Any]], models: Optional[Iterable[str]] = None) -> List[Request]:
    """One Request per model request with a start time and a positive latency."""
    wanted = set(models) if models else None
    out: List[Request] = []
    for i, row in enumerate(rows):
        pairs, _ = request_timings(row)
        for timing, target in pairs:
            start_ms = timing.get("start_ms")
            latency = float(timing.get("latency_s") or 0.0)
            if not start_ms or latency <= 0:
                continue
            if wanted is not None and (target.get("model") or timing.get("model")) not in wanted:
                continue
            start = int(round(float(start_ms) * 1e6))
            ttft = float(timing.get("ttft_s") or 0.0)
            out.append(Request(
                row=i, stat=target, role=str(target.get("role") or timing.get("role") or "agent"),
                model=target.get("model") or timing.get("model"),
                start=start, first=start + int(ttft * NS) if ttft > 0 else None, end=start + int(latency * NS),
            ))
    out.sort(key=lambda r: r.start)
    return out


class Busy:
    """Union of kernel intervals (all devices), with O(log n) busy time in any window."""

    def __init__(self, intervals: Iterable[Tuple[float, float]]):
        starts: List[float] = []
        ends: List[float] = []
        for a, b in sorted(iv for iv in intervals if iv[1] > iv[0]):
            if ends and a <= ends[-1]:
                ends[-1] = max(ends[-1], b)
            else:
                starts.append(a)
                ends.append(b)
        self.starts, self.ends = starts, ends
        self.cum = [0.0]
        for a, b in zip(starts, ends):
            self.cum.append(self.cum[-1] + (b - a))
        self.total = self.cum[-1]

    def before(self, t: float) -> float:
        i = bisect_right(self.starts, t) - 1
        if i < 0:
            return 0.0
        return self.cum[i] + min(self.ends[i], t) - self.starts[i]

    def between(self, a: float, b: float) -> float:
        return max(0.0, self.before(b) - self.before(a)) if b > a else 0.0


def merge(intervals: Iterable[Tuple[int, int]]) -> List[Tuple[int, int]]:
    out: List[Tuple[int, int]] = []
    for a, b in sorted(intervals):
        if out and a <= out[-1][1]:
            out[-1] = (out[-1][0], max(out[-1][1], b))
        else:
            out.append((a, b))
    return out


def align(
    kernels: Sequence[Kernel],
    windows: Sequence[Tuple[int, int]],
    *,
    clock: str = "utc",
    search_ms: float = 5000.0,
    threshold: float = 0.98,
) -> Tuple[int, Dict[str, Any]]:
    """Offset (ns) to add to kernel times, and how well kernels then fit the request windows."""
    busy = Busy((k.start_ns, k.end_ns) for k in kernels)
    if not windows or busy.total <= 0:
        return 0, {"offset_ms": 0.0, "in_request_fraction": None, "searched": False}

    def score(off: float) -> float:
        return sum(busy.between(a - off, b - off) for a, b in windows) / busy.total

    base = 0
    if clock != "utc":  # relative clock: start from first kernel = first request
        base = windows[0][0] - busy.starts[0]
    s0 = score(base)
    info: Dict[str, Any] = {"offset_ms": round(base / 1e6, 3), "in_request_fraction": round(s0, 4), "searched": False}
    if clock == "utc" and s0 >= threshold:
        return base, info

    span = search_ms * 1e6
    step = max(1e6, 2 * span / 2000)  # >= 1 ms, at most ~2000 coarse points

    def best_in(center: float, half: float, stp: float) -> Tuple[float, float]:
        best_off, best_sc = center, score(center)
        n = int(half // stp)
        for i in range(-n, n + 1):
            off = center + i * stp
            sc = score(off)
            if sc > best_sc + 1e-9 or (abs(sc - best_sc) <= 1e-9 and abs(off - base) < abs(best_off - base)):
                best_off, best_sc = off, sc
        return best_off, best_sc

    off, sc = best_in(base, span, step)
    off, sc = best_in(off, 2 * step, max(5e4, step / 20))  # refine to <= 0.05 ms

    # Kernels rarely fill a request window, so a range of offsets fits them all
    # equally well. Take the middle of that range rather than one of its edges.
    def edge(direction: int) -> float:
        good, bad, x = off, None, off
        while abs(x - off) <= span:
            x += direction * step
            if score(x) >= sc - 1e-9:
                good = x
            else:
                bad = x
                break
        if bad is None:
            return good
        while abs(bad - good) > 5e4:
            mid = (good + bad) / 2
            if score(mid) >= sc - 1e-9:
                good = mid
            else:
                bad = mid
        return good

    lo, hi = edge(-1), edge(+1)
    off = (lo + hi) / 2
    info["searched"] = True
    info["plateau_ms"] = [round(lo / 1e6, 3), round(hi / 1e6, 3)]
    if sc > s0 + 0.01 or clock != "utc":
        info.update(offset_ms=round(off / 1e6, 3), in_request_fraction=round(sc, 4))
        return int(round(off)), info
    return base, info


def attribute(
    rows: List[Dict[str, Any]],
    traces: Sequence[Trace],
    *,
    models: Optional[Iterable[str]] = None,
    search_ms: float = 5000.0,
    threshold: float = 0.98,
    top: int = 15,
) -> Dict[str, Any]:
    """Add ``agentcard.kernels`` to each row (and GPU times to its turn_stats); return a job summary."""
    reqs = requests_from_rows(rows, models)
    windows = merge((r.start, r.end) for r in reqs)

    shifted: List[Tuple[float, int, int, int, str, str]] = []  # (mid, start, end, device, name, category)
    trace_info: List[Dict[str, Any]] = []
    for tr in traces:
        off, info = align(tr.kernels, windows, clock=tr.clock, search_ms=search_ms, threshold=threshold)
        trace_info.append({"source": tr.source, "backend": tr.backend, "clock": tr.clock,
                           "kernels": len(tr.kernels), **info})
        for k in tr.kernels:
            a, b = k.start_ns + off, k.end_ns + off
            shifted.append(((a + b) / 2.0, a, b, k.device, k.name, k.category))
    shifted.sort(key=lambda x: x[0])
    busy = Busy((a, b) for _, a, b, _, _, _ in shifted)
    span = (min(x[1] for x in shifted), max(x[2] for x in shifted)) if shifted else None

    # Task windows: the trial's profiling window when recorded, else its requests' span.
    row_windows: List[Optional[Tuple[int, int]]] = []
    by_row: Dict[int, List[Request]] = defaultdict(list)
    for r in reqs:
        by_row[r.row].append(r)
    for i, row in enumerate(rows):
        kw = (row.get("agentcard") or {}).get("kernel_window") or {}
        if kw.get("start_ms") and kw.get("end_ms"):
            row_windows.append((int(float(kw["start_ms"]) * 1e6), int(float(kw["end_ms"]) * 1e6)))
        elif by_row.get(i):
            row_windows.append((min(r.start for r in by_row[i]), max(r.end for r in by_row[i])))
        else:
            row_windows.append(None)
    win_order = sorted((w[0], w[1], i) for i, w in enumerate(row_windows) if w)

    totals: Dict[str, float] = defaultdict(float)
    cat_total: Dict[str, float] = defaultdict(float)
    per_name: Dict[str, List[Any]] = {}
    row_outside: Dict[int, float] = defaultdict(float)
    devices = set()
    active: List[Request] = []
    active_rows: List[Tuple[int, int, int]] = []
    rp = wp = 0
    for mid, a, b, dev, name, cat in shifted:
        dur = b - a
        devices.add(dev)
        totals["kernel"] += dur
        cat_total[cat] += dur
        entry = per_name.setdefault(name, [0.0, 0, cat])
        entry[0] += dur
        entry[1] += 1
        while rp < len(reqs) and reqs[rp].start <= mid:
            active.append(reqs[rp])
            rp += 1
        if active:
            active = [r for r in active if r.end >= mid]
        if active:
            share = dur / len(active)
            totals["attributed"] += dur
            if len(active) > 1:
                totals["shared"] += dur
            for r in active:
                r.kernel += share
                r.cats[cat] += share
                if len(active) > 1:
                    r.shared += share
                r.phase["unknown" if r.first is None else ("prefill" if mid < r.first else "decode")] += share
            continue
        while wp < len(win_order) and win_order[wp][0] <= mid:
            active_rows.append(win_order[wp])
            wp += 1
        if active_rows:
            active_rows = [w for w in active_rows if w[1] >= mid]
        if active_rows:
            totals["outside_requests"] += dur
            for _, _, i in active_rows:
                row_outside[i] += dur / len(active_rows)
        else:
            totals["outside_windows"] += dur

    backends = sorted({t.backend for t in traces})
    job_roles: Dict[str, Dict[str, Any]] = {}
    job_phase: Dict[str, float] = defaultdict(float)
    rows_with = 0
    for i, row in enumerate(rows):
        win = row_windows[i]
        if win is None or span is None or win[1] < span[0] or win[0] > span[1]:
            continue  # this task was not profiled
        rows_with += 1
        mine = by_row.get(i, [])
        roles: Dict[str, Dict[str, Any]] = {}
        phase: Dict[str, float] = defaultdict(float)
        cats: Dict[str, float] = defaultdict(float)
        for r in mine:
            ro = roles.setdefault(r.role, {"requests": 0, "kernel": 0.0, "phase": defaultdict(float), "cats": defaultdict(float)})
            ro["requests"] += 1
            ro["kernel"] += r.kernel
            for k, v in r.phase.items():
                ro["phase"][k] += v
                phase[k] += v
            for k, v in r.cats.items():
                ro["cats"][k] += v
                cats[k] += v
            if r.stat is not None:
                r.stat["gpu_kernel_s"] = _s(r.kernel)
                r.stat["gpu_prefill_s"] = _s(r.phase.get("prefill", 0.0))
                r.stat["gpu_decode_s"] = _s(r.phase.get("decode", 0.0))
            jr = job_roles.setdefault(r.role, {"requests": 0, "kernel": 0.0, "phase": defaultdict(float), "cats": defaultdict(float)})
            jr["requests"] += 1
            jr["kernel"] += r.kernel
            for k, v in r.phase.items():
                jr["phase"][k] += v
                job_phase[k] += v
            for k, v in r.cats.items():
                jr["cats"][k] += v
        window_ns = win[1] - win[0]
        busy_ns = busy.between(*win)
        req_union = merge((r.start, r.end) for r in mine)
        row.setdefault("agentcard", {})["kernels"] = {
            "backend": "+".join(backends),
            "request_timing": request_timings(row)[1],
            "window_s": _s(window_ns),
            "gpu_busy_s": _s(busy_ns),
            "gpu_idle_s": _s(max(0.0, window_ns - busy_ns)),
            "requests_s": _s(sum(b - a for a, b in req_union)),
            "kernel_time_s": _s(sum(r.kernel for r in mine)),
            "by_phase": {k: _s(v) for k, v in phase.items() if v > 0},
            "by_category": _cats(cats),
            "by_role": {role: _role_out(v) for role, v in roles.items()},
            "shared_s": _s(sum(r.shared for r in mine)),
            "outside_requests_s": _s(row_outside.get(i, 0.0)),
        }

    ranked = sorted(per_name.items(), key=lambda kv: -kv[1][0])[:top]
    kernel_total = totals["kernel"] or 1.0
    return {
        "backends": backends,
        "traces": trace_info,
        "devices": sorted(devices),
        "rows": len(rows),
        "rows_profiled": rows_with,
        "kernel_time_s": _s(totals["kernel"]),
        "attributed_s": _s(totals["attributed"]),
        "shared_s": _s(totals["shared"]),
        "outside_requests_s": _s(totals["outside_requests"]),
        "outside_windows_s": _s(totals["outside_windows"]),
        "by_phase": {k: _s(v) for k, v in job_phase.items() if v > 0},
        "by_category": _cats(cat_total),
        "by_role": {role: _role_out(v) for role, v in job_roles.items()},
        "top_kernels": [
            {"name": short_name(name), "category": cat, "count": n, "time_s": _s(t), "share": round(t / kernel_total, 4)}
            for name, (t, n, cat) in ranked
        ],
    }


def _role_out(v: Mapping[str, Any]) -> Dict[str, Any]:
    out = {
        "requests": v["requests"],
        "kernel_time_s": _s(v["kernel"]),
        "prefill_s": _s(v["phase"].get("prefill", 0.0)),
        "decode_s": _s(v["phase"].get("decode", 0.0)),
    }
    if v["phase"].get("unknown", 0.0) > 0:  # requests without a first-token time (not streamed)
        out["unknown_s"] = _s(v["phase"]["unknown"])
    out["by_category"] = _cats(v["cats"])
    return out


__all__ = ["Request", "Busy", "align", "attribute", "merge", "request_timings", "requests_from_rows"]
