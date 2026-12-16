"""Model requests of a result row: times, tokens and roles, from whichever source is best.

Shared by the multi-agent metrics (``agent_cap.metrics.team``) and the kernel
attribution (``agent_cap.profiling``).
"""

from __future__ import annotations

from typing import Any, Dict, Iterable, List, Mapping, Tuple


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


def merge(intervals: Iterable[Tuple[int, int]]) -> List[Tuple[int, int]]:
    out: List[Tuple[int, int]] = []
    for a, b in sorted(intervals):
        if out and a <= out[-1][1]:
            out[-1] = (out[-1][0], max(out[-1][1], b))
        else:
            out.append((a, b))
    return out


def requests_of(row: Mapping[str, Any]) -> List[Dict[str, Any]]:
    """The row's timed requests: role, start/first-token/end (ms), input/cached/output tokens."""
    out = []
    for timing, target in request_timings(row)[0]:
        start, latency = timing.get("start_ms"), float(timing.get("latency_s") or 0.0)
        if not start or latency <= 0:
            continue
        ttft = float(timing.get("ttft_s") or 0.0)
        out.append({
            "role": str(target.get("role") or timing.get("role") or "agent"),
            "start": float(start),
            "first": float(start) + min(ttft, latency) * 1000.0 if ttft > 0 else None,
            "end": float(start) + latency * 1000.0,
            "tools": target.get("tool_names", timing.get("tool_names")),  # None: not recorded
            "num_tool_calls": target.get("num_tool_calls", timing.get("num_tool_calls")),
            "input": int(timing.get("input_tokens") or 0),
            "cached": int(timing.get("cached_tokens") or 0),
            "output": int(timing.get("output_tokens") or 0),
        })
    return out


__all__ = ["merge", "request_timings", "requests_of"]
