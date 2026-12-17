"""Would a faster GPU make a team finish sooner? The critical path of a multi-agent task.

A team's agents run in parallel, so only one chain of steps decides when the
task ends: its critical path. A step on it is a model call (GPU time: prefill
up to the first token, decode after it), a tool run between two calls of an
agent, or a hand-off between agents (a lead spawning a teammate, a report
reaching the lead), plus the harness's start-up before the first call and its
wrap-up after the last.

Who waits on whom comes from the trace:

* an agent's call follows its own previous call, after the tools that call
  ran, or, when the previous call handed work to other agents (``wait_agent``,
  ``spawn_teammate``, ... or no tool), after the last call of each other agent
  that ended during the wait (their reports);
* a teammate's first call follows the other agent's call that ended last
  before it (the one that spawned it).

``replay(row, prefill=k, decode=k)`` re-times the task with each model call's
prefill and decode k times shorter, and the tools, hand-offs, start-up and
wrap-up unchanged, keeping who waits on whom; the critical path may move to
another branch. Calls run no slower when they overlap in the replay than they
did in the trace. Prefill is the time to the first token, which includes any
time the request queued in the engine; a call without a first-token time
counts as decode.
"""

from __future__ import annotations

import math
from collections import defaultdict
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

from agent_cap.metrics.requests import requests_of
from agent_cap.metrics.team import _ratio, _wait_kind, agent_interval_ms

Edge = Tuple[int, float, str]  # (predecessor call, lag in ms, what the lag is: tools / handoff / other)

PARTS = ("prefill", "decode", "tools", "handoff", "other")


def _graph(reqs: Sequence[Mapping[str, Any]]) -> List[List[Edge]]:
    """Predecessors of each call (``reqs`` sorted by start)."""
    by_role: Dict[str, List[int]] = defaultdict(list)
    for i, r in enumerate(reqs):
        by_role[r["role"]].append(i)
    preds: List[List[Edge]] = [[] for _ in reqs]
    first_role = reqs[0]["role"] if reqs else None
    for role, idx in by_role.items():
        others = [j for j, r in enumerate(reqs) if r["role"] != role]
        for k, i in enumerate(idx):
            r = reqs[i]
            if k == 0:
                if role == first_role:
                    continue
                before = [j for j in others if reqs[j]["end"] <= r["start"]]
                if before:  # spawned by the other agent's call that ended last before it
                    s = max(before, key=lambda j: reqs[j]["end"])
                    preds[i].append((s, r["start"] - reqs[s]["end"], "handoff"))
                continue
            p = idx[k - 1]
            kind = _wait_kind(reqs[p])
            wakers: Dict[str, int] = {}
            if kind != "tools":  # handed work to others: woken by their last calls during the wait
                for j in others:
                    if reqs[p]["end"] <= reqs[j]["end"] <= r["start"]:
                        o = reqs[j]["role"]
                        if o not in wakers or reqs[j]["end"] > reqs[wakers[o]]["end"]:
                            wakers[o] = j
            if wakers:
                lag = r["start"] - max(reqs[j]["end"] for j in wakers.values())
                preds[i] += [(j, lag, "handoff") for j in wakers.values()]
                preds[i].append((p, 0.0, "handoff"))
            else:
                preds[i].append((p, max(0.0, r["start"] - reqs[p]["end"]),
                                 "tools" if kind in ("tools", None) else "other"))
    return preds


def _durations(r: Mapping[str, Any]) -> Tuple[float, float]:
    """(prefill, decode) of a call in ms."""
    total = r["end"] - r["start"]
    if r.get("first") is None:
        return 0.0, total
    pre = min(max(r["first"] - r["start"], 0.0), total)
    return pre, total - pre


def _task(row: Mapping[str, Any]) -> Optional[Dict[str, Any]]:
    reqs = sorted(requests_of(row), key=lambda r: r["start"])
    if not reqs:
        return None
    span = agent_interval_ms(row) or (reqs[0]["start"], max(r["end"] for r in reqs))
    t0 = min(span[0], reqs[0]["start"])
    t1 = max(span[1], max(r["end"] for r in reqs))
    return {"reqs": reqs, "preds": _graph(reqs), "t0": t0, "t1": t1}


def _schedule(task: Mapping[str, Any], prefill: float, decode: float) -> Tuple[List[float], List[float], float]:
    """Start and end of each call, and the task's end, with prefill and decode sped up."""
    reqs, preds, t0, t1 = task["reqs"], task["preds"], task["t0"], task["t1"]
    start: List[float] = []
    end: List[float] = []
    for i, r in enumerate(reqs):
        s = max((end[j] + lag for j, lag, _ in preds[i]), default=r["start"] - t0)
        pre, dec = _durations(r)
        start.append(s)
        end.append(s + (pre / prefill if math.isfinite(prefill) else 0.0)
                   + (dec / decode if math.isfinite(decode) else 0.0))
    wrap_up = t1 - max(r["end"] for r in reqs)
    return start, end, max(end) + wrap_up


def critical_path(row: Mapping[str, Any]) -> Optional[Dict[str, Any]]:
    """The task's critical path in seconds, by part (prefill, decode, tools, handoff, other),
    and the calls on it."""
    task = _task(row)
    if task is None:
        return None
    reqs, preds = task["reqs"], task["preds"]
    start, end, finish = _schedule(task, 1.0, 1.0)
    parts = dict.fromkeys(PARTS, 0.0)
    parts["other"] += finish - max(end)  # wrap-up after the last call
    i: Optional[int] = max(range(len(reqs)), key=lambda j: end[j])
    path = []
    while i is not None:
        path.append(i)
        pre, dec = _durations(reqs[i])
        parts["prefill"] += pre
        parts["decode"] += dec
        if not preds[i]:
            parts["other"] += start[i]  # start-up before the first call
            break
        j, lag, kind = max(preds[i], key=lambda e: end[e[0]] + e[1])
        parts[kind] += start[i] - end[j]
        i = j
    total = finish
    return {"task_s": round(total / 1000.0, 3),
            **{f"{k}_s": round(v / 1000.0, 3) for k, v in parts.items()},
            "calls_on_path": [reqs[k]["role"] for k in reversed(path)]}


def replay(row: Mapping[str, Any], prefill: float = 1.0, decode: float = 1.0) -> Optional[float]:
    """The task's time in seconds with prefill and decode ``prefill`` and ``decode`` times faster."""
    task = _task(row)
    if task is None:
        return None
    return _schedule(task, prefill, decode)[2] / 1000.0


def faster_gpu(rows: Sequence[Mapping[str, Any]]) -> Dict[str, Any]:
    """Job level: the share of the critical path spent on the GPU, and the task speedup
    with a faster GPU (ratios of sums over tasks, so long tasks weigh more)."""
    tot = dict.fromkeys(PARTS, 0.0)
    task_s = 0.0
    replays = {"gpu_2x": 0.0, "gpu_inf": 0.0, "prefill_2x": 0.0, "decode_2x": 0.0}
    factors = {"gpu_2x": (2.0, 2.0), "gpu_inf": (math.inf, math.inf),
               "prefill_2x": (2.0, 1.0), "decode_2x": (1.0, 2.0)}
    n = 0
    for row in rows:
        cp = critical_path(row)
        if cp is None:
            continue
        n += 1
        task_s += cp["task_s"]
        for k in PARTS:
            tot[k] += cp[f"{k}_s"]
        for name, (p, d) in factors.items():
            replays[name] += replay(row, p, d)
    if not n:
        return {"tasks": 0}
    gpu = tot["prefill"] + tot["decode"]
    return {
        "tasks": n,
        "task_s_mean": _ratio(task_s, n, 1),
        "gpu_share": _ratio(gpu, task_s),
        **{f"{k}_share": _ratio(v, task_s) for k, v in tot.items()},
        "speedup_gpu_2x": _ratio(task_s, replays["gpu_2x"], 2),
        "speedup_gpu_inf": _ratio(task_s, replays["gpu_inf"], 2),
        "speedup_prefill_2x": _ratio(task_s, replays["prefill_2x"], 2),
        "speedup_decode_2x": _ratio(task_s, replays["decode_2x"], 2),
    }


__all__ = ["critical_path", "faster_gpu", "replay"]
