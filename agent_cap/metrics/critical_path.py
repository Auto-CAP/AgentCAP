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
did in the trace.

The agent's run is timed by Harbor and the calls by the metering proxy or the
harness, possibly on another machine. Each measures durations well, but their
clocks can be apart. When calls fall outside the run, the run is moved by the
smallest amount that contains them (``clock_shift_ms``); its length stays.

Prefill is the time to the first token, which includes any
time the request queued in the engine; a call without a first-token time
counts as decode.
"""

from __future__ import annotations

import math
from collections import defaultdict
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

from agent_cap.metrics.requests import requests_of
from agent_cap.metrics.team import _ratio, _wait_kind, agent_interval_ms, data_check
from agent_cap.utils.records import quantile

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
    first, last = reqs[0]["start"], max(r["end"] for r in reqs)
    t0, t1 = agent_interval_ms(row) or (first, last)
    shift = 0.0
    if last - first > t1 - t0:
        t0, t1 = min(t0, first), max(t1, last)  # the calls span more than the run: no shift helps
    elif first < t0:
        shift = first - t0
    elif last > t1:
        shift = last - t1
    return {"reqs": reqs, "preds": _graph(reqs), "t0": t0 + shift, "t1": t1 + shift, "clock_shift_ms": shift}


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
    return {"task_s": round(total / 1000.0, 3), "clock_shift_ms": round(task["clock_shift_ms"]),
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
    with a faster GPU. These are ratios of sums over tasks, so a few long tasks can decide
    them; the ``_p50`` values are the median over tasks, what a typical task gets."""
    tot = dict.fromkeys(PARTS, 0.0)
    task_s = 0.0
    replays = {"gpu_2x": 0.0, "gpu_inf": 0.0, "prefill_2x": 0.0, "decode_2x": 0.0}
    factors = {"gpu_2x": (2.0, 2.0), "gpu_inf": (math.inf, math.inf),
               "prefill_2x": (2.0, 1.0), "decode_2x": (1.0, 2.0)}
    n = shifted = 0
    times: List[float] = []
    per_task: Dict[str, List[float]] = {name: [] for name in replays}
    for row in rows:
        cp = critical_path(row)
        if cp is None:
            continue
        n += 1
        task_s += cp["task_s"]
        times.append(cp["task_s"])
        shifted += abs(cp["clock_shift_ms"]) > 100
        for k in PARTS:
            tot[k] += cp[f"{k}_s"]
        for name, (p, d) in factors.items():
            t = replay(row, p, d)
            replays[name] += t
            if t:
                per_task[name].append(cp["task_s"] / t)
    if not n:
        return {"tasks": 0}
    gpu = tot["prefill"] + tot["decode"]
    return {
        "tasks": n,
        "tasks_clock_shifted": shifted,
        "task_s_mean": _ratio(task_s, n, 1),
        "task_s_p50": quantile(times, 0.5),
        "task_s_p95": quantile(times, 0.95),
        "gpu_share": _ratio(gpu, task_s),
        **{f"{k}_share": _ratio(v, task_s) for k, v in tot.items()},
        "speedup_gpu_2x": _ratio(task_s, replays["gpu_2x"], 2),
        "speedup_gpu_inf": _ratio(task_s, replays["gpu_inf"], 2),
        "speedup_prefill_2x": _ratio(task_s, replays["prefill_2x"], 2),
        "speedup_decode_2x": _ratio(task_s, replays["decode_2x"], 2),
        **{f"speedup_{name}_p50": _ratio(quantile(vals, 0.5), 1.0, 2) for name, vals in per_task.items()},
    }


def call_speed(rows: Sequence[Mapping[str, Any]]) -> Dict[str, Optional[float]]:
    """How fast model calls ran: prefill seconds per prompt token not cached, decode seconds
    per output token, over calls with a first-token time."""
    pre_s = pre_tok = dec_s = dec_tok = 0.0
    for row in rows:
        for r in requests_of(row):
            if r.get("first") is None:
                continue
            pre, dec = _durations(r)
            pre_s, pre_tok = pre_s + pre / 1000.0, pre_tok + max(r["input"] - r["cached"], 0)
            dec_s, dec_tok = dec_s + dec / 1000.0, dec_tok + r["output"]
    return {"prefill_s_per_token": pre_s / pre_tok if pre_tok else None,
            "decode_s_per_token": dec_s / dec_tok if dec_tok else None}


def _by_task(rows: Sequence[Mapping[str, Any]]) -> Dict[str, List[Mapping[str, Any]]]:
    out: Dict[str, List[Mapping[str, Any]]] = defaultdict(list)
    for i, row in enumerate(rows):
        out[str(row.get("task_id") or row.get("harbor_trial") or i)].append(row)
    return out


def _models(rows: Sequence[Mapping[str, Any]]) -> List[str]:
    return sorted({str(st["model"]) for row in rows for st in row.get("turn_stats") or []
                   if isinstance(st, dict) and st.get("model")})


def validate(rows_a: Sequence[Mapping[str, Any]], rows_b: Sequence[Mapping[str, Any]],
             prefill: Optional[float] = None, decode: Optional[float] = None) -> Dict[str, Any]:
    """Check the faster-GPU prediction: the same tasks run on GPU A (``rows_a``) and GPU B
    (``rows_b``). Replay A's tasks with B's call speed-up (measured from the two runs'
    calls, or given as ``prefill`` and ``decode``), and compare the predicted task speedup
    with the measured one. Tasks are matched by id; repeated runs of a task are averaged.

    ``error`` is on the sums, where errors of single tasks cancel out;
    ``task_error_p50`` is the median size of the error of one task."""
    a, b = _by_task(rows_a), _by_task(rows_b)
    common = sorted(set(a) & set(b))
    if not common:
        return {"tasks": 0}
    a_rows = [r for t in common for r in a[t]]
    b_rows = [r for t in common for r in b[t]]
    sa, sb = call_speed(a_rows), call_speed(b_rows)
    measured = {"prefill": _ratio(sa["prefill_s_per_token"], sb["prefill_s_per_token"], 3),
                "decode": _ratio(sa["decode_s_per_token"], sb["decode_s_per_token"], 3)}
    pf = prefill if prefill is not None else measured["prefill"]
    df = decode if decode is not None else measured["decode"]
    out: Dict[str, Any] = {
        "tasks": len(common),
        "tasks_only_a": len(set(a) - set(b)), "tasks_only_b": len(set(b) - set(a)),
        "models_a": _models(a_rows), "models_b": _models(b_rows),
        "cached_tokens_reported_a": data_check(a_rows)["cached_tokens_reported"],
        "cached_tokens_reported_b": data_check(b_rows)["cached_tokens_reported"],
        "call_speedup_measured": measured,
        "call_speedup_used": {"prefill": pf, "decode": df},
        "factors_from": "given" if prefill is not None or decode is not None else "measured calls",
    }
    if not pf or not df:
        return {**out, "note": "no first-token times: give --prefill-factor and --decode-factor"}

    def mean(xs: List[Optional[float]]) -> float:
        xs = [x for x in xs if x is not None]
        return sum(xs) / len(xs) if xs else 0.0

    timed = {t: (mean([(critical_path(r) or {}).get("task_s") for r in a[t]]),
                 mean([(critical_path(r) or {}).get("task_s") for r in b[t]]),
                 mean([replay(r, pf, df) for r in a[t]])) for t in common}
    timed = {t: v for t, v in timed.items() if all(v)}  # a run without timed calls says nothing
    if not timed:
        return {**out, "note": "no task has timed model calls in both runs"}
    t_a, t_b, t_pred = (sum(v[i] for v in timed.values()) for i in range(3))
    predicted, actual = _ratio(t_a, t_pred, 3), _ratio(t_a, t_b, 3)
    return {**out,
            "task_s_a": round(t_a, 1), "task_s_b": round(t_b, 1), "task_s_b_predicted": round(t_pred, 1),
            "speedup_predicted": predicted, "speedup_measured": actual,
            "error": _ratio(predicted - actual, actual) if predicted and actual else None,
            "tasks_untimed": len(common) - len(timed),
            "speedup_predicted_p50": _ratio(quantile([v[0] / v[2] for v in timed.values()], 0.5), 1.0, 3),
            "speedup_measured_p50": _ratio(quantile([v[0] / v[1] for v in timed.values()], 0.5), 1.0, 3),
            "task_error_p50": _ratio(quantile([abs(v[1] / v[2] - 1.0) for v in timed.values()], 0.5), 1.0)}


def format_validation(v: Mapping[str, Any]) -> str:
    if not v.get("tasks"):
        return "no task in both runs (tasks are matched by task_id)"
    m, u = v["call_speedup_measured"], v["call_speedup_used"]

    def x(val: Any) -> str:
        return f"{val:.2f}x" if isinstance(val, (int, float)) else "-"

    lines = [
        "Faster GPU: prediction against the other GPU (docs/multi_agent.md, new question)",
        f"{'tasks in both runs':44s}{v['tasks']:>10d}",
        f"{'call speedup, prefill: measured / used':44s}{x(m['prefill']):>10s}{x(u['prefill']):>10s}",
        f"{'call speedup, decode: measured / used':44s}{x(m['decode']):>10s}{x(u['decode']):>10s}",
    ]
    if v["tasks_only_a"] or v["tasks_only_b"]:
        lines.append(f"left out: {v['tasks_only_a']} tasks run only on this GPU, {v['tasks_only_b']} only on the other")
    if v["models_a"] and v["models_b"] and v["models_a"] != v["models_b"]:
        lines.append(f"warning: the runs used different models ({', '.join(v['models_a'])} / {', '.join(v['models_b'])}), "
                     "so the GPU is not the only difference")
    if False in (v["cached_tokens_reported_a"], v["cached_tokens_reported_b"]):
        which = "both runs" if v["cached_tokens_reported_a"] == v["cached_tokens_reported_b"] else "one run"
        lines.append(f"warning: {which} report no cached tokens, so prefill speed is per prompt token instead of per "
                     "computed one" + ("" if which == "both runs" else " there, and the prefill speedup is wrong"))
    if v.get("note"):
        return "\n".join(lines + [v["note"]])
    if v["tasks_untimed"]:
        lines.append(f"left out: {v['tasks_untimed']} tasks without timed model calls")
    err = f"{v['error']:+.1%}" if v.get("error") is not None else "-"
    lines += [
        f"{'task time, this GPU (s, sum over tasks)':44s}{v['task_s_a']:>10.1f}",
        f"{'task time, other GPU: predicted':44s}{v['task_s_b_predicted']:>10.1f}",
        f"{'task time, other GPU: measured':44s}{v['task_s_b']:>10.1f}",
        f"{'task speedup: predicted':44s}{x(v['speedup_predicted']):>10s}",
        f"{'task speedup: measured':44s}{x(v['speedup_measured']):>10s}",
        f"{'prediction error':44s}{err:>10s}",
        f"{'typical task (median): predicted / measured':44s}{x(v['speedup_predicted_p50']):>10s}{x(v['speedup_measured_p50']):>10s}",
        f"{'typical size of the error of one task':44s}{v['task_error_p50']:>10.1%}",
    ]
    return "\n".join(lines)


__all__ = ["call_speed", "critical_path", "faster_gpu", "format_validation", "replay", "validate"]
