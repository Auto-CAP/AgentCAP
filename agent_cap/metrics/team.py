"""Multi-agent metrics: what a coding team does to the machine serving the model.

The report opens with docs/multi_agent.md: its new question, *how much faster
does a team finish on a faster GPU?* (critical path and replay,
``agent_cap.metrics.critical_path``), then its four multi-agent metrics.

One model, served on one machine. Run the same tasks with a single agent and
with a multi-agent harness (subagents, a lead with teammates, plan-execute).
The claim (docs/metrics.md section 5): the multi-agent harness costs the machine
capacity through memory, not compute. Its agents hold more KV cache, partly
while waiting on each other, and that limits how many tasks the machine runs
at once. The report follows the evidence:

1. compute is idle: request duty (GAR), engine busy fraction, MFU;
2. memory fills first: KV-cache usage, preemptions, prefix-cache hit rate and
   recomputed prefill (engine ``/metrics``, ``engine_metrics.jsonl``);
3. multi-agent: KV demand per task (context x time held), held while waiting
   on tools or on other agents, per role; parallelism; peak demand against KV
   capacity;
4. conclusion: GPU-hours per solved task, against the single agent.

Inputs: ``results.jsonl`` (request times and tokens in ``turn_stats``), and
optionally ``engine_metrics.jsonl`` beside it. Job-level values are ratios of
sums over tasks, so long tasks weigh more, as they do on the hardware.
"""

from __future__ import annotations

import json
import sys
from collections import defaultdict
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

from agent_cap.metrics.requests import merge, requests_of
from agent_cap.utils.records import quantile, read_jsonl


def _ratio(a: Optional[float], b: Optional[float], digits: int = 4) -> Optional[float]:
    return round(a / b, digits) if a is not None and b else None


# --------------------------------------------------------------------------- #
# Time and KV demand of one task
# --------------------------------------------------------------------------- #

def agent_interval_ms(row: Mapping[str, Any]) -> Optional[Tuple[float, float]]:
    """When the task's agent ran: Harbor's agent execution, else its requests' span."""
    ex = (row.get("agentcard") or {}).get("agent_execution") or {}
    if ex.get("started_ms") and ex.get("finished_ms"):
        return float(ex["started_ms"]), float(ex["finished_ms"])
    reqs = requests_of(row)
    if not reqs:
        return None
    return min(r["start"] for r in reqs), max(r["end"] for r in reqs)


def _split_wait(a: float, b: float, others: List[Tuple[float, float]]) -> List[Tuple[float, float, str]]:
    """Split a waiting interval into stretches spent waiting on other agents (one of them
    has a model request in flight) and on tools (none has)."""
    segs: List[Tuple[float, float, str]] = []
    t = a
    for s, e in others:
        if e <= t or s >= b:
            continue
        s2, e2 = max(s, t), min(e, b)
        if s2 > t:
            segs.append((t, s2, "tools"))
        segs.append((s2, e2, "agents"))
        t = e2
    if t < b:
        segs.append((t, b, "tools"))
    return segs


# Tools whose call means the agent is waiting on other agents (DSH Agent Teams, Claude Code
# subagents, generic delegation).
COORDINATION_TOOLS = {"wait_agent", "wait", "wait_for_agent", "spawn_teammate", "spawn_agent", "send_message",
                      "team_task_list", "Task", "task", "agent", "subagent", "delegate", "run_subagent"}


def _wait_kind(req: Mapping[str, Any]) -> Optional[str]:
    """What an agent waits on after this request, from the tools it called: ``agents`` when
    it called a coordination tool or no tool at all (it handed work to another agent),
    ``tools`` otherwise; None when the request does not record its tools."""
    names = req.get("tools")
    if names is not None:
        if any(n in COORDINATION_TOOLS for n in names):
            return "agents"
        return "tools" if names else "agents"
    if req.get("num_tool_calls") == 0:
        return "agents"
    return None


def kv_holds(row: Mapping[str, Any]) -> List[Tuple[str, float, float, int, str]]:
    """KV demand of one task as intervals: (role, from_ms, to_ms, context tokens, state).

    An agent (one role) needs its context, ``input + output`` tokens of its
    latest request, kept from that request's start until its next request
    starts, so that the next call does not recompute it. ``state`` is ``call``
    while its request runs. Between a request's end and its next start the agent
    waits, on ``agents`` or on ``tools``: from the tools the request called
    (``wait_agent`` and other coordination tools, or none at all, mean it waits
    on other agents); when tools are not recorded, it counts as waiting on
    agents while another agent of the task has a model request in flight. After
    its last request the agent needs nothing kept.
    """
    by_role: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    for r in requests_of(row):
        by_role[r["role"]].append(r)
    others = {role: merge((r["start"], r["end"]) for o, rs in by_role.items() if o != role for r in rs)
              for role in by_role}
    holds = []
    for role, reqs in by_role.items():
        reqs.sort(key=lambda r: r["start"])
        for i, r in enumerate(reqs):
            ctx = r["input"] + r["output"]
            if i + 1 < len(reqs):
                nxt = reqs[i + 1]["start"]
                holds.append((role, r["start"], min(r["end"], nxt), ctx, "call"))
                if nxt > r["end"]:
                    kind = _wait_kind(r)
                    if kind is None:
                        holds += [(role, a, b, ctx, state) for a, b, state in _split_wait(r["end"], nxt, others[role])]
                    else:
                        holds.append((role, r["end"], nxt, ctx, kind))
            else:
                holds.append((role, r["start"], r["end"], ctx, "call"))
    return holds


def kv_demand(row: Mapping[str, Any]) -> Dict[str, Any]:
    """KV demand of one task in token-seconds: in total, while waiting, while waiting on
    other agents, and per role."""
    total = waiting = on_agents = 0.0
    roles: Dict[str, Dict[str, float]] = defaultdict(lambda: defaultdict(float))
    peak = 0
    for role, a, b, ctx, state in kv_holds(row):
        ts = ctx * max(0.0, b - a) / 1000.0
        total += ts
        roles[role]["token_s"] += ts
        if state != "call":
            waiting += ts
            roles[role]["waiting_token_s"] += ts
        if state == "agents":
            on_agents += ts
            roles[role]["waiting_agents_token_s"] += ts
        peak = max(peak, ctx)
    return {"token_s": total, "waiting_token_s": waiting, "waiting_agents_token_s": on_agents,
            "peak_context": peak, "by_role": {r: dict(v) for r, v in roles.items()}}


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


WAIT_BUCKETS = ((10_000.0, "<10s"), (60_000.0, "10s-1min"), (300_000.0, "1-5min"), (float("inf"), ">5min"))


def cache_reuse(rows: Sequence[Mapping[str, Any]]) -> Dict[str, Any]:
    """How much of an agent's context the prefix cache still holds when it calls again, and
    how much of a subagent's first prompt was already cached (shared with other agents).

    An agent's context only grows, so its previous prompt is a prefix of its next
    one. After a wait, ``min(cached tokens, previous prompt) / previous prompt`` is
    the share of its context the engine kept; the rest it recomputed. Needs cached
    tokens in the usage (vLLM ``--enable-prompt-tokens-details``).
    """
    buckets = {label: [0.0, 0.0] for _, label in WAIT_BUCKETS}
    kinds = {"tools": [0.0, 0.0], "agents": [0.0, 0.0]}
    roles: Dict[str, List[float]] = defaultdict(lambda: [0.0, 0.0])
    first = [0.0, 0.0]
    recompute = 0.0
    reported = False
    for row in rows:
        reqs = sorted(requests_of(row), key=lambda r: r["start"])
        reported = reported or any(r["cached"] for r in reqs)
        by_role: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
        for r in reqs:
            by_role[r["role"]].append(r)
        lead = reqs[0]["role"] if reqs else None
        for role, rs in by_role.items():
            if role != lead:  # a subagent's first call: what it found cached from the others
                first[0] += min(rs[0]["cached"], rs[0]["input"])
                first[1] += rs[0]["input"]
            for prev, cur in zip(rs, rs[1:]):
                gap, reusable = cur["start"] - prev["end"], prev["input"]
                if gap < 0 or reusable <= 0:
                    continue
                kept = min(cur["cached"], reusable)
                recompute += reusable - kept
                label = next(lbl for limit, lbl in WAIT_BUCKETS if gap < limit)
                for acc in (buckets[label], roles[role]):
                    acc[0] += kept
                    acc[1] += reusable
                kind = _wait_kind(prev)
                if kind in kinds:
                    kinds[kind][0] += kept
                    kinds[kind][1] += reusable
    if not reported:
        return {"reported": False}
    total = [sum(v[0] for v in buckets.values()), sum(v[1] for v in buckets.values())]
    return {
        "reported": True,
        "resume_hit": _ratio(total[0], total[1]),
        "resume_hit_by_wait": {label: _ratio(*v) for label, v in buckets.items() if v[1]},
        "resume_hit_by_wait_kind": {kind: _ratio(*v) for kind, v in kinds.items() if v[1]},
        "resume_hit_by_role": {role: _ratio(*v) for role, v in roles.items() if v[1]},
        "recomputed_after_wait_per_task": _ratio(recompute, len(rows), 0),
        "subagent_first_call_hit": _ratio(*first) if first[1] else None,
    }


# Roles that coordinate rather than do the task themselves (CAPAgent strategies, DSH lead).
COORDINATOR_ROLES = {"planner", "supervisor", "lead", "orchestrator", "coordinator", "manager"}


def _coordination_requests(reqs: Sequence[Mapping[str, Any]]) -> List[bool]:
    """Which requests coordinate: they call a coordination tool, come from a coordinating
    role, or call no tool from an agent that delegates (a lead's final synthesis)."""
    delegates = {r["role"] for r in reqs if any(n in COORDINATION_TOOLS for n in (r.get("tools") or []))}
    out = []
    for r in reqs:
        names = r.get("tools")
        out.append(bool(
            any(n in COORDINATION_TOOLS for n in (names or []))
            or r["role"].lower() in COORDINATOR_ROLES
            or (names == [] and r["role"] in delegates)
        ))
    return out


def multi_agent(rows: Sequence[Mapping[str, Any]]) -> Dict[str, Any]:
    """Metrics that exist only with several agents, over the tasks that have them.

    * agents alive vs in a model call: an agent is alive (its context must be
      kept) from its first request to its last; memory follows alive agents,
      compute follows agents in a call;
    * GPU work spent on coordination: prompt tokens computed plus tokens
      generated in coordinating requests (spawning, waiting, delegating,
      merging), over all;
    * time with requests of two or more agents in flight, i.e. when the engine
      can batch the team's agents together;
    * subagents' first prompt: how much was already cached from the others
      (shared), and how many tokens were computed (duplicated otherwise).
    """
    tasks = 0
    span = alive = active = overlap = calls = 0.0
    coord_work = work = 0.0
    first_cached = first_input = 0.0
    agents = 0
    cached_reported = False
    for row in rows:
        reqs = sorted(requests_of(row), key=lambda r: r["start"])
        roles = list(dict.fromkeys(r["role"] for r in reqs))
        if len(roles) < 2:
            continue
        tasks += 1
        agents += len(roles)
        cached_reported = cached_reported or any(r["cached"] for r in reqs)
        t0, t1 = reqs[0]["start"], max(r["end"] for r in reqs)
        span += t1 - t0
        for role in roles:
            mine = [r for r in reqs if r["role"] == role]
            alive += max(r["end"] for r in mine) - mine[0]["start"]
            active += sum(b - a for a, b in merge((r["start"], r["end"]) for r in mine))
            if role != roles[0]:
                first_cached += min(mine[0]["cached"], mine[0]["input"])
                first_input += mine[0]["input"]
        events = sorted([(r["start"], 1) for r in reqs] + [(r["end"], -1) for r in reqs])
        n, last = 0, None
        for t, d in events:
            if last is not None:
                if n >= 2:
                    overlap += t - last
                if n >= 1:
                    calls += t - last
            n += d
            last = t
        for r, is_coord in zip(reqs, _coordination_requests(reqs)):
            w = max(0, r["input"] - r["cached"]) + r["output"]
            work += w
            if is_coord:
                coord_work += w
    if not tasks:
        return {"tasks": 0}
    return {
        "tasks": tasks,
        "agents_per_task": round(agents / tasks, 2),
        "agents_alive": _ratio(alive, span, 2),
        "agents_in_calls": _ratio(active, span, 2),
        "alive_but_not_in_calls": _ratio(alive - active, alive),
        "coordination_work_share": _ratio(coord_work, work),
        "overlap_share": _ratio(overlap, calls),
        # without cached tokens in the usage (vLLM --enable-prompt-tokens-details) these are unknown
        "subagent_first_prompt_cached": _ratio(first_cached, first_input) if cached_reported else None,
        "subagent_first_prompt_computed_per_task": _ratio(first_input - first_cached, tasks, 0) if cached_reported else None,
    }


def task_metrics(row: Mapping[str, Any]) -> Dict[str, Any]:
    """Per-task request duty (GAR) and parallelism."""
    iv = [(r["start"], r["end"]) for r in requests_of(row)]
    union_ms = sum(b - a for a, b in merge(iv))
    span = agent_interval_ms(row)
    e2e_ms = max(float(row.get("e2e_latency_s") or 0.0) * 1000.0, (span[1] - span[0]) if span else 0.0)
    return {"request_duty": _ratio(union_ms, e2e_ms),
            "parallelism": _ratio(sum(b - a for a, b in iv), union_ms, 2)}


# --------------------------------------------------------------------------- #
# One job
# --------------------------------------------------------------------------- #

def _faster_gpu(rows: Sequence[Mapping[str, Any]]) -> Dict[str, Any]:
    from agent_cap.metrics.critical_path import faster_gpu  # imports this module
    return faster_gpu(rows)


def response_times(rows: Sequence[Mapping[str, Any]]) -> Dict[str, Optional[float]]:
    """Median and tail over model calls: time to first token, and decode time per token. A mean
    hides the slow calls, and one slow call on the critical path delays the whole team."""
    reqs = [r for row in rows for r in requests_of(row) if r["first"] is not None]
    ttft = [(r["first"] - r["start"]) / 1000.0 for r in reqs]
    tpot = [(r["end"] - r["first"]) / (r["output"] - 1) for r in reqs if r["output"] > 1]
    return {f"{name}_p{q}": None if (v := quantile(vals, q / 100)) is None else round(v, 3)
            for name, vals in (("ttft_s", ttft), ("decode_ms_per_token", tpot)) for q in (50, 95, 99)}


def data_check(rows: Sequence[Mapping[str, Any]]) -> Dict[str, Any]:
    """What the rows lack that the metrics need. Each gap changes a metric without failing."""
    calls = [r for row in rows for r in requests_of(row)]
    # an agent's second call repeats its first prompt: some of it is cached, if the engine says so
    repeats = any(len(reqs) > len({r["role"] for r in reqs}) for reqs in map(requests_of, rows))
    return {
        "tasks": len(rows),
        "cached_tokens_reported": any(r["cached"] for r in calls) if repeats else None,
        "tasks_not_evaluated": sum(row.get("eval_passed") is None for row in rows),
        "tasks_without_timed_calls": sum(not requests_of(row) for row in rows),
        "calls": len(calls),
        "calls_without_first_token": _ratio(sum(r["first"] is None for r in calls), len(calls)),
        "calls_without_tool_names": _ratio(sum(r["tools"] is None for r in calls), len(calls)),
    }


def job_metrics(
    rows: Sequence[Mapping[str, Any]],
    *,
    gpus: Optional[int] = None,
    wall_time_s: Optional[float] = None,
    engine: Optional[Mapping[str, Any]] = None,
    kv_capacity_tokens: Optional[int] = None,
    kv_bytes_per_token: Optional[float] = None,
) -> Dict[str, Any]:
    """The evidence for one job: one configuration (single agent, team) at one concurrency.

    GPU time is ``GPUs x`` the time during which at least one task's agent ran
    (union of Harbor's agent-execution intervals), which leaves out image builds
    and the verifier. ``wall_time_s`` is used only when no task has agent times.
    """
    engine = dict(engine or {})
    tok: Dict[str, Dict[str, int]] = defaultdict(lambda: defaultdict(int))
    union_ms = sum_ms = e2e_ms = 0.0
    kv_total = kv_wait = kv_wait_agents = 0.0
    kv_role: Dict[str, Dict[str, float]] = defaultdict(lambda: defaultdict(float))
    agent_spans = []
    passed = 0
    for row in rows:
        passed += bool(row.get("eval_passed"))
        reqs = requests_of(row)
        for r in reqs:
            for key, val in (("input_tokens", r["input"]), ("cached_tokens", r["cached"]),
                             ("output_tokens", r["output"]), ("requests", 1)):
                tok[r["role"]][key] += val
        iv = [(r["start"], r["end"]) for r in reqs]
        u = sum(b - a for a, b in merge(iv))
        union_ms += u
        sum_ms += sum(b - a for a, b in iv)
        span = agent_interval_ms(row)
        if span:
            agent_spans.append(span)
        e2e_ms += max(float(row.get("e2e_latency_s") or 0.0) * 1000.0, (span[1] - span[0]) if span else 0.0, u)
        d = kv_demand(row)
        kv_total += d["token_s"]
        kv_wait += d["waiting_token_s"]
        kv_wait_agents += d["waiting_agents_token_s"]
        for role, v in d["by_role"].items():
            for key, val in v.items():
                kv_role[role][key] += val

    n = len(rows)
    check = data_check(rows)
    agent_wall_s = sum(b - a for a, b in merge(agent_spans)) / 1000.0 if agent_spans else None
    basis_s, basis = (agent_wall_s, "agent execution") if agent_wall_s else (wall_time_s, "job wall time")
    gpu_h = basis_s * gpus / 3600.0 if basis_s and gpus else None
    all_in = sum(t["input_tokens"] for t in tok.values())
    all_cached = sum(t["cached_tokens"] for t in tok.values())
    all_out = sum(t["output_tokens"] for t in tok.values())
    capacity = kv_capacity_tokens or engine.get("kv_capacity_tokens")
    gb = (lambda token_s: round(token_s * kv_bytes_per_token / 1e9, 1)) if kv_bytes_per_token else (lambda _: None)
    roles = sorted(set(tok) | set(kv_role))
    return {
        "tasks": n,
        "passed": passed,
        "accuracy": _ratio(passed, n - check["tasks_not_evaluated"]),
        "data_check": check,
        "response_times": response_times(rows),
        # 1. compute is idle
        "request_duty": _ratio(union_ms, e2e_ms),
        "engine_busy_fraction": engine.get("engine_busy_fraction"),
        "mfu": engine.get("mfu"),
        "achieved_tflops_per_gpu": engine.get("achieved_tflops_per_gpu"),
        # 2. memory fills first
        "kv_usage_mean": engine.get("kv_usage_mean"),
        "kv_usage_p95": engine.get("kv_usage_p95"),
        "kv_full_fraction": engine.get("kv_full_fraction"),
        "preemptions_per_task": _ratio(engine.get("preemptions"), n, 2),
        "engine_prefix_hit_rate": engine.get("prefix_hit_rate"),
        "cache_hit": _ratio(all_cached, all_in),
        "recomputed_prefill_per_solved": _ratio(engine.get("prefill_tokens_computed"), passed, 0),
        "waiting_requests_mean": engine.get("waiting_mean"),
        # 3. a team needs more KV
        "kv_token_s_per_task": _ratio(kv_total, n, 0),
        "kv_token_s_per_solved": _ratio(kv_total, passed, 0),
        "kv_gb_s_per_task": gb(kv_total / n) if n else None,
        "kv_waiting_share": _ratio(kv_wait, kv_total),
        "kv_waiting_tools_share": _ratio(kv_wait - kv_wait_agents, kv_total),
        "kv_waiting_agents_share": _ratio(kv_wait_agents, kv_total),
        "kv_demand": demand_curve(rows, capacity),
        "io_ratio": _ratio(all_in, all_out, 1),
        "cache_reuse": cache_reuse(rows),
        "multi_agent": multi_agent(rows),
        "faster_gpu": _faster_gpu(rows),
        "agent_time_s_per_task": _ratio(sum(b - a for a, b in agent_spans) / 1000.0, len(agent_spans), 1)
        if agent_spans else None,
        "parallelism": _ratio(sum_ms, union_ms, 2),
        # conclusion
        "gpu_hours_per_solved": _ratio(gpu_h, passed) if gpu_h is not None else None,
        "solved_per_gpu_hour": _ratio(passed, gpu_h, 2) if gpu_h else None,
        "tasks_per_gpu_hour": _ratio(n, gpu_h, 2) if gpu_h else None,
        "gpu_hours_per_task": _ratio(gpu_h, n, 6) if gpu_h is not None else None,
        "tokens_per_task": _ratio(all_in + all_out, n, 0),
        "by_role": {
            role: {
                "requests": tok[role]["requests"],
                "kv_token_s_per_task": _ratio(kv_role[role]["token_s"], n, 0),
                "kv_share": _ratio(kv_role[role]["token_s"], kv_total),
                "kv_waiting_share": _ratio(kv_role[role]["waiting_token_s"], kv_role[role]["token_s"]),
                "kv_waiting_agents_share": _ratio(kv_role[role]["waiting_agents_token_s"], kv_role[role]["token_s"]),
                "cache_hit": _ratio(tok[role]["cached_tokens"], tok[role]["input_tokens"]),
                "io_ratio": _ratio(tok[role]["input_tokens"], tok[role]["output_tokens"], 1),
            }
            for role in roles
        },
        "inputs": {"gpus": gpus, "time_basis": basis if gpu_h is not None else None,
                   "gpu_time_s": round(basis_s, 1) if basis_s else None, "kv_capacity_tokens": capacity,
                   "kv_bytes_per_token": kv_bytes_per_token, "engine_samples": engine.get("samples")},
    }


def compare(team: Mapping[str, Any], baseline: Mapping[str, Any]) -> Dict[str, Any]:
    """A team against the single agent on the same tasks and hardware."""
    def rel(key: str) -> Optional[float]:
        a, b = team.get(key), baseline.get(key)
        return round(a / b - 1.0, 4) if a is not None and b else None

    acc_t, acc_b = team.get("accuracy"), baseline.get("accuracy")
    t_team, t_base = team.get("agent_time_s_per_task"), baseline.get("agent_time_s_per_task")
    kv_team, kv_base = team.get("kv_token_s_per_task"), baseline.get("kv_token_s_per_task")
    speedup = round(t_base / t_team, 3) if t_team and t_base else None
    memory = round(kv_team / kv_base, 3) if kv_team and kv_base else None
    return {
        "accuracy_delta": round(acc_t - acc_b, 4) if acc_t is not None and acc_b is not None else None,
        "speedup": speedup,  # single agent's time per task / the team's
        "kv_memory_ratio": memory,  # the team's KV memory-time per task / the single agent's
        "speedup_per_memory": round(speedup / memory, 3) if speedup and memory else None,
        "kv_token_s_per_task_change": rel("kv_token_s_per_task"),
        "gpu_hours_per_task_change": rel("gpu_hours_per_task"),
        "tokens_per_task_change": rel("tokens_per_task"),
        "gpu_hours_per_solved_change": rel("gpu_hours_per_solved"),
    }


# --------------------------------------------------------------------------- #
# Reading a results directory
# --------------------------------------------------------------------------- #

def _run_of(row: Mapping[str, Any]) -> Tuple[Any, ...]:
    """Which run of which task a row is about: the task, Harbor's trial, and when it started.
    Two runs of a task differ in the last two, a run recorded twice in none."""
    starts = [st.get("start_ms") for st in row.get("turn_stats") or [] if isinstance(st, dict) and st.get("start_ms")]
    execution = (row.get("agentcard") or {}).get("agent_execution") or {}
    return row.get("task_id"), row.get("harbor_trial"), execution.get("started_ms") or min(starts, default=None)


def load_rows(results: Path) -> List[Dict[str, Any]]:
    """The rows of a results.jsonl, each run once (a file put together from several can hold
    one twice; its last row counts). Says what it leaves out."""
    read, damaged = read_jsonl(Path(results))
    runs: Dict[Any, Dict[str, Any]] = {}
    for i, row in enumerate(read):
        run = _run_of(row)
        runs[run if row.get("task_id") is not None and run[1:] != (None, None) else i] = row
    if damaged:
        print(f"{results}: skipped {len(damaged)} unreadable line(s), first {damaged[0]}", file=sys.stderr)
    if len(runs) < len(read):
        print(f"{results}: {len(read) - len(runs)} row(s) repeat a run already in the file, counted once", file=sys.stderr)
    return list(runs.values())


def wall_time_from_teas(results: Path) -> Optional[float]:
    """Job wall time (s) from the TEAS metrics file next to results.jsonl (fallback GPU time)."""
    for path in reversed(sorted(Path(results).parent.glob("metrics_*.json"))):
        try:
            return float(json.loads(path.read_text(encoding="utf-8"))["performance"]["total_wall_time_min"]) * 60.0
        except (OSError, ValueError, KeyError, TypeError):
            continue
    return None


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
    from agent_cap.metrics.engine import load_samples, summarize

    results = Path(results)
    samples = load_samples(results.parent / "engine_metrics.jsonl")
    engine = summarize(samples, gpus=gpus, peak_tflops=peak_tflops, peak_tbps=peak_tbps) if samples else {}
    job = job_metrics(
        load_rows(results), gpus=gpus,
        wall_time_s=wall_time_s if wall_time_s is not None else wall_time_from_teas(results),
        engine=engine, kv_capacity_tokens=kv_capacity_tokens, kv_bytes_per_token=kv_bytes_per_token,
    )
    job["engine"] = engine
    return job


# --------------------------------------------------------------------------- #
# Text report
# --------------------------------------------------------------------------- #

def _get(d: Mapping[str, Any], key: str) -> Any:
    """``a.b.c`` lookups into nested dicts."""
    for part in key.split("."):
        if not isinstance(d, Mapping):
            return None
        d = d.get(part)
    return d


def _fmt(v: Any, kind: str = "") -> str:
    if v is None:
        return "-"
    if kind == "pct":
        return f"{v:.1%}"
    if kind == "int":
        return f"{v:,.0f}"
    if kind == "x":
        return f"{v:.2f}x"
    return f"{v:g}" if isinstance(v, (int, float)) else str(v)


REPORT = [
    ("accuracy", "accuracy", "pct"),
    ("New question: faster GPU (docs/multi_agent.md)", None, ""),
    ("task speedup if the GPU were 2x faster", "faster_gpu.speedup_gpu_2x", "x"),
    ("   the typical (median) task", "faster_gpu.speedup_gpu_2x_p50", "x"),
    ("   ceiling: no GPU can make the task faster", "faster_gpu.speedup_gpu_inf", "x"),
    ("   the typical (median) task", "faster_gpu.speedup_gpu_inf_p50", "x"),
    ("   task speedup, prefill 2x faster", "faster_gpu.speedup_prefill_2x", "x"),
    ("   task speedup, decode 2x faster", "faster_gpu.speedup_decode_2x", "x"),
    ("GPU share of the critical path", "faster_gpu.gpu_share", "pct"),
    ("   prefill (compute)", "faster_gpu.prefill_share", "pct"),
    ("   decode (HBM bandwidth)", "faster_gpu.decode_share", "pct"),
    ("   tools", "faster_gpu.tools_share", "pct"),
    ("   hand-offs between agents", "faster_gpu.handoff_share", "pct"),
    ("   start-up, wrap-up, other", "faster_gpu.other_share", "pct"),
    ("   (against a run on another GPU: python -m agent_cap.metrics validate)", None, ""),
    ("Multi-agent metrics (docs/multi_agent.md)", None, ""),
    ("1. active agents (in a model call), mean", "multi_agent.agents_in_calls", ""),
    ("   alive agents (context kept), mean", "multi_agent.agents_alive", ""),
    ("2. memory idle waiting on other agents", "kv_waiting_agents_share", "pct"),
    ("3. overlap (2+ agents calling at once)", "multi_agent.overlap_share", "pct"),
    ("4. coordination share of GPU work", "multi_agent.coordination_work_share", "pct"),
    ("   context still cached after a wait", "cache_reuse.resume_hit", "pct"),
    ("Details", None, ""),
    ("   agents per task", "multi_agent.agents_per_task", ""),
    ("   KV memory-time per task (token-s)", "kv_token_s_per_task", "int"),
    ("   of which waiting on tools", "kv_waiting_tools_share", "pct"),
    ("   context recomputed after waits / task", "cache_reuse.recomputed_after_wait_per_task", "int"),
    ("   subagents' first prompt already cached", "multi_agent.subagent_first_prompt_cached", "pct"),
    ("   task time, median (s)", "faster_gpu.task_s_p50", ""),
    ("   task time, p95 (s)", "faster_gpu.task_s_p95", ""),
    ("   time to first token, median (s)", "response_times.ttft_s_p50", ""),
    ("   time to first token, p95 (s)", "response_times.ttft_s_p95", ""),
    ("   decode per token, median (ms)", "response_times.decode_ms_per_token_p50", ""),
    ("   decode per token, p95 (ms)", "response_times.decode_ms_per_token_p95", ""),
    ("   agent time per task, mean (s)", "agent_time_s_per_task", ""),
    ("   tokens per task", "tokens_per_task", "int"),
    ("   GPU-hours per solved task", "gpu_hours_per_solved", ""),
    ("Engine (only with --engine-metrics)", None, ""),
    ("   engine busy (requests running)", "engine_busy_fraction", "pct"),
    ("   KV-cache usage while serving, p95", "kv_usage_p95", "pct"),
    ("   preemptions per task", "preemptions_per_task", ""),
    ("   prefix-cache hit rate (engine)", "engine_prefix_hit_rate", "pct"),
]


def _problems(job: Mapping[str, Any]) -> List[str]:
    """The gaps of ``data_check`` that are there, each with the metric it affects."""
    c = job.get("data_check") or {}
    shifted = (job.get("faster_gpu") or {}).get("tasks_clock_shifted")
    out = []
    if n := c.get("tasks_not_evaluated"):
        out.append(f"{n} of {c['tasks']} tasks were not evaluated; accuracy is over the others")
    if n := c.get("tasks_without_timed_calls"):
        out.append(f"{n} of {c['tasks']} tasks have no timed model calls; the faster-GPU and multi-agent metrics leave them out")
    if share := c.get("calls_without_first_token"):
        out.append(f"{share:.0%} of the calls have no first-token time and count as decode; run with --meter for the "
                   "prefill/decode split")
    if share := c.get("calls_without_tool_names"):
        out.append(f"{share:.0%} of the calls have no tool names; who waits on whom is estimated from overlaps. "
                   "Re-export the job with python -m agent_cap.harbor export")
    if c.get("cached_tokens_reported") is False:
        out.append("no call reports cached tokens, so whole prompts count as computed: metric 4, the coordination share, "
                   "and cache hits are off. Serve with --enable-prompt-tokens-details (vLLM) or --enable-cache-report (SGLang)")
    if shifted:
        out.append(f"{shifted} of {c.get('tasks')} tasks have model calls outside the agent's run: two clocks are apart. "
                   "The run was moved to contain them")
    return out


def format_report(job: Mapping[str, Any], base: Optional[Mapping[str, Any]] = None,
                  cmp: Optional[Mapping[str, Any]] = None) -> str:
    cols = [("this job", job)] + ([("baseline", base)] if base else [])
    lines = [f"{'':46s}" + "".join(f"{name:>14s}" for name, _ in cols)]
    for label, key, kind in REPORT:
        if key is None:
            lines.append(label)
            continue
        if key.startswith("cmp."):  # team against the baseline: one value, in the first column
            lines.append(f"{label:46s}" + f"{_fmt(_get(cmp or {}, key[4:]), kind):>14s}")
            continue
        lines.append(f"{label:46s}" + "".join(f"{_fmt(_get(d, key), kind):>14s}" for _, d in cols))
    for name, d in cols:
        by_wait = (d.get("cache_reuse") or {}).get("resume_hit_by_wait") or {}
        if by_wait:
            lines.append(f"   {name}: context still cached, by wait length: "
                         + ", ".join(f"{k} {v:.0%}" for k, v in by_wait.items()))
        demand = d.get("kv_demand") or {}
        if demand.get("capacity_tokens"):
            lines.append(f"   {name}: peak KV demand {demand['peak_tokens']:,} tokens = "
                         f"{demand['peak_over_capacity']:.2f}x capacity; above capacity "
                         f"{demand['time_over_capacity']:.1%} of the time")
        basis = (d.get("inputs") or {}).get("time_basis")
        if basis:
            lines.append(f"   {name}: GPU time from {basis} ({d['inputs']['gpu_time_s']} s x {d['inputs']['gpus']} GPUs)")
    lines.append("per role (this job): requests, KV share; of its KV: waiting, waiting on agents; cache hit, input:output")
    for role, v in job["by_role"].items():
        lines.append(f"  {role:16s} {v['requests']:>6d} {_fmt(v['kv_share'], 'pct'):>8s} "
                     f"{_fmt(v['kv_waiting_share'], 'pct'):>8s} {_fmt(v['kv_waiting_agents_share'], 'pct'):>8s} "
                     f"{_fmt(v['cache_hit'], 'pct'):>8s} {_fmt(v['io_ratio']):>8s}")
    if cmp:
        d = cmp.get("accuracy_delta")
        parts = [f"accuracy {d * 100:+.1f} pp" if d is not None else "accuracy -"]
        for key, label in (("speedup", "speedup"), ("kv_memory_ratio", "KV memory-time"),
                           ("speedup_per_memory", "speedup per memory")):
            v = cmp.get(key)
            parts.append(f"{label} {v:.2f}x" if v is not None else f"{label} -")
        for key, label in (("kv_token_s_per_task_change", "KV demand per task"),
                           ("gpu_hours_per_task_change", "GPU-hours per task"),
                           ("tokens_per_task_change", "tokens per task"),
                           ("gpu_hours_per_solved_change", "GPU-hours per solved task")):
            v = cmp.get(key)
            parts.append(f"{label} {v:+.0%}" if v is not None else f"{label} -")
        lines.append("this job vs baseline: " + "; ".join(parts))
    for name, d in cols:
        lines += [f"check, {name}: {problem}" for problem in _problems(d)]
    return "\n".join(lines)


__all__ = ["agent_interval_ms", "cache_reuse", "compare", "multi_agent", "data_check", "demand_curve", "format_report", "job_from_results", "job_metrics",
           "kv_demand", "kv_holds", "load_rows", "response_times", "task_metrics"]
