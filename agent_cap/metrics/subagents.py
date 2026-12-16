"""How each agent of a task (subagent, teammate, lead, planner, executor) uses the GPU.

From request times and tokens only (``results.jsonl``), per agent:

* time in model calls, and time waiting on tools or on other agents;
* estimated GPU time: while ``n`` requests (of any task of the job) are in
  flight on the engine, each is credited ``1/n`` of the elapsed time
  (processor sharing; an estimate, not a measurement);
* the mean number of requests in flight during its calls: how much it was
  batched with others;
* prefill tokens computed (prompt minus cached), cached tokens, decode tokens;
* how much of its context the prefix cache still held when it called again
  after a wait (``kept``; see ``agent_cap.metrics.team.cache_reuse``);
* KV held (context tokens x time; see ``agent_cap.metrics.team.kv_holds``).

``timeline`` draws one task: a lane per agent, its calls (prefill, decode) and
waits, the KV each agent holds over time, and the requests in flight.
"""

from __future__ import annotations

from collections import defaultdict
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

from agent_cap.metrics.requests import requests_of
from agent_cap.metrics.team import agent_interval_ms, kv_holds


def _shares(intervals: Sequence[Tuple[float, float, Any]]) -> Dict[Any, Tuple[float, float]]:
    """Processor sharing over intervals: key -> (credited time, time-weighted mean concurrency)."""
    events = []
    for a, b, key in intervals:
        if b > a:
            events += [(a, 1, key), (b, -1, key)]
    events.sort(key=lambda e: (e[0], e[1]))
    active: Dict[Any, int] = defaultdict(int)
    credit: Dict[Any, float] = defaultdict(float)
    weighted: Dict[Any, float] = defaultdict(float)
    n, last = 0, None
    for t, d, key in events:
        if last is not None and n > 0 and t > last:
            for k, c in active.items():
                if c:
                    credit[k] += c * (t - last) / n
                    weighted[k] += c * (t - last) * n
        active[key] += d
        n += d
        last = t
    totals: Dict[Any, float] = defaultdict(float)
    for a, b, key in intervals:
        totals[key] += max(0.0, b - a)
    return {key: (credit[key], weighted[key] / total if total else 0.0) for key, total in totals.items()}


def agent_usage(rows: Sequence[Mapping[str, Any]]) -> Dict[str, Any]:
    """Per-agent use of the GPU over a job, totals and per task where the agent appears."""
    intervals = []
    per_req = []
    for i, row in enumerate(rows):
        for j, r in enumerate(requests_of(row)):
            intervals.append((r["start"], r["end"], (i, j)))
            per_req.append((i, j, r))
    shares = _shares(intervals)
    agents: Dict[str, Dict[str, float]] = defaultdict(lambda: defaultdict(float))
    tasks_with: Dict[str, set] = defaultdict(set)
    for i, j, r in per_req:
        a = agents[r["role"]]
        tasks_with[r["role"]].add(i)
        call_ms = r["end"] - r["start"]
        gpu_ms, conc = shares.get((i, j), (0.0, 0.0))
        a["requests"] += 1
        a["call_s"] += call_ms / 1000.0
        a["gpu_s"] += gpu_ms / 1000.0
        a["conc_weighted"] += conc * call_ms
        a["prefill_tokens"] += max(0, r["input"] - r["cached"])
        a["cached_tokens"] += r["cached"]
        a["decode_tokens"] += r["output"]
    for i, row in enumerate(rows):
        for role, s, e, ctx, state in kv_holds(row):
            a = agents[role]
            if state == "tools":
                a["wait_tools_s"] += (e - s) / 1000.0
            elif state == "agents":
                a["wait_agents_s"] += (e - s) / 1000.0
            a["kv_token_s"] += ctx * (e - s) / 1000.0
    from agent_cap.metrics.team import cache_reuse

    kept_by_role = cache_reuse(rows).get("resume_hit_by_role") or {}
    gpu_total = sum(a["gpu_s"] for a in agents.values()) or 1.0
    kv_total = sum(a["kv_token_s"] for a in agents.values()) or 1.0
    out: Dict[str, Any] = {}
    for role, a in agents.items():
        n = len(tasks_with[role]) or 1
        out[role] = {
            "tasks": len(tasks_with[role]),
            "requests_per_task": round(a["requests"] / n, 2),
            "call_s_per_task": round(a["call_s"] / n, 2),
            "wait_tools_s_per_task": round(a["wait_tools_s"] / n, 2),
            "wait_agents_s_per_task": round(a["wait_agents_s"] / n, 2),
            "gpu_s_per_task": round(a["gpu_s"] / n, 2),
            "gpu_share": round(a["gpu_s"] / gpu_total, 4),
            "batched_with": round(a["conc_weighted"] / (a["call_s"] * 1000.0), 2) if a["call_s"] else None,
            "prefill_tokens_per_task": round(a["prefill_tokens"] / n),
            "cached_tokens_per_task": round(a["cached_tokens"] / n),
            "decode_tokens_per_task": round(a["decode_tokens"] / n),
            "kv_token_s_per_task": round(a["kv_token_s"] / n),
            "kv_share": round(a["kv_token_s"] / kv_total, 4),
            "context_kept_after_wait": kept_by_role.get(role),
        }
    order = sorted(out, key=lambda r: min((q["start"] for _, _, q in per_req if q["role"] == r), default=0.0))
    return {role: out[role] for role in order}


def format_usage(usage: Mapping[str, Mapping[str, Any]]) -> str:
    head = (f"{'agent':12s} {'tasks':>5s} {'req/task':>8s} {'in calls':>9s} {'wait tools':>10s} {'wait agents':>11s} "
            f"{'GPU s (est)':>11s} {'GPU share':>9s} {'batched':>7s} {'prefill tok':>11s} {'decode tok':>10s} {'KV share':>8s} "
            f"{'kept':>5s}")
    lines = [head, "(seconds and tokens per task in which the agent appears)"]
    for role, u in usage.items():
        lines.append(f"{role:12s} {u['tasks']:>5d} {u['requests_per_task']:>8g} {u['call_s_per_task']:>9g} "
                     f"{u['wait_tools_s_per_task']:>10g} {u['wait_agents_s_per_task']:>11g} {u['gpu_s_per_task']:>11g} "
                     f"{u['gpu_share']:>9.1%} {u['batched_with'] if u['batched_with'] is not None else '-':>7} "
                     f"{u['prefill_tokens_per_task']:>11,} {u['decode_tokens_per_task']:>10,} {u['kv_share']:>8.1%} "
                     f"{format(u['context_kept_after_wait'], '.0%') if u.get('context_kept_after_wait') is not None else '-':>5s}")
    return "\n".join(lines)


def pick_task(rows: Sequence[Mapping[str, Any]], task: Optional[str] = None) -> Optional[int]:
    """Index of the row to draw: ``task`` (task_id or trial), else the task with most agents, then most requests."""
    if task:
        for i, r in enumerate(rows):
            if task in (r.get("task_id"), r.get("harbor_trial")):
                return i
        return None
    best = None
    for i, r in enumerate(rows):
        reqs = requests_of(r)
        key = (len({q["role"] for q in reqs}), len(reqs))
        if reqs and (best is None or key > best[0]):
            best = (key, i)
    return best[1] if best else None


# --------------------------------------------------------------------------- #
# Figures
# --------------------------------------------------------------------------- #

def _colors(roles: Sequence[str]) -> Dict[str, str]:
    from agent_cap.metrics.plots import SERIES

    return {r: SERIES[i % len(SERIES)] for i, r in enumerate(roles)}


def plot_timeline(row: Mapping[str, Any], out, title: str = ""):
    """One task: lanes of calls and waits per agent; KV held per agent; requests in flight."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import Patch

    from agent_cap.metrics.plots import GRID, SURFACE, TEXT, TEXT2, _style

    reqs = requests_of(row)
    span = agent_interval_ms(row)
    t0 = span[0] if span else min(r["start"] for r in reqs)
    roles = list(dict.fromkeys(r["role"] for r in sorted(reqs, key=lambda q: q["start"])))
    colors = _colors(roles)
    lane = {r: i for i, r in enumerate(roles)}
    sec = lambda t: (t - t0) / 1000.0  # noqa: E731

    fig, (ax, kv, inflight) = plt.subplots(3, 1, figsize=(13, 2.2 + 0.7 * len(roles) + 4.2), sharex=True,
                                           gridspec_kw={"height_ratios": [max(1.2, 0.55 * len(roles)), 1.4, 0.8]},
                                           facecolor=SURFACE)
    # lanes: waits first (thin, textured), calls on top (prefill solid, decode light)
    for role, a, b, ctx, state in kv_holds(row):  # noqa: B007
        if state == "call" or b <= a:
            continue
        ax.barh(lane[role], sec(b) - sec(a), left=sec(a), height=0.32, color=colors[role], alpha=0.35,
                hatch="////" if state == "tools" else "xxxx", edgecolor=SURFACE, linewidth=0)
    for r in reqs:
        first = r["first"] if r["first"] is not None else r["start"]
        if first > r["start"]:
            ax.barh(lane[r["role"]], sec(first) - sec(r["start"]), left=sec(r["start"]), height=0.62,
                    color=colors[r["role"]], edgecolor=SURFACE, linewidth=0.5)
        ax.barh(lane[r["role"]], sec(r["end"]) - sec(first), left=sec(first), height=0.62,
                color=colors[r["role"]], alpha=0.5, edgecolor=SURFACE, linewidth=0.5)
    ax.set_yticks(range(len(roles)), roles)
    ax.set_ylim(len(roles) - 0.4, -0.6)
    _style(ax, "Model calls and waits per agent", "", "")
    ax.grid(axis="y", visible=False)
    ax.grid(axis="x", color=GRID, linewidth=0.8)
    ax.legend(handles=[Patch(facecolor="#888888", label="prefill (to first token)"),
                       Patch(facecolor="#888888", alpha=0.5, label="decode"),
                       Patch(facecolor="#888888", alpha=0.35, hatch="////", label="waiting on tools"),
                       Patch(facecolor="#888888", alpha=0.35, hatch="xxxx", label="waiting on other agents")],
              frameon=False, fontsize=8, loc="upper center", bbox_to_anchor=(0.5, -0.02), ncol=4)

    # KV held per agent over time (stacked steps)
    holds = kv_holds(row)
    points = sorted({sec(t) for _, a, b, _, _ in holds for t in (a, b)})
    if points:
        stacks = []
        for role in roles:
            mine = [(sec(a), sec(b), ctx) for r2, a, b, ctx, _ in holds if r2 == role]
            stacks.append([sum(ctx for a, b, ctx in mine if a <= t < b) for t in points])
        kv.stackplot(points, stacks, colors=[colors[r] for r in roles], step="post", alpha=0.75,
                     edgecolor=SURFACE, linewidth=0.5, labels=roles)
        kv.set_ylim(0, max(sum(level) for level in zip(*stacks)) * 1.3 or 1)  # headroom for the legend
    kv.yaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(
        lambda v, _: f"{v / 1e3:g}k" if v >= 1e3 else f"{v:g}"))
    _style(kv, "KV cache each agent needs kept (context tokens)", "tokens", "")
    kv.legend(frameon=False, fontsize=8, loc="upper right", ncol=len(roles))

    # requests of this task in flight
    ev = sorted([(sec(r["start"]), 1) for r in reqs] + [(sec(r["end"]), -1) for r in reqs])
    xs, ys, n = [], [], 0
    for t, d in ev:
        xs.append(t)
        n += d
        ys.append(n)
    inflight.step(xs, ys, where="post", color=TEXT2, linewidth=1.5)
    end = sec(span[1]) if span else (xs[-1] if xs else 1.0)
    inflight.set_xlim(0, max(end, xs[-1] if xs else 0.0) * 1.01)  # from the agent's start
    inflight.set_yticks(range(0, max(ys or [1]) + 1))
    _style(inflight, "Requests of this task in flight on the engine", "requests", "seconds since the task started")
    fig.suptitle(title or f"{row.get('task_id', 'task')}: how each agent uses the GPU", x=0.01, ha="left",
                 fontsize=12, color=TEXT, fontweight="bold")
    fig.tight_layout(h_pad=1.8)
    fig.savefig(out, dpi=200, facecolor=SURFACE)
    plt.close(fig)
    return out


def plot_usage(usage: Mapping[str, Mapping[str, Any]], out, title: str = ""):
    """Per agent, four panels: time (calls / waits), estimated GPU time, tokens, KV held."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import Patch

    from agent_cap.metrics.plots import GRID, SURFACE, TEXT, _style

    roles = list(usage)
    colors = _colors(roles)
    fig, axes = plt.subplots(1, 4, figsize=(15, 1.6 + 0.55 * len(roles)), sharey=True, facecolor=SURFACE)
    y = range(len(roles))

    def stacked(ax, parts, hatches, alphas):
        for i, role in enumerate(roles):
            left = 0.0
            for key, hatch, alpha in zip(parts, hatches, alphas):
                w = float(usage[role].get(key) or 0.0)
                if w > 0:
                    ax.barh(i, w, left=left, height=0.6, color=colors[role], alpha=alpha, hatch=hatch,
                            edgecolor=SURFACE, linewidth=1.5)
                    left += w

    stacked(axes[0], ["call_s_per_task", "wait_tools_s_per_task", "wait_agents_s_per_task"],
            [None, "////", "xxxx"], [1.0, 0.35, 0.35])
    _style(axes[0], "Time per task", "", "seconds")
    axes[0].legend(handles=[Patch(facecolor="#888888", label="in model calls"),
                            Patch(facecolor="#888888", alpha=0.35, hatch="////", label="waiting on tools"),
                            Patch(facecolor="#888888", alpha=0.35, hatch="xxxx", label="waiting on agents")],
                   frameon=False, fontsize=7, loc="lower right")
    for i, role in enumerate(roles):
        axes[1].barh(i, usage[role]["gpu_s_per_task"], height=0.6, color=colors[role], edgecolor=SURFACE)
    _style(axes[1], "GPU time per task (estimated)", "", "seconds")
    stacked(axes[2], ["prefill_tokens_per_task", "decode_tokens_per_task"], [None, "...."], [1.0, 0.5])
    _style(axes[2], "Tokens computed per task", "", "tokens")
    axes[2].legend(handles=[Patch(facecolor="#888888", label="prefill (not cached)"),
                            Patch(facecolor="#888888", alpha=0.5, hatch="....", label="decode")],
                   frameon=False, fontsize=7, loc="lower right")
    for i, role in enumerate(roles):
        axes[3].barh(i, usage[role]["kv_token_s_per_task"], height=0.6, color=colors[role], edgecolor=SURFACE)
    _style(axes[3], "KV held per task", "", "token-seconds")
    fmt = matplotlib.ticker.FuncFormatter(lambda v, _: f"{v / 1e6:g}M" if v >= 1e6 else (f"{v / 1e3:g}k" if v >= 1e3 else f"{v:g}"))
    for ax in axes:
        ax.grid(axis="y", visible=False)
        ax.grid(axis="x", color=GRID, linewidth=0.8)
        ax.xaxis.set_major_formatter(fmt)
    axes[0].set_yticks(list(y), roles)
    axes[0].set_ylim(len(roles) - 0.4, -0.6)
    fig.suptitle(title or "How each agent uses the GPU (per task in which it appears)", x=0.01, ha="left",
                 fontsize=12, color=TEXT, fontweight="bold")
    fig.tight_layout()
    fig.savefig(out, dpi=200, facecolor=SURFACE)
    plt.close(fig)
    return out


__all__ = ["agent_usage", "format_usage", "pick_task", "plot_timeline", "plot_usage"]
