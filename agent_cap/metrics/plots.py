"""Figures for the memory-bound claim, from a concurrency sweep (``python -m agent_cap.metrics sweep``).

One PNG, four panels, one per step of the argument:

(a) tasks per GPU-hour against concurrency: where throughput stops growing;
(b) KV-cache usage p95 and MFU against concurrency: memory full, compute idle;
(c) KV demand per task by agent: in calls, waiting on tools, waiting on other agents;
(d) GPU-hours per solved task against concurrency: the cost.

Needs matplotlib (``pip install matplotlib``).
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List, Mapping

# reference categorical palette (light), fixed order; text and grid inks
SERIES = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]
TEXT, TEXT2, GRID, SURFACE = "#191919", "#666666", "#e5e5e5", "#ffffff"


def _style(ax, title: str, ylabel: str, xlabel: str = "concurrent tasks") -> None:
    ax.set_title(title, loc="left", fontsize=11, color=TEXT, fontweight="bold")
    ax.set_ylabel(ylabel, color=TEXT2, fontsize=9)
    if xlabel:
        ax.set_xlabel(xlabel, color=TEXT2, fontsize=9)
    ax.tick_params(colors=TEXT2, labelsize=8, length=0)
    ax.grid(axis="y", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    ax.spines["bottom"].set_color(GRID)


def _lines(ax, by_cfg: Mapping[str, List[Mapping[str, Any]]], key: str, colors: Mapping[str, str],
           style: str = "-", label_suffix: str = "") -> List[tuple]:
    """Draw one line per configuration; return (label, x, y, color, style) of each line's end."""
    ends = []
    for cfg, rows in by_cfg.items():
        pts = [(r["concurrency"], r[key]) for r in rows if r.get(key) is not None]
        if not pts:
            continue
        xs, ys = zip(*pts)
        ax.plot(xs, ys, linestyle=style, color=colors[cfg], linewidth=2, marker="o", markersize=6,
                markeredgecolor=SURFACE, markeredgewidth=1.5)
        ends.append((cfg + label_suffix, xs[-1], ys[-1], colors[cfg], style))
    return ends


def _end_labels(ax, ends: List[tuple], min_gap_px: float = 12.0) -> None:
    """Name each line at its right end, nudging labels apart so they never overlap."""
    if not ends:
        return
    ax.figure.canvas.draw()  # settle the axis limits
    to_px = ax.transData.transform
    items = sorted(((to_px((x, y))[1], label, x, y) for label, x, y, _, _ in ends), key=lambda t: t[0])
    placed: List[float] = []
    for py, label, x, y in items:
        target = max(py, placed[-1] + min_gap_px) if placed else py
        placed.append(target)
        ax.annotate(label, (x, y), xytext=(7, target - py), textcoords="offset points",
                    va="center", fontsize=8, color=TEXT, annotation_clip=False)


def _legend(ax, ends: List[tuple], loc: str) -> None:
    """Legend with line samples only (a marker would cut a solid sample in two)."""
    from matplotlib.lines import Line2D

    handles = [Line2D([], [], color=c, linestyle=st, linewidth=2, label=label) for label, _, _, c, st in ends]
    ax.legend(handles=handles, frameon=False, fontsize=8, loc=loc, handlelength=2.8)


def plot_sweep(data: Mapping[str, Any], out: Path, title: str = "") -> Path:
    """``data`` is the JSON written by ``sweep`` ({"rows": [...], "verdicts": {...}})."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    rows = [r for r in data["rows"] if r.get("concurrency") is not None]
    verdicts = data.get("verdicts") or {}
    # the single-agent baseline first, so it keeps the first color in every figure
    configs = sorted(dict.fromkeys(r["config"] for r in rows), key=lambda c: (c != "single", c.startswith("team"), c))
    colors = {cfg: SERIES[i % len(SERIES)] for i, cfg in enumerate(configs)}
    by_cfg: Dict[str, List[Mapping[str, Any]]] = {c: sorted((r for r in rows if r["config"] == c),
                                                            key=lambda r: r["concurrency"]) for c in configs}
    concs = sorted({r["concurrency"] for r in rows})

    fig, axes = plt.subplots(2, 2, figsize=(12, 8.5), facecolor=SURFACE)
    (a, b), (c, d) = axes

    for ax in (a, b, d):
        ax.set_xscale("log", base=2)
        ax.set_xticks(concs, [str(x) for x in concs])
        ax.minorticks_off()

    # (a) throughput, with each configuration's saturation point
    ends_a = _lines(a, by_cfg, "tasks_per_gpu_hour", colors)
    for cfg, v in verdicts.items():
        sat = next((r for r in by_cfg.get(cfg, []) if r["concurrency"] == v.get("saturation_concurrency")), None)
        if sat and sat.get("tasks_per_gpu_hour") is not None and not str(v.get("verdict", "")).startswith("not"):
            a.plot([sat["concurrency"]], [sat["tasks_per_gpu_hour"]], "o", markersize=14, markerfacecolor="none",
                   markeredgecolor=colors[cfg], markeredgewidth=2)
            a.annotate(v["verdict"], (sat["concurrency"], sat["tasks_per_gpu_hour"]), xytext=(10, -16),
                       textcoords="offset points", ha="left", fontsize=8, color=TEXT2)
    _style(a, "(a) Throughput: where it stops growing", "tasks per GPU-hour")
    _legend(a, ends_a, "best")
    _end_labels(a, ends_a)

    # (b) memory full, compute idle: one percentage axis, line style tells the measure
    ends_b = _lines(b, by_cfg, "kv_usage_p95", colors, "-", " KV p95")
    ends_b += _lines(b, by_cfg, "mfu", colors, "--", " MFU")
    b.axhline(0.9, color=TEXT2, linewidth=1, linestyle=":")
    b.annotate("90% KV", (concs[0], 0.9), xytext=(0, 4), textcoords="offset points", fontsize=8, color=TEXT2)
    b.set_ylim(0, 1.05)
    b.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0))
    _style(b, "(b) Memory fills, compute stays idle", "KV-cache usage p95 (solid), MFU (dashed)")
    _legend(b, ends_b, "best")
    _end_labels(b, ends_b)

    # (c) KV demand per task by role, at each configuration's lowest concurrency
    roles = list(dict.fromkeys(role for r in rows for role in (r.get("by_role") or {})))
    role_color = {role: SERIES[(len(configs) + i) % len(SERIES)] for i, role in enumerate(roles)}
    for i, cfg in enumerate(configs):
        first = by_cfg[cfg][0]
        left = 0.0
        for role, v in (first.get("by_role") or {}).items():
            total = float(v.get("kv_token_s_per_task") or 0.0)
            waiting = total * float(v.get("kv_waiting_share") or 0.0)
            on_agents = total * float(v.get("kv_waiting_agents_share") or 0.0)
            parts = (("in calls", total - waiting, None), ("waiting on tools", waiting - on_agents, "////"),
                     ("waiting on agents", on_agents, "xxxx"))
            for part, width, hatch in parts:
                if width <= 0:
                    continue
                c.barh(i, width, left=left, height=0.55, color=role_color[role], edgecolor=SURFACE,
                       linewidth=2, hatch=hatch, alpha=0.55 if hatch else 1.0)
                left += width
            if total > 0 and total / max(1.0, sum(float(x.get("kv_token_s_per_task") or 0)
                                                    for x in first["by_role"].values())) > 0.08:
                c.annotate(role, (left - total / 2, i), ha="center", va="center", fontsize=8, color=TEXT)
    c.set_yticks(range(len(configs)), [f"{cfg} (c={by_cfg[cfg][0]['concurrency']})" for cfg in configs])
    c.set_ylim(len(configs) - 0.4 + 0.9, -0.6)  # first configuration on top; headroom below for the legend
    from matplotlib.patches import Patch

    handles = [Patch(color=role_color[r], label=r) for r in roles]
    handles += [Patch(facecolor="#bbbbbb", edgecolor=SURFACE, label="in calls"),
                Patch(facecolor="#bbbbbb", edgecolor=SURFACE, hatch="////", alpha=0.55, label="waiting on tools"),
                Patch(facecolor="#bbbbbb", edgecolor=SURFACE, hatch="xxxx", alpha=0.55, label="waiting on agents")]
    c.legend(handles=handles, frameon=False, fontsize=8, loc="lower left", ncol=min(4, len(handles)))
    c.xaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(
        lambda v, _: f"{v / 1e6:g}M" if v >= 1e6 else (f"{v / 1e3:g}k" if v >= 1e3 else f"{v:g}")))
    _style(c, "(c) Who holds the KV cache, and while doing what", "", "KV demand per task (token-seconds)")
    c.grid(axis="x", color=GRID, linewidth=0.8)
    c.grid(axis="y", visible=False)

    # (d) cost
    ends_d = _lines(d, by_cfg, "gpu_hours_per_solved", colors)
    _style(d, "(d) Cost per solved task (lower is better)", "GPU-hours per solved task")
    _legend(d, ends_d, "best")
    _end_labels(d, ends_d)
    if title:
        fig.suptitle(title, x=0.01, ha="left", fontsize=12, color=TEXT)
    fig.tight_layout(h_pad=2.5, w_pad=2.5)
    out = Path(out)
    fig.savefig(out, dpi=200, facecolor=SURFACE)
    plt.close(fig)
    return out


def plot_from_file(sweep_json: Path, out: Path, title: str = "") -> Path:
    return plot_sweep(json.loads(Path(sweep_json).read_text(encoding="utf-8")), out, title)


__all__ = ["plot_sweep", "plot_from_file"]
