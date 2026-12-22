"""Is there anything for a router to gain? Headroom of a benchmark's teams.

From the table of ``agent_cap.routing.export``: for each benchmark, every task
was run with every candidate team. Compare

* the **best fixed team**: one team for the whole benchmark, chosen on training
  tasks (highest accuracy, then lowest cost);
* the **per-task oracle**: for each task, the team with the highest success on
  it, the cheapest one among equals.

``headroom`` = oracle accuracy − best fixed team's accuracy, on the test tasks.
It bounds what any router that picks one team per task can add. The oracle's
cost says how much cheaper the same choices could be.

A team run several times on a task counts with its mean success and mean cost.
With a single run per team and task the oracle also collects lucky successes,
so its accuracy is an upper bound.
"""

from __future__ import annotations

import math
import random
from collections import defaultdict
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

Cell = Tuple[float, Optional[float]]  # mean success, mean cost in $ (None: unknown)


def _mean(xs: Sequence[float]) -> Optional[float]:
    return sum(xs) / len(xs) if xs else None


def _std(xs: Sequence[float]) -> Optional[float]:
    if len(xs) < 2:
        return None
    m = sum(xs) / len(xs)
    return math.sqrt(sum((x - m) ** 2 for x in xs) / (len(xs) - 1))


def _round(x: Optional[float], digits: int = 4) -> Optional[float]:
    return None if x is None else round(x, digits)


def build_matrix(rows: Sequence[Mapping[str, Any]], min_coverage: float = 0.95) -> Dict[str, Any]:
    """Cells ``task -> team -> (mean success, mean cost)`` of one benchmark.

    Rows without an outcome are left out. Teams that ran fewer than
    ``min_coverage`` of the benchmark's tasks are dropped, then the tasks that
    any remaining team lacks, so that every kept team has every kept task.
    Tasks where some cost is unknown are dropped too while they are as few, so
    that one damaged record does not make every cost of the benchmark unknown.
    """
    runs: Dict[str, Dict[str, List[Tuple[float, Optional[float]]]]] = defaultdict(lambda: defaultdict(list))
    same_model: Dict[str, bool] = {}
    for r in rows:
        if r.get("success") is None:
            continue
        runs[str(r["task_id"])][r["team"]].append((1.0 if r["success"] else 0.0, r.get("cost_usd")))
        models = {info.get("model") for info in (r.get("roles") or {}).values()}
        same_model[r["team"]] = len(models) == 1
    all_tasks = sorted(runs)
    all_teams = sorted({team for cells in runs.values() for team in cells})
    teams = [t for t in all_teams
             if all_tasks and sum(t in runs[task] for task in all_tasks) / len(all_tasks) >= min_coverage]
    tasks = [task for task in all_tasks if all(t in runs[task] for t in teams)]

    cells: Dict[str, Dict[str, Cell]] = {}
    n_runs = 0
    for task in tasks:
        cells[task] = {}
        for team in teams:
            obs = runs[task][team]
            n_runs += len(obs)
            costs = [c for _, c in obs if c is not None]
            cells[task][team] = (sum(s for s, _ in obs) / len(obs),
                                 sum(costs) / len(costs) if len(costs) == len(obs) else None)
    uncosted = {t for t in tasks if any(cost is None for _, cost in cells[t].values())}
    if len(uncosted) <= (1 - min_coverage) * len(tasks) + 1e-9:
        tasks = [t for t in tasks if t not in uncosted]
        n_runs -= sum(len(runs[t][team]) for t in uncosted for team in teams)
        for t in uncosted:
            del cells[t]
    return {
        "tasks": tasks, "teams": teams, "cells": cells, "same_model": same_model,
        "teams_dropped": sorted(set(all_teams) - set(teams)),
        "tasks_dropped": len(all_tasks) - len(tasks),
        "runs_per_cell": _round(n_runs / (len(tasks) * len(teams)), 2) if tasks and teams else None,
    }


def _team_score(cells: Mapping[str, Mapping[str, Cell]], tasks: Sequence[str], team: str) -> Tuple[float, Optional[float]]:
    """Accuracy and mean cost per task of one team on these tasks."""
    acc = sum(cells[t][team][0] for t in tasks) / len(tasks)
    costs = [cells[t][team][1] for t in tasks]
    cost = None if any(c is None for c in costs) else sum(costs) / len(costs)  # type: ignore[arg-type]
    return acc, cost


def _best_team(cells: Mapping[str, Mapping[str, Cell]], tasks: Sequence[str], teams: Sequence[str]) -> Optional[str]:
    """Highest accuracy on these tasks; among equals the cheapest, then by name."""
    if not teams or not tasks:
        return None

    def key(team: str) -> Tuple[float, float, str]:
        acc, cost = _team_score(cells, tasks, team)
        return (-acc, math.inf if cost is None else cost, team)

    return min(teams, key=key)


def _oracle(cells: Mapping[str, Mapping[str, Cell]], tasks: Sequence[str], teams: Sequence[str]) -> Tuple[float, Optional[float]]:
    """Per task the team with the highest success, the cheapest among equals."""
    acc = 0.0
    costs: List[Optional[float]] = []
    for t in tasks:
        success, cost, _ = min(((cells[t][team][0], cells[t][team][1], team) for team in teams),
                               key=lambda c: (-c[0], math.inf if c[1] is None else c[1], c[2]))
        acc += success
        costs.append(cost)
    return acc / len(tasks), (None if any(c is None for c in costs) else sum(costs) / len(costs))  # type: ignore[arg-type]


def _evaluate(cells: Mapping[str, Mapping[str, Cell]], train: Sequence[str], test: Sequence[str],
              teams: Sequence[str], same_model: Mapping[str, bool]) -> Dict[str, Any]:
    fixed = _best_team(cells, train, teams)
    single = _best_team(cells, train, [t for t in teams if same_model.get(t)])
    fixed_acc, fixed_cost = _team_score(cells, test, fixed)  # type: ignore[arg-type]
    oracle_acc, oracle_cost = _oracle(cells, test, teams)
    single_acc = _team_score(cells, test, single)[0] if single else None
    return {
        "best_fixed_team": fixed, "best_fixed_accuracy": fixed_acc, "best_fixed_cost_usd": fixed_cost,
        "best_single_model_team": single, "best_single_model_accuracy": single_acc,
        "mean_team_accuracy": sum(_team_score(cells, test, t)[0] for t in teams) / len(teams),
        "oracle_accuracy": oracle_acc, "oracle_cost_usd": oracle_cost,
        "headroom": oracle_acc - fixed_acc,
        "oracle_cost_ratio": oracle_cost / fixed_cost if oracle_cost is not None and fixed_cost else None,
    }


def benchmark_headroom(rows: Sequence[Mapping[str, Any]], *, splits: int = 5, train_fraction: float = 0.5,
                       seed: int = 0, min_coverage: float = 0.95) -> Dict[str, Any]:
    """Headroom of one benchmark. ``splits`` random train/test splits, averaged; with
    ``splits=0`` the best fixed team is chosen and scored on all tasks (hindsight)."""
    m = build_matrix(rows, min_coverage)
    tasks, teams, cells = m["tasks"], m["teams"], m["cells"]
    out: Dict[str, Any] = {
        "tasks": len(tasks), "teams": len(teams), "runs_per_cell": m["runs_per_cell"],
        "teams_dropped": m["teams_dropped"], "tasks_dropped": m["tasks_dropped"],
    }
    if len(teams) < 2 or len(tasks) < 2:
        return {**out, "note": "needs at least 2 teams that ran the same 2 tasks"}

    best = [max(cells[t][team][0] for team in teams) for t in tasks]
    worst = [min(cells[t][team][0] for team in teams) for t in tasks]
    out.update({
        # what a router can change: tasks that some teams solve and others do not
        "tasks_no_team_solves": _round(sum(b == 0 for b in best) / len(tasks)),
        "tasks_every_team_solves": _round(sum(w == 1 for w in worst) / len(tasks)),
        "tasks_routable": _round(sum(b > w for b, w in zip(best, worst)) / len(tasks)),
    })

    evals = []
    if splits <= 0:
        evals.append(_evaluate(cells, tasks, tasks, teams, m["same_model"]))
    else:
        rng = random.Random(seed)
        n_train = min(max(1, round(len(tasks) * train_fraction)), len(tasks) - 1)
        for _ in range(splits):
            order = tasks[:]
            rng.shuffle(order)
            evals.append(_evaluate(cells, order[:n_train], order[n_train:], teams, m["same_model"]))

    def avg(key: str) -> Optional[float]:
        vals = [e[key] for e in evals if e[key] is not None]
        return _round(_mean(vals)) if len(vals) == len(evals) else None

    picks: Dict[str, int] = defaultdict(int)
    for e in evals:
        picks[e["best_fixed_team"]] += 1
    out.update({
        "selection": "chosen and scored on all tasks" if splits <= 0
        else f"chosen on {train_fraction:.0%} of the tasks, scored on the rest, {splits} splits",
        "best_fixed_team": max(sorted(picks), key=lambda t: picks[t]),
        "best_fixed_team_picked": f"{max(picks.values())}/{len(evals)}",
        "best_single_model_accuracy": avg("best_single_model_accuracy"),
        "mean_team_accuracy": avg("mean_team_accuracy"),
        "best_fixed_accuracy": avg("best_fixed_accuracy"),
        "oracle_accuracy": avg("oracle_accuracy"),
        "headroom": avg("headroom"),
        "headroom_std": _round(_std([e["headroom"] for e in evals])),
        "best_fixed_cost_usd": _round(_mean([e["best_fixed_cost_usd"] for e in evals if e["best_fixed_cost_usd"] is not None])
                                      if all(e["best_fixed_cost_usd"] is not None for e in evals) else None, 6),
        "oracle_cost_usd": _round(_mean([e["oracle_cost_usd"] for e in evals if e["oracle_cost_usd"] is not None])
                                  if all(e["oracle_cost_usd"] is not None for e in evals) else None, 6),
        "oracle_cost_ratio": avg("oracle_cost_ratio"),
        "splits": evals,
    })
    return out


def headroom(rows: Sequence[Mapping[str, Any]], **kwargs: Any) -> Dict[str, Dict[str, Any]]:
    """Headroom per benchmark of the table."""
    by_benchmark: Dict[str, List[Mapping[str, Any]]] = defaultdict(list)
    for r in rows:
        by_benchmark[str(r.get("benchmark") or "")].append(r)
    return {b: benchmark_headroom(rs, **kwargs) for b, rs in sorted(by_benchmark.items())}


def _pct(x: Optional[float]) -> str:
    return "-" if x is None else f"{x:.1%}"


def format_headroom(result: Mapping[str, Mapping[str, Any]]) -> str:
    lines = []
    for bench, h in result.items():
        lines.append(f"{bench}: {h['tasks']} tasks, {h['teams']} teams"
                     + (f", {h['runs_per_cell']:g} run(s) per team and task" if h.get("runs_per_cell") else ""))
        if h.get("teams_dropped") or h.get("tasks_dropped"):
            lines.append(f"  left out: {len(h['teams_dropped'])} teams that ran too few tasks, "
                         f"{h['tasks_dropped']} tasks that a kept team lacks or whose cost is unknown")
        if h.get("note"):
            lines.append(f"  {h['note']}")
            continue
        point = (h["headroom"] or 0.0) * 100
        std = f" (std {h['headroom_std'] * 100:.1f})" if h.get("headroom_std") is not None else ""
        lines += [
            f"  tasks no team solves / every team solves / routable: {_pct(h['tasks_no_team_solves'])} / "
            f"{_pct(h['tasks_every_team_solves'])} / {_pct(h['tasks_routable'])}",
            f"  best fixed team, {h['selection']}: {h['best_fixed_team']} (picked {h['best_fixed_team_picked']})",
            f"  {'best single model':28s}{_pct(h['best_single_model_accuracy']):>8s}",
            f"  {'mean over teams':28s}{_pct(h['mean_team_accuracy']):>8s}",
            f"  {'best fixed team':28s}{_pct(h['best_fixed_accuracy']):>8s}",
            f"  {'per-task oracle':28s}{_pct(h['oracle_accuracy']):>8s}",
            f"  {'headroom':28s}{point:>+7.1f} points{std}",
        ]
        if h.get("oracle_cost_ratio") is not None:
            lines.append(f"  cost per task: best fixed ${h['best_fixed_cost_usd']:.4f}, oracle ${h['oracle_cost_usd']:.4f} "
                         f"({h['oracle_cost_ratio']:.2f}x)")
        else:
            lines.append("  cost per task: unknown (some runs have no cost; check the price table)")
        if h.get("runs_per_cell") is not None and h["runs_per_cell"] < 1.5:
            lines.append("  one run per team and task: the oracle also counts lucky successes, so this headroom is an upper bound")
    return "\n".join(lines)


__all__ = ["benchmark_headroom", "build_matrix", "format_headroom", "headroom"]
