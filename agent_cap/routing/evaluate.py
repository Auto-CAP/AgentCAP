"""Score routers by replay: metrics 2 to 4 of docs/router_benchmark.md.

A router's output is a file of choices, one JSON row per task::

    {"benchmark": "...", "router": "knn", "setting": "0.5", "split": 0,
     "task_id": "...", "team": "planner=a,executor=b", "router_cost_usd": 0.0001}

``setting`` is one position of the router's cost knob and ``split`` one
train/test split; both are optional. Every task was already run with every team
(the table of ``agent_cap.routing.export``), so a choice is scored by looking up
that run. The router's own cost, if given, is added to the team's.

Within a split the tasks with a choice are the test tasks. The best fixed team
and the random mix are chosen on the other tasks of the table, which the router
may have trained on. When a router chose for every task there are none left, and
they are chosen on the test tasks themselves (``hindsight``), which favours them.

* **gap closed**: (router - best fixed) / (oracle - best fixed) accuracy, at the
  most accurate setting that costs no more than the best fixed team;
* **cost to match**: cost of the cheapest setting that reaches the best fixed
  team's accuracy, over the best fixed team's cost;
* **deployment and role choices**: share of picks with a self-hosted executor,
  share of hybrid teams, and how often the pick changes each role's model from
  the best fixed team's, next to the bottleneck role of the Shapley analysis.

With several splits, accuracies and costs are averaged first and the ratios are
taken on the averages: a ratio per split explodes when one split has no headroom.
"""

from __future__ import annotations

import json
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

from agent_cap.routing.export import ROLE_ORDER, served_model
from agent_cap.routing.headroom import _best_team, _mean, _oracle, _round, _team_score, build_matrix

EPS = 1e-9
Matrix = Mapping[str, Any]


# --------------------------------------------------------------------------- #
# Choices
# --------------------------------------------------------------------------- #

def load_choices(paths: Sequence[Path]) -> List[Dict[str, Any]]:
    """Rows of choice files. The router's name defaults to the file's name. ``team`` is a
    label of the table, or ``{role: model}``."""
    rows = []
    for path in map(Path, paths):
        for n, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
            if not line.strip():
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError as e:
                raise ValueError(f"{path}:{n}: not JSON ({e.msg})") from None
            if not isinstance(row, dict) or row.get("task_id") is None or not row.get("team"):
                raise ValueError(f"{path}:{n}: a choice needs task_id and team")
            team = row["team"]
            if isinstance(team, dict):
                order = [r for r in ROLE_ORDER if r in team] + sorted(r for r in team if r not in ROLE_ORDER)
                team = ",".join(f"{role}={team[role]}" for role in order)
            setting = row.get("setting")
            rows.append({
                "benchmark": row.get("benchmark"), "router": str(row.get("router") or path.stem),
                "setting": "" if setting is None else str(setting), "split": str(row.get("split") or 0),
                "task_id": str(row["task_id"]), "team": team,
                "router_cost_usd": float(row.get("router_cost_usd") or 0.0),
            })
    return rows


# --------------------------------------------------------------------------- #
# Reference points
# --------------------------------------------------------------------------- #

def shapley(ww: float, sw: float, ws: float, ss: float) -> Tuple[float, float]:
    """Accuracy gained by upgrading the planner and the executor (equation 1 of the paper),
    from the accuracies of the teams weak-weak, strong-weak, weak-strong, strong-strong
    (planner first)."""
    return 0.5 * (sw - ww) + 0.5 * (ss - ws), 0.5 * (ws - ww) + 0.5 * (ss - sw)


def role_criticality(matrix: Matrix, roles_of: Mapping[str, Mapping[str, Any]]) -> Optional[Dict[str, Any]]:
    """Shapley values of the planner and executor upgrade, averaged over every pair of models
    whose four teams were all run. The weaker model of a pair is the one with the lower
    accuracy in both roles. None without such a pair."""
    acc: Dict[Tuple[str, str], float] = {}
    for team in matrix["teams"]:
        roles = roles_of[team]
        if set(roles) == {"planner", "executor"}:
            acc[served_model(roles["planner"]), served_model(roles["executor"])] = \
                _team_score(matrix["cells"], matrix["tasks"], team)[0]
    models = sorted({p for p, e in acc if p == e})
    pairs = []
    for i, a in enumerate(models):
        for b in models[i + 1:]:
            if (a, b) in acc and (b, a) in acc:
                w, s = (a, b) if acc[a, a] <= acc[b, b] else (b, a)
                pairs.append(shapley(acc[w, w], acc[s, w], acc[w, s], acc[s, s]))
    if not pairs:
        return None
    planner, executor = _mean([p for p, _ in pairs]), _mean([e for _, e in pairs])
    return {"planner": _round(planner), "executor": _round(executor), "pairs": len(pairs),
            "bottleneck": "tie" if abs(planner - executor) < EPS else ("planner" if planner > executor else "executor")}


def random_mix(points: Mapping[str, Tuple[float, Optional[float]]], cost: float) -> Optional[Dict[str, float]]:
    """The best way to spend ``cost`` per task without looking at the task: ``{team: share}``.

    ``points`` are (accuracy, cost) per team. Teams on the upper hull of accuracy over cost
    are mixed at random so that the expected cost is ``cost``; above the most accurate team's
    cost it is that team, below the cheapest team's it is the cheapest."""
    known = [(c, a, t) for t, (a, c) in points.items() if c is not None]
    if not known or len(known) < len(points):
        return None
    hull: List[Tuple[float, float, str]] = []
    for c, a, t in sorted(known, key=lambda p: (p[0], -p[1], p[2])):
        if hull and a <= hull[-1][1]:
            continue  # costs more and is no better
        while len(hull) >= 2:
            (c0, a0, _), (c1, a1, _) = hull[-2], hull[-1]
            if (a1 - a0) * (c - c0) > (a - a0) * (c1 - c0):
                break
            hull.pop()  # on or below the line between its neighbours
        hull.append((c, a, t))
    if cost <= hull[0][0]:
        return {hull[0][2]: 1.0}
    for (c0, _, t0), (c1, _, t1) in zip(hull, hull[1:]):
        if cost <= c1:
            share = (cost - c0) / (c1 - c0)
            return {t0: 1.0 - share, t1: share}
    return {hull[-1][2]: 1.0}


# --------------------------------------------------------------------------- #
# One router on one benchmark
# --------------------------------------------------------------------------- #

def _share(flags: Sequence[Optional[bool]]) -> Optional[float]:
    return None if not flags or any(f is None for f in flags) else sum(map(bool, flags)) / len(flags)


def _choice_stats(picks: Sequence[str], fixed: str, roles_of: Mapping[str, Mapping[str, Any]]) -> Dict[str, Any]:
    """Deployment of the picked teams, and how often each role's model or its deployment
    differs from the fixed team's."""
    self_hosted, hybrid = [], []
    changed: Dict[str, List[bool]] = defaultdict(list)
    for team in picks:
        roles = roles_of[team]
        kinds = {info.get("self_hosted") for info in roles.values()}
        hybrid.append(None if None in kinds else len(kinds) > 1)
        self_hosted.append((roles.get("executor") or {}).get("self_hosted"))
        for role in set(roles) | set(roles_of[fixed]):
            a, b = roles.get(role), roles_of[fixed].get(role)
            changed[role].append((a and served_model(a)) != (b and served_model(b)))
    return {"self_hosted_executor": _share(self_hosted), "hybrid": _share(hybrid),
            "changed": {role: sum(flags) / len(picks) for role, flags in changed.items()}}


def _score_split(matrix: Matrix, roles_of: Mapping[str, Mapping[str, Any]],
                 by_setting: Mapping[str, Mapping[str, Tuple[str, float]]]) -> Optional[Dict[str, Any]]:
    """Reference points and every setting of one split, all on the same test tasks: those for
    which every setting has a choice that the table can score."""
    cells, teams = matrix["cells"], set(matrix["teams"])
    test = [t for t in matrix["tasks"] if all(t in ch and ch[t][0] in teams for ch in by_setting.values())]
    if not test:
        return None
    asked = {t for ch in by_setting.values() for t in ch}
    train = [t for t in matrix["tasks"] if t not in asked]
    basis = train or test
    fixed = _best_team(cells, basis, matrix["teams"])
    points = {team: _team_score(cells, basis, team) for team in matrix["teams"]}
    fixed_acc, fixed_cost = _team_score(cells, test, fixed)  # type: ignore[arg-type]
    oracle_acc, oracle_cost = _oracle(cells, test, matrix["teams"])

    settings = {}
    for name, ch in by_setting.items():
        costs = [cells[t][ch[t][0]][1] for t in test]
        cost = None if any(c is None for c in costs) else \
            (sum(costs) + sum(ch[t][1] for t in test)) / len(test)  # type: ignore[arg-type]
        mix = random_mix(points, cost) if cost is not None else None
        settings[name] = {
            "accuracy": sum(cells[t][ch[t][0]][0] for t in test) / len(test),
            "cost_usd": cost,
            "router_cost_usd": sum(ch[t][1] for t in test) / len(test),
            "random_accuracy": sum(w * _team_score(cells, test, team)[0] for team, w in mix.items()) if mix else None,
            **_choice_stats([ch[t][0] for t in test], fixed, roles_of),  # type: ignore[arg-type]
        }
    return {"test_tasks": len(test), "unscored_tasks": len(asked - set(test)), "hindsight": not train,
            "best_fixed_team": fixed, "best_fixed_accuracy": fixed_acc, "best_fixed_cost_usd": fixed_cost,
            "oracle_accuracy": oracle_acc, "oracle_cost_usd": oracle_cost, "settings": settings}


def _avg(values: Sequence[Optional[float]]) -> Optional[float]:
    return None if not values or any(v is None for v in values) else _mean(values)  # type: ignore[arg-type]


def evaluate_router(matrix: Matrix, roles_of: Mapping[str, Mapping[str, Any]],
                    choices: Sequence[Mapping[str, Any]]) -> Dict[str, Any]:
    """Metrics 2 to 4 for one router on one benchmark."""
    by_split: Dict[str, Dict[str, Dict[str, Tuple[str, float]]]] = defaultdict(lambda: defaultdict(dict))
    for c in choices:
        tasks = by_split[c["split"]][c["setting"]]
        if c["task_id"] in tasks:
            raise ValueError(f"router {c['router']!r} has two choices for task {c['task_id']!r} "
                             f"(setting {c['setting']!r}, split {c['split']})")
        tasks[c["task_id"]] = (c["team"], c["router_cost_usd"])
    all_settings = sorted({s for settings in by_split.values() for s in settings})
    common = [s for s in all_settings if all(s in settings for settings in by_split.values())]
    splits = [r for _, settings in sorted(by_split.items())
              if common and (r := _score_split(matrix, roles_of, {s: settings[s] for s in common}))]
    out: Dict[str, Any] = {"splits": len(splits), "settings_skipped": sorted(set(all_settings) - set(common))}
    if not splits:
        return {**out, "note": "no choice names a task and a team of the table"}

    fixed_acc, fixed_cost = _avg([s["best_fixed_accuracy"] for s in splits]), _avg([s["best_fixed_cost_usd"] for s in splits])
    oracle_acc = _avg([s["oracle_accuracy"] for s in splits])
    room = oracle_acc - fixed_acc  # type: ignore[operator]
    rows = []
    for name in common:
        per = [s["settings"][name] for s in splits]
        acc, cost = _avg([p["accuracy"] for p in per]), _avg([p["cost_usd"] for p in per])
        roles = sorted({r for p in per for r in p["changed"]}, key=lambda r: (ROLE_ORDER + (r,)).index(r))
        rows.append({
            "setting": name, "accuracy": acc, "cost_usd": cost,
            "router_cost_usd": _avg([p["router_cost_usd"] for p in per]),
            "random_accuracy": _avg([p["random_accuracy"] for p in per]),
            "gap_closed": (acc - fixed_acc) / room if room > EPS else None,  # type: ignore[operator]
            "within_budget": None if cost is None or fixed_cost is None else cost <= fixed_cost * (1 + EPS),
            "self_hosted_executor": _avg([p["self_hosted_executor"] for p in per]),
            "hybrid": _avg([p["hybrid"] for p in per]),
            "changed": {r: _avg([p["changed"].get(r, 0.0) for p in per]) for r in roles},
        })

    def order(r: Mapping[str, Any]) -> Tuple[float, float]:
        return -r["accuracy"], r["cost_usd"] or 0.0

    costed = all(r["within_budget"] is not None for r in rows)
    affordable = [r for r in rows if r["within_budget"]] if costed else rows
    best = min(affordable, key=order) if affordable else None
    matching = [r for r in rows if r["accuracy"] >= fixed_acc - EPS] if costed else []
    match = min(matching, key=lambda r: r["cost_usd"]) if matching else None
    shown = best or min(rows, key=order)

    critical = role_criticality(matrix, roles_of)
    changes = shown["changed"]
    most = [r for r in changes if changes[r] == max(changes.values())]
    most_changed = most[0] if len(most) == 1 else None

    def clean(r: Mapping[str, Any]) -> Dict[str, Any]:
        rounded = {k: (_round(v, 6 if k.endswith("_usd") else 4) if isinstance(v, float) else v) for k, v in r.items()}
        return {**rounded, "changed": {role: _round(v) for role, v in r["changed"].items()}}

    teams = sorted({s["best_fixed_team"] for s in splits})
    return {
        **out,
        "test_tasks": _round(_mean([s["test_tasks"] for s in splits]), 1),
        "unscored_tasks": sum(s["unscored_tasks"] for s in splits),
        "hindsight": any(s["hindsight"] for s in splits),
        "best_fixed_teams": teams,
        "best_fixed_accuracy": _round(fixed_acc), "best_fixed_cost_usd": _round(fixed_cost, 6),
        "oracle_accuracy": _round(oracle_acc), "headroom": _round(room),
        "costs_known": costed,
        "gap_closed": best and _round(best["gap_closed"]),
        "gap_closed_setting": best and best["setting"],
        "cost_to_match": _round(match["cost_usd"] / fixed_cost) if match and fixed_cost else None,
        "cost_to_match_setting": match and match["setting"],
        "shown_setting": shown["setting"],
        "role_changed_most": most_changed,
        "role_criticality": critical,
        "changes_bottleneck_role": None if not critical or critical["bottleneck"] == "tie" or most_changed is None
        else most_changed == critical["bottleneck"],
        "settings": [clean(r) for r in rows],
    }


def _aliases(roles_of: Mapping[str, Mapping[str, Any]]) -> Dict[str, List[str]]:
    """Team label without deployments -> the teams it can mean."""
    out: Dict[str, List[str]] = defaultdict(list)
    for team, roles in roles_of.items():
        out[",".join(f"{role}={info['model']}" for role, info in roles.items())].append(team)
    return out


def _resolve(choice: Mapping[str, Any], roles_of: Mapping[str, Any], aliases: Mapping[str, Sequence[str]]) -> Mapping[str, Any]:
    """The choice with a team of the table. A label may leave out ``@self-hosted`` where the
    table has only one deployment of those models; otherwise it has to say which."""
    team = choice["team"]
    if team in roles_of or team not in aliases:
        return choice  # known, or unknown to the table: reported as unscored
    if len(aliases[team]) > 1:
        raise ValueError(f"router {choice['router']!r}: team {team!r} was run with several deployments, "
                         f"name one of {', '.join(sorted(aliases[team]))}")
    return {**choice, "team": aliases[team][0]}


def evaluate(rows: Sequence[Mapping[str, Any]], choices: Sequence[Mapping[str, Any]],
             min_coverage: float = 0.95) -> Dict[str, Dict[str, Any]]:
    """``benchmark -> router -> metrics`` for a table and the choices of any number of routers."""
    by_benchmark: Dict[str, List[Mapping[str, Any]]] = defaultdict(list)
    for r in rows:
        by_benchmark[str(r.get("benchmark") or "")].append(r)
    grouped: Dict[str, Dict[str, List[Mapping[str, Any]]]] = defaultdict(lambda: defaultdict(list))
    for c in choices:
        bench = c["benchmark"]
        if bench is None and len(by_benchmark) == 1:
            bench = next(iter(by_benchmark))
        if bench not in by_benchmark:
            raise ValueError(f"router {c['router']!r}: benchmark {bench!r} is not in the table "
                             f"({', '.join(sorted(by_benchmark))})")
        grouped[bench][c["router"]].append(c)
    out: Dict[str, Dict[str, Any]] = {}
    for bench, routers in sorted(grouped.items()):
        matrix = build_matrix(by_benchmark[bench], min_coverage)
        roles_of = {r["team"]: r.get("roles") or {} for r in by_benchmark[bench]}
        aliases = _aliases(roles_of)
        out[bench] = {name: evaluate_router(matrix, roles_of, [_resolve(c, roles_of, aliases) for c in cs])
                      for name, cs in sorted(routers.items())}
    return out


# --------------------------------------------------------------------------- #
# Report
# --------------------------------------------------------------------------- #

def _pct(x: Optional[float]) -> str:
    return "-" if x is None else f"{x:.1%}"


def _usd(x: Optional[float]) -> str:
    return "-" if x is None else f"${x:.4f}"


def format_evaluation(result: Mapping[str, Mapping[str, Any]]) -> str:
    lines = []
    for bench, routers in result.items():
        for name, e in routers.items():
            lines.append(f"{bench} / {name}")
            if e.get("note"):
                lines.append(f"  {e['note']}")
                continue
            lines.append(f"  {e['test_tasks']:g} test tasks, {e['splits']} split(s), {len(e['settings'])} setting(s)")
            if e["unscored_tasks"]:
                lines.append(f"  left out: {e['unscored_tasks']} tasks whose choice the table cannot score")
            if e["settings_skipped"]:
                lines.append(f"  left out: settings missing from a split: {', '.join(e['settings_skipped'])}")
            shown = next(r for r in e["settings"] if r["setting"] == e["shown_setting"])
            at = f" (setting {shown['setting']})" if shown["setting"] else ""
            lines += [
                f"  {'':28s}{'accuracy':>9s}{'cost/task':>11s}",
                f"  {'best fixed team':28s}{_pct(e['best_fixed_accuracy']):>9s}{_usd(e['best_fixed_cost_usd']):>11s}",
                f"  {'random at the same cost':28s}{_pct(shown['random_accuracy']):>9s}{_usd(shown['cost_usd']):>11s}",
                f"  {'router':28s}{_pct(shown['accuracy']):>9s}{_usd(shown['cost_usd']):>11s}{at}",
                f"  {'per-task oracle':28s}{_pct(e['oracle_accuracy']):>9s}",
            ]
            if e["headroom"] <= EPS:
                gap = "undefined, no headroom"
            elif e["gap_closed"] is None:
                gap = "-, every setting costs more than the best fixed team"
            else:
                gap = _pct(e["gap_closed"]) + ("" if e["costs_known"] else ", cost not checked")
            if not e["costs_known"]:
                match = "unknown (some runs have no cost; check the price table)"
            elif e["cost_to_match"] is None:
                match = "never reaches the best fixed team's accuracy"
            else:
                match = f"{e['cost_to_match']:.3f}x" + \
                    (f" (setting {e['cost_to_match_setting']})" if e["cost_to_match_setting"] else "")
            changed = ", ".join(f"{role} {_pct(v)}" for role, v in shown["changed"].items())
            lines += [
                f"  gap closed: {gap}",
                f"  cost to match: {match}",
                f"  picks: self-hosted executor {_pct(shown['self_hosted_executor'])}, hybrid {_pct(shown['hybrid'])}",
                f"  changed from the best fixed team: {changed}",
            ]
            critical = e["role_criticality"]
            if critical:
                lines.append(f"  bottleneck role (Shapley over {critical['pairs']} model pair(s)): {critical['bottleneck']}, "
                             f"planner {critical['planner'] * 100:+.1f}, executor {critical['executor'] * 100:+.1f} points")
            if e["hindsight"]:
                lines.append("  the router chose for every task, so the best fixed team is picked in hindsight on the test tasks")
    return "\n".join(lines)


__all__ = ["evaluate", "evaluate_router", "format_evaluation", "load_choices", "random_mix", "role_criticality", "shapley"]
