"""One table for router evaluation, from the run directories of team experiments.

A team run (``agent_cap.runner.team_runner``) leaves, per run, in one directory:

* ``metadata_<suffix>.json``: the strategy, the model of each role and whether it is self-hosted;
* ``output-data_<suffix>.jsonl``: one row per task with the outcome and token totals;
* ``detailed-results_<suffix>.jsonl``: one row per model request with its role and tokens;
* ``trajectories_<suffix>/task_<index>/plan_request.json``: the task's prompt.

Runs of the newer ``agent_cap.agents`` framework (and Harbor exports) leave a
``results.jsonl`` instead, whose rows carry the role and model of every request
in ``turn_stats``; those are read too. They do not say whether a model is
self-hosted, so that comes from the price table: an entry with
``self_hosted: true`` is self-hosted, any other priced model is an API model.

``export_runs`` turns any number of such runs into rows of one table:
``(benchmark, task, team) -> success, cost, tokens per role, latency``. The same
team run twice on a task gives two rows (``run`` tells them apart); the headroom
computation averages them. Costs come from a price table in $ per million
tokens, so the same runs can be priced as API, self-hosted or hybrid.
"""

from __future__ import annotations

import csv
import json
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

from agent_cap.cost.hybrid import APICostConfig, compute_api_cost

ROLE_ORDER = ("planner", "verifier", "executor")
PRICE_KEYS = {
    "input": ("input", "input_price_per_1m"),
    "output": ("output", "output_price_per_1m"),
    "cached_input": ("cached_input", "cache_read", "cache_read_price_per_1m"),
}


# --------------------------------------------------------------------------- #
# Prices
# --------------------------------------------------------------------------- #

def _load_structured(path: Path) -> Any:
    text = path.read_text(encoding="utf-8")
    if path.suffix.lower() == ".json":
        return json.loads(text)
    import yaml  # the experiment configs are YAML

    return yaml.safe_load(text)


def _price_entry(raw: Mapping[str, Any]) -> Optional[Dict[str, float]]:
    out: Dict[str, float] = {}
    for key, names in PRICE_KEYS.items():
        for name in names:
            if raw.get(name) is not None:
                out[key] = float(raw[name])
                break
    if "input" not in out or "output" not in out:
        return None
    out.setdefault("cached_input", out["input"])  # no cache discount unless given
    if raw.get("self_hosted") is not None:
        out["self_hosted"] = bool(raw["self_hosted"])
    return out


def prices_from_configs(config_dir: Path) -> Dict[str, Dict[str, float]]:
    """Prices found in experiment configs: every block with an ``id`` and
    ``input_price_per_1m`` / ``output_price_per_1m`` (the API models)."""
    prices: Dict[str, Dict[str, float]] = {}

    def walk(node: Any) -> None:
        if isinstance(node, dict):
            if node.get("id") and (entry := _price_entry(node)):
                prices.setdefault(str(node["id"]), entry)
            for value in node.values():
                walk(value)
        elif isinstance(node, list):
            for value in node:
                walk(value)

    for path in sorted(Path(config_dir).rglob("*.y*ml")):
        try:
            walk(_load_structured(path))
        except Exception:  # an unreadable config only means no prices from it
            continue
    return prices


def load_prices(path: Optional[Path] = None, config_dir: Optional[Path] = None) -> Dict[str, Dict[str, float]]:
    """``{model: {input, output, cached_input}}`` in $ per million tokens. A price file
    (YAML or JSON, ``{model: {input: .., output: .., cached_input: .., self_hosted: ..}}``,
    optionally under a top-level ``models`` key) wins over prices found in experiment configs."""
    prices = prices_from_configs(config_dir) if config_dir else {}
    if path:
        data = _load_structured(Path(path)) or {}
        data = data.get("models", data) if isinstance(data, dict) else {}
        for model, raw in data.items():
            if isinstance(raw, dict) and (entry := _price_entry(raw)):
                prices[str(model)] = entry
    return prices


# --------------------------------------------------------------------------- #
# Runs
# --------------------------------------------------------------------------- #

def find_runs(paths: Sequence[Path]) -> List[Tuple[Path, str]]:
    """``(directory, suffix)`` of every run under the given paths."""
    runs = []
    for root in paths:
        root = Path(root)
        files = [root] if root.is_file() else sorted(root.rglob("output-data_*.jsonl"))
        for f in files:
            if f.name.startswith("output-data_") and f.suffix == ".jsonl":
                runs.append((f.parent, f.name[len("output-data_"):-len(".jsonl")]))
    return runs


def _read_jsonl(path: Path) -> List[Dict[str, Any]]:
    rows = []
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if line:
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError:
                continue  # a run killed mid-write leaves a partial last line
    return rows


def _roles(metadata: Mapping[str, Any]) -> Dict[str, Dict[str, Any]]:
    roles = ((metadata.get("model_config") or {}).get("roles")) or {}
    ordered = [r for r in ROLE_ORDER if r in roles] + sorted(r for r in roles if r not in ROLE_ORDER)
    return {r: {"model": str(roles[r].get("name")), "self_hosted": bool(roles[r].get("is_local"))} for r in ordered}


def team_label(roles: Mapping[str, Mapping[str, Any]]) -> str:
    return ",".join(f"{role}={info['model']}" for role, info in roles.items())


def _deployment(roles: Mapping[str, Mapping[str, Any]]) -> str:
    kinds = {info.get("self_hosted") for info in roles.values()}
    if None in kinds:
        return "unknown"
    return "hybrid" if len(kinds) > 1 else ("self-hosted" if kinds == {True} else "api")


def _task_text(traj_dir: Path, index: Any) -> Optional[str]:
    """The task's prompt: the first user message of its first recorded request."""
    try:
        task_dir = traj_dir / f"task_{int(index):03d}"
    except (TypeError, ValueError):
        return None
    if not task_dir.is_dir():
        return None
    candidates = [task_dir / "plan_request.json"] + sorted(task_dir.glob("*request*.json"))
    for path in candidates:
        if not path.is_file():
            continue
        try:
            messages = json.loads(path.read_text(encoding="utf-8")).get("messages") or []
        except (json.JSONDecodeError, OSError):
            continue
        for m in messages:
            if m.get("role") == "user":
                content = m.get("content")
                if isinstance(content, list):  # content parts
                    content = "\n".join(str(p.get("text", "")) for p in content if isinstance(p, dict))
                if content:
                    return str(content)
    return None


def _role_tokens(detailed: Iterable[Mapping[str, Any]]) -> Dict[str, Dict[str, Dict[str, int]]]:
    """task_id -> role -> summed input / cached / output tokens and requests."""
    out: Dict[str, Dict[str, Dict[str, int]]] = defaultdict(lambda: defaultdict(lambda: defaultdict(int)))
    for row in detailed:
        role, task = row.get("role"), row.get("task_id")
        if role is None or task is None:
            continue
        acc = out[str(task)][str(role)]
        acc["input_tokens"] += int(row.get("input_tokens") or 0)
        acc["cached_tokens"] += int(row.get("cached_tokens") or 0)
        acc["output_tokens"] += int(row.get("output_tokens") or 0)
        acc["requests"] += 1
    return out


def _cost(roles: Mapping[str, Mapping[str, Any]], tokens: Mapping[str, Mapping[str, int]],
          totals: Mapping[str, Any], prices: Mapping[str, Mapping[str, float]],
          missing: set) -> Tuple[Optional[float], Dict[str, Optional[float]]]:
    """Cost of one task in $, in total and per role; None when a price or the tokens are unknown."""
    models = {info["model"] for info in roles.values()}
    per_role: Dict[str, Optional[float]] = {}

    def price_of(model: str) -> Optional[APICostConfig]:
        p = prices.get(model)
        if p is None:
            missing.add(model)
            return None
        return APICostConfig(model, p["input"], p["output"], p["cached_input"])

    if tokens:
        for role, info in roles.items():
            t, cfg = tokens.get(role), price_of(info["model"])
            if t is None:
                per_role[role] = 0.0  # the role made no request in this task
            elif cfg is None:
                per_role[role] = None
            else:
                per_role[role] = compute_api_cost(cfg, t["input_tokens"], t["output_tokens"], t["cached_tokens"])
        total = None if any(v is None for v in per_role.values()) else sum(per_role.values())  # type: ignore[arg-type]
        return total, per_role
    if len(models) == 1:  # no per-role tokens, but one model: the task's totals are enough
        cfg = price_of(next(iter(models)))
        if cfg is not None:
            return compute_api_cost(cfg, int(totals.get("input_tokens") or 0), int(totals.get("output_tokens") or 0)), {}
    return None, {}


def export_run(directory: Path, suffix: str, prices: Mapping[str, Mapping[str, float]],
               missing: Optional[set] = None, benchmark: Optional[str] = None) -> List[Dict[str, Any]]:
    """Rows of the table for one run; empty when its metadata is missing. ``benchmark``
    replaces the dataset name of the metadata."""
    missing = missing if missing is not None else set()
    meta_path = directory / f"metadata_{suffix}.json"
    if not meta_path.is_file():
        return []
    metadata = json.loads(meta_path.read_text(encoding="utf-8"))
    roles = _roles(metadata)
    if not roles:
        return []
    env = metadata.get("system_environment") or {}
    detailed_path = directory / f"detailed-results_{suffix}.jsonl"
    tokens = _role_tokens(_read_jsonl(detailed_path)) if detailed_path.is_file() else {}
    traj_dir = directory / f"trajectories_{suffix}"

    latest: Dict[str, Dict[str, Any]] = {}
    for row in _read_jsonl(directory / f"output-data_{suffix}.jsonl"):
        if row.get("task_id") is not None:
            latest[str(row["task_id"])] = row  # a resumed run repeats a task: keep its last row

    rows = []
    for task_id, row in latest.items():
        passed = row.get("eval_passed")
        cost, cost_by_role = _cost(roles, tokens.get(task_id) or {}, row, prices, missing)
        rows.append({
            "benchmark": str(benchmark or env.get("dataset") or ""),
            "task_id": task_id,
            "team": team_label(roles),
            "strategy": (metadata.get("model_config") or {}).get("strategy"),
            "roles": {r: dict(info) for r, info in roles.items()},
            "deployment": _deployment(roles),
            "success": None if passed is None else bool(passed),
            "score": row.get("eval_score"),
            "cost_usd": None if cost is None else round(cost, 6),
            "cost_usd_by_role": {r: (None if v is None else round(v, 6)) for r, v in cost_by_role.items()},
            "tokens_by_role": {r: dict(t) for r, t in (tokens.get(task_id) or {}).items()},
            "input_tokens": row.get("input_tokens"),
            "output_tokens": row.get("output_tokens"),
            "e2e_latency_s": row.get("e2e_latency_s"),
            "num_requests": row.get("num_requests"),
            "errors": len(row.get("errors") or []),
            "task_text": _task_text(traj_dir, row.get("index")) if traj_dir.is_dir() else None,
            "run": f"{directory.parent.name}/{directory.name}/{suffix}",
        })
    return rows


def _order_roles(roles: Iterable[str]) -> List[str]:
    roles = list(dict.fromkeys(roles))
    return [r for r in ROLE_ORDER if r in roles] + sorted(r for r in roles if r not in ROLE_ORDER)


def export_results_jsonl(path: Path, prices: Mapping[str, Mapping[str, float]],
                         missing: Optional[set] = None, benchmark: Optional[str] = None) -> List[Dict[str, Any]]:
    """Rows of the table from a ``results.jsonl`` whose rows have ``turn_stats`` with the
    role and model of each request. The benchmark is the dataset of the ``metadata_*.json``
    beside it, else the row's ``dataset``, else the directory's name."""
    missing = missing if missing is not None else set()
    directory = Path(path).parent
    metas = sorted(directory.glob("metadata_*.json"))
    meta = json.loads(metas[0].read_text(encoding="utf-8")) if len(metas) == 1 else {}
    dataset = (meta.get("system_environment") or {}).get("dataset")
    default_model = (meta.get("model_config") or {}).get("model_name")

    latest: Dict[str, Dict[str, Any]] = {}
    for row in _read_jsonl(Path(path)):
        if row.get("task_id") is not None:
            latest[str(row["task_id"])] = row
    rows = []
    for task_id, row in latest.items():
        stats = [st for st in (row.get("turn_stats") or []) if isinstance(st, dict)]
        models: Dict[str, Dict[str, int]] = defaultdict(lambda: defaultdict(int))
        tokens: Dict[str, Dict[str, int]] = defaultdict(lambda: defaultdict(int))
        for st in stats:
            role = str(st.get("role") or "agent")
            model = st.get("model") or row.get("model") or default_model
            if model:
                models[role][str(model)] += 1
            tokens[role]["input_tokens"] += int(st.get("input_tokens") or 0)
            tokens[role]["cached_tokens"] += int(st.get("cached_tokens") or 0)
            tokens[role]["output_tokens"] += int(st.get("output_tokens") or 0)
            tokens[role]["requests"] += 1
        if not models:
            continue  # nothing says which model served this task
        roles = {}
        for role in _order_roles(models):
            model = max(sorted(models[role]), key=lambda m: models[role][m])
            # a priced model is an API model unless its price entry says self_hosted; unpriced: unknown
            roles[role] = {"model": model,
                           "self_hosted": bool(prices[model].get("self_hosted", False)) if model in prices else None}
        usage = row.get("total_usage") or {}
        totals = {"input_tokens": usage.get("input_tokens", row.get("input_tokens")),
                  "output_tokens": usage.get("output_tokens", row.get("output_tokens"))}
        cost, cost_by_role = _cost(roles, tokens, totals, prices, missing)
        passed = row.get("eval_passed")
        rows.append({
            "benchmark": str(benchmark or dataset or row.get("dataset") or directory.name),
            "task_id": task_id,
            "team": team_label(roles),
            "strategy": row.get("strategy"),
            "roles": roles,
            "deployment": _deployment(roles),
            "success": None if passed is None else bool(passed),
            "score": row.get("eval_score"),
            "cost_usd": None if cost is None else round(cost, 6),
            "cost_usd_by_role": {r: (None if v is None else round(v, 6)) for r, v in cost_by_role.items()},
            "tokens_by_role": {r: dict(t) for r, t in tokens.items()},
            "input_tokens": totals["input_tokens"],
            "output_tokens": totals["output_tokens"],
            "e2e_latency_s": row.get("e2e_latency_s"),
            "num_requests": usage.get("requests", len(stats)),
            "errors": len(row.get("errors") or []),
            "task_text": row.get("task_text") or row.get("prompt"),
            "run": f"{directory.parent.name}/{directory.name}/results.jsonl",
        })
    return rows


TEXT_KEYS = ("task_text", "prompt", "question", "problem_statement", "text", "input")


def load_task_texts(path: Path) -> Dict[str, str]:
    """``task_id -> text`` from a JSON object, or from JSONL rows with ``task_id`` (or ``id``)
    and the text under one of ``task_text``, ``prompt``, ``question``, ``problem_statement``,
    ``text``, ``input``."""
    path = Path(path)
    if path.suffix.lower() == ".json":
        data = json.loads(path.read_text(encoding="utf-8"))
        if isinstance(data, dict):
            return {str(k): str(v) for k, v in data.items() if isinstance(v, str)}
        rows = [r for r in data if isinstance(r, dict)]
    else:
        rows = _read_jsonl(path)
    out = {}
    for r in rows:
        task = r.get("task_id", r.get("id"))
        text = next((r[k] for k in TEXT_KEYS if isinstance(r.get(k), str) and r[k]), None)
        if task is not None and text:
            out[str(task)] = text
    return out


def export_runs(paths: Sequence[Any], prices: Mapping[str, Mapping[str, float]],
                task_texts: Optional[Mapping[str, str]] = None) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    """The table for every run under ``paths``, and what was found on the way. A path may
    be given as ``(benchmark, path)`` to name the benchmark of everything under it. A
    directory with both layouts is read once: the team runner's files when their metadata
    names the roles, else its ``results.jsonl``. ``task_texts`` fills in task texts that
    the runs do not hold."""
    missing: set = set()
    rows: List[Dict[str, Any]] = []
    skipped = []
    done_dirs = set()
    n_team = n_results = 0
    for entry in paths:
        benchmark, root = entry if isinstance(entry, tuple) else (None, entry)
        root = Path(root)
        for directory, suffix in find_runs([root]):
            got = export_run(directory, suffix, prices, missing, benchmark)
            if got:
                rows.extend(got)
                n_team += 1
                done_dirs.add(directory.resolve())
            elif not (directory / "results.jsonl").is_file():
                skipped.append(f"{directory}/{suffix}")
        files = [root] if root.name == "results.jsonl" else sorted(root.rglob("results.jsonl"))
        for f in files:
            f = f.resolve()
            if f.parent in done_dirs:
                continue
            got = export_results_jsonl(f, prices, missing, benchmark)
            if got:
                rows.extend(got)
                n_results += 1
                done_dirs.add(f.parent)
            else:
                skipped.append(str(f))
    if task_texts:
        for r in rows:
            if not r["task_text"]:
                r["task_text"] = task_texts.get(r["task_id"])
    info = {
        "runs": n_team + n_results + len(skipped),
        "runs_skipped": skipped,  # no metadata naming the roles, and no usable results.jsonl
        "rows": len(rows),
        "benchmarks": sorted({r["benchmark"] for r in rows}),
        "teams": len({(r["benchmark"], r["team"]) for r in rows}),
        "rows_without_outcome": sum(r["success"] is None for r in rows),
        "rows_without_cost": sum(r["cost_usd"] is None for r in rows),
        "rows_without_task_text": sum(not r["task_text"] for r in rows),
        "models_without_price": sorted(missing),
    }
    return rows, info


# --------------------------------------------------------------------------- #
# Files
# --------------------------------------------------------------------------- #

CSV_COLUMNS = ["benchmark", "task_id", "team", "strategy", "deployment", "success", "score", "cost_usd",
               "input_tokens", "output_tokens", "e2e_latency_s", "num_requests", "errors", "run"]


def write_table(rows: Sequence[Mapping[str, Any]], path: Path) -> None:
    with Path(path).open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


def write_csv(rows: Sequence[Mapping[str, Any]], path: Path) -> None:
    """A flat view for spreadsheets: the main columns, plus model and tokens of each role."""
    roles = [r for r in ROLE_ORDER if any(r in row["roles"] for row in rows)]
    roles += sorted({r for row in rows for r in row["roles"]} - set(roles))
    extra = [f"{r}_{k}" for r in roles for k in ("model", "self_hosted", "input_tokens", "cached_tokens", "output_tokens", "cost_usd")]
    with Path(path).open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=CSV_COLUMNS + extra)
        writer.writeheader()
        for row in rows:
            flat = {k: row.get(k) for k in CSV_COLUMNS}
            for r in roles:
                info, tok = row["roles"].get(r) or {}, row["tokens_by_role"].get(r) or {}
                flat[f"{r}_model"], flat[f"{r}_self_hosted"] = info.get("model"), info.get("self_hosted")
                for k in ("input_tokens", "cached_tokens", "output_tokens"):
                    flat[f"{r}_{k}"] = tok.get(k)
                flat[f"{r}_cost_usd"] = (row.get("cost_usd_by_role") or {}).get(r)
            writer.writerow(flat)


def load_table(path: Path) -> List[Dict[str, Any]]:
    return _read_jsonl(Path(path))


__all__ = ["export_results_jsonl", "export_run", "export_runs", "find_runs", "load_task_texts", "load_prices", "load_table", "prices_from_configs",
           "team_label", "write_csv", "write_table"]
