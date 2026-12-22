"""python -m agent_cap.routing: data for the router benchmark (docs/router_benchmark.md).

  export    one table (benchmark, task, team) -> success, cost, from team run directories
  headroom  per benchmark: best fixed team against the per-task oracle
  evaluate  per router: gap closed, cost to match, deployment and role choices
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional

RESULT_SCHEMA = 1


def _write_result(out: Path, kind: str, table: Path, settings: Dict[str, Any], result: Any) -> None:
    """A result with what it was computed from: the table's digest, the settings, the commit."""
    from agent_cap.utils.records import provenance, sha256_files, write_atomic

    write_atomic(out, [json.dumps({"schema": RESULT_SCHEMA, "kind": kind, **provenance(),
                                   "table": {"file": str(table), "sha256": sha256_files(table)},
                                   "settings": settings, "result": result}, indent=1)])


def _check_table(table: Path) -> None:
    """Say so when the table is not the one its manifest describes."""
    from agent_cap.routing.export import manifest_path
    from agent_cap.utils.records import sha256_files

    try:
        recorded = json.loads(manifest_path(table).read_text(encoding="utf-8"))["table"]["sha256"]
    except (OSError, ValueError, KeyError, TypeError):
        return  # a table made by hand
    if recorded != sha256_files(table):
        print(f"warning: {table} was changed after its export; its manifest does not describe it", file=sys.stderr)


def cmd_export(args: argparse.Namespace) -> int:
    from agent_cap.routing.export import (export_runs, load_prices, load_task_texts, write_csv, write_manifest,
                                          write_table)

    prices = load_prices(Path(args.prices) if args.prices else None,
                         Path(args.configs) if args.configs else None)
    paths = []
    for item in args.runs:  # PATH, or BENCHMARK=PATH
        name, sep, rest = item.partition("=")
        paths.append((name, Path(rest)) if sep and not Path(item).exists() else Path(item))
    texts = load_task_texts(Path(args.task_text)) if args.task_text else None
    rows, info = export_runs(paths, prices, texts)
    if not rows:
        print(f"no team runs found under {', '.join(args.runs)} (looking for output-data_*.jsonl "
              "with its metadata_*.json, or results.jsonl with turn_stats)", file=sys.stderr)
        return 1
    out = Path(args.out)
    write_table(rows, out)
    manifest = write_manifest(out, info, prices)
    print(f"{info['rows']} rows from {len(info['runs'])} runs: "
          f"{info['teams']} teams over {len(info['benchmarks'])} benchmarks ({', '.join(info['benchmarks'])})")
    print(f"table: {out}")
    print(f"manifest: {manifest} (accuracy and cost of every run, and the prices used)")
    if args.csv:
        write_csv(rows, out.with_suffix(".csv"))
        print(f"csv: {out.with_suffix('.csv')}")
    for key, label in (("runs_skipped", "runs skipped (no metadata or no roles)"),
                       ("runs_duplicate", "runs found again, counted once"),
                       ("models_without_price", "models without a price (their runs have no cost)"),
                       ("self_hosted_priced_as_api", "self-hosted models priced from an API entry"),
                       ("damaged_lines", "unreadable lines, left out"),
                       ("inconsistent_tasks", "tasks whose requests do not add up to their totals, cost unknown")):
        if items := info[key]:
            more = f" and {len(items) - 5} more, see the manifest" if len(items) > 5 else ""
            print(f"{label}: {', '.join(items[:5])}{more}", file=sys.stderr)
    for key, label in (("rows_without_outcome", "rows without an outcome (not evaluated)"),
                       ("rows_without_cost", "rows without a cost"),
                       ("rows_without_task_text", "rows without the task text (no trajectories)")):
        if info[key]:
            print(f"{label}: {info[key]} of {info['rows']}", file=sys.stderr)
    return 0


def cmd_headroom(args: argparse.Namespace) -> int:
    from agent_cap.routing.export import load_table
    from agent_cap.routing.headroom import format_headroom, headroom

    table = Path(args.table)
    _check_table(table)
    rows = load_table(table)
    if not rows:
        print(f"no rows in {table}", file=sys.stderr)
        return 1
    settings = dict(splits=args.splits, train_fraction=args.train_fraction, seed=args.seed, min_coverage=args.min_coverage)
    result = headroom(rows, **settings)
    print(format_headroom(result))
    out = Path(args.out) if args.out else table.with_name("headroom.json")
    _write_result(out, "headroom", table, settings, result)
    print(f"headroom: {out}")
    return 0


def cmd_evaluate(args: argparse.Namespace) -> int:
    from agent_cap.routing.evaluate import evaluate, format_evaluation, load_choices
    from agent_cap.routing.export import load_table

    from agent_cap.utils.records import sha256_files

    table = Path(args.table)
    _check_table(table)
    result = evaluate(load_table(table), load_choices([Path(p) for p in args.choices]), args.min_coverage)
    print(format_evaluation(result))
    out = Path(args.out) if args.out else table.with_name("router_eval.json")
    _write_result(out, "evaluate", table, {
        "min_coverage": args.min_coverage,
        "choices": [{"file": p, "sha256": sha256_files(Path(p))} for p in args.choices]}, result)
    print(f"evaluation: {out}")
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="python -m agent_cap.routing", description=__doc__.splitlines()[0])
    sub = parser.add_subparsers(dest="cmd", required=True)

    p = sub.add_parser("export", help="one table from team run directories")
    p.add_argument("--runs", nargs="+", required=True, metavar="[BENCHMARK=]PATH",
                   help="directories to search for runs (output-data_*.jsonl beside metadata_*.json, or "
                        "results.jsonl); BENCHMARK=PATH names the benchmark of the runs under PATH")
    p.add_argument("--task-text", help="JSON {task_id: text} or JSONL rows with task_id and prompt/question/..., "
                                       "for runs that do not hold the task text")
    p.add_argument("--prices", help="YAML or JSON: {model: {input: $/M, output: $/M, cached_input: $/M, "
                                    "self_hosted: true|false}}; model@self-hosted prices that deployment")
    p.add_argument("--configs", help="directory of experiment configs to read API prices from (e.g. configs/)")
    p.add_argument("--out", default="router_table.jsonl")
    p.add_argument("--csv", action="store_true", help="also write a flat .csv beside --out")
    p.set_defaults(func=cmd_export)

    p = sub.add_parser("headroom", help="best fixed team against the per-task oracle")
    p.add_argument("--table", required=True, help="router_table.jsonl from export")
    p.add_argument("--splits", type=int, default=5,
                   help="random train/test splits to choose the fixed team on (0: choose and score on all tasks)")
    p.add_argument("--train-fraction", type=float, default=0.5)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--min-coverage", type=float, default=0.95,
                   help="drop teams that ran fewer than this share of a benchmark's tasks")
    p.add_argument("--out", help="default: headroom.json beside --table")
    p.set_defaults(func=cmd_headroom)

    p = sub.add_parser("evaluate", help="score routers' choices by replay against the table")
    p.add_argument("--table", required=True, help="router_table.jsonl from export")
    p.add_argument("--choices", nargs="+", required=True,
                   help="JSONL of {task_id, team} rows, optionally with router, benchmark, setting, split, router_cost_usd")
    p.add_argument("--min-coverage", type=float, default=0.95,
                   help="drop teams that ran fewer than this share of a benchmark's tasks")
    p.add_argument("--out", help="default: router_eval.json beside --table")
    p.set_defaults(func=cmd_evaluate)
    return parser


def main(argv: Optional[List[str]] = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        return args.func(args)
    except (OSError, ValueError) as e:  # bad input: say which, without a traceback
        print(e, file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
