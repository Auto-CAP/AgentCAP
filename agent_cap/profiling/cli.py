"""python -m agent_cap.profiling: start a profiled engine, open windows, attribute kernels.

  wrap       run an engine command under the torch profiler or nsys
  attribute  add per-task kernel breakdowns to results.jsonl
  insights   five multi-agent hardware metrics, optionally against a single-agent baseline
  start/stop open/close a profiling window by hand
"""

from __future__ import annotations

import argparse
import json
import os
import shlex
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

SUMMARY_FILENAME = "kernels_summary.json"


def attribute_results(
    results: Path,
    traces: Sequence[Path],
    *,
    out: Optional[Path] = None,
    summary: Optional[Path] = None,
    models: Optional[Sequence[str]] = None,
    search_ms: float = 5000.0,
    nsys: str = "nsys",
) -> Tuple[Dict[str, Any], Path, Path]:
    """Read rows and traces, attribute, write rows (default: in place) and the job summary."""
    from agent_cap.profiling.attribute import attribute
    from agent_cap.profiling.traces import load_traces

    results = Path(results)
    rows = [json.loads(line) for line in results.read_text(encoding="utf-8").splitlines() if line.strip()]
    loaded, warnings = load_traces([Path(t) for t in traces], nsys=nsys)
    result = attribute(rows, loaded, models=models, search_ms=search_ms)
    result["warnings"] = warnings
    out = Path(out) if out else results
    out.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")
    summary = Path(summary) if summary else results.parent / SUMMARY_FILENAME
    summary.write_text(json.dumps(result, ensure_ascii=False, indent=1), encoding="utf-8")
    return result, out, summary


def format_summary(s: Dict[str, Any]) -> str:
    lines = [
        f"kernel time {s['kernel_time_s']:.3f} s on {len(s['devices'])} device(s), "
        f"{s['rows_profiled']}/{s['rows']} tasks profiled; attributed {s['attributed_s']:.3f} s "
        f"(shared {s['shared_s']:.3f} s), outside requests {s['outside_requests_s']:.3f} s, "
        f"outside task windows {s['outside_windows_s']:.3f} s",
    ]
    for t in s["traces"]:
        frac = t.get("in_request_fraction")
        lines.append(f"  trace {Path(t['source']).name}: {t['kernels']} kernels, clock {t['clock']}, "
                     f"offset {t['offset_ms']} ms{' (searched)' if t.get('searched') else ''}, "
                     f"in requests {'-' if frac is None else f'{frac:.1%}'}")
    for role, v in s["by_role"].items():
        lines.append(f"  {role}: {v['requests']} requests, {v['kernel_time_s']:.3f} s "
                     f"(prefill {v['prefill_s']:.3f}, decode {v['decode_s']:.3f})")
    if s["by_category"]:
        total = s["kernel_time_s"] or 1.0
        lines.append("  by category: " + ", ".join(f"{k} {v / total:.0%}" for k, v in s["by_category"].items()))
    for w in s.get("warnings") or []:
        lines.append(f"  warning: {w}")
    return "\n".join(lines)


def cmd_attribute(args: argparse.Namespace) -> int:
    models = [m for m in (args.models or "").split(",") if m] or None
    result, out, summary = attribute_results(
        Path(args.results), [Path(t) for t in args.traces], out=args.out, summary=args.summary,
        models=models, search_ms=args.search_ms, nsys=args.nsys,
    )
    print(format_summary(result))
    print(f"rows: {out}\nsummary: {summary}")
    return 0 if result["traces"] else 1


def cmd_insights(args: argparse.Namespace) -> int:
    from agent_cap.profiling.insights import compare, format_report, job_from_results

    job = job_from_results(Path(args.results), gpus=args.gpus, wall_time_s=args.wall_time_s)
    base = cmp = None
    if args.baseline:
        base = job_from_results(Path(args.baseline), gpus=args.gpus, wall_time_s=args.baseline_wall_time_s)
        cmp = compare(job, base)
    print(format_report(job, base, cmp))
    out = Path(args.out) if args.out else Path(args.results).parent / "insights.json"
    out.write_text(json.dumps({"job": job, "baseline": base, "vs_baseline": cmp}, indent=1), encoding="utf-8")
    print(f"insights: {out}")
    return 0


def cmd_wrap(args: argparse.Namespace) -> int:
    from agent_cap.profiling.launch import profiled_command

    command = list(args.command)
    if command and command[0] == "--":
        command = command[1:]
    if not command:
        print("give the engine command after --, e.g. -- vllm serve Qwen/Qwen3.5-4B --port 30000", file=sys.stderr)
        return 2
    Path(args.out).mkdir(parents=True, exist_ok=True)
    cmd, env = profiled_command(command, args.backend, Path(args.out), engine=args.engine, nsys=args.nsys)
    shown = " ".join(f"{k}={shlex.quote(v)}" for k, v in env.items())
    print(((shown + " ") if shown else "") + shlex.join(cmd), file=sys.stderr)
    if args.print:
        return 0
    os.execvpe(cmd[0], cmd, {**os.environ, **env})
    return 0  # not reached


def cmd_window(args: argparse.Namespace) -> int:
    from agent_cap.profiling.engine import ProfileConfig, SyncWindow, post_sync

    config = ProfileConfig.coerce({"url": args.url, "engine": args.engine,
                                   "max_iterations": getattr(args, "max_iterations", 0) or 0})
    if args.cmd == "start":
        window = SyncWindow(config, args.label)
        ok = window.start()
        print(json.dumps(window.window.record))
        return 0 if ok else 1
    status = post_sync(config.url, "/stop_profile", None, config.timeout_s)
    print(f"POST /stop_profile: HTTP {status}")
    return 0 if status < 400 else 1


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="python -m agent_cap.profiling", description=__doc__.splitlines()[0])
    sub = parser.add_subparsers(dest="cmd", required=True)

    p = sub.add_parser("wrap", help="run an inference engine with profiling enabled")
    p.add_argument("--backend", choices=["torch", "nsys"], required=True)
    p.add_argument("--out", required=True, help="directory for traces / nsys reports")
    p.add_argument("--engine", choices=["vllm", "sglang"], help="default: from the command")
    p.add_argument("--nsys", default="nsys", help="nsys executable")
    p.add_argument("--print", action="store_true", help="print the command instead of running it")
    p.add_argument("command", nargs=argparse.REMAINDER, help="-- <engine command>")
    p.set_defaults(func=cmd_wrap)

    p = sub.add_parser("attribute", help="attribute kernels in traces to the tasks in results.jsonl")
    p.add_argument("--results", required=True, help="results.jsonl (rows with turn_stats)")
    p.add_argument("--traces", nargs="+", required=True, help="trace files or directories")
    p.add_argument("--out", help="write rows here (default: rewrite --results)")
    p.add_argument("--summary", help=f"job summary (default: {SUMMARY_FILENAME} beside --results)")
    p.add_argument("--models", help="only requests to these models (comma-separated)")
    p.add_argument("--search-ms", type=float, default=5000.0, help="clock-offset search range")
    p.add_argument("--nsys", default="nsys", help="nsys executable, to export .nsys-rep files")
    p.set_defaults(func=cmd_attribute)

    p = sub.add_parser("insights", help="multi-agent hardware metrics for a job (docs/metrics.md section 6)")
    p.add_argument("--results", required=True, help="results.jsonl of the job (e.g. a team)")
    p.add_argument("--baseline", help="results.jsonl of the single-agent baseline on the same tasks")
    p.add_argument("--gpus", type=int, help="GPUs serving the model (default: devices in kernels_summary.json)")
    p.add_argument("--wall-time-s", type=float, help="job wall time (default: from the TEAS metrics file)")
    p.add_argument("--baseline-wall-time-s", type=float, help="baseline job wall time (default: its TEAS metrics file)")
    p.add_argument("--out", help="default: insights.json beside --results")
    p.set_defaults(func=cmd_insights)

    for name in ("start", "stop"):
        p = sub.add_parser(name, help=f"{name} a profiling window")
        p.add_argument("--url", required=True, help="engine, e.g. http://localhost:30000")
        p.add_argument("--engine", choices=["vllm", "sglang"], default="vllm")
        if name == "start":
            p.add_argument("--label", default="manual")
            p.add_argument("--max-iterations", type=int, default=0)
        p.set_defaults(func=cmd_window)
    return parser


def main(argv: Optional[List[str]] = None) -> int:
    args = build_parser().parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())
