"""python -m agent_cap.metrics: multi-agent metrics (docs/metrics.md section 5).

  sample   record a vLLM engine's /metrics to JSONL during a run started elsewhere
  report   the evidence for one job (single agent or team), optionally against a baseline
  subagents  how each agent of a task uses the GPU: calls, waits, GPU time, tokens, KV (with figures)
  validate check the faster-GPU prediction against the same tasks run on another GPU
  sweep    a concurrency sweep: saturation point and what limits it, per configuration
  plot     the four figures of the argument from a sweep
"""

from __future__ import annotations

import argparse
import json
import signal
import sys
import time
from pathlib import Path
from typing import List, Optional


def _engine_opts(p: argparse.ArgumentParser) -> None:
    p.add_argument("--gpus", type=int, help="GPUs serving the model (for GPU-hours)")
    p.add_argument("--peak-tflops", type=float,
                   help="peak dense TFLOPS per GPU for MFU, at the GEMM precision (H100 SXM: 989 BF16, 1979 FP8)")
    p.add_argument("--peak-tbps", type=float, help="peak memory bandwidth per GPU in TB/s (H100 SXM: 3.35)")
    p.add_argument("--kv-capacity-tokens", type=int, help="engine KV capacity (default: from engine_metrics.jsonl)")


def cmd_sample(args: argparse.Namespace) -> int:
    from agent_cap.metrics.engine import EngineSampler, load_samples, summarize

    sampler = EngineSampler(args.url, Path(args.out), interval_s=args.interval).start()
    stop = {"now": False}
    for sig in (signal.SIGINT, signal.SIGTERM):
        signal.signal(sig, lambda *_: stop.update(now=True))
    deadline = time.time() + args.duration if args.duration else None
    print(f"sampling {sampler.url} every {args.interval}s into {args.out}; Ctrl-C to stop", file=sys.stderr)
    while not stop["now"] and (deadline is None or time.time() < deadline):
        time.sleep(0.5)
    sampler.stop()
    print(json.dumps(summarize(load_samples(Path(args.out))), indent=1))
    return 0


def _write(out: Path, data: dict, inputs: List[Path]) -> None:
    """A result with the files it came from, written whole or not at all."""
    from agent_cap.utils.records import provenance, sha256_files, write_atomic

    source = {**provenance(), "inputs": [{"file": str(p), "sha256": sha256_files(p)} for p in inputs]}
    write_atomic(out, [json.dumps({**data, "source": source}, indent=1)])


def cmd_report(args: argparse.Namespace) -> int:
    from agent_cap.metrics.team import compare, format_report, job_from_results

    common = dict(gpus=args.gpus, peak_tflops=args.peak_tflops, peak_tbps=args.peak_tbps,
                  kv_capacity_tokens=args.kv_capacity_tokens, kv_bytes_per_token=args.kv_bytes_per_token)
    job = job_from_results(Path(args.results), wall_time_s=args.wall_time_s, **common)
    base = cmp = None
    if args.baseline:
        base = job_from_results(Path(args.baseline), **common)
        cmp = compare(job, base)
    print(format_report(job, base, cmp))
    out = Path(args.out) if args.out else Path(args.results).parent / "team_metrics.json"
    _write(out, {"job": job, "baseline": base, "vs_baseline": cmp},
           [Path(args.results)] + ([Path(args.baseline)] if args.baseline else []))
    print(f"metrics: {out}")
    return 0


def cmd_validate(args: argparse.Namespace) -> int:
    from agent_cap.metrics.critical_path import format_validation, validate
    from agent_cap.metrics.team import load_rows

    v = validate(load_rows(Path(args.results)), load_rows(Path(args.other)),
                 prefill=args.prefill_factor, decode=args.decode_factor)
    print(format_validation(v))
    out = Path(args.out) if args.out else Path(args.other).parent / "faster_gpu_validation.json"
    _write(out, v, [Path(args.results), Path(args.other)])
    print(f"validation: {out}")
    return 0


def cmd_sweep(args: argparse.Namespace) -> int:
    from agent_cap.metrics.sweep import format_sweep, sweep_rows, verdict, write_csv

    rows = sweep_rows([Path(r) for r in args.results], gpus=args.gpus, peak_tflops=args.peak_tflops,
                      peak_tbps=args.peak_tbps, kv_capacity_tokens=args.kv_capacity_tokens)
    verdicts = verdict(rows)
    print(format_sweep(rows, verdicts))
    out = Path(args.out)
    write_csv(rows, out)
    data_path = out.with_suffix(".json")
    _write(data_path, {"rows": rows, "verdicts": verdicts}, [Path(r) for r in args.results])
    print(f"sweep: {out}, {data_path}")
    if args.plot:
        try:
            from agent_cap.metrics.plots import plot_from_file

            print(f"figure: {plot_from_file(data_path, out.with_suffix('.png'))}")
        except ImportError:
            print("figure: skipped (pip install matplotlib)", file=sys.stderr)
    return 0


def cmd_subagents(args: argparse.Namespace) -> int:
    from agent_cap.metrics.subagents import agent_usage, format_usage, pick_task, plot_timeline, plot_usage
    from agent_cap.metrics.team import load_rows

    rows = load_rows(Path(args.results))
    usage = agent_usage(rows)
    print(format_usage(usage))
    out_dir = Path(args.out_dir) if args.out_dir else Path(args.results).parent
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "subagents.json").write_text(json.dumps(usage, indent=1), encoding="utf-8")
    print(f"metrics: {out_dir / 'subagents.json'}")
    if args.no_plot:
        return 0
    try:
        print(f"figure: {plot_usage(usage, out_dir / 'subagents.png')}")
        i = pick_task(rows, args.task)
        if i is None:
            print(f"no task {args.task!r} with timed requests", file=sys.stderr)
        else:
            name = str(rows[i].get("harbor_trial") or rows[i].get("task_id") or i)
            print(f"timeline: {plot_timeline(rows[i], out_dir / f'timeline_{name}.png')}")
    except ImportError:
        print("figures: skipped (pip install matplotlib)", file=sys.stderr)
    return 0


def cmd_plot(args: argparse.Namespace) -> int:
    from agent_cap.metrics.plots import plot_from_file

    out = Path(args.out) if args.out else Path(args.sweep).with_suffix(".png")
    print(f"figure: {plot_from_file(Path(args.sweep), out)}")
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="python -m agent_cap.metrics", description=__doc__.splitlines()[0])
    sub = parser.add_subparsers(dest="cmd", required=True)

    p = sub.add_parser("sample", help="sample a vLLM engine's /metrics until stopped")
    p.add_argument("--url", required=True, help="engine root, e.g. http://localhost:30000")
    p.add_argument("--out", required=True, help="JSONL to append to; put it beside the job's results.jsonl "
                                                "as engine_metrics.jsonl")
    p.add_argument("--interval", type=float, default=2.0)
    p.add_argument("--duration", type=float, help="stop after this many seconds (default: Ctrl-C / SIGTERM)")
    p.set_defaults(func=cmd_sample)

    p = sub.add_parser("report", help="the evidence for one job, optionally against a single-agent baseline")
    p.add_argument("--results", required=True, help="results.jsonl of the job (e.g. a team)")
    p.add_argument("--baseline", help="results.jsonl of the single agent on the same tasks")
    _engine_opts(p)
    p.add_argument("--wall-time-s", type=float, help="GPU time if tasks have no agent times (default: TEAS wall time)")
    p.add_argument("--kv-bytes-per-token", type=float, help="KV bytes per token of the model, to report GB-s")
    p.add_argument("--out", help="default: team_metrics.json beside --results")
    p.set_defaults(func=cmd_report)

    p = sub.add_parser("validate", help="check the faster-GPU prediction against the same tasks on another GPU")
    p.add_argument("--results", required=True, help="results.jsonl of the run to predict from (GPU A)")
    p.add_argument("--other", required=True, help="results.jsonl of the same tasks on the other GPU (GPU B)")
    p.add_argument("--prefill-factor", type=float,
                   help="how many times faster GPU B's prefill is (default: measured from the two runs' calls)")
    p.add_argument("--decode-factor", type=float,
                   help="how many times faster GPU B's decode is (default: measured; H100 -> H200 HBM: 1.43)")
    p.add_argument("--out", help="default: faster_gpu_validation.json beside --other")
    p.set_defaults(func=cmd_validate)

    p = sub.add_parser("sweep", help="concurrency sweep: saturation point and what limits it")
    p.add_argument("--results", nargs="+", required=True,
                   help="results.jsonl of each run, in job dirs named <config>-c<concurrency>-... "
                        "(as scripts/sweep_concurrency.sh names them)")
    p.add_argument("--out", default="sweep.csv", help="CSV; the full data goes to the same name with .json")
    p.add_argument("--plot", action="store_true", help="also draw the figures (needs matplotlib)")
    _engine_opts(p)
    p.set_defaults(func=cmd_sweep)

    p = sub.add_parser("subagents", help="how each agent of a task (subagent, teammate, role) uses the GPU")
    p.add_argument("--results", required=True, help="results.jsonl")
    p.add_argument("--task", help="task id or trial to draw a timeline for (default: the one with most agents)")
    p.add_argument("--out-dir", help="default: beside --results")
    p.add_argument("--no-plot", action="store_true")
    p.set_defaults(func=cmd_subagents)

    p = sub.add_parser("plot", help="figures from a sweep's .json")
    p.add_argument("--sweep", required=True)
    p.add_argument("--out", help="PNG (default: beside --sweep)")
    p.set_defaults(func=cmd_plot)
    return parser


def main(argv: Optional[List[str]] = None) -> int:
    args = build_parser().parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())
