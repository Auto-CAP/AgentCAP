"""Multi-agent hardware metrics (docs/metrics.md section 6) on hand-computed rows."""

from __future__ import annotations

import json

import pytest

from agent_cap.profiling.cli import main as profiling_main
from agent_cap.profiling.insights import compare, job_metrics, task_metrics

T0 = 1_795_000_000_000.0


def req(role, start_s, dur_s, inp, cached, out):
    return {"role": role, "start_ms": T0 + start_s * 1000, "latency_s": dur_s, "ttft_s": 0.1,
            "input_tokens": inp, "cached_tokens": cached, "output_tokens": out}


def team_row():
    """lead 0-2 s, worker1 1-3 s (overlap 1 s), lead 6-7 s; task 10 s; profiled in task mode."""
    return {
        "task_id": "t", "eval_passed": True, "e2e_latency_s": 10.0,
        "turn_stats": [req("lead", 0, 2, 1000, 600, 10), req("worker1", 1, 2, 500, 0, 20), req("lead", 6, 1, 1200, 1000, 5)],
        "agentcard": {
            "kernel_window": {"started": True},
            "kernels": {"window_s": 10.0, "gpu_busy_s": 2.0, "kernel_time_s": 2.0, "shared_s": 0.5,
                        "by_role": {"lead": {"kernel_time_s": 1.5, "prefill_s": 0.5},
                                    "worker1": {"kernel_time_s": 0.5, "prefill_s": 0.1}}},
        },
    }


def single_rows():
    return [
        {"task_id": "t", "eval_passed": True, "e2e_latency_s": 8.0,
         "turn_stats": [req("agent", 0, 1, 800, 0, 10), req("agent", 3, 1, 900, 0, 10)]},
        {"task_id": "u", "eval_passed": False, "e2e_latency_s": 8.0,
         "turn_stats": [req("agent", 0, 1, 800, 0, 10), req("agent", 3, 1, 900, 0, 10)]},
    ]


def test_task_metrics():
    m = task_metrics(team_row())
    assert m == {"request_duty": 0.4, "parallelism": 1.25, "gpu_duty": 0.2}  # union 4 s of 10; 5 s of requests in 4 s


def test_job_metrics_team():
    j = job_metrics([team_row()], wall_time_s=100.0, gpus=2)
    assert (j["accuracy"], j["gpu_duty"], j["request_duty"]) == (1.0, 0.2, 0.4)
    assert j["cache_hit"] == round(1600 / 2700, 4) and j["io_ratio"] == round(2700 / 35, 1)
    assert j["prefill_share"] == 0.3 and j["shared_fraction"] == 0.25 and j["parallelism"] == 1.25
    assert j["gpu_hours_per_solved"] == round(100 * 2 / 3600, 4)
    assert j["busy_gpu_hours_per_solved"] == round(2.0 / 3600, 6) and j["tokens_per_task"] == 2735
    lead = j["by_role"]["lead"]
    assert lead["cache_hit"] == round(1600 / 2200, 4) and lead["gpu_share"] == 0.75
    assert lead["prefill_share"] == round(0.5 / 1.5, 4) and lead["requests"] == 2


def test_job_metrics_without_kernels_or_wall_time():
    j = job_metrics(single_rows())
    assert j["accuracy"] == 0.5 and j["parallelism"] == 1.0 and j["request_duty"] == 0.25
    assert j["gpu_duty"] is None and j["prefill_share"] is None and j["gpu_hours_per_solved"] is None
    assert j["cache_hit"] == 0.0


def test_compare_team_with_baseline():
    team = job_metrics([team_row()], wall_time_s=100.0, gpus=2)
    base = job_metrics(single_rows(), wall_time_s=60.0, gpus=2)
    c = compare(team, base)
    assert c["accuracy_delta"] == 0.5
    assert c["gpu_hours_per_task_overhead"] == pytest.approx((100 / 1) / (60 / 2) - 1, abs=1e-3)
    assert c["tokens_per_task_overhead"] == pytest.approx(2735 / 1720 - 1, abs=1e-3)


def test_insights_cli(tmp_path, capsys):
    for name, rows, wall_min in (("team", [team_row()], 100 / 60), ("single", single_rows(), 1.0)):
        d = tmp_path / name
        d.mkdir()
        (d / "results.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
        (d / "metrics_nl2repo_x.json").write_text(json.dumps({"performance": {"total_wall_time_min": wall_min}}))
    (tmp_path / "team" / "kernels_summary.json").write_text(json.dumps({"devices": [0, 1]}))
    assert profiling_main(["insights", "--results", str(tmp_path / "team" / "results.jsonl"),
                           "--baseline", str(tmp_path / "single" / "results.jsonl"), "--gpus", "2"]) == 0
    out = json.loads((tmp_path / "team" / "insights.json").read_text())
    assert out["job"]["inputs"] == {"wall_time_s": 100.0, "gpus": 2} and out["vs_baseline"]["accuracy_delta"] == 0.5
    text = capsys.readouterr().out
    assert "1. GPU duty cycle" in text and "this job vs baseline: accuracy +50.0 pp" in text
