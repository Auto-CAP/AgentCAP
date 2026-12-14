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
    assert (out["job"]["inputs"]["wall_time_s"], out["job"]["inputs"]["gpus"]) == (100.0, 2)
    assert out["vs_baseline"]["accuracy_delta"] == 0.5
    text = capsys.readouterr().out
    assert "1. Compute is idle" in text and "this job vs baseline: accuracy +50.0 pp" in text


# --------------------------------------------------------------------------- #
# KV demand (evidence 3) and engine metrics (evidence 1 and 2)
# --------------------------------------------------------------------------- #

def test_kv_demand_counts_context_held_until_next_call():
    from agent_cap.profiling.insights import demand_curve, kv_demand

    row = team_row()
    d = kv_demand(row)
    # lead: 1010 tokens 0-6 s (2 s in the call, 4 s waiting), then 1205 tokens for its last call (1 s)
    # worker1: 520 tokens during its only call (2 s)
    assert d["by_role"]["lead"] == {"token_s": 1010 * 6 + 1205 * 1, "waiting_token_s": 1010 * 4}
    assert d["by_role"]["worker1"] == {"token_s": 520 * 2}
    assert d["token_s"] == 1010 * 6 + 1205 + 1040 and d["waiting_token_s"] == 4040 and d["peak_context"] == 1205
    curve = demand_curve([row], capacity_tokens=1200)
    # 0-1 s 1010, 1-3 s 1010 + 520 = 1530, 3-6 s 1010, 6-7 s 1205: above 1200 during 3 of 7 s
    assert curve["peak_tokens"] == 1530 and curve["peak_over_capacity"] == 1.275
    assert curve["time_over_capacity"] == round(3 / 7, 4) and curve["mean_tokens"] == round(8305 / 7)


PROM = """# HELP vllm:kv_cache_usage_perc KV-cache usage.
# TYPE vllm:kv_cache_usage_perc gauge
vllm:kv_cache_usage_perc{engine="0",model_name="m"} %(kv)s
vllm:num_requests_running{engine="0",model_name="m"} %(run)s
vllm:num_requests_waiting{engine="0",model_name="m"} 1.0
vllm:num_preemptions_total{engine="0",model_name="m"} %(pre)s
vllm:prefix_cache_queries_total{engine="0",model_name="m"} %(q)s
vllm:prefix_cache_hits_total{engine="0",model_name="m"} %(h)s
vllm:prompt_tokens_total{engine="0",model_name="m"} %(q)s
vllm:generation_tokens_total{engine="0",model_name="m"} 100.0
vllm:estimated_flops_per_gpu_total{engine="0",model_name="m"} %(fl)s
vllm:cache_config_info{block_size="16",num_gpu_blocks="1000",enable_prefix_caching="True"} 1.0
"""


def test_engine_snapshot_and_summary():
    from agent_cap.profiling.engine_metrics import snapshot, summarize

    a = snapshot(PROM % dict(kv=0.5, run=2, pre=3, q=1000, h=900, fl=0), 0.0)
    b = snapshot(PROM % dict(kv=1.0, run=4, pre=7, q=3000, h=1900, fl=100e12), 10_000.0)
    assert a["kv_capacity_tokens"] == 16000 and a["kv_usage"] == 0.5 and b["preemptions"] == 7
    s = summarize([a, b], peak_tflops=1000.0)
    assert s["preemptions"] == 4 and s["prefix_hit_rate"] == 0.5  # 1000 of 2000 new queries hit
    assert s["prefill_tokens_computed"] == 1000 and s["kv_full_fraction"] == 0.5
    assert s["achieved_tflops_per_gpu"] == 10.0 and s["mfu"] == 0.01 and s["engine_busy_fraction"] == 1.0


def test_insights_reads_engine_metrics(tmp_path):
    from agent_cap.profiling.engine_metrics import snapshot
    from agent_cap.profiling.insights import job_from_results

    (tmp_path / "results.jsonl").write_text(json.dumps(team_row()) + "\n")
    rows = [snapshot(PROM % dict(kv=kv, run=1, pre=p, q=q, h=h, fl=0), t)
            for t, kv, p, q, h in ((0, 0.9, 0, 0, 0), (2000, 1.0, 2, 1000, 400))]
    (tmp_path / "engine_metrics.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    j = job_from_results(tmp_path / "results.jsonl", gpus=1, wall_time_s=10.0)
    assert j["kv_usage_p95"] == 1.0 and j["preemptions_per_task"] == 2.0 and j["engine_prefix_hit_rate"] == 0.4
    assert j["recomputed_prefill_per_solved"] == 600 and j["kv_demand"]["capacity_tokens"] == 16000


# --------------------------------------------------------------------------- #
# Concurrency sweep verdict
# --------------------------------------------------------------------------- #

def _sweep(cfg, points):
    return [{"config": cfg, "concurrency": c, "tasks_per_gpu_hour": t, "kv_usage_p95": kv,
             "preemptions_per_task": pre, "mfu": mfu, "engine_busy_fraction": 0.9}
            for c, t, kv, pre, mfu in points]


def test_sweep_verdicts():
    from agent_cap.profiling.sweep import label, verdict

    rows = (_sweep("team2", [(1, 10, 0.3, 0, 0.05), (4, 30, 0.97, 2, 0.12), (8, 31, 1.0, 9, 0.13)])
            + _sweep("dense", [(1, 10, 0.2, 0, 0.3), (4, 30, 0.5, 0, 0.7), (8, 30, 0.5, 0, 0.72)])
            + _sweep("tools", [(1, 10, 0.2, 0, 0.05), (4, 12, 0.3, 0, 0.06), (8, 12, 0.3, 0, 0.06)])
            + _sweep("rising", [(1, 10, 0.2, 0, 0.05), (2, 20, 0.3, 0, 0.06)]))
    v = verdict(rows)
    assert (v["team2"]["saturation_concurrency"], v["team2"]["verdict"]) == (4, "memory-bound")
    assert v["dense"]["verdict"] == "compute-bound"
    assert v["tools"]["verdict"] == "bound elsewhere" and v["tools"]["saturation_concurrency"] == 4
    assert v["rising"]["verdict"].startswith("not saturated")
    assert label("results/harbor/sweep-plan-execute-c16-20261214/results.jsonl") == ("plan-execute", 16)
    assert label("results/harbor/sweep-team2-c4-x/results.jsonl") == ("team2", 4)
