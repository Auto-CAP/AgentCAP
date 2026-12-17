"""Multi-agent metrics (docs/metrics.md section 5) on hand-computed rows."""

from __future__ import annotations

import json

import pytest

from agent_cap.metrics.cli import main as metrics_main
from agent_cap.metrics.team import compare, demand_curve, job_from_results, job_metrics, kv_demand, task_metrics

T0 = 1_795_000_000_000.0


def req(role, start_s, dur_s, inp, cached, out):
    return {"role": role, "start_ms": T0 + start_s * 1000, "latency_s": dur_s, "ttft_s": 0.1,
            "input_tokens": inp, "cached_tokens": cached, "output_tokens": out}


def team_row(agent_s=10.0):
    """lead 0-2 s, worker1 1-3 s (overlap 1 s), lead 6-7 s; the agent ran 0-10 s."""
    return {
        "task_id": "t", "eval_passed": True, "e2e_latency_s": 10.0,
        "turn_stats": [req("lead", 0, 2, 1000, 600, 10), req("worker1", 1, 2, 500, 0, 20), req("lead", 6, 1, 1200, 1000, 5)],
        "agentcard": {"agent_execution": {"started_ms": T0, "finished_ms": T0 + agent_s * 1000}},
    }


def single_rows():
    rows = []
    for task, passed in (("t", True), ("u", False)):
        rows.append({"task_id": task, "eval_passed": passed, "e2e_latency_s": 8.0,
                     "turn_stats": [req("agent", 0, 1, 800, 0, 10), req("agent", 3, 1, 900, 0, 10)],
                     "agentcard": {"agent_execution": {"started_ms": T0, "finished_ms": T0 + 8000}}})
    return rows


def test_task_metrics():
    assert task_metrics(team_row()) == {"request_duty": 0.4, "parallelism": 1.25}  # 4 s of requests in 10 s


def test_job_metrics_team():
    j = job_metrics([team_row()], gpus=2, wall_time_s=999.0)
    assert (j["accuracy"], j["request_duty"], j["parallelism"]) == (1.0, 0.4, 1.25)
    assert j["cache_hit"] == round(1600 / 2700, 4) and j["io_ratio"] == round(2700 / 35, 1)
    # GPU time: the agent's 10 s on 2 GPUs (the job wall time is not used)
    assert j["inputs"]["time_basis"] == "agent execution" and j["inputs"]["gpu_time_s"] == 10.0
    assert j["gpu_hours_per_solved"] == round(20 / 3600, 4) and j["tokens_per_task"] == 2735
    assert j["kv_token_s_per_task"] == 1010 * 6 + 1205 + 520 * 2 and j["kv_waiting_share"] == round(4040 / 8305, 4)
    lead = j["by_role"]["lead"]
    assert lead["kv_share"] == round(7265 / 8305, 4) and lead["kv_waiting_share"] == round(4040 / 7265, 4)
    assert lead["kv_waiting_agents_share"] == round(1010 / 7265, 4)
    assert j["kv_waiting_agents_share"] == round(1010 / 8305, 4) and j["kv_waiting_tools_share"] == round(3030 / 8305, 4)
    assert lead["cache_hit"] == round(1600 / 2200, 4) and lead["requests"] == 2
    assert j["mfu"] is None and j["kv_usage_p95"] is None  # no engine metrics given


def test_gpu_time_falls_back_to_wall_time():
    j = job_metrics([{"task_id": "x", "eval_passed": True}], gpus=1, wall_time_s=3600.0)
    assert j["inputs"]["time_basis"] == "job wall time" and j["gpu_hours_per_solved"] == 1.0
    assert job_metrics([{"task_id": "x"}])["gpu_hours_per_solved"] is None


def test_compare_team_with_baseline():
    team = job_metrics([team_row()], gpus=2)
    base = job_metrics(single_rows(), gpus=2)  # two tasks running 0-8 s at once: 8 s of GPU time
    c = compare(team, base)
    assert c["accuracy_delta"] == 0.5
    assert c["gpu_hours_per_task_change"] == pytest.approx((10 / 1) / (8 / 2) - 1, abs=1e-3)
    assert c["tokens_per_task_change"] == pytest.approx(2735 / 1720 - 1, abs=1e-3)
    assert c["kv_token_s_per_task_change"] == pytest.approx(8305 / (810 * 3 + 910) - 1, abs=1e-3)


def test_kv_demand_counts_context_held_until_next_call():
    row = team_row()
    d = kv_demand(row)
    # lead: 1010 tokens 0-6 s (2 s in the call, 4 s waiting), then 1205 tokens for its last call (1 s)
    # worker1: 520 tokens during its only call (2 s)
    # lead waits 2-6 s: 2-3 s while worker1's request runs (on agents), 3-6 s on tools
    assert d["by_role"]["lead"] == {"token_s": 1010 * 6 + 1205 * 1, "waiting_token_s": 1010 * 4,
                                    "waiting_agents_token_s": 1010 * 1}
    assert d["by_role"]["worker1"] == {"token_s": 520 * 2}
    assert d["token_s"] == 8305 and d["waiting_token_s"] == 4040 and d["waiting_agents_token_s"] == 1010
    assert d["peak_context"] == 1205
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
    from agent_cap.metrics.engine import snapshot, summarize

    a = snapshot(PROM % dict(kv=0.5, run=2, pre=3, q=1000, h=900, fl=0), 0.0)
    b = snapshot(PROM % dict(kv=1.0, run=4, pre=7, q=3000, h=1900, fl=100e12), 10_000.0)
    idle = snapshot(PROM % dict(kv=0.0, run=0, pre=7, q=3000, h=1900, fl=100e12), 12_000.0)
    assert a["kv_capacity_tokens"] == 16000 and a["kv_usage"] == 0.5 and b["preemptions"] == 7
    s = summarize([a, b, idle], peak_tflops=1000.0)
    assert s["preemptions"] == 4 and s["prefix_hit_rate"] == 0.5  # 1000 of 2000 new queries hit
    assert s["prefill_tokens_computed"] == 1000
    assert s["kv_full_fraction"] == 0.5 and s["kv_usage_p95"] == 1.0  # the idle sample does not count
    assert s["engine_busy_fraction"] == round(2 / 3, 4)
    assert s["achieved_tflops_per_gpu"] == round(100 / 12, 2) and s["mfu"] == round(100 / 12 / 1000, 4)


def test_report_reads_engine_metrics(tmp_path):
    from agent_cap.metrics.engine import snapshot

    (tmp_path / "results.jsonl").write_text(json.dumps(team_row()) + "\n")
    rows = [snapshot(PROM % dict(kv=kv, run=1, pre=p, q=q, h=h, fl=0), t)
            for t, kv, p, q, h in ((0, 0.9, 0, 0, 0), (2000, 1.0, 2, 1000, 400))]
    (tmp_path / "engine_metrics.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    j = job_from_results(tmp_path / "results.jsonl", gpus=1)
    assert j["kv_usage_p95"] == 1.0 and j["preemptions_per_task"] == 2.0 and j["engine_prefix_hit_rate"] == 0.4
    assert j["recomputed_prefill_per_solved"] == 600 and j["kv_demand"]["capacity_tokens"] == 16000


def test_report_cli(tmp_path, capsys):
    for name, rows in (("team", [team_row()]), ("single", single_rows())):
        d = tmp_path / name
        d.mkdir()
        (d / "results.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    assert metrics_main(["report", "--results", str(tmp_path / "team" / "results.jsonl"),
                         "--baseline", str(tmp_path / "single" / "results.jsonl"), "--gpus", "2"]) == 0
    out = json.loads((tmp_path / "team" / "team_metrics.json").read_text())
    assert out["job"]["inputs"]["gpu_time_s"] == 10.0 and out["vs_baseline"]["accuracy_delta"] == 0.5
    text = capsys.readouterr().out
    assert "New question: faster GPU" in text and "task speedup if the GPU were 2x faster" in text
    assert "Multi-agent metrics" in text
    assert "2. memory idle waiting on other agents" in text
    assert "this job vs baseline: accuracy +50.0 pp" in text


# --------------------------------------------------------------------------- #
# Concurrency sweep verdict
# --------------------------------------------------------------------------- #

def _sweep(cfg, points):
    return [{"config": cfg, "concurrency": c, "tasks_per_gpu_hour": t, "kv_usage_p95": kv,
             "preemptions_per_task": pre, "mfu": mfu, "engine_busy_fraction": 0.9}
            for c, t, kv, pre, mfu in points]


def test_sweep_verdicts():
    from agent_cap.metrics.sweep import label, verdict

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


def test_sweep_cli_writes_csv_and_json(tmp_path):
    for cfg, c in (("single", 1), ("single", 2), ("team2", 1), ("team2", 2)):
        d = tmp_path / f"sweep-{cfg}-c{c}-x"
        d.mkdir()
        rows = single_rows() if cfg == "single" else [team_row()]
        (d / "results.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    out = tmp_path / "sweep.csv"
    results = sorted(str(p) for p in tmp_path.glob("sweep-*/results.jsonl"))
    assert metrics_main(["sweep", "--results", *results, "--gpus", "1", "--out", str(out)]) == 0
    data = json.loads(out.with_suffix(".json").read_text())
    assert {(r["config"], r["concurrency"]) for r in data["rows"]} == {("single", 1), ("single", 2), ("team2", 1), ("team2", 2)}
    assert "lead" in data["rows"][-1]["by_role"] and out.read_text().startswith("config,concurrency")


def test_export_records_agent_execution(tmp_path):
    from agent_cap.harbor.export_teas import trial_row
    from agent_cap.metrics.team import agent_interval_ms

    trial = tmp_path / "math-verify__a"
    (trial / "agent").mkdir(parents=True)
    (trial / "result.json").write_text(json.dumps({
        "task_name": "nl2repo/math-verify", "verifier_result": {"rewards": {"reward": 1.0}},
        "agent_execution": {"started_at": "2026-12-14T10:00:00Z", "finished_at": "2026-12-14T10:01:30Z"}}))
    (trial / "agent" / "capagent_result.json").write_text(json.dumps({"task_id": "math-verify", "turn_stats": []}))
    row = trial_row(trial)
    ex = row["agentcard"]["agent_execution"]
    assert ex["finished_ms"] - ex["started_ms"] == 90_000.0
    assert agent_interval_ms(row) == (ex["started_ms"], ex["finished_ms"])


# --------------------------------------------------------------------------- #
# What agents wait on, and how each agent uses the GPU
# --------------------------------------------------------------------------- #

def test_waits_follow_the_tools_called():
    """A lead that called wait_agent waits on agents for the whole gap; a worker that ran bash waits on tools."""
    row = {"task_id": "t", "turn_stats": [
        dict(req("lead", 0, 1, 1000, 0, 10), tool_names=["spawn_teammate"]),
        dict(req("worker1", 1, 1, 500, 0, 10), tool_names=["bash"]),
        dict(req("lead", 2, 1, 1100, 0, 10), tool_names=["wait_agent"]),
        dict(req("worker1", 8, 1, 600, 0, 10), tool_names=[]),
        dict(req("lead", 9, 1, 1200, 0, 10), tool_names=[]),
    ]}
    d = kv_demand(row)
    # lead: waits 1-2 s and 3-9 s on agents (spawn_teammate, wait_agent); worker1: 2-8 s on tools (bash)
    assert d["by_role"]["lead"]["waiting_agents_token_s"] == 1010 * 1 + 1110 * 6
    assert d["by_role"]["worker1"]["waiting_token_s"] == 510 * 6 and "waiting_agents_token_s" not in d["by_role"]["worker1"]


def test_agent_usage_shares_the_gpu_between_overlapping_requests():
    from agent_cap.metrics.subagents import agent_usage, pick_task

    row = {"task_id": "t", "turn_stats": [
        dict(req("lead", 0, 2, 1000, 400, 10), tool_names=["wait_agent"]),
        dict(req("worker1", 1, 2, 500, 0, 20), tool_names=["bash"]),
        dict(req("lead", 6, 1, 1200, 1000, 5), tool_names=[]),
    ]}
    u = agent_usage([row])
    # 0-1 s lead alone, 1-2 s both (half each), 2-3 s worker1 alone, 6-7 s lead alone
    assert u["lead"]["gpu_s_per_task"] == 2.5 and u["worker1"]["gpu_s_per_task"] == 1.5
    assert u["lead"]["gpu_share"] == round(2.5 / 4, 4) and u["worker1"]["batched_with"] == 1.5
    assert u["lead"]["prefill_tokens_per_task"] == 600 + 200 and u["lead"]["decode_tokens_per_task"] == 15
    assert u["lead"]["wait_agents_s_per_task"] == 4.0 and list(u) == ["lead", "worker1"]
    assert pick_task([{"task_id": "x", "turn_stats": []}, row]) == 1


def test_subagents_cli(tmp_path, capsys):
    (tmp_path / "results.jsonl").write_text(json.dumps(team_row()) + "\n")
    assert metrics_main(["subagents", "--results", str(tmp_path / "results.jsonl"), "--no-plot"]) == 0
    assert "lead" in json.loads((tmp_path / "subagents.json").read_text())
    assert "GPU share" in capsys.readouterr().out


def test_cache_reuse_after_waits_and_across_agents():
    from agent_cap.metrics.team import cache_reuse

    row = {"task_id": "t", "turn_stats": [
        dict(req("lead", 0, 1, 1000, 0, 10), tool_names=["bash"]),
        dict(req("worker1", 0.5, 1, 800, 600, 10), tool_names=["bash"]),
        dict(req("lead", 3, 1, 1500, 900, 10), tool_names=["wait_agent"]),   # 2 s after a tool: kept 900 of 1000
        dict(req("lead", 124, 1, 2000, 300, 10), tool_names=[]),            # 120 s waiting on agents: 300 of 1500
    ]}
    c = cache_reuse([row])
    assert c["reported"] and c["resume_hit"] == round(1200 / 2500, 4)
    assert c["resume_hit_by_wait"] == {"<10s": 0.9, "1-5min": 0.2}
    assert c["resume_hit_by_wait_kind"] == {"tools": 0.9, "agents": 0.2}
    assert c["recomputed_after_wait_per_task"] == 100 + 1200 and c["subagent_first_call_hit"] == 0.75
    assert c["resume_hit_by_role"] == {"lead": round(1200 / 2500, 4)}
    assert cache_reuse([team_row()])["reported"] is True
    assert cache_reuse([{"turn_stats": [req("a", 0, 1, 10, 0, 1)]}]) == {"reported": False}


def test_multi_agent_only_metrics():
    from agent_cap.metrics.team import multi_agent

    row = {"task_id": "t", "turn_stats": [
        dict(req("lead", 0, 1, 1000, 0, 10), tool_names=["spawn_teammate"]),
        dict(req("worker1", 1, 2, 500, 300, 20), tool_names=["bash"]),
        dict(req("worker1", 4, 1.5, 600, 500, 10), tool_names=[]),
        dict(req("lead", 5, 1, 1100, 1000, 10), tool_names=["wait_agent"]),
        dict(req("lead", 9, 1, 1200, 1100, 50), tool_names=[]),
    ]}
    m = multi_agent([row, {"task_id": "single", "turn_stats": [req("agent", 0, 1, 10, 0, 1)]}])
    assert m["tasks"] == 1 and m["agents_per_task"] == 2
    # alive: lead 0-10 s, worker1 1-5.5 s; in calls: lead 3 s, worker1 3.5 s; over a 10 s task
    assert (m["agents_alive"], m["agents_in_calls"]) == (1.45, 0.65)
    assert m["alive_but_not_in_calls"] == round(8 / 14.5, 4)
    # coordination: lead's spawn, wait and closing call (it delegates): 1010 + 110 + 150 of 1600 tokens computed
    assert m["coordination_work_share"] == round(1270 / 1600, 4)
    assert m["overlap_share"] == round(0.5 / 6, 4)  # worker1 4-5.5 s and lead 5-6 s overlap 0.5 s
    assert m["subagent_first_prompt_cached"] == 0.6 and m["subagent_first_prompt_computed_per_task"] == 200
    assert multi_agent([{"turn_stats": [req("agent", 0, 1, 10, 0, 1)]}]) == {"tasks": 0}


def test_compare_reports_speedup_per_memory():
    team, base = job_metrics([team_row(agent_s=5.0)], gpus=1), job_metrics(single_rows(), gpus=1)
    c = compare(team, base)
    assert c["speedup"] == round(8.0 / 5.0, 3)
    assert c["kv_memory_ratio"] == round(team["kv_token_s_per_task"] / base["kv_token_s_per_task"], 3)
    assert c["speedup_per_memory"] == round(c["speedup"] / c["kv_memory_ratio"], 3)


# --------------------------------------------------------------------------- #
# Critical path: would a faster GPU make the team finish sooner?
# --------------------------------------------------------------------------- #

def _team_row(calls, end_s, ttft=0.1):
    t0 = 1_795_000_000_000.0
    return {"task_id": "t", "eval_passed": True, "e2e_latency_s": end_s,
            "agentcard": {"agent_execution": {"started_ms": t0, "finished_ms": t0 + end_s * 1000}},
            "turn_stats": [{"role": role, "start_ms": t0 + a * 1000, "latency_s": b - a, "ttft_s": ttft,
                            "input_tokens": 100, "cached_tokens": 0, "output_tokens": 10, "tool_names": tools}
                           for role, a, b, tools in calls]}


def test_critical_path_of_the_worked_example():
    """docs/multi_agent.md: lead -> teammate 2 -> lead; teammate 1 has 1 s of slack."""
    from agent_cap.metrics.critical_path import critical_path, faster_gpu
    row = _team_row([("lead", 0, 1, ["spawn_teammate", "wait_agent"]),
                     ("teammate-1", 1, 3, ["bash"]), ("teammate-2", 2, 4, ["bash"]),
                     ("teammate-1", 6, 8, []), ("teammate-2", 7, 9, []),
                     ("lead", 9, 10, [])], 10)
    cp = critical_path(row)
    assert cp["calls_on_path"] == ["lead", "teammate-2", "teammate-2", "lead"]
    assert (cp["prefill_s"] + cp["decode_s"], cp["tools_s"], cp["handoff_s"], cp["other_s"]) == \
        pytest.approx((6.0, 3.0, 1.0, 0.0))
    fg = faster_gpu([row])
    assert fg["gpu_share"] == 0.6
    assert fg["speedup_gpu_2x"] == round(10 / 7, 2)
    assert fg["speedup_gpu_inf"] == 2.5


def test_faster_gpu_moves_the_critical_path():
    """Teammate 2 computes for 8 s, teammate 1 runs a 6 s tool: with a fast enough GPU,
    teammate 1's tool decides when the task ends, not the GPU."""
    from agent_cap.metrics.critical_path import critical_path, replay
    row = _team_row([("lead", 0, 1, ["spawn_teammate", "wait_agent"]),
                     ("teammate-1", 1, 2, ["bash"]), ("teammate-2", 1, 5, ["bash"]),
                     ("teammate-2", 6, 10, []), ("teammate-1", 8, 9, []),
                     ("lead", 10, 11, [])], 11)
    cp = critical_path(row)
    assert cp["calls_on_path"] == ["lead", "teammate-2", "teammate-2", "lead"]
    assert cp["prefill_s"] + cp["decode_s"] == pytest.approx(10.0)
    # the critical path alone would promise 11x; the replay finds teammate 1's 6 s tool
    assert replay(row, float("inf"), float("inf")) == pytest.approx(6.0)
    assert replay(row, 1.0, 1.0) == pytest.approx(11.0)


def test_critical_path_of_a_single_agent_is_all_of_its_steps():
    from agent_cap.metrics.critical_path import critical_path, replay
    row = _team_row([("agent", 1, 2, ["bash"]), ("agent", 4, 6, ["bash"]), ("agent", 7, 8, [])], 9)
    cp = critical_path(row)
    assert cp["prefill_s"] + cp["decode_s"] == pytest.approx(4.0)
    assert cp["tools_s"] == pytest.approx(3.0)
    assert cp["other_s"] == pytest.approx(2.0)  # 1 s start-up, 1 s wrap-up
    assert replay(row, 2.0, 2.0) == pytest.approx(7.0)


def test_validate_against_a_run_on_a_gpu_twice_as_fast(tmp_path):
    """GPU B runs every call twice as fast; the team's tools and hand-offs take as long.
    The replay of A's trace predicts B's task time exactly."""
    from agent_cap.metrics.critical_path import validate
    a = _team_row([("lead", 0, 1, ["spawn_teammate", "wait_agent"]),
                   ("teammate-1", 1, 3, ["bash"]), ("teammate-2", 2, 4, ["bash"]),
                   ("teammate-1", 6, 8, []), ("teammate-2", 7, 9, []),
                   ("lead", 9, 10, [])], 10)
    b = _team_row([("lead", 0, 0.5, ["spawn_teammate", "wait_agent"]),
                   ("teammate-1", 0.5, 1.5, ["bash"]), ("teammate-2", 1.5, 2.5, ["bash"]),
                   ("teammate-1", 4.5, 5.5, []), ("teammate-2", 5.5, 6.5, []),
                   ("lead", 6.5, 7.0, [])], 7, ttft=0.05)
    v = validate([a], [b])
    assert v["call_speedup_measured"] == {"prefill": 2.0, "decode": 2.0}
    assert v["speedup_measured"] == round(10 / 7, 3)
    assert v["speedup_predicted"] == v["speedup_measured"] and v["error"] == 0
    # before B exists: its speedups from the spec sheet
    given = validate([a], [b], prefill=1.0, decode=2.0)
    assert given["factors_from"] == "given" and given["speedup_predicted"] < given["speedup_measured"]
    # the command
    import json as _json
    from agent_cap.metrics.cli import main as metrics_main
    for name, row in (("a", a), ("b", b)):
        (tmp_path / name).mkdir()
        (tmp_path / name / "results.jsonl").write_text(_json.dumps(row) + "\n", encoding="utf-8")
    assert metrics_main(["validate", "--results", str(tmp_path / "a" / "results.jsonl"),
                         "--other", str(tmp_path / "b" / "results.jsonl")]) == 0
    out = _json.loads((tmp_path / "b" / "faster_gpu_validation.json").read_text())
    assert out["speedup_measured"] == out["speedup_predicted"]


def test_validate_reports_the_error_of_the_documented_example():
    """docs/multi_agent.md, new question: GPU B runs every call twice as fast but finishes
    in 7.2 s, 0.2 s later than the replay: predicted 1.43x, measured 1.39x, error +2.9%."""
    from agent_cap.metrics.critical_path import validate
    a = _team_row([("lead", 0, 1, ["spawn_teammate", "wait_agent"]),
                   ("teammate-1", 1, 3, ["bash"]), ("teammate-2", 2, 4, ["bash"]),
                   ("teammate-1", 6, 8, []), ("teammate-2", 7, 9, []),
                   ("lead", 9, 10, [])], 10)
    b = _team_row([("lead", 0, 0.5, ["spawn_teammate", "wait_agent"]),
                   ("teammate-1", 0.5, 1.5, ["bash"]), ("teammate-2", 1.5, 2.5, ["bash"]),
                   ("teammate-1", 4.5, 5.5, []), ("teammate-2", 5.5, 6.5, []),
                   ("lead", 6.5, 7.0, [])], 7.2, ttft=0.05)
    v = validate([a], [b])
    assert v["speedup_predicted"] == 1.429 and v["speedup_measured"] == 1.389
    assert v["error"] == pytest.approx(0.029, abs=0.001)
