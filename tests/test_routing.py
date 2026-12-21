"""Router benchmark data (docs/router_benchmark.md): export of team runs and headroom."""

import json

import pytest

from agent_cap.routing.cli import main as routing_main
from agent_cap.routing.export import export_runs, load_prices, load_table
from agent_cap.routing.headroom import benchmark_headroom, headroom

PRICES = {"models": {"p": {"input": 0.0, "output": 0.0},
                     "a": {"input": 0.0, "output": 1.0}, "b": {"input": 0.0, "output": 1.0},
                     "c": {"input": 0.0, "output": 1.0, "cached_input": 0.0}}}


def _write_run(root, name, executor, solved, out_tokens, *, planner="p", local=False, dataset="bench",
               tasks=("t1", "t2", "t3", "t4"), stamp="20260101_000000", evaluated=True):
    """One team run in the layout of agent_cap.runner.team_runner."""
    d = root / name / "team_plan_execute"
    d.mkdir(parents=True)
    suffix = f"{dataset}_{stamp}"
    (d / f"metadata_{suffix}.json").write_text(json.dumps({
        "model_config": {"strategy": "plan-execute", "roles": {
            "planner": {"name": planner, "is_local": False},
            "executor": {"name": executor, "is_local": local}}},
        "system_environment": {"dataset": dataset}}))
    with (d / f"output-data_{suffix}.jsonl").open("w") as out, (d / f"detailed-results_{suffix}.jsonl").open("w") as req:
        for i, task in enumerate(tasks):
            out.write(json.dumps({"index": i, "task_id": task, "input_tokens": 100, "output_tokens": out_tokens + 10,
                                  "e2e_latency_s": 1.0, "num_requests": 3, "errors": [],
                                  "eval_passed": (task in solved) if evaluated else None, "eval_score": None}) + "\n")
            req.write(json.dumps({"task_id": task, "role": "planner", "input_tokens": 50, "output_tokens": 10,
                                  "cached_tokens": 0}) + "\n")
            for part in (0.25, 0.75):  # two executor requests
                req.write(json.dumps({"task_id": task, "role": "executor", "input_tokens": 25,
                                      "output_tokens": int(out_tokens * part), "cached_tokens": 0}) + "\n")
            task_dir = d / f"trajectories_{suffix}" / f"task_{i:03d}"
            task_dir.mkdir(parents=True)
            (task_dir / "plan_request.json").write_text(json.dumps({"messages": [
                {"role": "system", "content": "plan"}, {"role": "user", "content": f"do {task}"}]}))
    return d


@pytest.fixture
def example(tmp_path):
    """docs/router_benchmark.md: team A ($0.01 per task) solves tasks 1 and 4, B ($0.04) solves 1 and 2,
    C ($0.10) solves 1, 2 and 3."""
    _write_run(tmp_path, "A", "a", {"t1", "t4"}, 10_000)
    _write_run(tmp_path, "B", "b", {"t1", "t2"}, 40_000)
    _write_run(tmp_path, "C", "c", {"t1", "t2", "t3"}, 100_000, local=True)
    prices = tmp_path / "prices.json"
    prices.write_text(json.dumps(PRICES))
    return tmp_path, prices


def test_export_builds_one_row_per_task_and_team(example):
    root, prices = example
    rows, info = export_runs([root], load_prices(prices))
    assert info["rows"] == 12 and info["teams"] == 3 and info["benchmarks"] == ["bench"]
    assert not info["models_without_price"] and not info["rows_without_cost"]
    row = next(r for r in rows if r["team"] == "planner=p,executor=c" and r["task_id"] == "t3")
    assert row["success"] is True and row["deployment"] == "hybrid" and row["task_text"] == "do t3"
    assert row["cost_usd"] == pytest.approx(0.10)
    assert row["tokens_by_role"]["executor"] == {"input_tokens": 50, "cached_tokens": 0,
                                                 "output_tokens": 100_000, "requests": 2}
    assert row["cost_usd_by_role"] == {"planner": 0.0, "executor": pytest.approx(0.10)}
    assert next(r for r in rows if r["team"] == "planner=p,executor=a")["deployment"] == "api"


def test_export_reports_models_without_a_price(example, tmp_path):
    root, _ = example
    rows, info = export_runs([root], {"p": {"input": 0, "output": 0, "cached_input": 0}})
    assert info["models_without_price"] == ["a", "b", "c"] and info["rows_without_cost"] == 12
    assert all(r["cost_usd"] is None for r in rows)


def test_prices_from_experiment_configs(tmp_path):
    (tmp_path / "team.yaml").write_text(
        "planner:\n  id: big\n  input_price_per_1m: 5.0\n  output_price_per_1m: 25.0\n"
        "executor:\n  id: local\n  is_local: true\n")
    assert load_prices(config_dir=tmp_path) == {"big": {"input": 5.0, "output": 25.0, "cached_input": 5.0}}


def test_headroom_of_the_documented_example(example):
    """Best fixed team C: 3 of 4 at $0.10. Oracle: 4 of 4 at $0.04 (A, B, C, A)."""
    root, prices = example
    rows, _ = export_runs([root], load_prices(prices))
    h = benchmark_headroom(rows, splits=0)
    assert (h["tasks"], h["teams"], h["runs_per_cell"]) == (4, 3, 1.0)
    assert h["best_fixed_team"] == "planner=p,executor=c"
    assert h["best_fixed_accuracy"] == 0.75 and h["oracle_accuracy"] == 1.0 and h["headroom"] == 0.25
    assert h["best_fixed_cost_usd"] == pytest.approx(0.10) and h["oracle_cost_usd"] == pytest.approx(0.04)
    assert h["oracle_cost_ratio"] == pytest.approx(0.4)
    assert (h["tasks_no_team_solves"], h["tasks_every_team_solves"], h["tasks_routable"]) == (0.0, 0.25, 0.75)
    assert h["best_single_model_accuracy"] is None  # no team with one model in both roles


def test_headroom_with_splits_chooses_the_team_on_training_tasks(tmp_path):
    """Team S solves every even task, team T the first six of ten: whatever the split,
    the fixed team is scored on tasks it was not chosen on."""
    tasks = tuple(f"t{i}" for i in range(10))
    _write_run(tmp_path, "S", "a", {t for i, t in enumerate(tasks) if i % 2 == 0}, 10_000, tasks=tasks)
    _write_run(tmp_path, "T", "b", set(tasks[:6]), 10_000, tasks=tasks)
    rows, _ = export_runs([tmp_path], load_prices(None))
    h = benchmark_headroom(rows, splits=5, seed=1)
    assert len(h["splits"]) == 5 and h["selection"].endswith("5 splits")
    for s in h["splits"]:
        assert s["oracle_accuracy"] >= s["best_fixed_accuracy"]
    assert h["headroom"] == pytest.approx(sum(s["headroom"] for s in h["splits"]) / 5, abs=1e-4)
    assert h["oracle_cost_ratio"] is None  # no prices given


def test_repeated_runs_average_and_shrink_the_oracle(tmp_path):
    """One run: the oracle takes each team's lucky success. With a second run in which the
    success moves to the other task, every cell is 0.5 and the headroom is gone."""
    _write_run(tmp_path, "A1", "a", {"t1"}, 10_000, tasks=("t1", "t2"))
    _write_run(tmp_path, "B1", "b", {"t2"}, 10_000, tasks=("t1", "t2"))
    rows, _ = export_runs([tmp_path], {})
    assert benchmark_headroom(rows, splits=0)["headroom"] == 0.5
    _write_run(tmp_path, "A2", "a", {"t2"}, 10_000, tasks=("t1", "t2"), stamp="20260102_000000")
    _write_run(tmp_path, "B2", "b", {"t1"}, 10_000, tasks=("t1", "t2"), stamp="20260102_000000")
    rows, _ = export_runs([tmp_path], {})
    h = benchmark_headroom(rows, splits=0)
    assert h["runs_per_cell"] == 2.0 and h["headroom"] == 0.0


def test_teams_that_ran_too_few_tasks_are_left_out(tmp_path):
    _write_run(tmp_path, "A", "a", {"t1"}, 10_000)
    _write_run(tmp_path, "B", "b", {"t2"}, 10_000)
    _write_run(tmp_path, "C", "c", {"t1"}, 10_000, tasks=("t1",))          # 1 of 4 tasks
    _write_run(tmp_path, "D", "d", set(), 10_000, evaluated=False)          # never evaluated
    rows, info = export_runs([tmp_path], {})
    assert info["rows_without_outcome"] == 4
    h = benchmark_headroom(rows, splits=0)
    assert h["teams"] == 2 and h["tasks"] == 4 and h["teams_dropped"] == ["planner=p,executor=c"]


def test_cli_export_then_headroom(example, capsys):
    root, prices = example
    table = root / "out" / "router_table.jsonl"
    assert routing_main(["export", "--runs", str(root), "--prices", str(prices), "--out", str(table), "--csv"]) == 0
    assert len(load_table(table)) == 12 and table.with_suffix(".csv").read_text().count("\n") == 13
    assert routing_main(["headroom", "--table", str(table), "--splits", "0"]) == 0
    text = capsys.readouterr().out
    assert "per-task oracle" in text and "+25.0 points" in text and "(0.40x)" in text
    assert "upper bound" in text  # one run per team and task
    saved = json.loads((table.parent / "headroom.json").read_text())
    assert saved["bench"]["headroom"] == 0.25
    assert headroom(load_table(table), splits=0)["bench"]["oracle_accuracy"] == 1.0


def test_cli_export_without_runs(tmp_path):
    assert routing_main(["export", "--runs", str(tmp_path), "--out", str(tmp_path / "t.jsonl")]) == 1


def _write_results_jsonl(root, name, planner, executor, solved, *, tasks=("t1", "t2"), dataset=None):
    """One run in the layout of the agent_cap.agents framework: results.jsonl with turn_stats."""
    d = root / name
    d.mkdir(parents=True)
    if dataset:
        (d / f"metadata_{dataset}_20260101_000000.json").write_text(json.dumps(
            {"model_config": {"model_name": executor}, "system_environment": {"dataset": dataset}}))
    with (d / "results.jsonl").open("w") as f:
        for task in tasks:
            f.write(json.dumps({
                "task_id": task, "strategy": "plan-execute", "e2e_latency_s": 2.0, "errors": [],
                "eval_passed": task in solved,
                "total_usage": {"input_tokens": 300, "output_tokens": 2100, "requests": 3},
                "turn_stats": [
                    {"role": "planner", "model": planner, "input_tokens": 100, "cached_tokens": 0, "output_tokens": 100},
                    {"role": "executor", "model": executor, "input_tokens": 100, "cached_tokens": 0, "output_tokens": 1000},
                    {"role": "executor", "model": executor, "input_tokens": 100, "cached_tokens": 100, "output_tokens": 1000},
                ]}) + "\n")
    return d


def test_export_reads_results_jsonl_with_turn_stats(tmp_path):
    """The newer layout: roles and models come from turn_stats, self-hosting from the price table."""
    _write_results_jsonl(tmp_path, "run1", "big", "small", {"t1"}, dataset="bench2")
    prices = {"big": {"input": 10.0, "output": 100.0, "cached_input": 1.0, "self_hosted": False},
              "small": {"input": 1.0, "output": 1.0, "cached_input": 0.0, "self_hosted": True}}
    rows, info = export_runs([tmp_path], prices)
    assert info["rows"] == 2 and info["runs"] == 1 and not info["runs_skipped"]
    row = rows[0]
    assert row["benchmark"] == "bench2" and row["team"] == "planner=big,executor=small"
    assert row["deployment"] == "hybrid" and row["success"] is True and row["num_requests"] == 3
    # planner: 100 in at $10/M + 100 out at $100/M; executor: 100 uncached in + 2000 out at $1/M, 100 cached free
    assert row["cost_usd_by_role"] == {"planner": pytest.approx(0.011), "executor": pytest.approx(0.0021)}
    assert row["cost_usd"] == pytest.approx(0.0131)
    # a model without a price has an unknown deployment, not a guessed one
    rows, _ = export_runs([tmp_path], {"big": {"input": 1, "output": 1, "cached_input": 1}})
    assert rows[0]["deployment"] == "unknown" and rows[0]["cost_usd"] is None


def test_a_directory_with_both_layouts_is_read_once(example):
    root, prices = example
    d = root / "A" / "team_plan_execute"
    (d / "results.jsonl").write_text(json.dumps({
        "task_id": "t1", "eval_passed": True,
        "turn_stats": [{"role": "executor", "model": "a", "input_tokens": 1, "output_tokens": 1}]}) + "\n")
    rows, info = export_runs([root], load_prices(prices))
    assert info["rows"] == 12 and info["runs"] == 3


def test_cli_names_the_benchmark_and_fills_task_texts(tmp_path, capsys):
    _write_results_jsonl(tmp_path / "runs", "run1", "big", "small", {"t1"})
    _write_results_jsonl(tmp_path / "runs", "run2", "big", "big", {"t1", "t2"})
    texts = tmp_path / "tasks.jsonl"
    texts.write_text(json.dumps({"task_id": "t1", "question": "first"}) + "\n" + json.dumps({"id": "t2", "prompt": "second"}) + "\n")
    prices = tmp_path / "prices.yaml"
    prices.write_text("big: {input: 10, output: 100}\nsmall: {input: 1, output: 1, self_hosted: true}\n")
    table = tmp_path / "table.jsonl"
    assert routing_main(["export", "--runs", f"mybench={tmp_path / 'runs'}", "--prices", str(prices),
                         "--task-text", str(texts), "--out", str(table)]) == 0
    rows = load_table(table)
    assert {r["benchmark"] for r in rows} == {"mybench"} and len(rows) == 4
    assert {r["task_id"]: r["task_text"] for r in rows} == {"t1": "first", "t2": "second"}
    assert {r["team"]: r["deployment"] for r in rows} == {"planner=big,executor=small": "hybrid",
                                                           "planner=big,executor=big": "api"}
    assert routing_main(["headroom", "--table", str(table), "--splits", "0"]) == 0
    out = capsys.readouterr().out
    assert "mybench: 2 tasks, 2 teams" in out and "best single model" in out
    assert json.loads((tmp_path / "headroom.json").read_text())["mybench"]["best_single_model_accuracy"] == 1.0
