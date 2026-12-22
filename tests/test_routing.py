"""Router benchmark data (docs/router_benchmark.md): export of team runs and headroom."""

import json
import shutil

import pytest

from agent_cap.routing.cli import main as routing_main
from agent_cap.routing.evaluate import evaluate, load_choices, random_mix, shapley
from agent_cap.routing.export import export_runs, load_prices, load_table, manifest_path, team_label, write_table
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
    row = next(r for r in rows if r["team"] == "planner=p,executor=c@self-hosted" and r["task_id"] == "t3")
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
    assert h["best_fixed_team"] == "planner=p,executor=c@self-hosted"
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
    assert saved["result"]["bench"]["headroom"] == 0.25 and saved["settings"]["splits"] == 0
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
    assert info["rows"] == 2 and len(info["runs"]) == 1 and not info["runs_skipped"]
    row = rows[0]
    assert row["benchmark"] == "bench2" and row["team"] == "planner=big,executor=small@self-hosted"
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
    assert info["rows"] == 12 and len(info["runs"]) == 3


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
    assert {r["team"]: r["deployment"] for r in rows} == {"planner=big,executor=small@self-hosted": "hybrid",
                                                           "planner=big,executor=big": "api"}
    assert routing_main(["headroom", "--table", str(table), "--splits", "0"]) == 0
    out = capsys.readouterr().out
    assert "mybench: 2 tasks, 2 teams" in out and "best single model" in out
    assert json.loads((tmp_path / "headroom.json").read_text())["result"]["mybench"]["best_single_model_accuracy"] == 1.0


# --------------------------------------------------------------------------- #
# Metrics 2 to 4: gap closed, cost to match, deployment and role choices
# --------------------------------------------------------------------------- #

A, B, C = ("planner=p,executor=a", "planner=p,executor=b", "planner=p,executor=c")


def _choices(path, picks, **fields):
    with path.open("a") as f:
        for task, team in picks.items():
            f.write(json.dumps({"task_id": task, "team": team, **fields}) + "\n")
    return path


def _table(cells):
    """Rows from {task: {(planner, executor): (success, cost)}}; model names ending in _local are self-hosted."""
    rows = [{"benchmark": "bench", "task_id": task, "success": ok, "cost_usd": cost,
             "roles": {"planner": {"model": p, "self_hosted": p.endswith("_local")},
                       "executor": {"model": e, "self_hosted": e.endswith("_local")}}}
            for task, teams in cells.items() for (p, e), (ok, cost) in teams.items()]
    return [{**r, "team": team_label(r["roles"])} for r in rows]


def test_evaluate_the_documented_example(example, tmp_path, capsys):
    """docs/router_benchmark.md: the router picks A, B, C, C: 3 of 4 like team C, at $0.0625 instead of $0.10."""
    root, prices = example
    table = tmp_path / "table.jsonl"
    routing_main(["export", "--runs", str(root), "--prices", str(prices), "--out", str(table)])
    choices = _choices(tmp_path / "myrouter.jsonl", {"t1": A, "t2": B, "t3": C, "t4": C})
    assert routing_main(["evaluate", "--table", str(table), "--choices", str(choices)]) == 0
    e = json.loads((tmp_path / "router_eval.json").read_text())["result"]["bench"]["myrouter"]
    assert e["headroom"] == 0.25 and e["gap_closed"] == 0.0
    assert e["cost_to_match"] == pytest.approx(0.625)
    s = e["settings"][0]
    assert s["accuracy"] == 0.75 and s["cost_usd"] == pytest.approx(0.0625)
    # teams A ($0.01, 50%) and C ($0.10, 75%) mixed to $0.0625: 7/12 of the tasks go to C
    assert s["random_accuracy"] == pytest.approx(0.5 + 0.25 * 7 / 12, abs=1e-4)
    assert s["self_hosted_executor"] == 0.5 and s["hybrid"] == 0.5  # C, twice
    assert s["changed"] == {"planner": 0.0, "executor": 0.5} and e["role_changed_most"] == "executor"
    assert e["role_criticality"] is None and e["hindsight"] is True
    out = capsys.readouterr().out
    assert "gap closed: 0.0%" in out and "cost to match: 0.625x" in out and "hindsight" in out


def test_perfect_router_closes_the_gap_and_pays_for_itself(example):
    root, prices = example
    rows, _ = export_runs([root], load_prices(prices))
    picks = [{"task_id": t, "team": team} for t, team in (("t1", A), ("t2", B), ("t3", C), ("t4", A))]

    def run(router_cost):
        return evaluate(rows, [{"benchmark": None, "router": "r", "setting": "", "split": "0",
                                "router_cost_usd": router_cost, **c} for c in picks])["bench"]["r"]
    e = run(0.0)
    assert e["gap_closed"] == 1.0 and e["cost_to_match"] == pytest.approx(0.4)
    # the router's own cost counts: at $0.07 per call it is over the best fixed team's budget
    e = run(0.07)
    assert e["settings"][0]["cost_usd"] == pytest.approx(0.11) and e["settings"][0]["within_budget"] is False
    assert e["gap_closed"] is None and e["cost_to_match"] == pytest.approx(1.1)


def test_settings_are_swept_for_budget_and_for_cost(example, tmp_path):
    root, prices = example
    rows, _ = export_runs([root], load_prices(prices))
    f = tmp_path / "r.jsonl"
    _choices(f, {"t1": A, "t2": A, "t3": A, "t4": A}, setting="cheap")     # 2 of 4 at $0.01
    _choices(f, {"t1": A, "t2": B, "t3": A, "t4": A}, setting="middle")    # 3 of 4 at $0.0175
    _choices(f, {"t1": C, "t2": C, "t3": C, "t4": A}, setting="strong")    # 4 of 4 at $0.0775
    e = evaluate(rows, load_choices([f]))["bench"]["r"]
    assert e["gap_closed"] == 1.0 and e["gap_closed_setting"] == "strong"
    assert e["cost_to_match"] == pytest.approx(0.175) and e["cost_to_match_setting"] == "middle"


def test_fixed_team_is_chosen_on_the_tasks_the_router_did_not_answer():
    """On t1-t2 team x is best, on t3-t4 team y is. A router tested on t3-t4 is compared with x."""
    x, y = ("x", "x"), ("y", "y")
    rows = _table({"t1": {x: (True, 1.0), y: (False, 1.0)}, "t2": {x: (True, 1.0), y: (False, 1.0)},
                   "t3": {x: (False, 1.0), y: (True, 1.0)}, "t4": {x: (True, 1.0), y: (True, 1.0)}})
    choice = {"benchmark": "bench", "router": "r", "setting": "", "router_cost_usd": 0.0}
    team = "planner=y,executor=y"
    e = evaluate(rows, [{**choice, "split": "0", "task_id": t, "team": team} for t in ("t3", "t4")])["bench"]["r"]
    assert e["hindsight"] is False and e["best_fixed_teams"] == ["planner=x,executor=x"]
    assert (e["best_fixed_accuracy"], e["oracle_accuracy"], e["gap_closed"]) == (0.5, 1.0, 1.0)
    # a second split without headroom (x solves both) does not break the ratio: it is taken on the averages
    e = evaluate(rows, [{**choice, "split": s, "task_id": t, "team": team}
                        for s, ts in (("0", ("t3", "t4")), ("1", ("t1", "t4"))) for t in ts])["bench"]["r"]
    assert e["splits"] == 2 and e["headroom"] == 0.25 and e["gap_closed"] == 0.0


def test_choices_the_table_cannot_score_are_reported(example):
    root, prices = example
    rows, _ = export_runs([root], load_prices(prices))
    base = {"benchmark": None, "router": "r", "setting": "", "split": "0", "router_cost_usd": 0.0}
    e = evaluate(rows, [{**base, "task_id": "t1", "team": A}, {**base, "task_id": "t2", "team": "planner=p,executor=zzz"},
                        {**base, "task_id": "nope", "team": A}])["bench"]["r"]
    assert e["test_tasks"] == 1 and e["unscored_tasks"] == 2
    assert "note" in evaluate(rows, [{**base, "task_id": "nope", "team": A}])["bench"]["r"]
    with pytest.raises(ValueError, match="two choices"):
        evaluate(rows, [{**base, "task_id": "t1", "team": A}] * 2)
    with pytest.raises(ValueError, match="not in the table"):
        evaluate(rows, [{**base, "benchmark": "other", "task_id": "t1", "team": A}])


@pytest.mark.parametrize("cells, planner, executor", [
    ((60.0, 88.0, 62.0, 92.0), 29.0, 3.0),    # MedAgentBench, Qwen3.5-4B to 27B: planner-critical
    ((28.7, 20.0, 60.0, 57.3), -5.7, 34.3),   # FinanceBench: executor-critical
    ((20.2, 54.7, 52.0, 68.0), 25.3, 22.6),   # SWEBench, MiniMax-M2.7 to GLM-5.1
])
def test_shapley_reproduces_the_paper(cells, planner, executor):
    assert shapley(*cells) == (pytest.approx(planner, abs=0.06), pytest.approx(executor, abs=0.06))


def test_role_changes_against_the_bottleneck_role():
    """Upgrading the executor from w to s solves every task, upgrading the planner none."""
    teams = {("w", "w"): (False, 0.1), ("s", "w"): (False, 0.2), ("w", "s_local"): (True, 0.3), ("s", "s"): (True, 0.4),
             ("w", "s"): (True, 0.35)}
    rows = _table({f"t{i}": teams for i in range(4)})
    base = {"benchmark": "bench", "router": "r", "setting": "", "split": "0", "router_cost_usd": 0.0}
    e = evaluate(rows, [{**base, "task_id": f"t{i}", "team": "planner=w,executor=w"} for i in range(4)])["bench"]["r"]
    assert e["best_fixed_teams"] == ["planner=w,executor=s_local@self-hosted"]
    assert e["role_criticality"] == {"planner": 0.0, "executor": 1.0, "pairs": 1, "bottleneck": "executor"}
    assert e["role_changed_most"] == "executor" and e["changes_bottleneck_role"] is True
    assert e["cost_to_match"] is None  # never as accurate as the fixed team


def test_random_mix_uses_the_hull_and_its_ends():
    points = {"cheap": (0.4, 1.0), "bad": (0.5, 3.0), "good": (0.8, 5.0), "waste": (0.7, 9.0)}
    assert random_mix(points, 3.0) == {"cheap": pytest.approx(0.5), "good": pytest.approx(0.5)}  # 60%, "bad" gives 50%
    assert random_mix(points, 0.5) == {"cheap": 1.0} and random_mix(points, 20.0) == {"good": 1.0}
    assert random_mix({"a": (0.4, None)}, 1.0) is None


# --------------------------------------------------------------------------- #
# The table is derived data: nothing may change its results silently
# --------------------------------------------------------------------------- #

def test_a_run_found_twice_counts_once(example):
    """Overlapping paths and a copied directory are not repeated runs."""
    root, prices = example
    shutil.copytree(root / "A", root / "A_backup")
    rows, info = export_runs([root, root / "A"], load_prices(prices))
    assert info["rows"] == 12 and len(info["runs"]) == 3 and len(info["runs_duplicate"]) == 2
    assert benchmark_headroom(rows, splits=0)["runs_per_cell"] == 1.0


def test_api_and_self_hosted_deployments_of_a_model_are_two_teams(tmp_path):
    _write_run(tmp_path, "api", "m", {"t1"}, 10_000)
    _write_run(tmp_path, "local", "m", {"t1", "t2"}, 10_000, local=True)
    prices = {"p": {"input": 0, "output": 0, "cached_input": 0}, "m": {"input": 0, "output": 1.0, "cached_input": 0},
              "m@self-hosted": {"input": 0, "output": 0.1, "cached_input": 0}}
    rows, info = export_runs([tmp_path], prices)
    assert {r["team"]: r["cost_usd"] for r in rows} == {"planner=p,executor=m": pytest.approx(0.01),
                                                        "planner=p,executor=m@self-hosted": pytest.approx(0.001)}
    assert not info["self_hosted_priced_as_api"]
    assert benchmark_headroom(rows, splits=0)["best_fixed_team"] == "planner=p,executor=m@self-hosted"


def test_choice_labels_may_leave_out_the_deployment_unless_ambiguous():
    choice = {"benchmark": None, "router": "r", "setting": "", "split": "0", "router_cost_usd": 0.0, "task_id": "t1"}
    plain = {**choice, "team": "planner=x,executor=y_local"}
    rows = _table({"t1": {("x", "y_local"): (True, 1.0), ("x", "x"): (False, 1.0)}})
    e = evaluate(rows, [plain])["bench"]["r"]
    assert e["unscored_tasks"] == 0 and e["settings"][0]["hybrid"] == 1.0
    # the same two models, each self-hosted in one of two teams: the label could mean either
    other = {"planner": {"model": "x", "self_hosted": True}, "executor": {"model": "y_local", "self_hosted": False}}
    rows.append({**rows[0], "roles": other, "team": team_label(other)})
    with pytest.raises(ValueError, match="several deployments"):
        evaluate(rows, [plain])


def test_lost_request_rows_make_a_cost_unknown_not_wrong(example, tmp_path, capsys):
    root, prices = example
    f = next((root / "C").rglob("detailed-results_*.jsonl"))
    lines = f.read_text().splitlines()
    f.write_text("\n".join([lines[0], lines[1][:20]] + lines[2:]) + "\n")  # one of t1's executor requests
    table = tmp_path / "table.jsonl"
    assert routing_main(["export", "--runs", str(root), "--prices", str(prices), "--out", str(table)]) == 0
    err = capsys.readouterr().err
    assert f"{f}:2" in err and "do not add up" in err
    cost = {r["task_id"]: r["cost_usd"] for r in load_table(table) if "executor=c" in r["team"]}
    assert cost["t1"] is None and cost["t2"] == pytest.approx(0.10)


def test_a_few_unknown_costs_do_not_hide_all_the_others():
    x, y = ("x", "x"), ("y", "y")
    cells = {f"t{i}": {x: (True, 1.0), y: (i % 2 == 0, 0.5)} for i in range(40)}
    cells["t0"][x] = (True, None)
    h = benchmark_headroom(_table(cells), splits=0)
    assert h["tasks"] == 39 and h["tasks_dropped"] == 1 and h["best_fixed_cost_usd"] == 1.0
    for i in range(10):  # a quarter of the tasks: no longer a detail to leave out
        cells[f"t{i}"][x] = (True, None)
    h = benchmark_headroom(_table(cells), splits=0)
    assert h["tasks"] == 40 and h["best_fixed_cost_usd"] is None


def test_manifest_describes_the_table_and_its_inputs(example, tmp_path, capsys):
    root, prices = example
    table = tmp_path / "table.jsonl"
    export = ["export", "--runs", str(root), "--prices", str(prices), "--out", str(table)]
    routing_main(export)
    first, m = table.read_bytes(), json.loads(manifest_path(table).read_text())
    assert {r["teams"][0]: r["accuracy"] for r in m["runs"]} == {
        "planner=p,executor=a": 0.5, "planner=p,executor=b": 0.5, "planner=p,executor=c@self-hosted": 0.75}
    assert set(m["prices_usd_per_1m"]) == {"p", "a", "b", "c"} and m["self_hosted_priced_as_api"] == ["c"]
    routing_main(export)
    assert table.read_bytes() == first  # exporting again changes nothing
    routing_main(["headroom", "--table", str(table), "--splits", "0"])
    result = json.loads((tmp_path / "headroom.json").read_text())
    assert result["table"]["sha256"] == m["table"]["sha256"]
    capsys.readouterr()
    table.write_bytes(b"".join(first.splitlines(keepends=True)[1:]))
    routing_main(["headroom", "--table", str(table), "--splits", "0"])
    assert "was changed after its export" in capsys.readouterr().err


def test_table_versions(tmp_path):
    """Old rows are upgraded when read, unknown fields are kept, damage and newer versions are refused."""
    roles = {"planner": {"model": "p", "self_hosted": False}, "executor": {"model": "m", "self_hosted": True}}
    t = tmp_path / "t.jsonl"
    write_table([{"team": "planner=p,executor=m", "roles": roles, "added_later": 1}], t)
    assert load_table(t) == [{"team": "planner=p,executor=m@self-hosted", "roles": roles, "added_later": 1}]
    write_table([{"schema": 99}], t)
    with pytest.raises(ValueError, match="schema 99"):
        load_table(t)
    t.write_text('{"team": "a"}\n{"team": \n')
    with pytest.raises(ValueError, match="line 2 is damaged"):
        load_table(t)


def test_an_interrupted_write_leaves_the_old_file(tmp_path):
    t = tmp_path / "t.jsonl"
    write_table([{"team": "old"}], t)

    def rows():
        yield {"team": "new"}
        raise RuntimeError("killed")
    with pytest.raises(RuntimeError):
        write_table(rows(), t)
    assert load_table(t)[0]["team"] == "old" and list(tmp_path.iterdir()) == [t]


def test_one_unreadable_run_does_not_stop_the_export(example):
    root, prices = example
    next((root / "B").rglob("metadata_*.json")).write_text('{"model_config": ')
    rows, info = export_runs([root], load_prices(prices))
    assert info["rows"] == 8 and len(info["runs_skipped"]) == 1


def test_engine_samples_survive_a_sampler_killed_mid_line(tmp_path, capsys):
    from agent_cap.metrics.engine import load_samples
    f = tmp_path / "engine_metrics.jsonl"
    f.write_text('{"t_ms": 1}\n{"t_ms": 2}\n{"t_ms"')
    assert load_samples(f) == [{"t_ms": 1}, {"t_ms": 2}] and "unreadable" in capsys.readouterr().err
