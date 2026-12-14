"""Kernel-level profiling: trace readers, categories, clock alignment, attribution, engine windows."""

from __future__ import annotations

import asyncio
import json
from pathlib import Path

import pytest
from aiohttp import web

from agent_cap.profiling.attribute import attribute
from agent_cap.profiling.cli import attribute_results, main as profiling_main
from agent_cap.profiling.engine import KernelWindow, ProfileConfig, engine_root, profile_prefix, run_in_window
from agent_cap.profiling.kernels import categorize
from agent_cap.profiling.launch import profiled_command
from agent_cap.profiling.traces import load_traces, read_nsys_sqlite, read_torch_trace

from tests.profiling_fixtures import ATTN, GEMM, request_kernels, write_nsys_sqlite, write_torch_trace

MS = 1_000_000
S0_MS = 1_795_000_000_000.0  # request timeline (epoch ms)
S0 = int(S0_MS * MS)


def plan_execute_row(window=True):
    """planner at 0 ms, executor at 300 and 600 ms; each request 100 ms long, TTFT 10 ms."""
    turns = [("planner", 0), ("executor", 300), ("executor", 600)]
    row = {
        "task_id": "math-verify",
        "turn_stats": [
            {"role": role, "model": "Qwen/Qwen3.5-4B", "start_ms": S0_MS + t, "latency_s": 0.1, "ttft_s": 0.01,
             "input_tokens": 100, "output_tokens": 20}
            for role, t in turns
        ],
        "agentcard": {},
    }
    if window:
        row["agentcard"]["kernel_window"] = {"start_ms": S0_MS - 50, "end_ms": S0_MS + 800}
    kernels = []
    for _, t in turns:
        start = S0 + t * MS
        kernels += request_kernels(start, 10 * MS, start + 100 * MS)
    kernels.append((S0 + 200 * MS, S0 + 201 * MS, 0, GEMM))  # during tool time
    return row, kernels


def shift(kernels, ns):
    return [(a + ns, b + ns, d, n) for a, b, d, n in kernels]


# --------------------------------------------------------------------------- #

def test_categories():
    assert categorize(GEMM) == "gemm" and categorize(ATTN) == "attention"
    assert categorize("void vllm::reshape_and_cache_flash_kernel<__nv_bfloat16>") == "kv_cache"
    assert categorize("void flashinfer::sampling::TopKTopPSamplingFromProbKernel<1024u>") == "sampling"
    assert categorize("fused_moe_kernel") == "moe"
    assert categorize("ncclDevKernel_AllReduce_Sum_bf16_RING_LL") == "comm"
    assert categorize("mystery") == "other"


def test_read_nsys_sqlite_absolute_times(tmp_path):
    kernels = [(S0 + 5 * MS, S0 + 7 * MS, 1, GEMM)]
    path = write_nsys_sqlite(tmp_path / "r.sqlite", kernels, S0 - 10 * MS, memcpy=[(S0, S0 + MS, 1)])
    tr = read_nsys_sqlite(path)
    assert tr.clock == "utc" and tr.backend == "nsys"
    k = [k for k in tr.kernels if k.category == "gemm"][0]
    assert (k.start_ns, k.end_ns, k.device) == (S0 + 5 * MS, S0 + 7 * MS, 1)
    assert any(k.category == "memcpy" for k in tr.kernels)
    assert read_nsys_sqlite(write_nsys_sqlite(tmp_path / "rel.sqlite", kernels, S0, with_clock=False)).clock == "relative"


def test_read_torch_trace(tmp_path):
    kernels = [(S0 + 5 * MS, S0 + 7 * MS, 0, ATTN)]
    tr = read_torch_trace(write_torch_trace(tmp_path / "rank0.1.pt.trace.json.gz", kernels, S0))
    assert tr.clock == "utc" and [(k.start_ns, k.end_ns, k.category) for k in tr.kernels] == [(S0 + 5 * MS, S0 + 7 * MS, "attention")]
    rel = read_torch_trace(write_torch_trace(tmp_path / "rank0.2.pt.trace.json.gz", kernels, S0, with_base=False))
    assert rel.clock == "relative"


def test_attribute_plan_execute_exact(tmp_path):
    row, kernels = plan_execute_row()
    tr = read_nsys_sqlite(write_nsys_sqlite(tmp_path / "r.sqlite", kernels, S0 - 60_000 * MS))
    summary = attribute([row], [tr])
    k = row["agentcard"]["kernels"]
    # per request: prefill 2 ms GEMM + 1 ms attention; decode 18 x (1 ms GEMM + 0.5 ms norm)
    assert k["by_role"]["planner"] == {"requests": 1, "kernel_time_s": 0.03, "prefill_s": 0.003, "decode_s": 0.027,
                                       "by_category": {"attention": 0.001, "gemm": 0.02, "norm": 0.009}}
    assert k["by_role"]["executor"]["kernel_time_s"] == 0.06 and k["by_role"]["executor"]["requests"] == 2
    assert k["by_phase"] == {"prefill": 0.009, "decode": 0.081}
    assert k["kernel_time_s"] == 0.09 and k["outside_requests_s"] == 0.001 and k["shared_s"] == 0.0
    assert k["window_s"] == 0.85 and k["gpu_busy_s"] == 0.091 and k["gpu_idle_s"] == 0.759
    assert k["requests_s"] == 0.3
    first = row["turn_stats"][0]
    assert (first["gpu_kernel_s"], first["gpu_prefill_s"], first["gpu_decode_s"]) == (0.03, 0.003, 0.027)
    assert summary["traces"][0]["searched"] is False and summary["traces"][0]["in_request_fraction"] > 0.98
    assert summary["kernel_time_s"] == 0.091 and summary["attributed_s"] == 0.09
    assert summary["top_kernels"][0]["category"] == "gemm"


def test_tensor_parallel_counts_device_seconds(tmp_path):
    row, kernels = plan_execute_row()
    tp = kernels + [(a, b, 1, n) for a, b, _, n in kernels]
    attribute([row], [read_nsys_sqlite(write_nsys_sqlite(tmp_path / "tp.sqlite", tp, S0))])
    k = row["agentcard"]["kernels"]
    assert k["kernel_time_s"] == 0.18 and k["gpu_busy_s"] == 0.091  # summed over 2 devices; wall time once


def test_clock_offset_is_found(tmp_path):
    row, kernels = plan_execute_row()
    tr = read_nsys_sqlite(write_nsys_sqlite(tmp_path / "late.sqlite", shift(kernels, 150 * MS), S0))
    summary = attribute([row], [tr])
    info = summary["traces"][0]
    # the stray kernel in tool time stays outside requests: 90 of 91 ms inside
    assert info["searched"] and -151.0 <= info["offset_ms"] <= -147.0 and info["in_request_fraction"] == round(90 / 91, 4)
    assert row["agentcard"]["kernels"]["by_role"]["planner"]["prefill_s"] == 0.003


def test_relative_clock_is_aligned(tmp_path):
    row, kernels = plan_execute_row(window=False)
    kernels = kernels[:-1]  # no stray kernel
    tr = read_torch_trace(write_torch_trace(tmp_path / "rank0.pt.trace.json.gz", shift(kernels, -S0 + 1234 * MS), 0, with_base=False))
    assert tr.clock == "relative"
    summary = attribute([row], [tr])
    assert summary["traces"][0]["in_request_fraction"] == 1.0
    k = row["agentcard"]["kernels"]
    assert k["kernel_time_s"] == 0.09 and k["by_phase"] == {"prefill": 0.009, "decode": 0.081}


def test_overlapping_requests_share_kernels(tmp_path):
    row = {"task_id": "t", "turn_stats": [
        {"role": "lead", "start_ms": S0_MS, "latency_s": 0.1, "ttft_s": 0.01},
        {"role": "worker1", "start_ms": S0_MS + 50, "latency_s": 0.1, "ttft_s": 0.01},
    ]}
    kernels = request_kernels(S0, 10 * MS, S0 + 100 * MS) + request_kernels(S0 + 50 * MS, 10 * MS, S0 + 150 * MS)
    summary = attribute([row], [read_nsys_sqlite(write_nsys_sqlite(tmp_path / "s.sqlite", kernels, S0))])
    k = row["agentcard"]["kernels"]
    assert k["shared_s"] > 0 and summary["shared_s"] > 0
    assert abs(k["kernel_time_s"] - 0.06) < 1e-6  # every kernel counted once in total
    assert set(k["by_role"]) == {"lead", "worker1"}


def test_meter_times_with_harness_roles(tmp_path):
    """DSH behind the proxy: kernels follow the proxy's request times, roles come from DSH's logs."""
    lead = {"role": "lead", "start_ms": S0_MS - 53, "latency_s": 0.06, "ttft_s": 0.0, "input_tokens": 100, "output_tokens": 9}
    worker = {"role": "worker1", "start_ms": S0_MS + 250, "latency_s": 0.06, "ttft_s": 0.0, "input_tokens": 80, "output_tokens": 5}
    meter = [{"role": "agent", "start_ms": S0_MS + 300, "latency_s": 0.1, "ttft_s": 0.01, "input_tokens": 80, "output_tokens": 5},
             {"role": "agent", "start_ms": S0_MS, "latency_s": 0.1, "ttft_s": 0.01, "input_tokens": 100, "output_tokens": 9}]
    row = {"task_id": "t", "turn_stats": [lead, worker], "agentcard": {"meter": {"requests": 2, "turn_stats": meter}}}
    kernels = request_kernels(S0, 10 * MS, S0 + 100 * MS) + request_kernels(S0 + 300 * MS, 10 * MS, S0 + 400 * MS)
    summary = attribute([row], [read_nsys_sqlite(write_nsys_sqlite(tmp_path / "d.sqlite", kernels, S0))])
    k = row["agentcard"]["kernels"]
    assert k["request_timing"] == "meter-proxy" and summary["traces"][0]["in_request_fraction"] == 1.0
    assert k["by_role"]["lead"] == {"requests": 1, "kernel_time_s": 0.03, "prefill_s": 0.003, "decode_s": 0.027,
                                    "by_category": {"attention": 0.001, "gemm": 0.02, "norm": 0.009}}
    assert k["by_role"]["worker1"]["decode_s"] == 0.027
    assert (lead["gpu_prefill_s"], worker["gpu_kernel_s"]) == (0.003, 0.03)  # written to DSH's own entries


def test_unstreamed_requests_count_as_unknown_phase(tmp_path):
    row = {"task_id": "t", "turn_stats": [{"role": "agent", "start_ms": S0_MS, "latency_s": 0.1, "ttft_s": 0.0}]}
    kernels = request_kernels(S0, 10 * MS, S0 + 100 * MS)
    attribute([row], [read_nsys_sqlite(write_nsys_sqlite(tmp_path / "u.sqlite", kernels, S0))])
    k = row["agentcard"]["kernels"]
    role = k["by_role"]["agent"]
    assert k["by_phase"] == {"unknown": 0.03} and role["unknown_s"] == 0.03
    assert role["prefill_s"] + role["decode_s"] + role["unknown_s"] == role["kernel_time_s"]


def test_pairing_tolerates_input_without_cached_tokens():
    from agent_cap.profiling.attribute import request_timings

    own = [{"role": "lead", "start_ms": 100.0, "input_tokens": 300, "cached_tokens": 700, "output_tokens": 9},
           {"role": "worker1", "start_ms": 5000.0, "input_tokens": 1, "output_tokens": 4}]
    meter = [{"role": "agent", "start_ms": 150.0, "input_tokens": 1000, "cached_tokens": 700, "output_tokens": 9},
             {"role": "agent", "start_ms": 5300.0, "input_tokens": 999, "output_tokens": 4}]
    pairs, source = request_timings({"turn_stats": own, "agentcard": {"meter": {"turn_stats": meter}}})
    assert source == "meter-proxy"
    assert [(t["start_ms"], target["role"]) for t, target in pairs] == [(150.0, "lead"), (5300.0, "worker1")]


def test_unprofiled_rows_get_no_block_and_models_filter(tmp_path):
    row, kernels = plan_execute_row()
    later = {"task_id": "other", "turn_stats": [{"role": "agent", "start_ms": S0_MS + 3_600_000, "latency_s": 1.0}]}
    tr = read_nsys_sqlite(write_nsys_sqlite(tmp_path / "r.sqlite", kernels, S0))
    summary = attribute([row, later], [tr], models=["Qwen/Qwen3.5-4B"])
    assert "kernels" in row["agentcard"] and "agentcard" not in later
    assert summary["rows_profiled"] == 1


def test_load_traces_prefers_sqlite_and_reports_bad_files(tmp_path):
    row, kernels = plan_execute_row()
    write_nsys_sqlite(tmp_path / "agentcard.sqlite", kernels, S0)
    (tmp_path / "agentcard.nsys-rep").write_bytes(b"binary")
    (tmp_path / "broken.pt.trace.json").write_text("{not json")
    traces, warnings = load_traces([tmp_path])
    assert [Path(t.source).name for t in traces] == ["agentcard.sqlite"]
    assert len(warnings) == 1 and "broken.pt.trace.json" in warnings[0]


def test_attribute_cli_rewrites_results(tmp_path, capsys):
    row, kernels = plan_execute_row()
    results = tmp_path / "results.jsonl"
    results.write_text(json.dumps(row) + "\n")
    traces = tmp_path / "traces"
    traces.mkdir()
    write_torch_trace(traces / "agentcard_math-verify_rank0.1.pt.trace.json.gz", kernels, S0 - 5000 * MS)
    assert profiling_main(["attribute", "--results", str(results), "--traces", str(traces)]) == 0
    out = json.loads(results.read_text())
    assert out["agentcard"]["kernels"]["by_role"]["executor"]["kernel_time_s"] == 0.06
    summary = json.loads((tmp_path / "kernels_summary.json").read_text())
    assert summary["by_role"]["planner"]["prefill_s"] == 0.003
    assert "planner: 1 requests" in capsys.readouterr().out


# --------------------------------------------------------------------------- #

def test_profile_config_and_prefix():
    cfg = ProfileConfig.coerce('{"url": "http://h:30000/v1", "max_iterations": "200"}')
    assert cfg.url == "http://h:30000" and cfg.max_iterations == 200
    assert cfg.start_body("math-verify__AbC 1/x") == {"profile_prefix": "math-verify__AbC-1-x", "max_iterations": 200}
    assert ProfileConfig.coerce("http://h:30000").url == "http://h:30000"
    assert ProfileConfig.coerce({"url": "http://h", "engine": "sglang"}).start_body("x") == {}
    assert ProfileConfig.coerce(None) is None
    with pytest.raises(ValueError):
        ProfileConfig.coerce({"max_iterations": 1})
    assert profile_prefix("__") == "agentcard" and len(profile_prefix("a" * 300)) == 128
    assert engine_root("http://h:1/v1/") == "http://h:1"


def _fake_engine(state):
    async def start(request):
        state["starts"].append(await request.json() if request.can_read_body else None)
        if state.get("busy"):
            state["busy"] = False
            return web.json_response({"error": "already profiling"}, status=409)
        return web.json_response({})

    async def stop(request):
        state["stops"] += 1
        return web.json_response({})

    app = web.Application()
    app.router.add_post("/start_profile", start)
    app.router.add_post("/stop_profile", stop)
    return app


def test_kernel_window_start_stop_and_409_recovery(tmp_path):
    async def go():
        state = {"starts": [], "stops": 0, "busy": True}
        runner = web.AppRunner(_fake_engine(state))
        await runner.setup()
        site = web.TCPSite(runner, "127.0.0.1", 0)
        await site.start()
        port = site._server.sockets[0].getsockname()[1]
        cfg = ProfileConfig.coerce({"url": f"http://127.0.0.1:{port}/v1", "max_iterations": 50})
        result = await run_in_window(cfg, "math-verify__x", tmp_path / "agent", asyncio.sleep(0.01, result=7))
        await runner.cleanup()
        return state, result

    state, result = asyncio.run(go())
    assert result == 7
    record = json.loads((tmp_path / "agent" / "kernel_window.json").read_text())
    assert record["started"] and record["stopped"] and record["recovered_stale_window"]
    assert record["end_ms"] >= record["start_ms"]
    assert state["starts"][-1] == {"profile_prefix": "math-verify__x", "max_iterations": 50}
    assert state["stops"] == 2  # the stale window, then ours


def test_kernel_window_failure_does_not_raise(tmp_path):
    async def go():
        window = KernelWindow(ProfileConfig(url="http://127.0.0.1:9"), "t")
        ok = await window.start()
        return ok, await window.stop()

    ok, record = asyncio.run(go())
    assert not ok and not record["started"] and record["errors"]


def test_profiled_command():
    cmd, env = profiled_command(["vllm", "serve", "m"], "torch", Path("/tmp/tr"))
    assert cmd[:3] == ["vllm", "serve", "m"] and json.loads(cmd[-1])["profiler"] == "torch" and env == {}
    cmd, env = profiled_command(["vllm", "serve", "m"], "nsys", Path("/tmp/tr"))
    assert cmd[:2] == ["nsys", "profile"] and "--capture-range=cudaProfilerApi" in cmd and "--cuda-graph-trace=node" in cmd
    assert json.loads(cmd[-1]) == {"profiler": "cuda"} and env["VLLM_WORKER_MULTIPROC_METHOD"] == "spawn"
    cmd, env = profiled_command(["python", "-m", "sglang.launch_server"], "torch", Path("/tmp/tr"))
    assert env["SGLANG_TORCH_PROFILER_DIR"] == "/tmp/tr"
    with pytest.raises(ValueError):
        profiled_command(["python", "-m", "sglang.launch_server"], "nsys", Path("/tmp/tr"))
    with pytest.raises(ValueError):
        profiled_command(["vllm", "serve", "m", "--profiler-config", "{}"], "torch", Path("/tmp/tr"))


# --------------------------------------------------------------------------- #
# Harbor wiring
# --------------------------------------------------------------------------- #

def _agent_entry(tmp_path, *argv):
    import yaml

    from agent_cap.harbor import cli

    (tmp_path / "ds").mkdir(exist_ok=True)
    out = tmp_path / "job.yaml"
    assert cli.main(["job", "--benchmark", "nl2repo", "--dataset", str(tmp_path / "ds"), "--out", str(out), *argv]) == 0
    return yaml.safe_load(out.read_text())["agents"][0]


def test_cli_profile_flags(tmp_path):
    local = ["--model", "Qwen/Qwen3.5-4B", "--base-url", "http://localhost:30000/v1"]
    cap = _agent_entry(tmp_path, *local, "--profile-kernels", "torch", "--profile-max-iterations", "500")
    assert cap["kwargs"]["profile"] == {"url": "http://localhost:30000", "engine": "vllm", "backend": "torch",
                                        "max_iterations": 500}
    dsh = _agent_entry(tmp_path, "--harness", "dsh", *local, "--profile-kernels", "nsys")
    assert dsh["import_path"] == "agent_cap.harbor.metered:dsh"  # metered by default when profiling
    assert "meter" not in dsh["kwargs"] and dsh["kwargs"]["profile"]["backend"] == "nsys"
    dsh = _agent_entry(tmp_path, "--harness", "dsh", *local, "--profile-kernels", "nsys", "--no-meter")
    assert dsh["import_path"] == "agent_cap.harbor.metered:dsh"  # the wrapper still opens the windows
    assert dsh["kwargs"]["meter"] is False
    codex = _agent_entry(tmp_path, "--harness", "codex", *local, "--profile-kernels", "torch")
    assert "meter" not in codex["kwargs"] and codex["kwargs"]["profile"]["url"] == "http://localhost:30000"
    job = _agent_entry(tmp_path, *local, "--profile-kernels", "torch", "--profile-scope", "job", "--concurrency", "4")
    assert "profile" not in job["kwargs"]  # the CLI opens one window around `harbor run`
    with pytest.raises(SystemExit):  # one window per trial cannot overlap
        _agent_entry(tmp_path, *local, "--profile-kernels", "torch", "--concurrency", "4")
    with pytest.raises(SystemExit):  # no engine to profile
        _agent_entry(tmp_path, "--model", "openai/gpt-5.4", "--profile-kernels", "torch")


def test_wrapper_strips_profile_kwarg_and_export_keeps_window(tmp_path):
    from agent_cap.harbor.export_teas import trial_row
    from agent_cap.harbor.metered import metered, resolve_agent_class

    cls = metered(resolve_agent_class("mini-swe-agent"), agent_name="mini-swe-agent")
    cls.preflight(kwargs={"profile": {"url": "http://h"}, "meter": False}, env={})  # not passed to the agent's options

    trial = tmp_path / "math-verify__a"
    (trial / "agent").mkdir(parents=True)
    (trial / "result.json").write_text(json.dumps({"task_name": "nl2repo/math-verify",
                                                   "verifier_result": {"rewards": {"reward": 1.0}}}))
    (trial / "agent" / "capagent_result.json").write_text(json.dumps({"task_id": "math-verify", "turn_stats": [],
                                                                       "agentcard": {"agent": "capagent"}}))
    (trial / "agent" / "kernel_window.json").write_text(json.dumps({"label": "math-verify__a", "start_ms": 1.0, "end_ms": 2.0}))
    row = trial_row(trial)
    assert row["agentcard"]["kernel_window"]["label"] == "math-verify__a"
