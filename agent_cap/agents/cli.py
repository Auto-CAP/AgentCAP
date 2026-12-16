"""CLI for the multi-agent module.

Examples:

    # Quickest smoke test (no API key required):
    python -m agent_cap.agents --mock --strategy plan-execute \
        --task "What is 2 + 3 * 4?"

    # Real LLMs:
    python -m agent_cap.agents --strategy plan-execute \
        --agent planner=name=gpt-4o,base_url=https://api.openai.com/v1,api_key=$OAI_KEY \
        --agent executor=name=gpt-4o-mini,base_url=https://api.openai.com/v1,api_key=$OAI_KEY \
        --task "Compute (12 + 8) / 4"

    # YAML config:
    python -m agent_cap.agents --config configs/agents_demo.yaml

    # List built-in strategies:
    python -m agent_cap.agents --list-strategies

    # Plug in a custom strategy module:
    python -m agent_cap.agents --load-module mypkg.my_strategies \
        --strategy my-strategy --task "..."
"""

from __future__ import annotations

import argparse
import asyncio
import copy
import glob
import json
import math
import os
import sys
import time
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import aiohttp

import agent_cap.agents.strategies as _builtin_strategies  # noqa: F401 - side effect registers
from agent_cap.agents.agent import Agent
from agent_cap.agents.evaluators import get_evaluator, list_evaluators
from agent_cap.agents.llm import MockLLMClient, RealLLMClient, make_client, resolve_protocol_name
from agent_cap.agents.metrics import aggregate_agent_metrics
from agent_cap.agents.registry import (
    get_strategy,
    list_strategies,
    load_modules,
)
from agent_cap.agents.strategies import SequentialStrategy
from agent_cap.agents.tools import LocalToolRegistry, build_demo_tools
from agent_cap.agents.types import AgentSpec, ModelEndpoint, RunResult, Task


DEFAULT_MCP_TASK_TIMEOUT_S = 600.0
RUNTIME_OBSERVATION_FILENAME = "runtime-observation.json"


def _build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="agent_cap.agents",
        description="AgentCAP multi-agent runner",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__,
    )
    p.add_argument("--strategy", default="plan-execute",
                   help="Strategy name (see --list-strategies)")
    p.add_argument("--list-strategies", action="store_true",
                   help="Print available strategies and exit")
    p.add_argument("--list-protocols", action="store_true",
                   help="Print available LLM protocols and exit")
    p.add_argument("--load-module", action="append", default=[],
                   metavar="MOD", help="Import this dotted module before resolving "
                                       "the strategy (repeatable). Use to load "
                                       "@register_strategy code.")
    p.add_argument("--config", type=str, default=None,
                   help="YAML config with `agents:` and optional `strategy:` and `task:`")
    p.add_argument("--agent", action="append", default=[],
                   metavar="ROLE=k=v,k=v",
                   help="Inline agent spec. Repeatable. "
                        "Example: planner=name=gpt-4o,base_url=...,api_key=...")

    quick = p.add_argument_group(
        "single-agent shortcuts",
        "Convenience flags that build one agent role named 'agent' when "
        "--agent / --role / --config do not already define it. Anything set "
        "via --agent overrides these.",
    )
    quick.add_argument("--model", default=None, help="Model name (alias for name=)")
    quick.add_argument("--base-url", default=None, help="OpenAI-compatible base URL")
    quick.add_argument("--api-key", default=None, help="Bearer API key (use EMPTY for self-hosted)")
    quick.add_argument("--max-tokens", type=int, default=None, help="Per-agent max_tokens")
    quick.add_argument("--temperature", type=float, default=None, help="Per-agent temperature")
    quick.add_argument("--top-p", type=float, default=None, help="Per-agent top_p")
    quick.add_argument("--seed", type=int, default=None, help="Per-agent sampling seed (harmony only)")
    quick.add_argument("--engine", default=None,
                       help="Per-agent serving engine variant (harmony: vllm | sglang)")
    quick.add_argument("--protocol", default=None,
                       help="Per-agent LLM protocol override (openai | harmony | mock | ...)")
    quick.add_argument("--system-prompt", default=None, help="Per-agent system prompt")
    quick.add_argument("--use-streaming", action="store_true", default=None,
                       help="Enable streaming on the per-agent client (sticky)")
    p.add_argument("--agents-file", action="append", default=[],
                   metavar="PATH",
                   help="YAML file containing only `agents:` (+ optional "
                        "`defaults:` / `include:`). Repeatable; later files "
                        "override earlier ones by role name.")
    p.add_argument("--agents-glob", action="append", default=[],
                   metavar="GLOB",
                   help="Glob pattern of YAML files to load as --agents-file. "
                        "e.g. 'specs/*.yaml'")
    p.add_argument("--role", action="append", default=[],
                   metavar="ROLE=AGENT",
                   help="Bind a strategy role to a named agent from the pool. "
                        "Repeatable. e.g. --role planner=gpt4o --role critic=gpt4o "
                        "(both share one endpoint definition).")
    p.add_argument("--task", type=str, default=None,
                   help="Single user prompt. Use --task-file for batch JSONL.")
    p.add_argument("--task-file", type=str, default=None,
                   help="JSONL file of tasks. Each line: {task_id, user_prompt, ...}")
    p.add_argument("--max-turns", type=int, default=None,
                   help="Max tool-use turns per agent run (default: YAML "
                        "`max_turns` or 20 if absent — matches official mcp-atlas)")
    p.add_argument("--sequence", type=str, default=None,
                   help="For --strategy sequential: comma-separated role order")
    p.add_argument("--mock", action="store_true",
                   help="Use deterministic offline LLM (no network, no API key)")
    p.add_argument("--demo-tools", action="store_true",
                   help="Expose a small built-in calc/echo tool registry to agents")
    p.add_argument("--no-tools", action="store_true",
                   help="Disable all tools even if --demo-tools or --config provides them")
    p.add_argument("--tool-backend", default=None,
                   help="Real tool backend: 'mcp' (more to come). "
                        "Use with --mcp-server-url")
    p.add_argument("--mcp-server-url", default=None,
                   help="MCP server URL for --tool-backend mcp")
    p.add_argument("--task-timeout", type=float, default=None,
                   help="Per-task deadline in seconds (default: 600 for MCP; "
                        "unbounded for other backends)")
    p.add_argument("--dataset", default=None,
                   help="Dataset name passed to unified_runner._load_dataset_tasks")
    p.add_argument("--task-indices", default=None,
                   help="Path to JSON file with 'indices' or 'new_indices' key, "
                        "or comma-separated dataset row indices. Overrides --num-tasks.")
    p.add_argument("--concurrency", type=int, default=1,
                   help="Number of tasks to run in parallel (default: 1)")
    p.add_argument("--sweagent-deployment", default="docker",
                   help="For --strategy sweagent: docker|modal|local|k8s")
    p.add_argument("--sweagent-dir", default="/tmp/swe_agent",
                   help="Path to swe-agent checkout (for --strategy sweagent)")
    p.add_argument("--sandbox-provider", default=None,
                   help="For --sweagent-deployment k8s: 'k8s' (built-in, "
                        "default), a dotted path 'module:Class' "
                        "implementing acquire/release, where 'module' is any "
                        "importable path including a bare top-level package "
                        "(e.g. TEASBench's "
                        "k8s_pod_providers:InClusterK8sProvider), or "
                        "an http(s) URL of an external sandbox broker "
                        "(POST /acquire {image,label} -> "
                        "{host,port,auth_token,handle}; POST /release "
                        "{handle}), e.g. run by TEASBench")
    p.add_argument("--exec-provider", default=None,
                   help="For the swebench-k8s / swebench-remote evaluator: "
                        "dotted path 'module:Class' implementing "
                        "acquire_exec/release_exec, or 'k8s' (built-in, "
                        "deprecated). Sets AGENTCAP_EXEC_PROVIDER for the "
                        "evaluator's finalize() step.")
    p.add_argument("--sweagent-image-repo", default="",
                   help="Docker image registry prefix; empty = local sweb.eval images")
    p.add_argument("--sweagent-call-limit", type=int, default=200,
                   help="--agent.model.per_instance_call_limit passed to sweagent")
    p.add_argument("--num-tasks", type=int, default=0,
                   help="Cap dataset tasks at N (0 = all)")
    p.add_argument("--evaluator", default=None,
                   help=f"Evaluator name. Built-in: {{{','.join(list_evaluators())}}}")
    p.add_argument("--judge", default=None,
                   metavar="k=v,k=v",
                   help="LLM judge config for --evaluator llm-judge "
                        "(or as fallback for evaluators that support it). "
                        "Example: name=gpt-4o,base_url=https://api.openai.com/v1,"
                        "api_key=$OPENAI_API_KEY")
    p.add_argument("--output-dir", default=None,
                   help="Write JSONL outputs and enable resume mode")
    p.add_argument("--resume", action="store_true",
                   help="Skip task_ids already present in <output-dir>/results.jsonl")
    p.add_argument("--output", type=str, default=None,
                   help="Write JSON result(s) here. Otherwise printed to stdout.")
    p.add_argument("--verbose", "-v", action="count", default=0,
                   help="-v prints per-task result, -vv also dumps turns")
    return p


def _parse_agent_spec(spec: str) -> Tuple[str, Dict[str, Any]]:
    role, sep, rest = spec.partition("=")
    if not sep:
        raise argparse.ArgumentTypeError(
            f"--agent expects ROLE=k=v,k=v; got: {spec!r}"
        )
    fields: Dict[str, Any] = {}
    for chunk in rest.split(","):
        chunk = chunk.strip()
        if not chunk:
            continue
        k, _, v = chunk.partition("=")
        fields[k.strip()] = os.path.expandvars(v.strip())
    return role.strip(), fields


def _load_yaml(path: str) -> Dict[str, Any]:
    import yaml

    with open(path, "r", encoding="utf-8") as f:
        data = yaml.safe_load(f) or {}
    if not isinstance(data, dict):
        raise ValueError(f"{path}: top-level must be a mapping")
    return _expand_env(data)


def _expand_env(value: Any) -> Any:
    if isinstance(value, str):
        return os.path.expandvars(value)
    if isinstance(value, list):
        return [_expand_env(v) for v in value]
    if isinstance(value, dict):
        return {k: _expand_env(v) for k, v in value.items()}
    return value


def _collect_quick_agent_fields(args: argparse.Namespace) -> Dict[str, Any]:
    """Build per-agent fields from single-agent shortcut flags."""
    mapping = [
        ("model", "name"),
        ("base_url", "base_url"),
        ("api_key", "api_key"),
        ("max_tokens", "max_tokens"),
        ("temperature", "temperature"),
        ("top_p", "top_p"),
        ("seed", "seed"),
        ("engine", "engine"),
        ("protocol", "protocol"),
        ("system_prompt", "system_prompt"),
        ("use_streaming", "use_streaming"),
    ]
    fields: Dict[str, Any] = {}
    for cli_attr, endpoint_key in mapping:
        v = getattr(args, cli_attr, None)
        if v is None:
            continue
        if endpoint_key == "base_url" or endpoint_key == "api_key" or endpoint_key == "name":
            v = os.path.expandvars(str(v))
        fields[endpoint_key] = v
    return fields


def _build_agent_specs(args: argparse.Namespace) -> Dict[str, AgentSpec]:
    """Return role -> AgentSpec.

    Resolves the two YAML layouts:

    A) Inline (legacy / simple): `agents:` keys ARE role names.

    B) Pool + mapping (decoupled): `agents:` is a pool of endpoint defs (keys
       are arbitrary names); `roles:` maps strategy roles to agent names.
       Multiple roles can point to the same agent for endpoint sharing —
       each role still gets its own Agent instance with its own state.
    """
    pool: Dict[str, Dict[str, Any]] = {}
    roles_map: Dict[str, str] = {}

    def merge_layout(cfg: Dict[str, Any], base_dir: Path) -> None:
        nonlocal pool, roles_map
        expanded, this_roles = _resolve_layout(cfg, base_dir)
        pool.update(expanded)
        roles_map.update(this_roles)

    if args.config:
        merge_layout(_load_yaml(args.config), Path(args.config).parent)

    files: List[str] = list(args.agents_file or [])
    for pat in (args.agents_glob or []):
        files.extend(sorted(glob.glob(pat)))
    for path in files:
        merge_layout(_load_yaml(path), Path(path).parent)

    for raw_spec in args.agent:
        role, fields = _parse_agent_spec(raw_spec)
        pool[role] = fields
        roles_map[role] = role

    quick_fields = _collect_quick_agent_fields(args)
    if quick_fields and "agent" not in pool:
        pool["agent"] = quick_fields
        roles_map.setdefault("agent", "agent")
    elif quick_fields and "agent" in pool:
        for k, v in quick_fields.items():
            pool["agent"].setdefault(k, v)

    for raw in args.role:
        role, sep, agent_name = raw.partition("=")
        if not sep:
            raise argparse.ArgumentTypeError(f"--role expects ROLE=AGENT; got {raw!r}")
        roles_map[role.strip()] = agent_name.strip()

    if not roles_map:
        roles_map = {name: name for name in pool}

    specs: Dict[str, AgentSpec] = {}
    for role, agent_name in roles_map.items():
        if agent_name not in pool:
            raise ValueError(
                f"role '{role}' references unknown agent '{agent_name}'. "
                f"Pool: {sorted(pool)}"
            )
        specs[role] = AgentSpec.from_dict(role, pool[agent_name])

    return specs


def _resolve_layout(
    cfg: Dict[str, Any], base_dir: Path,
) -> Tuple[Dict[str, Dict[str, Any]], Dict[str, str]]:
    expanded = _expand_agents_block(cfg, base_dir)
    roles_cfg = cfg.get("roles")
    roles_map: Dict[str, str] = {}
    if isinstance(roles_cfg, dict):
        for role, value in roles_cfg.items():
            if isinstance(value, str):
                roles_map[str(role)] = value
            elif isinstance(value, dict) and "agent" in value:
                replicas = int(value.get("replicas", 1) or 1)
                agent_tpl = str(value["agent"])
                if replicas <= 1:
                    roles_map[str(role)] = agent_tpl
                else:
                    for i in range(replicas):
                        role_i = role.format(i=i) if "{i}" in str(role) else f"{role}-{i}"
                        agent_i = agent_tpl.format(i=i) if "{i}" in agent_tpl else agent_tpl
                        roles_map[role_i] = agent_i
            else:
                raise ValueError(
                    f"`roles.{role}` must be a string agent name or "
                    f"{{agent: name, replicas: N}}"
                )
    elif roles_cfg is not None:
        raise ValueError("`roles:` must be a mapping role->agent_name")

    return expanded, roles_map


def _expand_agents_block(cfg: Dict[str, Any], base_dir: Path) -> Dict[str, Dict[str, Any]]:
    """Resolve `include:`, apply `defaults:`, and expand `replicas:`.

    Returns: {role_name: merged_agent_dict}. Roles from later includes override
    earlier ones; the top-level `agents:` block wins over included files.
    """
    out: Dict[str, Dict[str, Any]] = {}

    for inc in (cfg.get("include") or []):
        inc_path = Path(inc)
        if not inc_path.is_absolute():
            inc_path = base_dir / inc_path
        inc_cfg = _load_yaml(str(inc_path))
        for role, raw in _expand_agents_block(inc_cfg, inc_path.parent).items():
            out[role] = raw

    defaults = cfg.get("defaults") or {}
    if not isinstance(defaults, dict):
        raise ValueError("`defaults:` must be a mapping")

    agents_cfg = cfg.get("agents") or {}
    if not isinstance(agents_cfg, dict):
        raise ValueError("`agents:` must be a mapping role->{...}")

    for role, raw in agents_cfg.items():
        if not isinstance(raw, dict):
            raise ValueError(f"agent '{role}' must be a mapping")
        replicas = int(raw.get("replicas", 1) or 1)
        clean = {k: v for k, v in raw.items() if k != "replicas"}
        if replicas <= 1:
            out[str(role)] = _merge_dicts(defaults, clean)
        else:
            for i in range(replicas):
                rolei = f"{role}-{i}"
                inst = copy.deepcopy(clean)
                if "name" in inst and "{i}" in str(inst["name"]):
                    inst["name"] = str(inst["name"]).format(i=i)
                if "base_url" in inst and "{i}" in str(inst["base_url"]):
                    inst["base_url"] = str(inst["base_url"]).format(i=i)
                out[rolei] = _merge_dicts(defaults, inst)

    return out


def _merge_dicts(base: Dict[str, Any], override: Dict[str, Any]) -> Dict[str, Any]:
    merged = copy.deepcopy(base)
    for k, v in override.items():
        merged[k] = v
    return merged


def _load_tasks(args: argparse.Namespace, config: Dict[str, Any]) -> List[Task]:
    tasks: List[Task] = []
    if args.task_file:
        with open(args.task_file, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                tasks.append(Task.from_dict(json.loads(line)))
    if args.task:
        tasks.append(Task(task_id="cli-task", user_prompt=args.task))

    dataset = args.dataset or config.get("dataset")
    if dataset:
        from agent_cap.agents.adapters import load_dataset_as_tasks

        n = int(args.num_tasks or config.get("num_tasks") or 0)
        indices_spec = args.task_indices or config.get("task_indices")
        indices: Optional[List[int]] = None
        if indices_spec:
            if str(indices_spec).endswith(".json"):
                spec = json.loads(Path(indices_spec).read_text())
                indices = list(spec.get("indices") or spec.get("new_indices") or [])
            else:
                indices = [int(x) for x in str(indices_spec).split(",") if x.strip()]
        tasks.extend(
            Task.from_dict(d)
            for d in load_dataset_as_tasks(str(dataset), n, indices=indices)
        )

    if not tasks and config.get("task"):
        tasks.append(Task.from_dict({"user_prompt": config["task"], "task_id": "config-task"}))
    if not tasks and config.get("tasks"):
        for i, t in enumerate(config["tasks"]):
            if isinstance(t, str):
                tasks.append(Task(task_id=f"task-{i}", user_prompt=t))
            elif isinstance(t, dict):
                tasks.append(Task.from_dict(t))
    if not tasks:
        tasks.append(Task(task_id="default", user_prompt="Say hello and stop."))
    return tasks


def _instantiate_strategy(args: argparse.Namespace):
    cls = get_strategy(args.strategy)
    if cls is SequentialStrategy:
        seq = [r.strip() for r in (args.sequence or "").split(",") if r.strip()]
        return SequentialStrategy(sequence=seq or None)
    return cls()


async def _run_async(args: argparse.Namespace) -> int:
    load_modules(args.load_module)

    # Set early, before the evaluator is constructed: SWEBenchK8sEvaluator
    # reads AGENTCAP_EXEC_PROVIDER (default "k8s") in finalize() to pick the
    # exec-container provider (agent_cap.agents.sandbox_providers).
    if args.exec_provider:
        os.environ["AGENTCAP_EXEC_PROVIDER"] = args.exec_provider

    if args.list_strategies:
        for name in list_strategies():
            print(name)
        return 0

    if args.list_protocols:
        from agent_cap.agents.llm import list_protocols
        for name in list_protocols():
            print(name)
        return 0

    config_data: Dict[str, Any] = _load_yaml(args.config) if args.config else {}
    if config_data.get("strategy") and args.strategy == "plan-execute":
        args.strategy = str(config_data["strategy"])

    specs = _build_agent_specs(args)
    if not specs:
        if args.mock:
            specs = _default_mock_specs(args.strategy)
        else:
            print("ERROR: no agents provided. Use --agent ... or --config or --mock.",
                  file=sys.stderr)
            return 2

    strategy = _instantiate_strategy(args)
    strategy.max_turns = int(args.max_turns if args.max_turns is not None else config_data.get("max_turns", 20))
    tasks = _load_tasks(args, config_data)

    evaluator_name = args.evaluator or config_data.get("evaluator")
    judge_cfg = _parse_judge_config(args.judge, config_data.get("judge"))
    evaluator: Any = (
        get_evaluator(evaluator_name, **judge_cfg) if evaluator_name else None
    )
    if evaluator_name and evaluator is None:
        print(f"ERROR: unknown evaluator '{evaluator_name}'. "
              f"Available: {list_evaluators()}", file=sys.stderr)
        return 2

    out_dir_value = args.output_dir or config_data.get("output_dir")
    out_dir = Path(out_dir_value).resolve() if out_dir_value else None
    done: Dict[str, Dict[str, Any]] = {}
    results_path: Optional[Path] = None
    output_data_path: Optional[Path] = None
    if out_dir is not None:
        out_dir.mkdir(parents=True, exist_ok=True)
        results_path = out_dir / "results.jsonl"
        output_data_path = out_dir / "output-data.jsonl"
        if args.resume and results_path.exists():
            done = _load_resume(
                results_path,
                retry_errors=_uses_mcp_backend(args, config_data),
            )
            print(f"resume: {len(done)} task(s) already complete in {results_path}",
                  file=sys.stderr)

    sweagent_cfg = {
        "deployment": args.sweagent_deployment,
        "sandbox_provider": args.sandbox_provider,
        "sweagent_dir": args.sweagent_dir,
        "image_repo": args.sweagent_image_repo,
        "per_instance_call_limit": args.sweagent_call_limit,
        "output_dir": str(out_dir) if out_dir else "/tmp/sweagent_out",
    }
    requested_concurrency = max(1, int(args.concurrency))
    task_timeout_s = _resolve_task_timeout(args, config_data)
    sem = asyncio.Semaphore(requested_concurrency)
    observed_max_concurrency = 0
    write_lock = asyncio.Lock()
    if out_dir is not None:
        _write_runtime_observation(
            out_dir,
            requested_task_concurrency=requested_concurrency,
            observed_max_task_concurrency=0,
            resume=args.resume,
        )

    async def run_all(llm, session=None) -> List[Dict[str, Any]]:
        results: List[Dict[str, Any]] = [None] * len(tasks)  # type: ignore
        sess = session if session is not None else getattr(llm, "_session", None)
        tools: Any = await _resolve_tools(args, config_data, session=sess)
        if results_path and args.resume:
            _compact_resume_results(results_path, tasks, done)
        res_f = results_path.open("a", encoding="utf-8") if results_path else None
        out_f = output_data_path.open("w", encoding="utf-8") if output_data_path else None

        async def _run_one(i: int, task: Task) -> None:
            nonlocal observed_max_concurrency
            if task.task_id in done:
                row = done[task.task_id]
                # Re-buffer resumed outputs into batch evaluators (e.g.
                # swebench finalize()) — otherwise resumed tasks are never
                # graded and the final accuracy silently drops them.
                if (evaluator is not None and hasattr(evaluator, "finalize")
                        and not row.get("errors")):
                    try:
                        evaluator.evaluate(_eval_meta(task), row.get("output_text", "") or "")
                    except Exception:
                        pass
                async with write_lock:
                    if out_f:
                        out_f.write(json.dumps(row, ensure_ascii=False) + "\n")
                        out_f.flush()
                    results[i] = row
                    _emit_progress(i, task, row)
                return
            async with sem:
                # The semaphore value has already been decremented on entry.
                # Recording its occupancy here proves the requested task
                # concurrency was actually reached, rather than merely
                # preserving the CLI argument in metadata.
                active_now = requested_concurrency - sem._value
                if active_now > observed_max_concurrency:
                    observed_max_concurrency = active_now
                    if out_dir is not None:
                        _write_runtime_observation(
                            out_dir,
                            requested_task_concurrency=requested_concurrency,
                            observed_max_task_concurrency=active_now,
                            resume=True,
                        )
                if hasattr(tools, "set_task_allowlist"):
                    unified = (task.metadata or {}).get("_unified_task")
                    et = getattr(unified, "enabled_tools", None) if unified else None
                    tools.set_task_allowlist(et)
                if task.metadata is None:
                    task.metadata = {}
                task.metadata.setdefault("sweagent_config", sweagent_cfg)
                agents = _build_agents(
                    specs, llm, tools,
                    session=sess, force_mock=args.mock,
                )
                task_sys = (task.metadata or {}).get("system_prompt") or ""
                if task_sys:
                    for ag in agents.values():
                        if not ag.state.messages or ag.state.messages[0].get("role") != "system":
                            ag.state.messages.insert(0, {"role": "system", "content": task_sys})
                        else:
                            ag.state.messages[0] = {"role": "system", "content": task_sys}
                task_started_at = time.perf_counter()
                try:
                    run_res = await _run_with_timeout(
                        strategy.run(task, agents, tools), task_timeout_s
                    )
                except Exception as exc:
                    run_res = _partial_failure_result(
                        task=task,
                        strategy_name=args.strategy,
                        agents=agents,
                        elapsed_s=time.perf_counter() - task_started_at,
                        exc=exc,
                        timeout_s=task_timeout_s,
                    )
                row = _serialize_result(run_res, args.verbose)
                if evaluator is not None and not row.get("errors"):
                    ev = evaluator.evaluate(_eval_meta(task), row.get("output_text", "") or "")
                    row["eval_passed"] = ev.passed
                    row["eval_score"] = ev.score
                    row["eval_details"] = ev.details
                elif row.get("errors"):
                    row["eval_passed"] = False
                    row["eval_score"] = 0.0
                    row["eval_details"] = {"evaluator": "skipped", "reason": "task errored"}
                async with write_lock:
                    if res_f:
                        res_f.write(json.dumps(row, ensure_ascii=False) + "\n")
                        res_f.flush()
                    if out_f:
                        out_f.write(json.dumps(row, ensure_ascii=False) + "\n")
                        out_f.flush()
                    results[i] = row
                    _emit_progress(i, task, row)

        try:
            await asyncio.gather(*(_run_one(i, t) for i, t in enumerate(tasks)))
        finally:
            if res_f:
                res_f.close()
            if out_f:
                out_f.close()
            if tools is not None and hasattr(tools, "teardown"):
                try:
                    await tools.teardown()
                except Exception:
                    pass
        return _require_complete_results(tasks, results)

    run_started_at = time.perf_counter()
    if args.mock:
        results = await run_all(MockLLMClient())
    else:
        connector = aiohttp.TCPConnector(force_close=True, enable_cleanup_closed=True)
        timeout = aiohttp.ClientTimeout(total=1800, connect=60, sock_connect=60, sock_read=1800)
        async with aiohttp.ClientSession(connector=connector, timeout=timeout) as session:
            results = await run_all(None, session=session)
    generation_wall_time_s = time.perf_counter() - run_started_at
    os.environ["TEAS_OBSERVED_MAX_CONCURRENCY"] = str(
        observed_max_concurrency
    )

    if evaluator is not None and hasattr(evaluator, "finalize") and out_dir is not None:
        print(f"\nRunning batch evaluator: {evaluator_name}", file=sys.stderr)
        eval_results = evaluator.finalize(out_dir)
        if eval_results and results_path is not None:
            iid_to_row = {}
            rows = []
            for line in results_path.read_text().splitlines():
                if not line.strip():
                    continue
                r = json.loads(line)
                rows.append(r)
                iid = (
                    (r.get("eval_details") or {}).get("instance_id")
                    or r.get("task_id")
                )
                if iid:
                    iid_to_row[iid] = r
            for iid, info in eval_results.items():
                row = iid_to_row.get(iid)
                if not row:
                    continue
                row["eval_passed"] = bool(info.get("resolved"))
                row["eval_score"] = 1.0 if info.get("resolved") else 0.0
                row["eval_details"] = {
                    "evaluator": evaluator_name,
                    "instance_id": iid,
                    **(info.get("details") or {}),
                }
            with results_path.open("w", encoding="utf-8") as f:
                for r in rows:
                    f.write(json.dumps(r, ensure_ascii=False) + "\n")
            results = rows

    wall_time_s = generation_wall_time_s
    if out_dir is not None:
        metrics = aggregate_agent_metrics(
            results,
            wall_time_s=wall_time_s,
            evaluator_name=evaluator_name,
        )
        suffix_base = str(
            args.dataset
            or config_data.get("dataset")
            or args.strategy
            or "agents"
        )
        suffix_base = "".join(
            ch if ch.isalnum() or ch in ("-", "_") else "-"
            for ch in suffix_base
        ).strip("-") or "agents"
        # Stable pointer with the CLI-internal aggregate schema. The
        # timestamped metrics_<dataset>_<ts>.json name is reserved for the
        # TEAS-format writer below on sweagent runs (different schema, same
        # naming pattern otherwise).
        metrics_path = out_dir / "metrics.json"
        metrics_path.write_text(
            json.dumps(metrics, ensure_ascii=False, indent=4),
            encoding="utf-8",
        )
        if args.strategy != "sweagent":
            ts_path = out_dir / f"metrics_{suffix_base}_{datetime.now().strftime('%Y%m%d_%H%M%S')}.json"
            ts_path.write_text(
                json.dumps(metrics, ensure_ascii=False, indent=4),
                encoding="utf-8",
            )
        print(f"metrics: {metrics_path}", file=sys.stderr)

        # TEAS-format outputs (metadata/metrics/detailed-results/output-data)
        # are written automatically for sweagent runs; hardware facts come
        # from TEAS_* env vars set by the launch script.
        if args.strategy == "sweagent" or (suffix_base or "").startswith("mcp-atlas"):
            try:
                from agent_cap.agents.teas_output import write_teas_outputs
                teas_path = write_teas_outputs(
                    out_dir,
                    [r for r in results if r is not None],
                    dataset=suffix_base,
                    wall_time_s=wall_time_s,
                    model_name=args.model,
                )
                if teas_path is not None:
                    print(f"teas outputs: {teas_path.parent} ({teas_path.name} et al.)",
                          file=sys.stderr)
            except Exception as exc:
                print(f"WARNING: TEAS output writing failed: {exc}", file=sys.stderr)

    _print_summary(results, evaluator_name)

    if out_dir is None:
        payload = results[0] if len(results) == 1 else results
        print(json.dumps(payload, ensure_ascii=False, indent=2))
    return 0


def _eval_meta(task: Task) -> Dict[str, Any]:
    meta = dict(task.metadata or {})
    src = meta.get("_unified_task")
    if src is not None:
        eval_cfg = getattr(src, "eval_config", None) or {}
        if isinstance(eval_cfg, dict):
            meta.update(eval_cfg)
            meta["eval_config"] = eval_cfg
    return meta


def _load_resume(
    path: Path, *, retry_errors: bool = False
) -> Dict[str, Dict[str, Any]]:
    out: Dict[str, Dict[str, Any]] = {}
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                row = json.loads(line)
            except Exception:
                continue
            tid = row.get("task_id")
            if isinstance(tid, str) and tid:
                if retry_errors and row.get("errors"):
                    out.pop(tid, None)
                else:
                    out[tid] = row
    return out


def _uses_mcp_backend(args: argparse.Namespace, config: Dict[str, Any]) -> bool:
    backend = str(args.tool_backend or config.get("tool_backend") or "").lower()
    return backend in ("mcp", "mcp-atlas")


def _atomic_write_text(path: Path, value: str) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    try:
        with temporary.open("w", encoding="utf-8") as handle:
            handle.write(value)
            handle.flush()
            os.fsync(handle.fileno())
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


def _compact_resume_results(
    path: Path,
    tasks: List[Task],
    done: Dict[str, Dict[str, Any]],
) -> None:
    text = "".join(
        json.dumps(done[task.task_id], ensure_ascii=False) + "\n"
        for task in tasks
        if task.task_id in done
    )
    _atomic_write_text(path, text)


def _resolve_task_timeout(
    args: argparse.Namespace, config: Dict[str, Any]
) -> Optional[float]:
    raw = args.task_timeout
    if raw is None:
        raw = config.get("task_timeout")
    if raw is None and _uses_mcp_backend(args, config):
        raw = DEFAULT_MCP_TASK_TIMEOUT_S
    if raw is None:
        return None
    timeout_s = float(raw)
    if not math.isfinite(timeout_s) or timeout_s <= 0:
        raise ValueError("task_timeout must be a finite positive number")
    return timeout_s


async def _run_with_timeout(awaitable: Any, timeout_s: Optional[float]) -> Any:
    if timeout_s is None:
        return await awaitable
    return await asyncio.wait_for(awaitable, timeout=timeout_s)


def _partial_failure_result(
    *,
    task: Task,
    strategy_name: str,
    agents: Dict[str, Agent],
    elapsed_s: float,
    exc: Exception,
    timeout_s: Optional[float],
) -> RunResult:
    if isinstance(exc, asyncio.TimeoutError) and timeout_s is not None:
        detail = f"task exceeded {timeout_s:g}s deadline"
    else:
        detail = str(exc) or "operation timed out"
    partial_output = ""
    for agent in reversed(list(agents.values())):
        partial_output = agent.final_text()
        if partial_output:
            break
    turns = [turn for agent in agents.values() for turn in agent.state.turns]
    return RunResult(
        task_id=task.task_id,
        strategy=strategy_name,
        output_text=partial_output,
        e2e_latency_s=max(0.0, elapsed_s),
        per_role_usage={role: agent.state.usage for role, agent in agents.items()},
        turns=turns,
        errors=[f"{type(exc).__name__}: {detail}"[:500]],
    )


def _require_complete_results(
    tasks: List[Task], results: List[Optional[Dict[str, Any]]]
) -> List[Dict[str, Any]]:
    missing = [task.task_id for task, result in zip(tasks, results) if result is None]
    if missing:
        raise RuntimeError(
            "task runner completed without result rows for: " + ", ".join(missing)
        )
    return [result for result in results if result is not None]


def _write_runtime_observation(
    out_dir: Path,
    *,
    requested_task_concurrency: int,
    observed_max_task_concurrency: int,
    resume: bool,
) -> Path:
    path = out_dir / RUNTIME_OBSERVATION_FILENAME
    previous: Dict[str, Any] = {}
    if resume and path.exists():
        try:
            previous = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            raise RuntimeError(f"cannot preserve runtime observation from {path}") from exc
        if not isinstance(previous, dict):
            raise RuntimeError(f"runtime observation is not a JSON object: {path}")
    payload = {
        "schema_version": 1,
        "publishable": False,
        "requested_task_concurrency": max(
            int(previous.get("requested_task_concurrency") or 0),
            int(requested_task_concurrency),
        ),
        "observed_max_task_concurrency": max(
            int(previous.get("observed_max_task_concurrency") or 0),
            int(observed_max_task_concurrency),
        ),
    }
    _atomic_write_text(
        path,
        json.dumps(payload, ensure_ascii=False, indent=2) + "\n",
    )
    return path


def _emit_progress(i: int, task: Task, row: Dict[str, Any]) -> None:
    score = row.get("eval_score")
    score_s = f" score={float(score):.3f}" if isinstance(score, (int, float)) else ""
    passed = row.get("eval_passed")
    passed_s = f" passed={bool(passed)}" if passed is not None else ""
    print(f"[{i}] {task.task_id}: {row.get('e2e_latency_s', 0):.2f}s"
          f"{score_s}{passed_s}", file=sys.stderr)


def _print_summary(results: List[Dict[str, Any]], evaluator_name: Optional[str]) -> None:
    n = len(results)
    if n == 0:
        return
    scores = [float(r.get("eval_score") or 0.0) for r in results if r.get("eval_score") is not None]
    passes = [bool(r.get("eval_passed")) for r in results if r.get("eval_passed") is not None]
    pass_rate = sum(passes) / max(len(passes), 1) if passes else None
    line = f"FINAL: n={n}"
    if evaluator_name == "gtfa" and pass_rate is not None:
        line += f"  acc={pass_rate:.3f}"
        if scores:
            line += (
                f"  mean_coverage_score="
                f"{sum(scores) / max(len(scores), 1):.3f}"
            )
    elif scores:
        line += f"  acc={sum(scores) / max(len(scores), 1):.3f}"
    if pass_rate is not None:
        line += f"  task_coverage={pass_rate:.3f}"
    if evaluator_name:
        line += f"  evaluator={evaluator_name}"
    print(line, file=sys.stderr)


async def _resolve_tools(
    args: argparse.Namespace,
    config: Dict[str, Any],
    session: Optional[aiohttp.ClientSession],
) -> Optional[object]:
    if args.no_tools:
        return None
    backend_name = (args.tool_backend or config.get("tool_backend") or "").strip().lower()
    if backend_name in ("mcp", "mcp-atlas"):
        if session is None:
            raise RuntimeError("MCP backend requires --mock disabled (real LLM session)")
        from agent_cap.agents.adapters import MCPProviderAdapter

        url = args.mcp_server_url or config.get("mcp_server_url") or "http://localhost:1984"
        return MCPProviderAdapter(session=session, mcp_server_url=str(url))
    if backend_name in ("math-python", "math_python", "mathpython", "python"):
        from agent_cap.agents.adapters import MathPythonProviderAdapter

        return MathPythonProviderAdapter()
    if backend_name and backend_name != "demo":
        raise ValueError(
            f"Unknown --tool-backend '{backend_name}'. "
            "Supported: mcp, math-python, demo."
        )
    return _build_tools(args, config)


def _parse_judge_config(cli_value, yaml_value) -> Dict[str, Any]:
    """Combine `--judge k=v,k=v` and YAML `judge:` block. CLI overrides YAML."""
    cfg: Dict[str, Any] = {}
    if isinstance(yaml_value, dict):
        cfg.update(yaml_value)
    if cli_value:
        for chunk in str(cli_value).split(","):
            chunk = chunk.strip()
            if not chunk:
                continue
            k, _, v = chunk.partition("=")
            cfg[k.strip()] = os.path.expandvars(v.strip())
    return cfg


def _build_agents(specs, llm, tools, session=None, force_mock=False):
    """Build one Agent per spec, auto-routing protocol per endpoint.

    `llm` is used when force_mock=True (single shared MockLLMClient).
    Otherwise, each spec's endpoint is routed through the protocol registry,
    so e.g. a gpt-oss endpoint gets Harmony while a Qwen endpoint gets OpenAI.
    """
    client_cache: Dict[str, Any] = {}

    def _client_for(spec) -> Any:
        if force_mock:
            return llm
        proto = resolve_protocol_name(spec.endpoint)
        if proto not in client_cache:
            client_cache[proto] = make_client(spec.endpoint, session=session)
        return client_cache[proto]

    return {role: Agent(spec, _client_for(spec), tools) for role, spec in specs.items()}


def _build_tools(args: argparse.Namespace, config: Dict[str, Any]) -> Optional[LocalToolRegistry]:
    if args.demo_tools or config.get("demo_tools") or args.mock:
        return build_demo_tools()
    return None


def _default_mock_specs(strategy_name: str) -> Dict[str, AgentSpec]:
    endpoint = ModelEndpoint(name="mock-model")
    if strategy_name == "single":
        return {"agent": AgentSpec(role="agent", endpoint=endpoint)}
    if strategy_name == "supervisor":
        return {
            "supervisor": AgentSpec(role="supervisor", endpoint=ModelEndpoint(name="mock-planner")),
            "worker": AgentSpec(role="worker", endpoint=endpoint),
        }
    if strategy_name == "sequential":
        return {
            "writer": AgentSpec(role="writer", endpoint=endpoint),
            "reviewer": AgentSpec(role="reviewer", endpoint=ModelEndpoint(name="mock-reviewer")),
        }
    return {
        "planner": AgentSpec(role="planner", endpoint=ModelEndpoint(name="mock-planner")),
        "executor": AgentSpec(role="executor", endpoint=endpoint),
    }


def _serialize_result(res, verbose: int) -> Dict[str, Any]:
    payload = res.to_dict()
    # Compact per-request stats (numbers only) so TEAS detailed-results can be
    # built for non-sweagent strategies without verbose message dumps.
    if getattr(res, "turns", None):
        payload["turn_stats"] = [
            {
                "role": t.role,
                "model": t.model,
                "start_ms": t.start_ms,
                "input_tokens": t.usage.input_tokens,
                "output_tokens": t.usage.output_tokens,
                "completion_tokens": t.usage.completion_tokens,
                "reasoning_tokens": t.usage.reasoning_tokens,
                "cached_tokens": t.usage.cached_tokens,
                "latency_s": round(t.latency_s, 6),
                "ttft_s": round(t.ttft_s, 6),
                "decode_s": round(t.decode_s, 6),
                "num_tool_calls": len(t.tool_calls),
                "tool_names": [str((tc.get("function") or {}).get("name") or "") for tc in t.tool_calls],
            }
            for t in res.turns
        ]
    if verbose >= 2:
        payload["turns"] = [
            {
                "role": t.role,
                "model": t.model,
                "assistant_content": t.assistant.get("content"),
                "tool_calls": [{"name": (tc.get("function") or {}).get("name"),
                                "arguments": (tc.get("function") or {}).get("arguments")}
                               for tc in t.tool_calls],
                "tool_results": t.tool_results,
                "latency_s": round(t.latency_s, 4),
            }
            for t in res.turns
        ]
    return payload


def main(argv: Optional[List[str]] = None) -> int:
    args = _build_arg_parser().parse_args(argv)
    try:
        return asyncio.run(_run_async(args))
    except KeyboardInterrupt:
        return 130


if __name__ == "__main__":
    sys.exit(main())
