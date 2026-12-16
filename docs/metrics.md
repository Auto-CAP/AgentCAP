# AgentCAP Benchmark & Profiling Metrics

Every Harbor benchmark run exported by AgentCAP (`python -m agent_cap.harbor run` / `export`, optionally with `agent_cap.profiling`) writes its outputs under `results/harbor/<job>/`.

## Output Files

| File | Scope | Contents |
|---|---|---|
| `metrics_<dataset>_<ts>.json` | Job | TEASBench aggregate summary: latency/throughput (`performance`), tokens/requests/tools (`agentic`), pass-all accuracy (`quality`), and hardware metadata |
| `results.jsonl` | Task | One JSON row per task: grading rewards, E2E latency, total and per-role token usage, per-request `turn_stats`, team spawn counts, agent execution times, and, when kernel-profiled, `agentcard.kernels` ([appendix](#appendix-gpu-kernel-level-profiling-deferred)) |
| `detailed-results_<dataset>_<ts>.jsonl` | Request | One JSON row per LLM request for TEASBench cost/latency analysis (prefill, decode, TPOT, throughput, tokens, tool calls) |
| `engine_metrics.jsonl` | Run | vLLM `/metrics` samples taken during the run (`--engine-metrics`, or `python -m agent_cap.metrics sample`): KV-cache usage, running/waiting requests, preemptions, prefix-cache hits, FLOPs ([§5](#5-multi-agent-metrics)) |
| `subagents.json`, `subagents.png`, `timeline_<trial>.png` | Job | How each agent of a task uses the GPU: calls, waits on tools and on other agents, estimated GPU time, tokens, KV ([§5](#5-multi-agent-metrics)) |
| `team_metrics.json` | Job | Multi-agent metrics (`python -m agent_cap.metrics report`): compute use, memory pressure, KV demand per task and per agent (in calls, waiting on tools, waiting on other agents), GPU-hours per solved task, optionally against the single agent ([§5](#5-multi-agent-metrics)) |
| `sweep-<stamp>.csv`, `.json`, `.png` | Sweep | One row per configuration and concurrency; saturation point and verdict per configuration; the figure (`scripts/sweep_concurrency.sh`, [§5](#5-multi-agent-metrics)) |
| `kernels_summary.json` | Job | Kernel profiling, deferred: GPU kernel time per task, phase, category and role ([appendix](#appendix-gpu-kernel-level-profiling-deferred)) |
| `metadata_<dataset>_<ts>.json` | Job | TEASBench run metadata (dataset, model, timestamps, config) |
| `output-data_<dataset>_<ts>.jsonl` | Task | Per-task raw outputs and grading records for TEASBench |
| `traces/*.pt.trace.json.gz` | Window | Kernel profiling, deferred: raw PyTorch profiler traces from the engine ([appendix](#appendix-gpu-kernel-level-profiling-deferred)) |
| `jobs/<job>/<trial>/` | Task | Harbor raw artifacts: `result.json`, `agent/dsh-stdout.jsonl`, `agent/meter_result.json`, `verifier/grade.json` |

---

## 1. Quality / Accuracy

| Metric / Field | Scope | File & Key Path | Unit / Type | Description |
|---|---|---|---|---|
| `acc` | Job | `metrics_*.json` → `quality.acc` | `0.0–1.0` | Pass-all accuracy (fraction of tasks passing 100% of hidden tests) |
| `passed` / `total_examples` | Job | `metrics_*.json` → `quality.{passed,total_examples}` | `int` | Count of pass-all tasks / total tasks evaluated |
| `eval_passed` | Task | `results.jsonl` → `eval_passed` | `bool` | Whether the task met the pass threshold (default `1.0`) |
| `eval_score` / `reward` | Task | `results.jsonl` → `eval_score`, `eval_details.rewards.reward` | `0.0–1.0` | Fraction of hidden unit tests passed |
| `pass_all` | Task | `results.jsonl` → `eval_details.rewards.pass_all` | `0.0 \| 1.0` | Binary indicator for passing all tests |
| `reward_hardened` | Task | `results.jsonl` → `eval_details.rewards.reward_hardened` | `0.0–1.0` | Score from the hardened verification pass (if run) |
| `passed`, `failed`, `errors`, `total`, `junit_passed` | Task | `results.jsonl` → `eval_details.rewards.*` | `int` | Unit test outcome counts from the verifier |
| `upstream_commit`, `test_case_count`, `hardened_pass_run` | Task | `results.jsonl` → `eval_details.grade.*` | `str / int / bool` | Verifier provenance and test-suite metadata |

---

## 2. Serving & End-to-End Performance

| Metric / Field | Scope | File & Key Path | Unit / Type | Description |
|---|---|---|---|---|
| `total_wall_time_min` | Job | `metrics_*.json` → `performance.total_wall_time_min` | `min` | Total job wall-clock duration |
| `avg_e2e_latency_s`, `p50_e2e_latency_s`, `p99_e2e_latency_s` | Job | `metrics_*.json` → `performance.*_e2e_latency_s` | `s` | Mean, median, and p99 per-task end-to-end runtime |
| `ttft`, `p99_ttft` | Job | `metrics_*.json` → `performance.{ttft,p99_ttft}` | `s` | Mean and p99 time to first token across all metered requests |
| `tpot`, `p99_tpot` | Job | `metrics_*.json` → `performance.{tpot,p99_tpot}` | `s/tok` | Mean and p99 time per output token across all metered requests |
| `e2e_latency_s` | Task | `results.jsonl` → `e2e_latency_s` | `s` | End-to-end agent execution time for the task |
| `start_ms` | Request | `results.jsonl` → `turn_stats[*].start_ms`, `agentcard.meter.turn_stats[*].start_ms` | `ms` (UTC epoch) | Request start timestamp (used for GPU kernel alignment) |
| `latency_s` | Request | `results.jsonl` → `turn_stats[*].latency_s`, `agentcard.meter.turn_stats[*].latency_s` | `s` | Total request latency (prefill + decode) |
| `ttft_s` / `prefill_time_s` | Request | `results.jsonl` → `*.turn_stats[*].ttft_s`, `detailed-results_*.jsonl` → `prefill_time_s` | `s` | Time to first token (prefill phase duration) |
| `decode_s` / `decode_time_s` | Request | `results.jsonl` → `*.turn_stats[*].decode_s`, `detailed-results_*.jsonl` → `decode_time_s` | `s` | Decode phase duration (`latency_s - ttft_s`) |
| `tpot_s` | Request | `detailed-results_*.jsonl` → `tpot_s` | `s/tok` | Time per output token for this request |
| `output_throughput_tok_s` | Request | `detailed-results_*.jsonl` → `output_throughput_tok_s` | `tok/s` | Decode generation throughput for this request |
| `status`, `stream`, `model`, `role` | Request | `results.jsonl` → `agentcard.meter.turn_stats[*]` | `int / bool / str` | HTTP status, streaming flag, served model ID, and agent role |

---

## 3. Agentic Activity & Token Usage

| Metric / Field | Scope | File & Key Path | Unit / Type | Description |
|---|---|---|---|---|
| `total_input_tokens` | Job | `metrics_*.json` → `agentic.total_input_tokens` | `tokens` | Total uncached prompt tokens across the job |
| `total_cached_tokens` | Job | `metrics_*.json` → `agentic.total_cached_tokens` | `tokens` | Total KV prefix-cache hit tokens across the job |
| `total_output_tokens` | Job | `metrics_*.json` → `agentic.total_output_tokens` | `tokens` | Total generated output tokens (including reasoning) |
| `avg_total_input_tokens`, `avg_total_output_tokens` | Job | `metrics_*.json` → `agentic.avg_total_*_tokens` | `tokens/task` | Mean uncached input and output tokens per task |
| `avg_input_tokens_per_request`, `avg_output_tokens_per_request` | Job | `metrics_*.json` → `agentic.avg_*_tokens_per_request` | `tokens/req` | Mean uncached input and output tokens per LLM request |
| `total_requests`, `avg_num_requests` | Job | `metrics_*.json` → `agentic.{total_requests,avg_num_requests}` | `count` | Total and per-task LLM API request counts |
| `total_tool_calls`, `avg_tool_call_count` | Job | `metrics_*.json` → `agentic.{total_tool_calls,avg_tool_call_count}` | `count` | Total and per-task tool invocations |
| `input_tokens`, `cached_tokens`, `output_tokens`, `completion_tokens`, `reasoning_tokens`, `requests` | Task / Role / Request | `results.jsonl` → `total_usage`, `per_role_usage.<role>`, `*.turn_stats[*]`; `detailed-results_*.jsonl` | `tokens / int` | Fine-grained token usage (with reasoning and prefix-cache split) at task, role, and request granularity |
| `num_turns`, `tool_calls`, `has_tool_calls`, `num_tool_calls` | Task / Request | `results.jsonl` → `num_turns`, `tool_calls`, `*.turn_stats[*].num_tool_calls`; `detailed-results_*.jsonl` | `int / bool` | Turn count and tool call counts |
| `errors` | Task | `results.jsonl` → `errors` | `list[str]` | Recorded trial/agent/metering errors, if any |

---

## 4. Multi-Agent Team Structure

| Metric / Field | Scope | File & Key Path | Unit / Type | Description |
|---|---|---|---|---|
| `strategy`, `dsh_version`, `teammates`, `protocol` | Task | `results.jsonl` → `agentcard.*` | `str / int` | Harness configuration (e.g. `single`, `team`, DSH version, configured teammate count) |
| `roles` | Task | `results.jsonl` → `agentcard.roles` | `dict[role, model]` | Role-to-model mapping (`lead`, teammates, or `planner`/`executor`/etc.) |
| `teammates_expected`, `teammates_spawned`, `teammate_sessions`, `teammates_completed` | Task | `results.jsonl` → `agentcard.team.*` | `int` | Expected vs. actually spawned/completed teammates and sessions |
| `per_role_usage` | Task | `results.jsonl` → `per_role_usage.<role>` | `dict` | Per-role breakdown of tokens (`input`, `cached`, `output`, `reasoning`) and `requests` |

---

## 5. Multi-Agent Metrics

One model, served on one machine. The same tasks run once with a single agent
and once with a multi-agent harness: subagents, a lead with teammates, or
plan-execute. These metrics show what the multi-agent harness does to that
machine. They need request times and tokens (`results.jsonl`) and the engine's
`/metrics`, and no kernel traces. The code is in `agent_cap/metrics` and the
command is `python -m agent_cap.metrics`.

### At a glance: multi-agent metrics

Six metrics that exist only when several agents work on a task: a DSH lead and
its teammates, subagents, a planner and its executor. They come from
`python -m agent_cap.metrics report` (section "Multi-agent", and the line
comparing with the single agent on the same tasks) and `subagents` (per agent).
Each follows prior work and says something about the machine.

| # | Metric | What it measures | What people learn | Prior work |
|---|---|---|---|---|
| 1 | **Agents alive vs agents in a model call** (time-averaged per task; share of alive time not in a call) | An agent is alive, and its context must be kept, from its first request to its last. Memory follows alive agents, compute follows agents in a call | How many contexts a team keeps on the GPU for each one it actually computes with: the gap is memory a team holds that a single agent does not | [12] caches of stalled agents idle in GPU memory; [13] agents' KV is evicted shortly before their next turn |
| 2 | **KV held while waiting on other agents** (share of the team's KV memory-time) | Memory held by agents blocked on other agents (a lead in `wait_agent`, a planner waiting for its executor) | The memory cost of coordination itself, which a single agent never pays | [12]; [4] keeping suspended KV costs 41% of serving goodput |
| 3 | **GPU work spent on coordination** (prompt tokens computed plus tokens generated in spawning, waiting, delegating and merging calls, over all) | How much of the team's GPU work goes into managing the team rather than the task | Whether coordination is a small tax or a large share of what the machine computes | [16] multi-agent overhead on tool-heavy tasks; [8] at equal token budgets a single agent matches the team |
| 4 | **Call time with two or more agents in flight** | When the engine can batch the team's agents together | Whether the team's parallelism reaches the GPU, or its agents take turns | [7] sibling agent requests rarely overlap in production |
| 5 | **Subagents' first prompt already cached**, and tokens computed for it | How much of a teammate's first prompt (task spec, system prompt) the engine holds from the others, and how much it computes again | How much of the team's extra context is shared rather than duplicated | [6] collective KV sharing cuts per-agent KV up to 17.5x; [13] |
| 6 | **Speedup per memory**: (single agent's time per task / the team's) / (the team's KV memory-time per task / the single agent's) | What the team's parallelism buys in task time for each unit of extra GPU memory it holds | Whether going multi-agent is a good trade on a fixed machine (above 1: faster than it is memory-hungry) | [16]; [11] report accuracy together with cost |

The sections below give the claim these metrics test, the definitions, and how
they relate to the engine's own counters.

### The claim

**On one machine serving one model, a multi-agent harness costs the machine
capacity through memory, not compute. Its agents hold more KV cache than a
single agent does, much of it while waiting on tools and on each other. That,
not GPU compute, limits how many tasks the machine can run at once.** The
harness is worth it on that machine only if its accuracy gain pays for the
capacity it takes.

A multi-agent harness differs from a single agent on the machine in three ways:

1. **More contexts.** Each agent keeps its own context in the KV cache. A shared
   prefix (the same task spec, the same system prompt) is cached once, so k
   agents cost less than k times one.
2. **Waiting on each other.** A single agent only waits on tools. In a
   multi-agent harness, agents also wait on other agents (a lead on its
   teammates, a planner on its executor). Their contexts stay resident all the
   while, with nothing computed.
3. **Requests that can batch.** Agents working at the same time send requests
   the engine can batch, which uses the GPU better. That only happens if their
   requests actually overlap.

Why this claim:

* **The premise holds for agents in general.** Agents spend most of their time
  outside the model [1] [2] [3]. Each call re-reads a growing transcript:
  AgentCARD's executor reads about 200 times more input tokens than the planner
  emits (Appendix B.3). Those tokens are KV cache that must stay resident
  between calls, or be recomputed.
* **Recent work shows the costs separately, on other workloads:**
  * keeping a waiting agent's KV cache costs serving capacity, and dropping it
    costs recomputation [4]; in multi-agent applications, caches of agents
    stalled on long function calls sit idle in GPU memory, and contention
    evicts critical agents' caches [12];
  * cache pressure can collapse serving [5];
  * capping the cache raises the energy per completed agent task [10];
  * multi-agent workloads strain KV storage, and sharing context across agents
    relieves it [6];
  * in production, sibling agent requests rarely overlap [7].

  Nobody has measured, on the same tasks and the same machine, what switching
  from a single agent to a multi-agent harness does to it, nor how much KV is
  held while agents wait on each other rather than on tools.
* **It can fail.** If throughput stops growing because compute is saturated, or
  while both memory and compute have room, the claim is wrong, and the sweep
  says so.

**Two kinds of workload.**

* **Tool-heavy tasks (NL2Repo).** The GPU computes little, and the KV cache is
  held mostly while agents wait. This is where the claim should show most
  clearly.
* **Reasoning-heavy tasks (IMO-AnswerBench).** Agents spend their time in long
  generations and their tools return quickly, so the engine stays busy and
  little KV is held while waiting. MFU is low here too, because decoding is
  bound by memory bandwidth, not compute, so judge idleness by the engine busy
  fraction.

The contrast between the two shows how much of the multi-agent cost comes from
waiting.

### The test

Run the same tasks as a single agent and as a team, on the same engine, at
increasing concurrency, and record the engine's `/metrics` during every run:

```bash
MODEL=Qwen/Qwen3.8-27B-FP8 BASE_URL=http://localhost:30000/v1 GPUS=2 PEAK_TFLOPS=1979 \
TASK_NAMES=<16 tasks> CONCURRENCIES="1 2 4 8 16" bash scripts/sweep_concurrency.sh
```

**Engine flags.** Start vLLM with `--enable-prompt-tokens-details` (cached
tokens) and, where the version has it, `--enable-mfu-metrics` (FLOPs).
`PEAK_TFLOPS` is the GPU's dense peak at the GEMM precision: H100 SXM 1979 for
FP8, 989 for BF16.

**What the script runs.** Every configuration at every concurrency, with
`--engine-metrics`, then `python -m agent_cap.metrics sweep --plot`. That
writes:

* `results/harbor/sweep-<stamp>.csv` and `.json`;
* the figure `sweep-<stamp>.png` (needs `pip install matplotlib`, or the `viz` extra).

The commands, for single jobs and for runs started by other scripts:

```bash
# the evidence for one job, against the single agent on the same tasks
python -m agent_cap.metrics report --results results/harbor/<team job>/results.jsonl \
  --baseline results/harbor/<single-agent job>/results.jsonl --gpus 2 --peak-tflops 1979

# record the engine's /metrics next to a job started by another script; stop with Ctrl-C
python -m agent_cap.metrics sample --url http://localhost:30000 --out results/harbor/<job>/engine_metrics.jsonl

# summarise a sweep, and redraw its figure
python -m agent_cap.metrics sweep --results results/harbor/sweep-*-c*-<stamp>/results.jsonl --gpus 2 --plot
python -m agent_cap.metrics plot --sweep results/harbor/sweep-<stamp>.json
```

### The evidence

| # | Evidence | Measured by | Supports the claim if | Refutes it if |
|---|---|---|---|---|
| 1 | Compute is idle | MFU, engine busy fraction, request duty (GAR) | MFU stays well below 50% at every concurrency | MFU approaches its practical peak (about 50% or more) |
| 2 | Memory fills first | at the saturation point: KV-cache usage p95, preemptions per task; across concurrency: engine prefix-cache hit rate, recomputed prefill per solved task | throughput stops growing where KV usage reaches about 90% or preemptions start, while MFU is still low; hit rate falls and recomputed prefill rises with concurrency | throughput stops growing with KV usage well below 90% and no preemptions |
| 3 | The multi-agent harness needs more KV | KV demand per task against the single agent's; its share held while waiting on tools and on other agents, per agent; parallelism; peak KV demand against the engine's KV capacity | the multi-agent KV demand per task is higher, a visible part is held while agents wait on each other, and it saturates at a lower concurrency | its KV demand per task is no higher than the single agent's |
| C | Conclusion | tasks per GPU-hour and GPU-hours per solved task against concurrency, single agent and multi-agent | the multi-agent curve flattens earlier: the machine runs fewer tasks at once; the harness is worth it only where its accuracy gain outweighs that [8] [9] [11] | |

The sweep's verdict per configuration applies these rules at the **saturation
point**, the lowest concurrency whose tasks per GPU-hour reach 90% of the best:

* **memory-bound:** KV p95 ≥ 0.9 or preemptions, with MFU < 0.5 (without MFU:
  the engine is idle part of the time);
* **compute-bound:** MFU ≥ 0.5 without full memory;
* **bound elsewhere:** neither;
* **not saturated:** throughput still grows at the highest concurrency run.

The thresholds are choices, printed with the numbers so they can be checked.

**If the claim fails.**

* **Bound elsewhere** points at the host: tools, sandbox CPU and memory. On the
  host side, memory, not CPU, limits how many coding agents run at once [2].
* **Compute-bound** means batching more requests per step is the lever, not
  memory.

Either outcome is worth reporting.

### The figure

`sweep --plot` draws one panel per step of the argument:

| Panel | Shows | What to look for |
|---|---|---|
| (a) Throughput | Tasks per GPU-hour against concurrency, one line per configuration; the saturation point circled with its verdict | Where each line flattens; the team flattening at a lower concurrency |
| (b) Memory fills, compute stays idle | KV-cache usage p95 (solid) and MFU (dashed) against concurrency, on one percentage axis | KV reaching the 90% line where (a) flattens, while MFU stays low |
| (c) Who holds the KV cache, and while doing what | KV demand per task for each configuration (at its lowest concurrency), split by agent; plain while in a model call, `////` while waiting on tools, `xxxx` while waiting on other agents | The multi-agent bar being longer, and how much of it is `xxxx`: memory held only because agents wait on each other |
| (d) Cost per solved task | GPU-hours per solved task against concurrency | The team's floor being higher, unless its accuracy gain closes the gap |

### How each agent uses the GPU

```bash
python -m agent_cap.metrics subagents --results results/harbor/<job>/results.jsonl [--task <task id>]
```

This shows, for each agent of a multi-agent task (subagents, a lead and its
teammates, a planner and its executor), what it does on the machine. It writes
`subagents.json`, `subagents.png` (per agent, averaged over the tasks in which
it appears) and `timeline_<trial>.png` (one task; by default the one with the
most agents).

| Column | Meaning |
|---|---|
| in calls | Seconds per task with one of the agent's model requests in flight |
| wait tools | Seconds between its requests after it called a tool other than a coordination tool |
| wait agents | Seconds between its requests after it called a coordination tool (`wait_agent`, `spawn_teammate`, `send_message`, `Task`, ...) or no tool, i.e. handed the work to another agent |
| GPU s (est) | Estimated GPU time: while `n` requests of the job are in flight on the engine, each is credited `1/n` of the time. A model of sharing, not a measurement |
| GPU share | The agent's part of all estimated GPU time |
| batched | Mean number of requests in flight on the engine during the agent's calls (1 = it ran alone) |
| prefill tok, decode tok | Prompt tokens computed (not served from the prefix cache), and tokens generated |
| KV share | The agent's part of all KV demand (context tokens × time kept) |

The timeline draws, on one time axis from the agent's start:

* **Calls and waits:** a lane per agent. Each call is split into prefill (to the
  first token, dark) and decode (light); waits on tools are `////`, waits on
  other agents `xxxx`.
* **KV cache:** the KV cache each agent needs kept, stacked.
* **Requests in flight:** the number of this task's requests in flight on the
  engine.

What to read from it:

* how long the lead holds its context while its teammates work;
* whether teammates call the model at the same time (requests in flight above
  1), so the engine can batch them;
* which agent's context dominates the memory.

**Tool names.** Waits are classified from the tools a request called:

* DSH logs them;
* CAPAgent records them;
* DSH runs exported earlier get them from the session logs when re-exported
  (`python -m agent_cap.harbor export`).

Without tool names, a wait counts as waiting on other agents while another
agent of the task has a model request in flight.

### The metrics

| Metric | Unit | Definition | Source |
|---|---|---|---|
| Request duty (GAR) | ratio | Share of a task's duration with at least one of its model requests in flight (`requests_s / e2e_latency_s`, summed over tasks). An upper bound on how busy the GPU is for the task | `results.jsonl` |
| Engine busy fraction | ratio | Share of engine samples with at least one request running | `engine_metrics.jsonl` |
| MFU | ratio | Achieved FLOPs per GPU per second (`vllm:estimated_flops_per_gpu`) divided by the GPU's peak (`--peak-tflops`) | `engine_metrics.jsonl` |
| KV-cache usage, mean and p95 | ratio | `vllm:kv_cache_usage_perc` over samples with a request running: the share of KV blocks held by running requests. Cached prefixes of waiting agents are evictable and do not count | `engine_metrics.jsonl` |
| Time with KV cache ≥ 95% full | ratio | Share of those samples with usage ≥ 0.95 | `engine_metrics.jsonl` |
| Preemptions per task | count | Increase of `vllm:num_preemptions` over the run, divided by tasks: requests pushed out of the batch for lack of KV memory | `engine_metrics.jsonl` |
| Prefix-cache hit rate (engine) | ratio | Increase of `vllm:prefix_cache_hits` over that of `vllm:prefix_cache_queries`, in tokens | `engine_metrics.jsonl` |
| Recomputed prefill per solved task | tokens | Prompt tokens processed minus those served from cache, divided by solved tasks: context the engine computed again | `engine_metrics.jsonl` |
| KV demand per task | token-s (GB-s with `--kv-bytes-per-token`) | For each agent (role) of the task: its context after a request (input + output tokens) times the time until its next request starts; for its last request, the request's own duration. Summed over agents. This is what the task needs kept to avoid recomputation, not what vLLM allocated | `results.jsonl` |
| KV demand held while waiting on tools | ratio | The part of KV demand between a request's end and the agent's next request, after the request called a tool other than a coordination tool | `results.jsonl` |
| KV demand held while waiting on other agents | ratio | The part of KV demand after a request that called a coordination tool (`wait_agent`, `spawn_teammate`, `Task`, ...) or no tool: the agent handed work to another agent (a lead waiting on its teammates, a planner on its executor). Zero for a single agent. Without recorded tool names: while another agent of the task has a model request in flight | `results.jsonl` |
| Peak KV demand / capacity | ratio | Highest total KV demand of all tasks in flight at once, over the engine's KV capacity (`num_gpu_blocks × block_size` from `vllm:cache_config_info`), and the share of time above it | both |
| GPU time | s | Time during which at least one task's agent ran: the union of Harbor's agent-execution intervals (`agentcard.agent_execution`). Image builds and the verifier are left out. Without agent times, the TEAS job wall time | `results.jsonl` |
| Tasks, and solved tasks, per GPU-hour | 1/GPU-h | Tasks (solved tasks) divided by `GPU time × GPUs / 3600` | `results.jsonl` |
| GPU-hours per solved task | GPU-h | `GPU time × GPUs / 3600 / solved tasks` | `results.jsonl` |
| Context still cached after a wait | ratio | For consecutive requests of one agent: `min(cached tokens, previous prompt) / previous prompt`, summed over waits; by wait length (<10s, 10s-1min, 1-5min, >5min) and by what the agent waited on. The previous prompt is a prefix of the next one, so this is the share of the agent's context the engine kept. Context compaction makes it look lower | `results.jsonl` (cached tokens: vLLM `--enable-prompt-tokens-details`) |
| Context recomputed after waits | tokens/task | `previous prompt − kept`, summed over waits | `results.jsonl` |
| Subagents' first prompt already cached | ratio | Cached tokens over prompt tokens of the first request of every agent but the task's first: what it found cached from the others | `results.jsonl` |
| Agents alive, agents in a model call | agents | Per task with several agents: sum over agents of (last request end − first request start), and of time with one of its requests in flight, each divided by the task's span; averaged over tasks by time | `results.jsonl` |
| GPU work spent on coordination | ratio | `(prompt − cached) + generated` tokens of coordinating requests over all requests. A request coordinates if it calls a coordination tool (`spawn_teammate`, `wait_agent`, `send_message`, `Task`, ...), comes from a coordinating role (planner, supervisor, lead, orchestrator), or calls no tool from an agent that delegates | `results.jsonl` |
| Call time with 2+ agents in flight | ratio | Time with at least two of the task's requests in flight, over time with at least one | `results.jsonl` |
| Speedup per memory | ratio | `(single agent's agent time per task / team's) / (team's KV memory-time per task / single agent's)`, on the same tasks | two `results.jsonl` |
| Parallelism | requests | `Σ latency_s / Σ requests_s`: how many of a task's requests are in flight at once while any is. 1.0 for a single agent; above 1.0 only if agents call the model at the same time, which is when the engine can batch them [7] | `results.jsonl` |

Notes:

* **Comparable runs.** Use the same task set for every run, with at least as
  many tasks as the highest concurrency. Optionally reset the prefix cache
  between runs (`RESET_PREFIX_CACHE=1`, vLLM dev mode), so that one run's cache
  does not help the next.
* **Request times and roles.** For DSH behind `--meter`, the proxy's request
  times and tokens are used, and the roles come from DSH's own entries for the
  same requests.
* **Kernel-level profiling** ([appendix](#appendix-gpu-kernel-level-profiling-deferred))
  is not needed here.

### References

1. C. Chang et al. *From LLM Inference to Agentic Workloads: Characterization and Implications for Serving Systems.* [arXiv:2608.15127](https://arxiv.org/abs/2608.15127), Aug 2026. Non-LLM components dominate latency in 5 of 10 agentic applications.
2. Y. Zheng et al. *AgentCgroup: Understanding and Controlling OS Resources of AI Agents.* [arXiv:2602.09345](https://arxiv.org/abs/2602.09345), Feb 2026. OS-level execution takes 55-60% of coding-agent task latency; memory, not CPU, is the concurrency bottleneck on the host.
3. K. Zhu et al. *TraceLab: Characterizing Coding Agent Workloads for LLM Serving.* [arXiv:2606.30560](https://arxiv.org/abs/2606.30560), Jun 2026. Long autonomous loops, long contexts with short outputs, high but imperfect prefix-cache hit rates.
4. M. Choi, A. Joshi. *Adaptive KV Retention for LLM Agents at Human-Approval Timescales.* [arXiv:2608.30830](https://arxiv.org/abs/2608.30830), Aug 2026. Keeping suspended KV state can cut active-serving goodput by 41%; evicting it makes resuming nearly 10x slower.
5. C. Lu, B. Zhou, Y. Lin, D. Ustiugov. *When Cache Pressure Becomes a Trap: Metastability in Agent Serving.* [arXiv:2611.02543](https://arxiv.org/abs/2611.02543), Nov 2026. Surges can trigger metastable failure in prefill-decode disaggregated engines.
6. Z. Bian et al. *TokenDance: Scaling Multi-Agent LLM Serving via Collective KV Cache Sharing.* [arXiv:2604.03143](https://arxiv.org/abs/2604.03143), Apr 2026. Sharing KV across agents serves up to 2.7x more concurrent agents and cuts per-agent KV storage up to 17.5x.
7. Y. Zheng et al. *Semantics, Workflows, and Infrastructure: Understanding Agent Serving at Production Scale.* [arXiv:2609.34432](https://arxiv.org/abs/2609.34432), Sep 2026. 11.7 million requests on over 10k GPUs; rare execution overlap among sibling requests.
8. D. Tran, D. Kiela. *Single-Agent LLMs Outperform Multi-Agent Systems on Multi-Hop Reasoning Under Equal Thinking Token Budgets.* [arXiv:2604.02460](https://arxiv.org/abs/2604.02460), Apr 2026.
9. D. Panigrahy et al. *Energy per Successful Goal: Goal-Level Energy Accounting for Agentic AI Systems.* [arXiv:2605.22883](https://arxiv.org/abs/2605.22883), May 2026. Charge every attempt to its goal; failed attempts cost about a full attempt each.
10. S. Abkin et al. *Understanding the Energy Cost of Quantized Agents on Shared GPUs.* [arXiv:2610.41672](https://arxiv.org/abs/2610.41672), Oct 2026. Capping the cache raises energy per verified completion by 34% with 16 agents.
11. S. Kapoor, B. Stroebl, Z. S. Siegel, N. Nadgir, A. Narayanan. *AI Agents That Matter.* TMLR 2025, [arXiv:2407.01502](https://arxiv.org/abs/2407.01502). Report accuracy together with cost.
12. Z. Bian et al. *TokenCake: A KV-Cache-centric Serving Framework for LLM-based Multi-Agent Applications.* EuroSys 2027, [arXiv:2510.18586](https://arxiv.org/abs/2510.18586). Caches of agents stalled on long function calls idle in GPU memory; contention evicts critical agents' caches; up to 47.06% lower end-to-end latency in memory-constrained settings.
13. Z. Pan et al. *KVFlow: Efficient Prefix Caching for Accelerating LLM-Based Multi-Agent Workflows.* NeurIPS 2025, [arXiv:2507.07400](https://arxiv.org/abs/2507.07400). LRU eviction often discards agents' KV caches shortly before their reuse; up to 1.83x (single workflow) and 2.19x (many concurrent workflows) speedup over SGLang.
14. R. Abhyankar et al. *InferCept: Efficient Intercept Support for Augmented Large Language Model Inference.* ICML 2024, [arXiv:2402.01869](https://arxiv.org/abs/2402.01869). Interceptions (tool calls) waste GPU resources; recomputing already computed contexts takes 37-40% of model forwarding time; 1.6-2x serving throughput.
15. Y. Ji. *Context Engineering for AI Agents: Lessons from Building Manus.* [Manus blog](https://manus.im/blog/Context-Engineering-for-AI-Agents-Lessons-from-Building-Manus), July 2025. KV-cache hit rate is the most important metric of a production agent; input:output tokens around 100:1.
16. Y. Kim et al. *Towards a Science of Scaling Agent Systems.* [arXiv:2512.08296](https://arxiv.org/abs/2512.08296), Dec 2025 (v3 Apr 2026). Multi-agent performance depends on coordination, model capability and the task; tool-heavy tasks appear to incur multi-agent overhead.

---

## Appendix: GPU Kernel-Level Profiling (Deferred)

Deferred: the multi-agent metrics of [§5](#5-multi-agent-metrics) do not use
kernel traces. This appendix documents `agent_cap.profiling` for later use.

Produced by `agent_cap.profiling` when a run profiles a self-hosted vLLM engine
(how to run it: [profiling.md](profiling.md)). These numbers say where the
engine's GPU time went for each task: how much the GPU computed for the task,
for which role, in which phase, and in which kind of kernel. API models have no
GPU numbers.

### What is measured

A task is a sequence of model requests with tool calls in between. Every request
has two phases on the GPU:

* **prefill**: the engine reads the whole prompt (system prompt, history, tool
  outputs) and computes the first token;
* **decode**: it produces the remaining output tokens, one engine step per token.

While the agent runs a tool, the engine does nothing for this task.

```
task window (window_s)
|<------------------------------------------------------------------------------>|
   planner request         tool calls         executor request          tool calls
   |<----------->|                            |<---------------->|
   start  |   end                             start   |        end
        first token                                 first token
   [prefill][decode]                          [prefill][decode ]
GPU ████    █ █ █ █                            ██████   █ █ █ █ █
                    <-- GPU idle for this task -->
```

A **kernel** is one GPU computation, for example one matrix multiplication in
one layer. One engine step runs hundreds of kernels. The profiler records when
each kernel started and ended, and on which GPU. Each kernel is then assigned to
the request that was in flight at its midpoint, and to that request's phase:
**prefill** if the kernel ran before the request's first token arrived,
**decode** if after. If several requests were in flight (the engine batched
them), the kernel's time is split evenly between them.

### Units

| Unit | Meaning |
|---|---|
| **s (wall)** | Clock time. |
| **GPU-s** | Kernel time added up over GPUs (device-seconds). With TP=2, one second of kernels on both GPUs is 2 GPU-s. This is the unit a price per GPU-hour applies to. On one GPU, kernels on different CUDA streams can overlap, so GPU-s can slightly exceed the wall time they cover. |

### Profiling modes: which numbers to use

| | Task mode | Rolling mode |
|---|---|---|
| How to run | `--profile-kernels torch --profile-scope task`, `--concurrency 1` | `scripts/run_harbor_profiled_k8s.sh` (default), `--concurrency 4` |
| What is recorded | every engine step of every task | a sample: one window of 10 engine steps every 7 minutes, shared by all tasks running at that moment |
| `window_s` | the trial, from `/start_profile` to `/stop_profile` | the task's first request start to its last request end |
| GPU-s values (`kernel_time_s`, `by_*`) | complete | only the sampled steps: far below the real totals. A task that was not in flight during any sample has 0 |
| `gpu_busy_s`, `gpu_idle_s` | real busy and idle time | not usable: "idle" is mostly time that was not sampled |
| Shares (`by_category`, `by_phase`, `by_role` divided by `kernel_time_s`; `top_kernels[].share`) | exact | estimates from the sampled steps, across the whole job |
| `shared_s` | 0 for a single agent; above 0 when teammates run in parallel | large: requests of 4 concurrent tasks are batched together, so per-task and per-role splits are approximate |

In rolling mode, report shares (for example "GEMM is 60% of GPU time",
"prefill is 30% of the executor's GPU time"), not absolute seconds.

### Per task: `results.jsonl` → `agentcard.kernels`

One block per task that overlaps the traces in time.

| Field | Unit | Meaning |
|---|---|---|
| `window_s` | s (wall) | Length of the task (see the modes table for which window). |
| `requests_s` | s (wall) | Time within the task during which at least one model request was in flight; overlapping requests count once. Includes requests to API models. `window_s - requests_s` is time spent outside model requests: tool calls and the agent's own logic. |
| `gpu_busy_s` | s (wall) | Time within `window_s` during which at least one kernel ran on at least one GPU. |
| `gpu_idle_s` | s (wall) | `window_s - gpu_busy_s`. |
| `kernel_time_s` | GPU-s | Total duration of the kernels assigned to this task's requests, added up over GPUs. Kernels in the window but outside every request are not included (see `outside_requests_s`). |
| `by_phase.prefill` | GPU-s | Part of `kernel_time_s` that ran before the request's first token. |
| `by_phase.decode` | GPU-s | Part of `kernel_time_s` that ran after the first token. |
| `by_phase.unknown` | GPU-s | Part of `kernel_time_s` from requests with no first-token time (not streamed). Present only when non-zero. |
| `by_category.<category>` | GPU-s | Part of `kernel_time_s` in each kind of kernel; see [Kernel categories](#kernel-categories). |
| `by_role.<role>.requests` | count | Model requests this role made in the task, including ones that ran no kernels (e.g. to an API model). |
| `by_role.<role>.kernel_time_s` | GPU-s | Part of `kernel_time_s` from this role's requests. |
| `by_role.<role>.prefill_s`, `.decode_s`, `.unknown_s` | GPU-s | That role's kernel time by phase (`unknown_s` only when non-zero). |
| `by_role.<role>.by_category` | GPU-s | That role's kernel time by category. |
| `shared_s` | GPU-s | Part of `kernel_time_s` from kernels that ran while several requests were in flight and were split between them. 0 when requests never overlap. |
| `outside_requests_s` | GPU-s | Kernel time inside the task window while none of the task's requests was in flight. Normally close to 0. |
| `backend` | | `torch` or `nsys`: which traces the numbers come from. |
| `request_timing` | | Where request times came from. `turn_stats`: the row's own times (CAPAgent, or the metering proxy for Harbor's agents). `meter-proxy`: the proxy's times, paired with the harness's own entries (DSH with `--meter`). |

How they add up (why: [Derivation](#derivation-how-each-number-is-computed)):

* `by_phase.prefill + by_phase.decode + by_phase.unknown = kernel_time_s`
* the values in `by_category` add up to `kernel_time_s`
* the roles' `kernel_time_s` add up to `kernel_time_s`; for each role,
  `prefill_s + decode_s + unknown_s = kernel_time_s`
* `gpu_busy_s + gpu_idle_s = window_s`
* task mode, one GPU: `kernel_time_s + outside_requests_s ≈ gpu_busy_s`; with
  TP=N, about N times `gpu_busy_s`

### Per request: `turn_stats[*]`

Each model request of a profiled task gets:

| Field | Unit | Meaning |
|---|---|---|
| `gpu_kernel_s` | GPU-s | Kernel time assigned to this request |
| `gpu_prefill_s` | GPU-s | Of which before the first token |
| `gpu_decode_s` | GPU-s | Of which after the first token |

They are written to the row's `turn_stats[*]`. For DSH behind `--meter`, those
are DSH's own entries, each paired with the proxy's record of the same request
(same input and output tokens, nearest start time). A proxy record that could not
be paired gets them in `agentcard.meter.turn_stats[*]` instead.

Compare them with the request's wall-clock fields: `ttft_s` (time to first
token as the client saw it, including queueing and network) and `decode_s`
(first token to last). A `gpu_prefill_s` far below `ttft_s` means the request
mostly waited.

### Per task: `results.jsonl` → `agentcard.kernel_window` (task mode)

The profiling window the trial opened:

| Field | Meaning |
|---|---|
| `label` | The trial name, also sent as vLLM's `profile_prefix` (the trace file name starts with it) |
| `url`, `engine`, `backend` | The engine and the profiler it was started with |
| `start_body` | The JSON sent with `/start_profile` (`profile_prefix`, `max_iterations`) |
| `start_ms`, `end_ms` | When the window was opened, and when closing it began (Unix ms) |
| `flushed_ms` | When `/stop_profile` returned, after the engine wrote its trace |
| `started`, `stopped` | Whether the two calls succeeded |
| `errors` | What went wrong, e.g. `HTTP 404` when the engine has no profiler |
| `recovered_stale_window` | A window left open earlier was closed first (`/start_profile` returned 409) |

### Per job: `kernels_summary.json`

| Field | Unit | Meaning |
|---|---|---|
| `kernel_time_s` | GPU-s | All kernels in all traces (unlike the per-task field, which counts only the task's requests) |
| `attributed_s` | GPU-s | Of which assigned to some request |
| `outside_requests_s` | GPU-s | Of which inside some task's window but during none of its requests |
| `outside_windows_s` | GPU-s | Of which outside every task's window |
| `shared_s` | GPU-s | Of `attributed_s`, kernels split between overlapping requests (full duration) |
| `by_category` | GPU-s | All kernels by category, assigned or not |
| `by_phase`, `by_role` | GPU-s | As per task, added up over all tasks |
| `top_kernels[]` | | The 15 kernels with the most total time: `name`, `category`, `count` (launches), `time_s` (GPU-s), `share` (of `kernel_time_s`) |
| `devices` | | GPU ids seen in the traces, e.g. `[0, 1]` for TP=2 |
| `rows`, `rows_profiled` | count | Tasks in `results.jsonl`, and how many overlap the traces in time and got a `kernels` block (in rolling mode, a task can be counted and still have 0 kernel time) |
| `traces[]` | | One entry per trace file: `source`, `backend`, `clock` (`utc` or `relative`), `kernels` (count), `offset_ms`, `in_request_fraction`, `searched`, and `plateau_ms` when searched; see [Can the numbers be trusted?](#can-the-numbers-be-trusted) |
| `warnings` | | Trace files that could not be read |

`kernel_time_s = attributed_s + outside_requests_s + outside_windows_s`.

### Derivation: how each number is computed

This section gives the formulas behind every field above (as implemented in
`agent_cap/profiling/attribute.py`) and shows why the totals add up.

#### Notation

| Symbol | Meaning |
|---|---|
| $k$ | A kernel. $s_k$, $e_k$: its start and end, after clock alignment. $\tau_k = e_k - s_k$: its duration. $m_k = (s_k + e_k)/2$: its midpoint. $c_k$: its category. |
| $r$ | A model request. $a_r$: its start (`start_ms`). $b_r = a_r + \text{latency}_r$: its end. $f_r = a_r + \text{ttft}_r$: its first token (undefined if the request has no TTFT). $\rho_r$: its role. |
| $R_i$ | The requests of task $i$. |
| $W_i = [w_i^-, w_i^+]$ | Task $i$'s window. |
| $A(t)$ | The requests in flight at time $t$, from all tasks: $A(t) = \{ r : a_r \le t \le b_r \}$. |
| $n_k$ | How many requests were in flight at kernel $k$'s midpoint: $n_k = \lvert A(m_k) \rvert$. |
| $v_k$ | How many task windows contain $m_k$. |
| $\lVert X \rVert$ | Total length of a set of time intervals $X$, overlaps counted once. |

#### Step 1: assign each kernel to requests and a phase

A kernel's time goes to the requests in flight at its midpoint, in equal parts:

```math
x_{k,r} =
\begin{cases}
\tau_k / n_k & \text{if } r \in A(m_k) \\
0 & \text{otherwise}
\end{cases}
\qquad\Rightarrow\qquad
\sum_r x_{k,r} = \tau_k \quad \text{whenever } n_k \ge 1
```

Its phase, for request $r$:

```math
\varphi(k, r) =
\begin{cases}
\text{unknown} & \text{if } r \text{ has no first-token time} \\
\text{prefill} & \text{if } m_k < f_r \\
\text{decode} & \text{if } m_k \ge f_r
\end{cases}
```

#### Step 2: per request (`turn_stats[*]`)

```math
\begin{aligned}
\texttt{gpu\_kernel\_s}(r) &= G_r = \sum_k x_{k,r} \\
\texttt{gpu\_prefill\_s}(r) &= \sum_{k:\ \varphi(k,r) = \text{prefill}} x_{k,r} \\
\texttt{gpu\_decode\_s}(r) &= \sum_{k:\ \varphi(k,r) = \text{decode}} x_{k,r}
\end{aligned}
```

#### Step 3: per task $i$ (`agentcard.kernels`)

GPU-seconds, built from the per-request numbers:

```math
\begin{aligned}
\texttt{kernel\_time\_s} &= T_i = \sum_{r \in R_i} G_r \\
\texttt{by\_phase}[p] &= \sum_{r \in R_i} \ \sum_{k:\ \varphi(k,r) = p} x_{k,r} \\
\texttt{by\_category}[c] &= \sum_{r \in R_i} \ \sum_{k:\ c_k = c} x_{k,r} \\
\texttt{by\_role}[\rho].\texttt{kernel\_time\_s} &= \sum_{r \in R_i,\ \rho_r = \rho} G_r \\
\texttt{shared\_s} &= \sum_{r \in R_i} \ \sum_{k:\ n_k \ge 2} x_{k,r} \\
\texttt{outside\_requests\_s} &= \sum_{k:\ n_k = 0,\ m_k \in W_i} \tau_k / v_k
\end{aligned}
```

Wall-clock seconds, from the union of all kernel intervals
$B = \bigcup_k [s_k, e_k]$ (all GPUs together):

```math
\begin{aligned}
\texttt{window\_s} &= w_i^+ - w_i^- \\
\texttt{gpu\_busy\_s} &= \lVert B \cap W_i \rVert \\
\texttt{gpu\_idle\_s} &= \texttt{window\_s} - \texttt{gpu\_busy\_s} \\
\texttt{requests\_s} &= \Big\lVert \bigcup_{r \in R_i} [a_r, b_r] \Big\rVert
\end{aligned}
```

#### Step 4: per job (`kernels_summary.json`)

Every kernel counts here, assigned or not:

```math
\begin{aligned}
\texttt{kernel\_time\_s} &= \sum_k \tau_k \\
\texttt{attributed\_s} &= \sum_{k:\ n_k \ge 1} \tau_k \\
\texttt{shared\_s} &= \sum_{k:\ n_k \ge 2} \tau_k \\
\texttt{outside\_requests\_s} &= \sum_{k:\ n_k = 0,\ v_k \ge 1} \tau_k \\
\texttt{outside\_windows\_s} &= \sum_{k:\ n_k = 0,\ v_k = 0} \tau_k \\
\texttt{by\_category}[c] &= \sum_{k:\ c_k = c} \tau_k \\
\texttt{top\_kernels[].share} &= \frac{\sum_{k \text{ with that name}} \tau_k}{\sum_k \tau_k}
\end{aligned}
```

#### Why the totals add up

1. **Phases, categories and roles each split the task's time exactly.** Every
   $x_{k,r}$ has exactly one phase, every kernel exactly one category, and every
   request exactly one role. Summing $G_r$ over phases, over categories, or over
   roles therefore regroups the same terms, so each breakdown adds up to $T_i$.
   For a role, $\texttt{prefill\_s} + \texttt{decode\_s} + \texttt{unknown\_s}$
   equals its $\texttt{kernel\_time\_s}$ for the same reason.
2. **No kernel time is lost or counted twice when it is split.** By Step 1,
   $\sum_r x_{k,r} = \tau_k$. Every request belongs to exactly one task, so
   $\sum_i T_i$ equals the job's `attributed_s`. Likewise, a kernel outside
   requests is split over the $v_k$ windows that contain it, so the tasks'
   `outside_requests_s` add up to the job's.
3. **Each kernel lands in exactly one job bucket.** A kernel either had a
   request in flight ($n_k \ge 1$), or none but lay in a task window
   ($n_k = 0, v_k \ge 1$), or neither ($n_k = v_k = 0$). Hence:

   ```math
   \texttt{kernel\_time\_s} = \texttt{attributed\_s} + \texttt{outside\_requests\_s} + \texttt{outside\_windows\_s}
   ```

4. **Busy and idle add up to the window** by the definition of `gpu_idle_s`.
5. **GPU-seconds against wall seconds.** On one GPU, kernels rarely overlap in
   time, so the kernels inside $W_i$ satisfy
   $\sum \tau_k \approx \lVert B \cap W_i \rVert$. In task mode only task $i$
   runs during $W_i$, and those kernels are exactly the ones counted in $T_i$
   or in `outside_requests_s`. This gives
   $T_i + \texttt{outside\_requests\_s} \approx \texttt{gpu\_busy\_s}$. With
   TP=N, every engine step runs the same kernels on N GPUs at the same time, so
   the sum is about N times `gpu_busy_s`.

#### A worked case

One request: 100 ms long, TTFT 10 ms, nothing else in flight ($n_k = 1$).

* **Prefill.** A 2 ms GEMM and a 1 ms attention kernel run 1 to 4 ms after the
  start. Their midpoints are before 10 ms, so they are prefill: 3 GPU-ms.
* **Decode.** One step every 5 ms from 11 ms on, while a step still fits before
  98 ms: 18 steps. Each step is a 1 ms GEMM and a 0.5 ms norm, so decode is
  $18 \times 1.5 = 27$ GPU-ms.
* **Totals.** $G_r = 30$ GPU-ms. `by_category` is GEMM $2 + 18 = 20$,
  attention 1, norm $18 \times 0.5 = 9$, which also adds up to 30.

Now let a second request (another teammate) be in flight during one 1 ms
kernel. Then $n_k = 2$: each request gets 0.5 GPU-ms, each task's `shared_s`
grows by 0.5, and the job's `shared_s` by the full 1.

#### Clock alignment

Kernel times come from the engine's clock, request times from the client's. Each
trace is shifted by an offset $\Delta$ before Step 1. Write $B_0$ for the trace's
busy intervals before shifting, and $U = \bigcup_r [a_r, b_r]$ for all requests
of all tasks. The fit of an offset is the fraction of kernel time that lands
inside requests:

```math
F(\Delta) = \frac{\lVert (B_0 + \Delta) \cap U \rVert}{\lVert B_0 \rVert}
```

1. If the trace has an absolute clock and $F(0) \ge 0.98$, then $\Delta = 0$.
2. Otherwise search $\Delta \in [-S, S]$, with $S = 5$ s (`--search-ms`). For a
   trace with a relative clock, the search is centred on the offset that puts
   the first kernel at the first request's start.
   1. **Coarse grid.** Steps of $h = \max(1\,\text{ms},\ 2S/2000)$.
   2. **Refine.** Around the best grid point, with steps of
      $\max(0.05\,\text{ms},\ h/20)$.
   3. **Plateau.** Kernels never fill a request completely, so a whole interval
      $P$ of offsets reaches the same best fit. Find its edges by stepping
      outwards by $h$ and then bisecting to 0.05 ms.
3. Take the middle of that interval, $\Delta^* = (\min P + \max P)/2$. If
   every kernel ran inside its own request, the true offset is somewhere in
   $P$, and the middle is the choice whose worst-case error
   ($\lvert P \rvert / 2$) is smallest. $\Delta^*$ is used if
   $F(\Delta^*) > F(0) + 0.01$, or if the clock is relative; otherwise
   $\Delta = 0$.

The summary reports `offset_ms` $= \Delta$, `in_request_fraction` $= F(\Delta)$
and `plateau_ms` $= [\min P, \max P]$.

#### Rolling mode: what the samples estimate

Let $S$ be the sampled kernels: those recorded during the rolling windows. The
share of category $c$ in the samples is

```math
\hat p_c = \frac{\sum_{k \in S,\ c_k = c} \tau_k}{\sum_{k \in S} \tau_k}
```

It estimates the share over every kernel of the job,
$p_c = \sum_{k:\ c_k = c} \tau_k \,/\, \sum_k \tau_k$, provided the sampled
steps are representative. They are taken at fixed times (every 7 minutes),
independent of what the tasks are doing. The same holds for phase and role
shares.

The absolute sums cover only a fraction of all engine steps, and that fraction
is not recorded. They are therefore not estimates of the job's real GPU time.

### Kernel categories

Each kernel goes into the first category whose pattern matches its name
(`CATEGORY_RULES` in `agent_cap/profiling/kernels.py`). There are 13.

| Category | What the kernels do | Typical names (vLLM) | What makes it grow |
|---|---|---|---|
| `gemm` | Matrix multiplications with the model's weights: QKV and output projections, MLP, LM head | `sm90_xmma_gemm_*`, `nvjet_*`, `cutlass_*gemm*`, `marlin*` | Tokens processed and model size. Usually the largest category |
| `attention` | Attention over the context (queries against the KV cache) | `flash_fwd*`, `FlashAttnFwdSm90`, `flashinfer::BatchPrefill*` / `BatchDecode*`, `paged_attention*` | Context length: long prompts in prefill, a long KV cache in decode |
| `comm` | Communication between GPUs for tensor or expert parallelism | `ncclDevKernel_AllReduce*`, `cross_device_reduce*` | Only with TP/EP > 1. A large share means more GPUs than the model needs |
| `moe` | Mixture-of-experts routing and expert matrix multiplications | `fused_moe_kernel`, `topkGatingSoftmax`, `moe_align_block_size` | MoE models only |
| `kv_cache` | Writing each new token's keys and values into the KV cache | `reshape_and_cache_flash_kernel` | Tokens processed |
| `norm` | RMSNorm / LayerNorm | `fused_add_rms_norm_kernel` | Tokens processed; small |
| `activation` | MLP activation (SiLU, GELU) | `act_and_mul_kernel` | Tokens processed; small |
| `rope` | Rotary position embedding | `rotary_embedding_kernel` | Tokens processed; small |
| `sampling` | Turning the last layer's output into the next token: softmax, top-k/top-p | `TopKTopPSamplingFromProbKernel`, `*softmax*` | Decode steps |
| `elementwise` | Other small PyTorch kernels, and kernels generated by `torch.compile` | `vectorized_elementwise_kernel`, `triton_poi_fused_*`, `triton_red_fused_*` | With `torch.compile`, part of the norm and activation work is fused into these |
| `memcpy` | GPU memory copies | | |
| `memset` | GPU memory fills | | |
| `other` | Names no rule matches | | Look them up in `top_kernels` and add a rule |

### Ratios worth computing

| Ratio | Meaning | Mode |
|---|---|---|
| `by_category.<c> / kernel_time_s` | share of GPU time in that kind of kernel | both |
| `by_phase.prefill / kernel_time_s` | how prefill-heavy the work is; grows with long contexts and many short turns | both |
| `by_role.<r>.kernel_time_s / kernel_time_s` | which role uses the GPU | both |
| `gpu_busy_s / window_s` | how much of the task's duration the GPU computed for it | task |
| `1 - requests_s / window_s` | share of the task spent outside model requests (tools, agent logic) | both (wall-clock only) |
| `1 - kernel_time_s / requests_s` (TP=1) | share of request time with no kernel running: queueing, network, gaps between decode steps | task |
| `kernel_time_s / 3600 × price per GPU-hour` | GPU cost of the computation itself; a GPU reserved for the task costs `window_s × GPUs / 3600 × price` regardless | task |

### Example: one task in task mode

Plan-execute on one GPU (illustrative numbers):

```json
"kernels": {
  "backend": "torch", "request_timing": "turn_stats",
  "window_s": 41.2, "requests_s": 12.1, "gpu_busy_s": 9.8, "gpu_idle_s": 31.4,
  "kernel_time_s": 9.7,
  "by_phase": {"prefill": 2.9, "decode": 6.8},
  "by_category": {"gemm": 6.1, "attention": 1.6, "kv_cache": 0.3, "sampling": 0.3, "norm": 0.7, "activation": 0.5, "rope": 0.2},
  "by_role": {
    "planner":  {"requests": 1, "kernel_time_s": 0.9, "prefill_s": 0.1, "decode_s": 0.8,
                 "by_category": {"gemm": 0.6, "attention": 0.1, "kv_cache": 0.02, "sampling": 0.05, "norm": 0.08, "activation": 0.04, "rope": 0.01}},
    "executor": {"requests": 14, "kernel_time_s": 8.8, "prefill_s": 2.8, "decode_s": 6.0,
                 "by_category": {"gemm": 5.5, "attention": 1.5, "kv_cache": 0.28, "sampling": 0.25, "norm": 0.62, "activation": 0.46, "rope": 0.19}}
  },
  "shared_s": 0.0, "outside_requests_s": 0.1
}
```

* The task took 41.2 s. The GPU computed for it during 9.8 s (24%); the other
  31.4 s it was free for other work.
* Model requests covered 12.1 s; for the remaining 29.1 s (71%) the agent was
  running tools or its own logic.
* During those 12.1 s of requests the GPU computed for 9.7 s; the other 2.4 s
  (20%) were queueing, network and gaps between decode steps. The remaining
  0.1 s of GPU work fell outside requests.
* The executor used 8.8 of the 9.7 GPU-s (91%): a cheaper planner would save
  little GPU time; a cheaper executor would.
* 70% of the GPU time is decode, and GEMM is 63% of all GPU time: the work scales
  with output tokens and model size more than with context length (attention 16%).
* `shared_s` is 0 (requests never overlapped) and `outside_requests_s` is 0.1:
  the attribution is clean.

### Can the numbers be trusted?

| Check | Where | Good | If not |
|---|---|---|---|
| Kernels line up with requests | `kernels_summary.json` → `traces[].in_request_fraction` | close to 1.0 (above about 0.95) | Clocks are off or something else ran on the GPU: per-request and per-role numbers are wrong |
| Clock offset | `traces[].offset_ms`, `searched`, `plateau_ms` | `searched: false`, offset 0 | The engine's and the client's clocks differed by `offset_ms`. `plateau_ms` is the range of offsets that fit equally well; its width is the uncertainty |
| Overlap | `shared_s / kernel_time_s` | 0, or small | Per-role and per-request numbers are approximate (kernels split evenly) |
| Stray GPU work | `outside_requests_s` | close to 0 | Another process used the GPU, or the window included other work |
| First-token times | `by_phase.unknown` | absent | Some requests were not streamed; enable streaming to split prefill from decode |
| Readable traces | `warnings` | empty | A trace file was skipped |
