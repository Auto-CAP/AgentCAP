# AgentCAP Benchmark & Profiling Metrics

Every Harbor benchmark run exported by AgentCAP (`python -m agent_cap.harbor run` / `export`, optionally with `agent_cap.profiling`) writes its outputs under `results/harbor/<job>/`.

## Output Files

| File | Scope | Contents |
|---|---|---|
| `metrics_<dataset>_<ts>.json` | Job | TEASBench aggregate summary: latency/throughput (`performance`), tokens/requests/tools (`agentic`), pass-all accuracy (`quality`), and hardware metadata |
| `results.jsonl` | Task | One JSON row per task: grading rewards, E2E latency, total and per-role token usage, per-request `turn_stats`, team spawn counts, and, when profiled, `agentcard.kernels` ([§5](#5-gpu-kernel-level-profiling)) |
| `detailed-results_<dataset>_<ts>.jsonl` | Request | One JSON row per LLM request for TEASBench cost/latency analysis (prefill, decode, TPOT, throughput, tokens, tool calls) |
| `insights.json` | Job | The five multi-agent hardware metrics, optionally against a single-agent baseline ([§6](#6-multi-agent-hardware-metrics)) |
| `kernels_summary.json` | Job | GPU kernel profile of the whole job: total kernel time and how much of it was assigned to requests, splits by phase, kernel category and role, the top 15 kernels, and per-trace clock alignment ([§5](#5-gpu-kernel-level-profiling)) |
| `metadata_<dataset>_<ts>.json` | Job | TEASBench run metadata (dataset, model, timestamps, config) |
| `output-data_<dataset>_<ts>.jsonl` | Task | Per-task raw outputs and grading records for TEASBench |
| `traces/*.pt.trace.json.gz` | Window | Raw PyTorch profiler traces copied from the engine, one per GPU per profiling window; the input of `python -m agent_cap.profiling attribute` |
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

## 5. GPU Kernel-Level Profiling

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

---

## 6. Multi-Agent Hardware Metrics

Five numbers that connect what an agent team does to what the hardware has to
provide. They follow one story, told by recent work: each step is a published
finding, the AgentCAP metric that measures it on your own workload, and the
hardware decision it informs. The papers each measure one piece, on their own
workloads. AgentCAP measures all five on the same tasks, for a single agent and
for a team, per role and per phase, from the engine's own kernel traces.

### The story

**1. An agent task keeps the GPU waiting.** An agent task is a session: many
model calls with tool calls in between. Non-LLM components dominate latency in
5 of 10 agentic applications [1]. For coding agents in containers, OS-level
execution (tool calls, container and agent initialisation) takes 55-60% of
end-to-end task latency [2]. Real coding-agent traces show long autonomous loops
and heavy-tailed tool calls [3].
*Measure:* **GPU duty cycle**, the share of the task during which the GPU
computes for it. *Decision:* how many tasks to put on one GPU (about
1 / duty cycle).

**2. Waiting is not free: the KV cache is the scarce resource.** Coding-agent
contexts are long and outputs short, with high but imperfect prefix-cache hit
rates [3]; Manus reports an input:output ratio around 100:1 and calls the
KV-cache hit rate the most important metric of a production agent [15]. Between
two calls, the request's KV cache is either kept or dropped. Keeping suspended
KV state can cut active-serving goodput by 41%; dropping it makes resuming
nearly 10x slower [4]. Under a burst, sessions and the prefix cache can feed
each other into metastable failure in prefill-decode disaggregated engines [5].
*Measure:* **prefix-cache hit rate per role**, with the input:output token
ratio. *Decision:* how much KV memory per GPU, whether to add a CPU-memory KV
tier, and admission control.

**3. A team multiplies contexts, and can share them.** Every agent of a team
keeps its own context, so a team holds several KV caches at once. Agents of one
team share much of their context: sharing KV cache collectively across agents
serves up to 2.7x more concurrent agents and cuts per-agent KV storage up to
17.5x [6]. Batching teammates together only helps if they actually run at the
same time. A two-week production trace of 11.7 million requests on over 10k GPUs
found rare execution overlap among sibling requests [7].
*Measure:* **parallelism** (how many of the task's requests are in flight at
once) and the **shared-batch fraction** of GPU time. *Decision:* whether to put
a team's agents on one engine, for shared prefixes and larger batches.

**4. Roles stress different hardware.** Prefill is compute-bound and decode is
memory-bandwidth-bound [14] [16]. Running prefill on GDDR-based accelerators and
decode on HBM-based GPUs gives up to 3.2x higher goodput and 4.8x higher goodput
per dollar [8]. Whether splitting pays depends on prefill provisioning and decode
memory bandwidth more than on the split itself [9], so the workload's phase mix
has to be measured.
*Measure:* **prefill share of GPU time per role**. *Decision:* which GPU serves
which role. This is the mixed deployments of AgentCARD.

**5. Is the team worth its hardware?** At equal thinking-token budgets, single
agents match or outperform multi-agent systems on multi-hop reasoning [10].
Multi-agent performance depends on coordination, model capability and the task,
and tool-heavy tasks appear to incur multi-agent overhead [11]. Cost has to be charged to
successful outcomes, failures included: each failed attempt adds about the
energy of a complete attempt, and the agentic-to-single-call ratio of energy per
successful goal ranges from 0.04x to 51.21x [12]. Savings per token can reverse
per completed task: with four agents whose requests fit in the cache, 4-bit
weights use 10-25% less energy than 8-bit, yet in live runs energy per verified
completion rises 49% [13].
*Measure:* **GPU-hours per solved task**, and the team's overhead over the
single agent on the same tasks. *Decision:* deploy the team only if it moves the
accuracy-cost frontier [17].

### The five metrics

| # | Metric | Formula (AgentCAP fields) | Unit | Task mode | Rolling mode | No traces |
|---|---|---|---|---|---|---|
| 1 | GPU duty cycle | `Σ gpu_busy_s / Σ window_s`; request duty `Σ requests_s / Σ e2e_latency_s` | ratio | yes | request duty only | request duty only |
| 2 | Prefix-cache hit rate, per role; input:output ratio | `Σ cached_tokens / Σ input_tokens`; `Σ input_tokens / Σ output_tokens` | ratio | yes | yes | yes |
| 3 | Prefill share of GPU time, per role | `Σ by_role.prefill_s / Σ by_role.kernel_time_s` | ratio | yes | estimate from samples | no |
| 4 | GPU-hours per solved task; team overhead | `wall time × GPUs / 3600 / passed tasks`; team GPU-hours per task / single − 1 | GPU-h | reserved and busy | reserved | reserved |
| 5 | Parallelism; shared-batch fraction | `Σ latency_s / Σ requests_s`; `Σ shared_s / Σ kernel_time_s` | requests; ratio | both | both (shared fraction from samples) | parallelism only |

Compute them for a team, against the single agent on the same tasks:

```bash
python -m agent_cap.profiling insights --results results/harbor/<team job>/results.jsonl \
  --baseline results/harbor/<single-agent job>/results.jsonl --gpus 2
```

This prints the five metrics, per role and against the baseline, and writes
`insights.json` beside `--results`. Job values are ratios of sums over tasks,
so long tasks weigh more, as they do on the hardware. `input_tokens` counts the
whole prompt, cached part included. vLLM reports cached tokens only when started
with `--enable-prompt-tokens-details`.

### Reading the numbers

1. **GPU duty cycle `d`.** About `1/d` such tasks fit on one GPU before it is
   busy all the time. This ignores batching gains and KV memory, which steps 2
   and 3 cover. Without traces, request duty is an upper bound.
2. **Hit rate and input:output ratio.** A role with a low hit rate and a high
   input:output ratio re-reads its context on every call. It gains most from
   more KV memory and a cache that knows the workflow.
3. **Parallelism.** A single agent is 1.0. If a team's parallelism stays near
   1.0, its agents take turns, as in the production trace [7], and gain nothing
   from batching. Well above 1.0, its extra tokens become larger batches, which
   pays back part of its overhead.
4. **Prefill share.** A prefill-heavy role (for example an executor reading long
   tool outputs) wants compute-dense hardware. A decode-heavy role (for example a
   planner writing plans) wants memory bandwidth, and can go where compute per
   byte is cheaper. Roles far apart are candidates for different hardware.
5. **GPU-hours per solved task.** Plot accuracy against GPU-hours per task, one
   point per configuration: single agent, team of 2, team of 4, mixed
   deployments. A configuration is worth its hardware only on the frontier.
   With power measured, energy per solved task replaces GPU-hours, as [12]
   recommends.

### References

Recent work (2026):

1. C. Chang et al. *From LLM Inference to Agentic Workloads: Characterization and Implications for Serving Systems.* [arXiv:2608.15127](https://arxiv.org/abs/2608.15127), Aug 2026.
2. Y. Zheng et al. *AgentCgroup: Understanding and Controlling OS Resources of AI Agents.* [arXiv:2602.09345](https://arxiv.org/abs/2602.09345), Feb 2026.
3. K. Zhu et al. *TraceLab: Characterizing Coding Agent Workloads for LLM Serving.* [arXiv:2606.30560](https://arxiv.org/abs/2606.30560), Jun 2026.
4. M. Choi, A. Joshi. *Adaptive KV Retention for LLM Agents at Human-Approval Timescales.* [arXiv:2608.30830](https://arxiv.org/abs/2608.30830), Aug 2026.
5. C. Lu, B. Zhou, Y. Lin, D. Ustiugov. *When Cache Pressure Becomes a Trap: Metastability in Agent Serving.* [arXiv:2611.02543](https://arxiv.org/abs/2611.02543), Nov 2026.
6. Z. Bian et al. *TokenDance: Scaling Multi-Agent LLM Serving via Collective KV Cache Sharing.* [arXiv:2604.03143](https://arxiv.org/abs/2604.03143), Apr 2026.
7. Y. Zheng et al. *Semantics, Workflows, and Infrastructure: Understanding Agent Serving at Production Scale.* [arXiv:2609.34432](https://arxiv.org/abs/2609.34432), Sep 2026.
8. Z. Wei et al. *HBM Is Not All You Need: Efficient Disaggregated LLM Serving across Memory-heterogeneous Accelerators.* [arXiv:2606.29986](https://arxiv.org/abs/2606.29986), Jun 2026.
9. R. Hadidi. *Should You Split Decode? Disaggregation Across Future Models and Accelerators.* [arXiv:2611.08299](https://arxiv.org/abs/2611.08299), Nov 2026.
10. D. Tran, D. Kiela. *Single-Agent LLMs Outperform Multi-Agent Systems on Multi-Hop Reasoning Under Equal Thinking Token Budgets.* [arXiv:2604.02460](https://arxiv.org/abs/2604.02460), Apr 2026.
11. Y. Kim et al. *Towards a Science of Scaling Agent Systems.* [arXiv:2512.08296](https://arxiv.org/abs/2512.08296), Dec 2025 (v3 Apr 2026).
12. D. Panigrahy et al. *Energy per Successful Goal: Goal-Level Energy Accounting for Agentic AI Systems.* [arXiv:2605.22883](https://arxiv.org/abs/2605.22883), May 2026.
13. S. Abkin et al. *Understanding the Energy Cost of Quantized Agents on Shared GPUs.* [arXiv:2610.41672](https://arxiv.org/abs/2610.41672), Oct 2026.

Background:

14. P. Patel et al. *Splitwise: Efficient Generative LLM Inference Using Phase Splitting.* ISCA 2024, [arXiv:2311.18677](https://arxiv.org/abs/2311.18677).
15. Y. Ji. *Context Engineering for AI Agents: Lessons from Building Manus.* [Manus blog](https://manus.im/blog/Context-Engineering-for-AI-Agents-Lessons-from-Building-Manus), July 2025.
16. S. Williams, A. Waterman, D. Patterson. *Roofline: An Insightful Visual Performance Model for Multicore Architectures.* Communications of the ACM, 2009.
17. S. Kapoor, B. Stroebl, Z. S. Siegel, N. Nadgir, A. Narayanan. *AI Agents That Matter.* TMLR 2025, [arXiv:2407.01502](https://arxiv.org/abs/2407.01502).
