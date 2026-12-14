# AgentCAP Benchmark & Profiling Metrics

Every Harbor benchmark run exported by AgentCAP (`python -m agent_cap.harbor run` / `export`, optionally with `agent_cap.profiling`) writes its outputs under `results/harbor/<job>/`.

## Output Files

| File | Scope | Contents |
|---|---|---|
| `metrics_<dataset>_<ts>.json` | Job | TEASBench aggregate summary: latency/throughput (`performance`), tokens/requests/tools (`agentic`), pass-all accuracy (`quality`), and hardware metadata |
| `results.jsonl` | Task | One JSON row per task: grading rewards, E2E latency, total and per-role token usage, per-request `turn_stats`, team spawn counts, and `agentcard.kernels` |
| `detailed-results_<dataset>_<ts>.jsonl` | Request | One JSON row per LLM request for TEASBench cost/latency analysis (prefill, decode, TPOT, throughput, tokens, tool calls) |
| `kernels_summary.json` | Job | Aggregate GPU kernel profiling summary: total/attributed/shared device-seconds, prefill vs. decode, 12 kernel categories, per-role breakdown, top 15 CUDA kernels, and per-trace clock alignment |
| `metadata_<dataset>_<ts>.json` | Job | TEASBench run metadata (dataset, model, timestamps, config) |
| `output-data_<dataset>_<ts>.jsonl` | Task | Per-task raw outputs and grading records for TEASBench |
| `traces/*.pt.trace.json.gz` | Window | Raw gzipped PyTorch Kineto CUDA traces (one per TP rank per profiling window) |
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

Produced by `agent_cap.profiling` (see [docs/profiling.md](profiling.md)). All `*_s` kernel times are **device-seconds** (summed across tensor-parallel ranks), while `window_s`, `gpu_busy_s`, `gpu_idle_s`, and `requests_s` are **wall-clock seconds**.

| Metric / Field | Scope | File & Key Path | Unit / Type | Description |
|---|---|---|---|---|
| `backends`, `devices` | Job | `kernels_summary.json` → `backends`, `devices` | `list` | Profiler backend (`torch` / `nsys`) and GPU device IDs (e.g. `[0, 1]` for `TP=2`) |
| `rows_profiled` / `rows` | Job | `kernels_summary.json` → `rows_profiled`, `rows` | `int` | Tasks overlapping at least one kernel trace / total tasks |
| `kernel_time_s` | Job / Task | `kernels_summary.json` → `kernel_time_s`; `results.jsonl` → `agentcard.kernels.kernel_time_s` | `device-s` | Total GPU kernel execution time summed across all devices |
| `attributed_s` | Job | `kernels_summary.json` → `attributed_s` | `device-s` | GPU kernel time matched to in-flight LLM requests |
| `shared_s` | Job / Task | `kernels_summary.json` → `shared_s`; `results.jsonl` → `agentcard.kernels.shared_s` | `device-s` | Kernel time executed while >1 request was concurrently batched (split evenly across active requests) |
| `outside_requests_s`, `outside_windows_s` | Job / Task | `kernels_summary.json`; `results.jsonl` → `agentcard.kernels.outside_requests_s` | `device-s` | Kernel time inside task windows but outside requests / outside all task windows |
| `window_s`, `gpu_busy_s`, `gpu_idle_s`, `requests_s` | Task | `results.jsonl` → `agentcard.kernels.*` | `wall-s` | Task window length, wall time any GPU ran a kernel, idle time (`window_s - gpu_busy_s`), and union of active request intervals |
| `by_phase` (`prefill`, `decode`, `unknown`) | Job / Task | `kernels_summary.json` → `by_phase`; `results.jsonl` → `agentcard.kernels.by_phase` | `device-s` | GPU kernel time split by prefill (`t < start + ttft`) vs. decode (`t >= start + ttft`) |
| `by_category` | Job / Task / Role | `kernels_summary.json` → `by_category`; `results.jsonl` → `agentcard.kernels.by_category` | `device-s` | GPU kernel time across 12 categories: `gemm`, `attention`, `comm`, `moe`, `kv_cache`, `norm`, `activation`, `rope`, `sampling`, `elementwise`, `memcpy`, `memset`, `other` |
| `by_role` | Job / Task | `kernels_summary.json` → `by_role.<role>`; `results.jsonl` → `agentcard.kernels.by_role.<role>` | `dict` | Per-role `requests`, `kernel_time_s`, `prefill_s`, `decode_s`, and `by_category` |
| `top_kernels` | Job | `kernels_summary.json` → `top_kernels[*]` | `list[dict]` | Top 15 CUDA kernels by total time: `name`, `category`, `count`, `time_s`, `share` |
| `traces` | Job | `kernels_summary.json` → `traces[*]` | `list[dict]` | Per-trace diagnostics: `source`, `backend`, `clock` (`utc`/`relative`), `kernels`, `offset_ms`, `in_request_fraction`, `searched` |
| `gpu_kernel_s`, `gpu_prefill_s`, `gpu_decode_s` | Request | `results.jsonl` → `agentcard.meter.turn_stats[*]` | `device-s` | Attributed GPU kernel time (total, prefill, decode) for each individual LLM request |

> **Note on rolling-window sampling (`scripts/run_harbor_profiled_k8s.sh`):** When running full concurrent multi-task benchmarks with periodic bounded windows (e.g., 10 engine steps every 7 minutes), relative breakdowns (`by_category` %, `by_phase` %, `by_role` %, `top_kernels` %) reflect an unbiased sample across the entire benchmark lifecycle, while absolute `kernel_time_s` / `gpu_busy_s` represent the sampled totals rather than 100%-duty-cycle wall time.
