# Kernel-level profiling

> **Deferred.** The multi-agent metrics ([metrics.md §5](metrics.md#5-multi-agent-metrics))
> do not use kernel traces. This page documents `agent_cap.profiling` for later use.

AgentCAP can record the GPU kernels a self-hosted inference engine (vLLM, or
SGLang with the torch profiler) runs for each task, and assign them to the
task's model requests. For each task it then reports how long the GPU computed
for it and how long it sat idle (while the agent ran tools), and splits the GPU
time by role (planner, executor, teammates, ...), by phase (prefill, decode)
and by kind of kernel (matrix multiplication, attention, communication, ...).
[metrics.md, appendix](metrics.md#appendix-gpu-kernel-level-profiling-deferred) defines every number.

API models have no kernels to record. In a team with mixed deployments, only the
roles served by the profiled engine get GPU numbers.

Three steps: start the engine with a profiler, run with profiling windows, and
attribute the kernels to tasks.

## 1. Start the engine with a profiler

```bash
python -m agent_cap.profiling wrap --backend torch --out traces -- \
  vllm serve Qwen/Qwen3.5-4B --port 30000 \
  --enable-auto-tool-choice --tool-call-parser qwen3_coder --reasoning-parser qwen3
```

`wrap` adds the profiler flags and runs the command. `--print` prints the
command without running it. The two backends:

| Backend | What `wrap` adds | Traces |
|---|---|---|
| `torch` | `--profiler-config '{"profiler": "torch", "torch_profiler_dir": "<out>", "torch_profiler_with_stack": false}'` | one Kineto trace per worker rank and window (`<prefix>_rank0.<id>.pt.trace.json.gz`), written when the window closes |
| `nsys` | `nsys profile --trace=cuda,nvtx --cuda-graph-trace=node --capture-range=cudaProfilerApi --capture-range-end=repeat ...`, `--profiler-config '{"profiler": "cuda"}'` and `VLLM_WORKER_MULTIPROC_METHOD=spawn` | `.nsys-rep` reports in `<out>`, possibly only once the engine exits |

Use `nsys` for lower overhead, and `torch` when Nsight Systems is not installed.
`--cuda-graph-trace=node` records the kernels inside CUDA graphs (decode) one at
a time; without it a graph shows up as a single launch. The flags follow
[vLLM's profiling guide](https://docs.vllm.ai/en/stable/contributing/profiling/)
(`--profiler-config` needs vLLM >= 0.13). For SGLang, `wrap --backend torch`
sets `SGLANG_TORCH_PROFILER_DIR`; nsys windows are wired up for vLLM only.

The native runner's `ModelServerManager` does the same when its `ServerConfig`
has `profiler="torch"` or `"nsys"`, and `profile_dir`.

## 2. Run with profiling windows

```bash
python -m agent_cap.harbor run --benchmark nl2repo --dataset datasets/nl2repo --task-names math-verify \
  --strategy plan-execute --model Qwen/Qwen3.5-4B --base-url http://localhost:30000/v1 \
  --profile-kernels torch --profile-traces traces
```

Each trial calls `POST /start_profile` on the engine before the agent starts,
and `POST /stop_profile` when it ends. The engine records only inside these
windows, so model loading and CUDA graph capture stay out of the trace. Each
window is saved as `<trial>/agent/kernel_window.json` and copied into the
result row as `agentcard.kernel_window`.

| Flag | Meaning |
|---|---|
| `--profile-kernels torch\|nsys` | turn profiling windows on; name the profiler the engine was started with |
| `--profile-url URL` | engine root (default: `--base-url` without `/v1`); needed when the team comes from `--role` |
| `--profile-scope task\|job` | `task` (default): one window per trial, needs `--concurrency 1`. `job`: one window around the whole job, for concurrent trials |
| `--profile-max-iterations N` | vLLM: record at most N engine steps per window, to bound trace size |
| `--profile-traces DIR` | where the engine writes traces, if this machine can read it; kernels are attributed right after the run |
| `--profile-engine vllm\|sglang` | engine type (default `vllm`) |

Every harness works. CAPAgent opens the windows itself. Other harnesses (DSH,
Codex, ...) go through the `agent_cap.harbor.metered` wrapper, which opens them
around the harness's own run. Per-request attribution needs exact request times,
so keep metering on (the default for Harbor's agents; with `--profile-kernels`,
also for DSH, whose own session logs have only whole milliseconds and often no
first-token time). With plain `harbor run`, pass the same setting as an agent kwarg:
`--ak profile=http://localhost:30000`, or
`--ak 'profile={"url": "http://localhost:30000", "max_iterations": 2000}'`.

A failed window never fails the trial. If the engine was not started with a
profiler, for example, `/start_profile` returns 404: the error is recorded in
`kernel_window.json` and the run goes on.

## 3. Attribute kernels to tasks

With `--profile-traces`, the run ends with this step. Otherwise, or for nsys
reports that only appear after the engine stops, run it yourself:

```bash
python -m agent_cap.profiling attribute --results results/harbor/<job>/results.jsonl --traces traces
```

It reads every trace under `--traces`:

* `*.pt.trace.json[.gz]`
* `*.sqlite`
* `*.nsys-rep`, exported with `nsys export --type sqlite` when `nsys` is on PATH

It adds `agentcard.kernels` to each profiled row, rewrites `results.jsonl`, and
writes `kernels_summary.json` beside it. It also works on `results.jsonl` from
the native runner (`python -m agent_cap.agents`): its `turn_stats` carry
`start_ms` and `role` too. Open windows there with
`python -m agent_cap.profiling start --url http://localhost:30000` and
`... stop`.

What the added fields mean: [metrics.md, appendix](metrics.md#appendix-gpu-kernel-level-profiling-deferred).

## Metrics

Every number in `agentcard.kernels`, `turn_stats` and `kernels_summary.json` is
defined in [metrics.md, appendix](metrics.md#appendix-gpu-kernel-level-profiling-deferred): what each
field measures, its unit (wall seconds or GPU-seconds), how the numbers add up,
what each kernel category is, which numbers to use with per-task windows versus
rolling sampling, and how to check that the attribution can be trusted.

## How attribution works

* **Requests.** Each `turn_stats` entry is one model request, with `start_ms`,
  `latency_s`, `ttft_s` and `role`. CAPAgent times its requests on the host;
  Harbor's agents are timed by the metering proxy. When a row carries both the
  harness's own entries and the proxy's (DSH with `--meter`), the proxy's times
  are used. Each proxy record is paired with the harness's entry for the same
  request (same input and output tokens, nearest start), so the harness's roles
  (`lead`, teammates) are kept. `request_timing` in the row says which was used.
* **Kernel to request.** A kernel belongs to the request whose
  `[start, start + latency]` contains the kernel's midpoint. Before
  `start + ttft` it counts as prefill, after it as decode.
* **Overlap.** When several requests are in flight at once (parallel
  teammates), the engine batches them together, and a trace cannot say which
  request a batched kernel served. The kernel's time is then split evenly
  between those requests and reported as `shared_s`.
* **Clocks.** Torch traces are absolute via `baseTimeNanoseconds`, nsys
  exports via `TARGET_INFO_SESSION_START_TIME`. Such a trace is used as it is
  when at least 98% of its kernel time falls inside requests. Otherwise, and for
  traces without an absolute clock, the offset that puts the most kernel time
  inside requests is searched (±5 s; `--search-ms`). Kernels rarely fill a
  request, so a range of offsets fits equally well (`plateau_ms`); its middle
  is used.

## Caveats

* **Profiling slows the engine.** Torch more than nsys. Do not take latency or
  throughput numbers from profiled runs: run the same job once without
  profiling for those.
* **Traces are large.** With `--cuda-graph-trace=node`, every decode step is
  hundreds of kernels. Use `--profile-max-iterations`, few tasks, or both.
  vLLM's `/stop_profile` waits for the trace flush, which can take minutes and
  counts towards the trial's agent time.
* **Overlapping requests are split approximately.** With `--profile-scope job`
  and `--concurrency > 1`, or with parallel teammates, kernels shared by
  several requests are split evenly between them (`shared_s`). Exact per-request
  numbers in that case need the engine's per-step batch composition (which
  requests, how many prefill/decode tokens); that is not implemented yet.
* **Permissions.** nsys CUDA tracing works without privileges. GPU hardware
  counters (Nsight Compute, DCGM profiling metrics) usually need admin rights
  (`NVreg_RestrictProfilingToAdminUsers=0`, or `SYS_ADMIN` in Kubernetes) and
  are not used here.
* **Not measured on real GPUs yet.** The attribution is tested with synthetic
  nsys exports and Kineto traces (`tests/test_profiling.py`). It is also tested
  end to end with Harbor against a fake engine that implements `/start_profile`
  and `/stop_profile` and writes traces at the times it served each request:
  single, plan-execute (with the engine clock 40 ms off), supervisor with a job
  window, and a DSH Agent Team. The reader's table and column names follow
  `nsys export --type sqlite`; check them against your Nsight Systems version
  if a report reads as empty.
