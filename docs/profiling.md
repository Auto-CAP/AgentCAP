# Kernel-level profiling

AgentCAP can record the GPU kernels a self-hosted inference engine (vLLM, or
SGLang with the torch profiler) runs for each task, and assign them to the
task's model requests. For each task it then reports how long the GPU computed
for it and how long it sat idle (while the agent ran tools), and splits the GPU
time by role (planner, executor, teammates, ...), by phase (prefill, decode)
and by kind of kernel (matrix multiplication, attention, communication, ...).
[Metrics](#metrics) defines every number.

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

What the added fields mean: [Metrics](#metrics).

## Metrics

### The picture

A task is a sequence of model requests with tool calls in between. Every
request has two phases on the GPU: **prefill**, where the engine reads the whole
prompt (system prompt, history, tool outputs) and computes the first token, and
**decode**, where it produces the remaining output tokens one at a time. While
the agent runs a tool, the engine has nothing to do for this task.

```
task window (window_s): from the trial's /start_profile to its /stop_profile
|<------------------------------------------------------------------------------>|
   planner request         tool calls         executor request          tool calls
   |<----------->|                            |<---------------->|
   start  |   end                             start   |        end
        first token                                 first token
   [prefill][decode]                          [prefill][decode ]
GPU ████    █ █ █ █                            ██████   █ █ █ █ █
                    <-- GPU idle for this task -->
```

A **kernel** is one GPU computation, for example one matrix multiplication of
one layer. Producing one token takes hundreds of kernels. The trace records
when each kernel started and ended on which GPU. AgentCAP assigns every kernel
to the request that was in flight when it ran, and to that request's phase:
prefill if it ran before the first token arrived, decode after.

Two units appear below:

* **s (wall)**: clock time.
* **GPU-s**: kernel time added up over GPUs. One second of kernels on each of 4
  tensor-parallel GPUs is 4 GPU-s. GPU-s is what a GPU-hour price applies to.
  On one GPU, kernels on different CUDA streams can overlap, so GPU-s can be
  slightly larger than the wall time they cover.

### Per task: `agentcard.kernels`

One block per task (row of `results.jsonl`) that ran while a profiling window
was open.

| Field | Unit | Definition |
|---|---|---|
| `window_s` | s (wall) | Length of the task. From the trial's `/start_profile` to its `/stop_profile` (see `agentcard.kernel_window`). Without a recorded window (`--profile-scope job`), from the first request's start to the last request's end. |
| `requests_s` | s (wall) | Time within the task during which at least one model request was in flight. Overlapping requests count once. Includes requests to API models (unless `attribute --models` restricts them). `window_s - requests_s` is time spent outside model requests: tool calls and the agent's own logic. |
| `gpu_busy_s` | s (wall) | Time within `window_s` during which at least one kernel ran on at least one GPU. |
| `gpu_idle_s` | s (wall) | `window_s - gpu_busy_s`. |
| `kernel_time_s` | GPU-s | Total duration of the kernels assigned to this task's requests, added up over GPUs. Kernels inside the window but outside every request are not included (see `outside_requests_s`). |
| `by_phase.prefill` | GPU-s | Part of `kernel_time_s` that ran before the request's first token. |
| `by_phase.decode` | GPU-s | Part of `kernel_time_s` that ran after the first token. |
| `by_phase.unknown` | GPU-s | Part of `kernel_time_s` from requests with no first-token time (not streamed). Present only when non-zero. |
| `by_category.<category>` | GPU-s | Part of `kernel_time_s` spent in each kind of kernel; see [Kernel categories](#kernel-categories). |
| `by_role.<role>.requests` | count | Model requests made by this role in this task (also requests that ran no kernels, e.g. to an API model). |
| `by_role.<role>.kernel_time_s` | GPU-s | Part of `kernel_time_s` from this role's requests. |
| `by_role.<role>.prefill_s`, `.decode_s`, `.unknown_s` | GPU-s | That role's kernel time by phase (`unknown_s` only when non-zero). |
| `by_role.<role>.by_category` | GPU-s | That role's kernel time by category. |
| `shared_s` | GPU-s | Part of `kernel_time_s` that came from kernels running while several requests were in flight at once (parallel teammates, concurrent tasks). The engine batched those requests together, so each such kernel was split evenly between them. 0 when requests never overlap. |
| `outside_requests_s` | GPU-s | Kernel time inside the task window but while none of the task's requests was in flight. Normally close to 0. |
| `backend` | | `torch` or `nsys`: which traces the numbers come from. |
| `request_timing` | | Where request times came from. `turn_stats`: the row's own request times (CAPAgent on the host, or the metering proxy for Harbor's agents). `meter-proxy`: the proxy's times paired with the harness's own entries (DSH). |

How the numbers add up:

* `by_phase.prefill + by_phase.decode + by_phase.unknown = kernel_time_s`
* the values in `by_category` add up to `kernel_time_s`
* the roles' `kernel_time_s` add up to `kernel_time_s`, and for each role
  `prefill_s + decode_s + unknown_s = kernel_time_s`
* `gpu_busy_s + gpu_idle_s = window_s`
* on one GPU, `kernel_time_s + outside_requests_s ≈ gpu_busy_s`; with N
  tensor-parallel GPUs, about N times `gpu_busy_s`

Ratios worth computing from them:

| Ratio | Meaning |
|---|---|
| `gpu_busy_s / window_s` | how much of the task's duration the GPU was computing for it |
| `1 - requests_s / window_s` | share of the task spent outside model requests (tools, agent logic) |
| `1 - kernel_time_s / requests_s` (one GPU) | share of request time with no kernel running for the task: queueing, network, tokenisation, gaps between decode steps |
| `by_phase.prefill / kernel_time_s` | how prefill-heavy the task is; grows with long contexts and many short turns |
| `by_role.<role>.kernel_time_s / kernel_time_s` | which role uses the GPU |
| `kernel_time_s / 3600 × price per GPU-hour` | GPU cost of the computation itself. A GPU reserved for the task costs `window_s × GPUs` regardless; the difference is idle time |

### Kernel categories

Each kernel is put in the first category whose pattern matches its name
(`CATEGORY_RULES` in `agent_cap/profiling/kernels.py`).

| Category | What the kernels do | Typical names (vLLM) | What makes it grow |
|---|---|---|---|
| `gemm` | Matrix multiplications with the model's weights: QKV and output projections, MLP, LM head | `sm90_xmma_gemm_*`, `nvjet_*`, `cutlass_*gemm*`, `marlin*` | Number of tokens processed and model size. Usually the largest category |
| `attention` | Attention over the context (queries against the KV cache) | `flash_fwd*`, `FlashAttnFwdSm90`, `flashinfer::BatchPrefill*` / `BatchDecode*`, `paged_attention*` | Context length: long prompts in prefill, a long KV cache in decode |
| `comm` | Communication between GPUs for tensor or expert parallelism | `ncclDevKernel_AllReduce*`, `cross_device_reduce*` | Only with TP/EP > 1. A large share means more GPUs than the model needs |
| `moe` | Mixture-of-experts routing and expert matrix multiplications | `fused_moe_kernel`, `topkGatingSoftmax`, `moe_align_block_size` | MoE models only |
| `kv_cache` | Writing each new token's keys and values into the KV cache | `reshape_and_cache_flash_kernel` | Number of tokens |
| `norm` | RMSNorm / LayerNorm | `fused_add_rms_norm_kernel` | Number of tokens; small |
| `activation` | MLP activation (SiLU, GELU) | `act_and_mul_kernel` | Number of tokens; small |
| `rope` | Rotary position embedding | `rotary_embedding_kernel` | Number of tokens; small |
| `sampling` | Turning the last layer's output into the next token: softmax, top-k/top-p | `TopKTopPSamplingFromProbKernel`, `*softmax*` | Number of decode steps |
| `elementwise` | Other small PyTorch kernels, and kernels generated by `torch.compile` | `vectorized_elementwise_kernel`, `triton_poi_fused_*`, `triton_red_fused_*` | With `torch.compile`, part of the norm/activation work is fused into these |
| `memcpy`, `memset` | GPU memory copies and fills | | |
| `other` | Names no rule matches | | Look them up in `top_kernels` in `kernels_summary.json` and add a rule |

### Per request: `turn_stats`

Each `turn_stats` entry (one model request) that ran while a window was open
gets:

| Field | Unit | Definition |
|---|---|---|
| `gpu_kernel_s` | GPU-s | Kernel time assigned to this request |
| `gpu_prefill_s` | GPU-s | Of which before the first token |
| `gpu_decode_s` | GPU-s | Of which after the first token |

Compare them with the request's existing wall-clock fields: `ttft_s` (time to
first token as the client saw it, including queueing and network) and
`decode_s` (first to last token). `gpu_prefill_s` far below `ttft_s` means the
request mostly waited.

### Per task: `agentcard.kernel_window`

The profiling window the trial opened (`--profile-scope task`):

| Field | Meaning |
|---|---|
| `label` | the trial name, also sent as vLLM's `profile_prefix` |
| `url`, `engine`, `backend` | the engine and the profiler it was started with |
| `start_body` | the JSON sent with `/start_profile` (`profile_prefix`, `max_iterations`) |
| `start_ms`, `end_ms` | when the window was opened and when closing it began (Unix ms) |
| `flushed_ms` | when `/stop_profile` returned, after the engine wrote its trace |
| `started`, `stopped` | whether the two calls succeeded |
| `errors` | what went wrong, e.g. `HTTP 404` when the engine has no profiler |
| `recovered_stale_window` | a window left open earlier was closed first (`/start_profile` returned 409) |

### Per job: `kernels_summary.json`

| Field | Unit | Definition |
|---|---|---|
| `kernel_time_s` | GPU-s | All kernels in all traces |
| `attributed_s` | GPU-s | Of which assigned to a request |
| `outside_requests_s` | GPU-s | Of which inside some task window but during no request |
| `outside_windows_s` | GPU-s | Of which outside every task window |
| `shared_s` | GPU-s | Of `attributed_s`, kernels split between overlapping requests (full duration) |
| `by_category` | GPU-s | All kernels by category, attributed or not |
| `by_phase`, `by_role` | GPU-s | As in the rows, added up over all tasks |
| `top_kernels` | | The 15 kernels with the most total time: `name`, `category`, `count` (launches), `time_s` (GPU-s), `share` (of `kernel_time_s`) |
| `devices` | | GPU ids seen in the traces |
| `rows`, `rows_profiled` | count | Rows in `results.jsonl`, and how many got a `kernels` block |
| `traces[]` | | One entry per trace file: `source`, `backend`, `clock` (`utc` or `relative`), `kernels` (count), `offset_ms`, `in_request_fraction`, `searched`, and `plateau_ms` when searched (see below) |
| `warnings` | | Trace files that could not be read |

`kernel_time_s = attributed_s + outside_requests_s + outside_windows_s`.

### Reading a row: an example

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
* During those 12.1 s of requests the GPU computed for 9.7 s (`kernel_time_s`
  on one GPU); the other 2.4 s (20%) were queueing, network and gaps between
  decode steps. The remaining 0.1 s of GPU work fell outside requests.
* The executor used 8.8 of the 9.7 GPU-s (91%): a cheaper planner would save
  little GPU time; a cheaper executor would.
* 70% of the kernel time is decode, and GEMM is 63% of all kernel time: the
  work scales with output tokens and model size more than with context length
  (attention 16%).
* `shared_s` is 0 (requests never overlapped) and `outside_requests_s` is 0.1:
  the attribution is clean.

### Can the numbers be trusted?

| Check | Where | Good | If not |
|---|---|---|---|
| Kernels line up with requests | `traces[].in_request_fraction` | close to 1.0 (above about 0.95) | clocks are off or something else ran on the GPU: per-request and per-role numbers are wrong |
| Clock offset | `traces[].offset_ms`, `searched`, `plateau_ms` | `searched: false`, offset 0 | the engine's and client's clocks differed by `offset_ms`. `plateau_ms` is the range of offsets that fit equally well; its width is the uncertainty |
| Overlap | `shared_s / kernel_time_s` | 0, or small | per-role and per-request numbers are approximate (kernels split evenly) |
| Stray GPU work | `outside_requests_s` | close to 0 | another process used the GPU, or the window included other work |
| First-token times | `by_phase.unknown` | absent | some requests were not streamed; enable streaming to split prefill from decode |
| Readable traces | `warnings` | empty | a trace file was skipped |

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
