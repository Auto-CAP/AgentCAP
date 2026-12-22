# Multi-Agent Coding on One Serving Machine

One model on one machine (vLLM, e.g. Qwen3.8-27B-FP8 on 2×H100), running a
DSH coding team on NL2Repo.

## What we found

- Each teammate has its own context: a lead with N teammates holds up to N + 1.
- The lead calls `spawn_teammate`, then waits in `wait_agent` with its context still cached.
- Teammates alternate model calls with `bash`.

## New question: how much faster does a team finish on a faster GPU?

**Run the same tasks on two GPUs, e.g. H100 and H200. How much faster does a
multi-agent coding team finish on the faster one, and can the trace from one
GPU predict it?**

The answer tells whether a faster GPU is worth it for multi-agent coding, and
which part of it pays: compute (prefill) or HBM bandwidth (decode).

### Why it is new

- For a single coding agent, tools and containers take 55–60% of task time, not the GPU [1]; tool time sits directly on its critical path [2].
- Serving systems give priority to agents on the critical path [3] [4].
- The closest work, MAServeBench [5], replays multi-agent traces with the work held fixed and finds the critical path the way we do, from each step's latest-finishing predecessor. It compares accelerators only operator by operator; each of its end-to-end runs uses one accelerator, where a larger KV cache or a higher request limit raises throughput without making tasks meet their deadlines. It does not run the same tasks on two GPUs, predict one from the other, or measure serving on coding tasks.
- What is new here: how much faster a real multi-agent coding team finishes on a faster GPU, whether one GPU's trace predicts it (checked on the second GPU), and how the speedup splits into prefill (compute), decode (HBM bandwidth) and tools.

### Why a team is different

A single agent is one chain of steps: every model call delays the end of the
task. In a team, agents run in parallel, and only one chain decides when the
task ends: the **critical path**.

- A faster GPU only helps the model calls on the critical path. Calls off it
  finish earlier, but the task does not end sooner.
- Once the GPU is faster, another chain, one with more tool time, can become
  the critical path.

### Example

![Critical path of a lead and two teammates](figures/multi_agent_example.png)

*Made-up example: the lead spawns two teammates and waits for them.*

The critical path runs lead → teammate 2 → lead and takes 10 s: 6 s of model
calls (60%), 3 s of `bash`, 1 s to spawn teammate 2. Teammate 1 is not on it:
it reports 1 s before the lead needs it. On a GPU twice as fast, the calls
take 3 s and the rest still 4 s: 7 s, **1.43× faster**. No GPU can make it
faster than 4 s, **2.5×**.

### Metrics

| # | Metric | What it tells |
|---|---|---|
| 1 | Measured task speedup | The answer: how much faster the team finishes on GPU B |
| 2 | Call speedup, for prefill and for decode | How much faster GPU B itself runs this team's model calls |
| 3 | GPU share of the critical path | Why: how much of the task's time a GPU can shorten at all, and so the most any faster GPU can give |
| 4 | Predicted task speedup, and its error | Whether the critical path explains the speedup; if it does, GPUs you do not have can be predicted |

### How each metric is computed

From the model calls each run made, recorded in `results.jsonl`: which agent
made each call, when it started, produced its first token and ended, how many
tokens it read and wrote, and which tools it called.

The examples use the task in the figure as the run on GPU A (10 s). Suppose
GPU B runs every call twice as fast and finishes the same task in 7.2 s.

#### 1. Measured task speedup

Task time on GPU A ÷ task time on GPU B, summed over the tasks both runs did;
a task run several times counts with its mean. Task time is the agent's run in
Harbor, from start-up to wrap-up.

Example: 10 s ÷ 7.2 s = **1.39×**.

A few long tasks can decide a sum, so the commands also print the **typical
task**: the median of the speedups of single tasks. For example, when nine 10 s
tasks spend 20% of their time on the GPU and one 1,000 s task 90%, a GPU twice
as fast makes the sum 1.73× faster, but the typical task only 1.11×.

#### 2. Call speedup, for prefill and for decode

- Prefill: time to the first token ÷ the prompt tokens not already cached,
  summed over all calls: seconds per prompt token. On GPU A ÷ on GPU B.
- Decode: time after the first token ÷ the output tokens, summed over all
  calls: seconds per output token. On GPU A ÷ on GPU B.

Example: prefill 0.112 ms per prompt token on A, 0.056 on B: **2.0×**. Decode
4.37 ms per output token on A, 2.19 on B: **2.0×**.

#### 3. GPU share of the critical path

1. **Who waits on whom.** An agent's call follows its own previous call, after
   the tools that call ran. When the previous call handed work to others
   (`wait_agent`, `spawn_teammate`, ...), it follows the last call of each
   teammate that ended during the wait. A teammate's first call follows the
   call that spawned it.
2. **The critical path.** Walk back from the call that ends last, each time to
   the step that finished last before it.
3. **Its parts**, each ÷ the task time: prefill (model calls up to the first
   token), decode (after it), tools, hand-offs between agents, and the
   harness's start-up and wrap-up.

Example on GPU A: the critical path is lead → teammate 2 → lead. Of its 10 s,
prefill is 0.4 s (**4%**), decode 5.6 s (**56%**), `bash` 3 s (**30%**) and
the spawn of teammate 2 1 s (**10%**). The GPU's share is **60%**.

The rest is a ceiling: even if model calls took no time, the 4 s of `bash`
and spawn would remain, so no GPU can make this task more than 10 s ÷ 4 s =
**2.5×** faster. (`report` works the ceiling out with the replay of metric 4,
since without model calls another chain can become the critical path.)

#### 4. Predicted task speedup, and its error

Replay GPU A's trace with each call's prefill shortened by the prefill
speedup and its decode by the decode speedup (metric 2). Tools, hand-offs,
start-up and wrap-up keep their times, and who waits on whom stays the same;
the critical path can move to another chain.

- Predicted speedup = task time on GPU A ÷ task time in the replay.
- Error = predicted speedup ÷ measured speedup (metric 1) − 1. On a sum, tasks
  predicted too fast and too slow cancel out, so the typical size of the error
  of one task (the median) is printed next to it.

Example: the replay takes 7 s, so the predicted speedup is **1.43×**, against
1.39× measured: an error of **+2.9%**. The real GPU B lost 0.2 s the replay
does not see, e.g. calls crowding together.

The replay assumes calls run no slower in it than they did in the trace;
prefill time includes any time a call queued in the engine. Exact definitions:
[metrics.md §5](metrics.md#definitions).

### How to run it

1. Run the team on GPU A (e.g. H100) and on GPU B (e.g. H200): same tasks, same
   model, and **the same engine settings**. A different batch limit, prefill
   chunk size, context length or CUDA graph setting changes the speed of the
   calls too, and would be counted as the GPU's. There are two
   [matched pairs of deployments](#matched-pairs-h100-and-h200).
2. Compare the two runs:

   ```bash
   python -m agent_cap.metrics validate --results <GPU A job>/results.jsonl \
     --other <GPU B job>/results.jsonl
   ```

   It prints metrics 1, 2 and 4. `report` on GPU A's run prints metric 3 and the ceiling.

- **If prediction and measurement agree**, the critical path explains the
  team's speedup, and the replay can stand in for GPUs you do not have.
- **If they do not**, something the replay leaves out matters: calls crowding
  together on the faster GPU, or the team taking other paths.

Compare over many tasks: each run takes its own path through a task, so single
tasks differ by chance. Before GPU B is available, predict from GPU A alone,
with B's speed-ups from the spec sheet: e.g. `--prefill-factor 1
--decode-factor 1.43` for H100 → H200 (HBM bandwidth 3.35 → 4.8 TB/s, the same
compute).

### Matched pairs: H100 and H200

Two models, each with one file per GPU in `k8s/`. The two files of a pair have
the same engine, settings and KV pool size, so that the comparison measures
speed and not memory size.

| Model | Files | GPUs | Use it for |
| :--- | :--- | :--- | :--- |
| Qwen3.8-27B-FP8, vLLM | `serve_qwen38_27b_fp8_vllm_{h100x2,h200x2}_compare.yaml` | 2 | the main result: the model fits both GPUs easily |
| DeepSeek-V4.1-Flash-1214, SGLang | `serve_dsv41_flash_1214_sglang_{h100x4,h200x4}_compare.yaml` | 4 | a second, larger model; see the limits below |

1. Start both servers (the commands are at the top of the files). For DeepSeek
   start the H100 server first: the H200 server takes its KV pool size from it.
   The log of the second server lists what still differs between the two: check
   that nothing but the GPU affects speed.
2. Run the same tasks against both, one after the other. Qwen:

   ```bash
   MODEL=Qwen/Qwen3.8-27B-FP8 CONTEXT_WINDOW=262144 MAX_TOKENS=65536 TAG=qwen38-h100x2 \
     BASE_URL=http://localhost:30000/v1 bash scripts/queue_nl2repo_dsh.sh team2-full
   MODEL=Qwen/Qwen3.8-27B-FP8 CONTEXT_WINDOW=262144 MAX_TOKENS=65536 TAG=qwen38-h200x2 \
     BASE_URL=http://localhost:30001/v1 bash scripts/queue_nl2repo_dsh.sh team2-full
   ```

   DeepSeek:

   ```bash
   MODEL=deepseek-ai/DeepSeek-V4.1-Flash-1214 CONCURRENCY=2 TAG=dsv41-h100x4 \
     BASE_URL=http://localhost:30000/v1 bash scripts/queue_nl2repo_dsh.sh team2-full
   MODEL=deepseek-ai/DeepSeek-V4.1-Flash-1214 CONCURRENCY=2 TAG=dsv41-h200x4 \
     BASE_URL=http://localhost:30001/v1 bash scripts/queue_nl2repo_dsh.sh team2-full
   ```

   The DeepSeek servers run 6 requests at once: two teams of three agents. With
   more tasks at once, calls also wait for a place in the batch.
3. Compare the two `results.jsonl` with `validate`, as above.

With the KV pool left to the engine (`KV_POOL_BYTES` or `KV_POOL_FROM` empty),
the H200 server uses all of its memory. Comparing that run with the capped one
shows what the extra memory adds.

Limits of the DeepSeek pair:

- The model barely fits on 4× H100 (307 GB of weights on 320 GB), so both run
  without CUDA graphs and with small prefill chunks. The CPU then takes a larger
  part of each step, which no GPU shortens, so the speedup is **probably smaller**
  than between two servers with room to spare.
- Its Engram tables are looked up in CPU memory, so the two hosts' CPUs are part
  of the comparison.

### Potential conclusions

1. **Either** a faster GPU barely speeds a team up, because tools and
   hand-offs make up most of its critical path, so faster sandboxes and fewer
   hand-offs matter more; **or** it speeds the team up almost in proportion.
2. **Either** the speedup comes through decode, so HBM bandwidth is the upgrade
   that pays; **or** through prefill, so compute is.
3. **Either** one GPU's trace predicts another GPU's result, so a team's
   speedup can be estimated without the hardware; **or** it does not, and the
   team must be run on each GPU.

## Multi-agent metrics

Four metrics that prior work has studied for agents in general. Here they
describe how a coding team uses one machine's GPU memory and compute.

### Prior work

- Agents waiting on tools leave their KV cache idle in GPU memory [3].
- Keeping that cache can cut goodput by 41%; dropping it makes resuming ~10× slower [6].
- Caches are often dropped just before reuse [7]; recomputing them takes 37–40% of forward time [8].
- Sibling agent requests rarely run at the same time [9].
- Multi-agent systems add overhead on tool-heavy tasks [10] [11].

### Questions and metrics

![Contexts held and agents computing, second by second](figures/multi_agent_agents.png)

*The same made-up task: what each agent does, and how many contexts sit in GPU
memory (alive) while how many compute (active). Shaded: two calls at once.*

| # | Question | Metric | Ref. |
|---|---|---|---|
| 1 | Do many contexts sit in memory while few compute? | Active vs alive agents | [3] |
| 2 | Is that memory held while agents wait on each other? | Memory idle waiting on other agents | [3] [6] |
| 3 | Do agents call the model together, so the GPU can batch them? | Overlap | [9] |
| 4 | How much compute goes to coordination? | Coordination share | [10] [11] |

### What the answers are for

#### 1. How many teams one machine can run

Every alive agent needs its context in the KV cache, whether it computes or
not. For example, if vLLM's KV cache holds 500k tokens and each context is 64k
tokens, at most 7 contexts fit: two teams of a lead and two teammates, even if
the GPU only ever computes for one agent at a time.

- If alive is well above active, memory, not compute, caps the number of
  teams. Make room in the KV cache (FP8 KV cache, offloading to CPU memory,
  fewer teammates); a faster GPU would not help.
- If alive is close to active, the memory is in use, and compute is the limit.

#### 2. Whether to offload a waiting lead's KV cache

Once the lead calls `wait_agent`, it will not call the model until a teammate
reports back, but its context still occupies GPU memory.

- If the share is large, move the lead's KV cache to CPU memory when it calls
  `wait_agent`, and copy it back when a teammate reports. That frees GPU memory
  for other agents, and the lead does not recompute its context [3] [7].
- If the share is small, this is not worth building.

#### 3. Whether more teammates make better use of the GPU

In each decode step the GPU reads the model weights once, for all running
requests together, so two requests in one step take about as long as one.
This is batching.

- If overlap is high, teammates call the model together and share steps: more
  teammates use the GPU better.
- If overlap is low, each step serves one agent: more teammates only add
  contexts to memory. To fill the GPU, run more tasks at once instead.

#### 4. How much the team's coordination costs

Spawning teammates, waiting, reading their reports and merging are model calls
too: the GPU processes their prompts and generates their output, but they write
no code.

- If the share is large, shorten hand-offs and reports, check in less often, or
  use fewer teammates.
- If the share is small, coordination costs the GPU little.

### How each metric is computed

All four come from the same model calls in `results.jsonl`, from one run. The
examples use the figure above.

#### 1. Active vs alive agents

Second by second, count two things:

- **alive**: agents whose context sits in the KV cache, from their first model
  call to their last;
- **active**: agents in a model call, i.e. using the GPU.

Then average each count over the task:

| Second | 0–1 | 1–2 | 2–3 | 3–4 | 4–5 | 5–6 | 6–7 | 7–8 | 8–9 | 9–10 | Average |
|---|---|---|---|---|---|---|---|---|---|---|---|
| Alive | 1 | 2 | 3 | 3 | 3 | 3 | 3 | 3 | 2 | 1 | **2.4** |
| Active | 1 | 1 | 2 | 1 | 0 | 0 | 1 | 2 | 1 | 1 | **1.0** |

On average, 2.4 contexts sit in GPU memory, but only 1 agent uses the GPU.

#### 2. Memory idle while waiting on other agents

An agent's memory use is the size of its context in tokens times how long it
is kept: 1,000 tokens kept for 8 s count as 8,000 token-seconds. After each
call, the agent keeps its context (the call's prompt plus its output) until its
next call.

1. Add up every agent's memory use over the task.
2. Add up the part used while an agent waits on another agent, e.g. the lead
   in `wait_agent`.
3. Divide the second by the first.

In the example:

- the lead keeps 1,000 tokens for 9 s, then 1,500 tokens for 1 s: 10,500;
- each teammate keeps 2,000 tokens for 5 s, then 3,000 tokens for 2 s: 16,000;
- the total is 42,500, and the lead waiting in `wait_agent` (1,000 tokens for
  8 s) is 8,000 of it: **19%**.

#### 3. Overlap

Of the time in which at least one agent calls the model, the share in which
two or more do. Only then can the GPU batch them.

From the table above: at least one agent is active in 8 of the 10 seconds, and
two are in 2 of them (2–3 s and 7–8 s): 2 / 8 = **25%**.

#### 4. Coordination share

The GPU's work in a call is the tokens it has to process: the prompt tokens
not already cached, plus the output tokens. The metric is the share of that
work spent in coordination calls: the lead's calls that spawn, wait on and
merge its teammates.

In the example, the lead's two calls process 1,000 + 500 = 1,500 tokens, and
each teammate's two calls 2,000 + 1,000 = 3,000: 1,500 / 7,500 = **20%**.

Exact definitions, including the edge cases:
[metrics.md §5](metrics.md#definitions).

### Potential conclusions

1. **Either** a team keeps many contexts in GPU memory while only about one
   computes, **or** most of its contexts are computing.
2. **Either** much of that memory belongs to agents waiting on each other
   (a lead in `wait_agent`), **or** little does.
3. **Either** teammates rarely call the model together, so more teammates add
   memory but no batching, **or** they often do, so more teammates fill the GPU.
4. **Either** a sizeable part of the compute goes to coordination, **or**
   nearly all of it goes to the task.

Overall, **either** a team on one machine is limited by memory: offload waiting
agents' KV caches, and run more tasks rather than more teammates [3] [7].
**Or** it is limited by compute, and more teammates use the GPU better.

## How we measure

1. Serve the model so that responses report cached tokens: vLLM with
   `--enable-prompt-tokens-details` (the vLLM configs in `k8s/` set it), SGLang
   with `--enable-cache-report`. Both are off by default; without them the
   coordination share counts whole prompts as computed.
2. Run the team through Harbor with `--meter`, which times every model call,
   including its first token:

   ```bash
   python -m agent_cap.harbor run --harness dsh --meter --ak teammates=2 \
     --benchmark nl2repo --dataset datasets/nl2repo \
     --model Qwen/Qwen3.8-27B-FP8 --base-url http://localhost:30000/v1
   ```

3. Compute the metrics:

   ```bash
   python -m agent_cap.metrics report --results results/harbor/<job>/results.jsonl --gpus 2
   ```

4. For the new question, run the same tasks on a second GPU and compare the two
   runs with `python -m agent_cap.metrics validate` (see
   [How to run it](#how-to-run-it)).

`report` prints the new question's metrics and the four multi-agent metrics
first; exact definitions are in
[metrics.md §5](metrics.md#5-multi-agent-metrics). They use the tools each
call made; DSH runs made before tool names were recorded need a re-export with
`python -m agent_cap.harbor export`.

At the end, `report` lists what the data lacks and which metric that affects:
tasks not evaluated or without timed calls, calls without a first-token time or
tool names, cached tokens never reported, and clocks that disagree. Read these
lines before the numbers.

## References

1. Y. Zheng et al. *AgentCgroup: Understanding and Controlling OS Resources of AI Agents.* [arXiv:2602.09345](https://arxiv.org/abs/2602.09345), 2026.
2. *Parallelizing Tool Execution and LLM Generation for Low-Latency Agent Serving.* [arXiv:2603.18897](https://arxiv.org/abs/2603.18897), 2026.
3. Z. Bian et al. *TokenCake: A KV-Cache-centric Serving Framework for LLM-based Multi-Agent Applications.* EuroSys 2027, [arXiv:2510.18586](https://arxiv.org/abs/2510.18586).
4. *HexAGenT: Efficient Agentic LLM Serving via Workflow- and Heterogeneity-Aware Scheduling.* [arXiv:2605.16637](https://arxiv.org/abs/2605.16637), 2026.
5. S. Qiu et al. *MAServeBench: Benchmarking Multi-Agent LLM Serving Systems with Hierarchical Collaboration Workloads.* [arXiv:2610.40293](https://arxiv.org/abs/2610.40293), 2026.
6. M. Choi, A. Joshi. *Adaptive KV Retention for LLM Agents at Human-Approval Timescales.* [arXiv:2608.30830](https://arxiv.org/abs/2608.30830), 2026.
7. Z. Pan et al. *KVFlow: Efficient Prefix Caching for Accelerating LLM-Based Multi-Agent Workflows.* [arXiv:2507.07400](https://arxiv.org/abs/2507.07400), 2025.
8. R. Abhyankar et al. *InferCept: Efficient Intercept Support for Augmented Large Language Model Inference.* [arXiv:2402.01869](https://arxiv.org/abs/2402.01869), 2024.
9. Y. Zheng et al. *Semantics, Workflows, and Infrastructure: Understanding Agent Serving at Production Scale.* [arXiv:2609.34432](https://arxiv.org/abs/2609.34432), 2026.
10. Y. Kim et al. *Towards a Science of Scaling Agent Systems.* [arXiv:2512.08296](https://arxiv.org/abs/2512.08296), 2025.
11. D. Tran, D. Kiela. *Single-Agent LLMs Outperform Multi-Agent Systems on Multi-Hop Reasoning Under Equal Thinking Token Budgets.* [arXiv:2604.02460](https://arxiv.org/abs/2604.02460), 2026.
