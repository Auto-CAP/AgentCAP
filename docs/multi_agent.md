# Multi-Agent Coding on One Serving Machine

## Summary

**What we show.** When one machine serves one model, a multi-agent coding
team spends the machine's GPU memory, not its compute. The team keeps several
agents' contexts in memory, but those agents mostly wait, on tools and on each
other. They rarely call the model at the same time, so the engine cannot batch
them, and part of their compute goes to coordinating instead of coding. A team
is therefore worth running only if its speedup and accuracy gain pay for the
extra memory.

**How.** We run the same NL2Repo tasks with a single agent and with a team (a
DSH lead with teammates, or an agent with subagents), on one model served by
one vLLM instance on one machine, e.g. Qwen3.8-27B-FP8 on 2×H100 with tensor
parallelism. Each step of the claim is measured by one metric:

| Step of the claim | Metric | Expected |
|---|---|---|
| The team keeps more contexts in memory than it computes with | 1. Active vs alive agents | alive well above active |
| Much of that memory is held by agents waiting on each other, which a single agent never does | 2. Memory held waiting on other agents | a large share |
| The agents rarely call the model together, so the engine cannot batch them | 3. Overlap | low |
| Part of the compute goes to coordination, not to the task | 4. Coordination share | a large share |
| Net result: the team saves less time than the memory it adds | 5. Speedup per memory | below 1 |

**What would prove it wrong.** High overlap and a speedup per memory above 1.
Then the team uses the GPU better than a single agent, and that is the result.

## Data

Every metric comes from the per-call records in `results.jsonl`: which agent
made the call, its start and end time, its prompt tokens (and how many were
cached), its output tokens, and the tools it called.

## Example

The numbers are made up so they can be checked by hand; the tool gives the
same results.

**Team**, one task, 9 s. The lead spawns one worker and waits for it:

| Time (s) | Lead | Worker |
|---|---|---|
| 0–1 | call: 950 prompt + 50 output tokens; calls `spawn_teammate`, `wait_agent` | – |
| 1–3 | waits on the worker | call: 1,500 + 500; calls `bash` |
| 3–6 | waits on the worker | `bash` runs |
| 6–8 | waits on the worker | call: 2,500 (2,000 cached) + 500; reports back |
| 8–9 | call: 1,100 (1,000 cached) + 100; merges | done |

**Single agent**, same task, 12 s: calls at 0–1 s (900 + 100), 4–6 s
(1,500 with 900 cached + 500) and 9–10 s (2,400 with 2,000 cached + 100), with
`bash` running in between.

## Metrics

### 1. Active vs alive agents

* **What.** An agent is *alive* from the start of its first call to the end of
  its last: its context stays in the KV cache all that time. It is *active*
  while one of its calls runs. Both are averaged over the task's time.
* **Example.** Alive = (lead 9 s + worker 7 s) / 9 s = **1.78**.
  Active = (lead 2 s + worker 4 s) / 9 s = **0.67**.
* **Shows.** GPU memory holds 1.78 contexts on average, while 0.67 compute.
* **Prior work.** Caches of agents stalled on long tool calls sit idle in GPU
  memory [1].

### 2. Memory held waiting on other agents

* **What.** KV memory-time is context tokens × seconds kept. An agent's
  context (prompt + output of its last call) is kept until its next call
  starts. A wait counts as *waiting on agents* when the call before it used a
  coordination tool such as `wait_agent` or `spawn_teammate`, or no tool;
  otherwise it counts as waiting on tools. The metric is the share of the
  team's memory-time held while waiting on agents.
* **Example.** Lead: 1,000 tokens × 8 s + 1,200 × 1 s = 9,200 token·s, of
  which 1,000 × 7 s = 7,000 in `wait_agent`. Worker: 2,000 × 5 s + 3,000 × 2 s
  = 16,000 (6,000 of it while `bash` runs). Share = 7,000 / 25,200 = **28%**.
* **Shows.** 28% of the team's memory is held by a lead that only waits. A
  single agent has none.
* **Prior work.** [1]; keeping a waiting agent's KV costs 41% of serving
  goodput [2].

### 3. Overlap

* **What.** Share of model-call time in which two or more of the task's agents
  call the model at once: the only time the engine can batch them.
* **Example.** The calls at 0–1, 1–3, 6–8 and 8–9 s never run together:
  **0%**.
* **Shows.** The team's parallelism does not reach the GPU.
* **Prior work.** In production, sibling agent requests rarely overlap [3].

### 4. Coordination share

* **What.** GPU work = prompt tokens not cached + output tokens. The metric is
  the share spent in calls that spawn, wait on, message or merge other agents.
* **Example.** Lead: 1,000 + 200 = 1,200. Worker: 2,000 + 1,000 = 3,000.
  Share = 1,200 / 4,200 = **29%**.
* **Shows.** 29% of the GPU work goes to coordination rather than code.
* **Prior work.** Multi-agent systems incur overhead on tool-heavy tasks [4];
  a single agent matches them at equal token budgets [5].

### 5. Speedup per memory

* **What.** (single agent's time per task ÷ team's) ÷ (team's KV memory-time
  per task ÷ single agent's).
* **Example.** Single agent's memory-time: 1,000 × 4 s + 2,000 × 5 s +
  2,500 × 1 s = 16,500. Speedup 12 / 9 = 1.33; memory 25,200 / 16,500 =
  1.53×. Result 1.33 / 1.53 = **0.87**.
* **Shows.** Below 1: the team takes more extra memory than the time it saves.
* **Prior work.** [4]; report accuracy together with cost [6].

### Optional: context still cached after a wait

The share of an agent's previous prompt that the engine still held when the
agent called again. It shows whether waiting gets contexts evicted and
recomputed [7] [8]. It needs vLLM's `--enable-prompt-tokens-details`, which the
`k8s/serve_*.yaml` configs set.

## Result

| Metric | Expected | Example | NL2Repo |
|---|---|---|---|
| 1. Active vs alive agents | alive well above active | 0.67 active, 1.78 alive | pending |
| 2. Memory held waiting on other agents | a large share | 28% | pending |
| 3. Overlap | low | 0% | pending |
| 4. Coordination share | a large share | 29% | pending |
| 5. Speedup per memory | below 1 | 0.87 | pending |
| Accuracy change | – | – | pending |

The example matches the claim on every metric: on this machine its team is
worth running only if it solves more tasks. The NL2Repo column comes from
`report` (below), which prints the accuracy change next to metric 5.

## How to run

```bash
python -m agent_cap.metrics report --results results/harbor/<team job>/results.jsonl \
  --baseline results/harbor/<single-agent job>/results.jsonl --gpus 2
python -m agent_cap.metrics subagents --results results/harbor/<team job>/results.jsonl
```

* **`report`** prints the five metrics first, then the details.
* **`subagents`** breaks them down per agent and draws a timeline of one task:
  calls, waits, the KV each agent keeps.

Metrics 2 and 4 use the tool names each call made. DSH and CAPAgent record
them; DSH runs made before that need a re-export with
`python -m agent_cap.harbor export`. Exact definitions:
[metrics.md §5](metrics.md#5-multi-agent-metrics).

## References

1. Z. Bian et al. *TokenCake: A KV-Cache-centric Serving Framework for LLM-based Multi-Agent Applications.* EuroSys 2027, [arXiv:2510.18586](https://arxiv.org/abs/2510.18586).
2. M. Choi, A. Joshi. *Adaptive KV Retention for LLM Agents at Human-Approval Timescales.* [arXiv:2608.30830](https://arxiv.org/abs/2608.30830), 2026.
3. Y. Zheng et al. *Semantics, Workflows, and Infrastructure: Understanding Agent Serving at Production Scale.* [arXiv:2609.34432](https://arxiv.org/abs/2609.34432), 2026.
4. Y. Kim et al. *Towards a Science of Scaling Agent Systems.* [arXiv:2512.08296](https://arxiv.org/abs/2512.08296), 2025.
5. D. Tran, D. Kiela. *Single-Agent LLMs Outperform Multi-Agent Systems on Multi-Hop Reasoning Under Equal Thinking Token Budgets.* [arXiv:2604.02460](https://arxiv.org/abs/2604.02460), 2026.
6. S. Kapoor et al. *AI Agents That Matter.* TMLR 2025, [arXiv:2407.01502](https://arxiv.org/abs/2407.01502).
7. Z. Pan et al. *KVFlow: Efficient Prefix Caching for Accelerating LLM-Based Multi-Agent Workflows.* [arXiv:2507.07400](https://arxiv.org/abs/2507.07400), 2025.
8. R. Abhyankar et al. *InferCept: Efficient Intercept Support for Augmented Large Language Model Inference.* [arXiv:2402.01869](https://arxiv.org/abs/2402.01869), 2024.
