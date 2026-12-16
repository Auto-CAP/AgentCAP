# Multi-Agent Coding on One Serving Machine

## Setup

One model, served by one vLLM instance on one machine, e.g. Qwen3.8-27B-FP8 on
2×H100 with tensor parallelism. All of that machine's GPUs serve the one
model, and the metrics describe that machine as a whole. The same NL2Repo
tasks run twice:

* with a single agent;
* with a team: a DSH lead that spawns teammates, or an agent with subagents.

## Question

What does the team change on the serving machine, compared with the single agent?

## What we want to show

A team keeps several contexts in the machine's GPU memory, but few of them are
computing at any moment. Its agents mostly wait, on tools and on each other,
and they rarely call the model at the same time, so the engine cannot batch
them. On a given machine, a team therefore costs memory rather than compute.
It is worth running only if its speedup and accuracy gain pay for that memory.

The data may disagree. For example, teammates may often call the model
together. Then the result is the opposite: the team uses the GPU better.

## Metrics

| # | Metric | Definition | Prior work |
|---|---|---|---|
| 1 | **Active / alive agents** | An agent is *alive* from its first model call to its last: its context must stay in the KV cache. It is *active* while one of its calls runs. The metric is the time-averaged number of each, per task | Caches of agents stalled on long tool calls sit idle in GPU memory [1] |
| 2 | **Memory held waiting on other agents** | Share of the team's KV memory-time (context tokens × seconds kept) held while an agent waits on another agent, e.g. a lead in `wait_agent`. A single agent has none | [1]; keeping a waiting agent's KV costs 41% of serving goodput [2] |
| 3 | **Overlap** | Share of model-call time during which two or more of the task's agents are calling the model, i.e. when the engine can batch them | In production, sibling agent requests rarely overlap [3] |
| 4 | **Coordination share** | Share of the GPU work (prompt tokens computed + tokens generated) spent in calls that spawn, wait on, message or merge other agents | Multi-agent systems incur overhead on tool-heavy tasks [4]; a single agent matches them at equal token budgets [5] |
| 5 | **Speedup per memory** | (single agent's time per task ÷ team's) ÷ (team's KV memory-time per task ÷ single agent's). Above 1: the team is faster by more than it is memory-hungry | [4]; report accuracy together with cost [6] |

An optional sixth metric: **context still cached after a wait**. It is the share
of an agent's previous prompt that the engine still held when the agent called
again. It shows whether waiting gets contexts evicted and recomputed [7] [8]. It
needs vLLM's `--enable-prompt-tokens-details`; the `k8s/serve_*.yaml` configs
set it.

## Worked example

All five metrics come from the per-call records in `results.jsonl`: each call's
agent, start and end time, prompt tokens (and how many were cached), output
tokens, and the tools it called. The numbers below are made up so they can be
checked by hand; the tool reproduces them.

**Team** (one task, 9 s). The lead spawns one worker and waits for it:

| Time (s) | Lead | Worker |
|---|---|---|
| 0–1 | call: 950 prompt + 50 output tokens; calls `spawn_teammate`, `wait_agent` | – |
| 1–3 | waits on the worker | call: 1,500 + 500; calls `bash` |
| 3–6 | waits on the worker | `bash` runs |
| 6–8 | waits on the worker | call: 2,500 (2,000 cached) + 500; reports back |
| 8–9 | call: 1,100 (1,000 cached) + 100; merges | done |

**Single agent** (same task, 12 s): calls at 0–1 s (900 + 100), 4–6 s
(1,500 with 900 cached + 500) and 9–10 s (2,400 with 2,000 cached + 100),
running `bash` in between.

| # | Computation | Result |
|---|---|---|
| 1 | Alive: lead 0–9 s + worker 1–8 s = 16 s, over 9 s. Active: lead 2 s + worker 4 s = 6 s, over 9 s | 1.78 alive, 0.67 active |
| 2 | An agent's context (prompt + output of its last call) is kept until its next call starts. Lead: 1,000 tokens × 8 s + 1,200 × 1 s = 9,200 token·s, of which 1,000 × 7 s = 7,000 while in `wait_agent`. Worker: 2,000 × 5 s + 3,000 × 2 s = 16,000 (6,000 of it while `bash` runs). Total 25,200 | 7,000 / 25,200 = 28% |
| 3 | The calls (0–1, 1–3, 6–8, 8–9 s) never run at the same time | 0% |
| 4 | GPU work = prompt tokens not cached + output tokens. Lead: 1,000 + 200 = 1,200. Worker: 2,000 + 1,000 = 3,000. The lead's calls spawn, wait on and merge the worker | 1,200 / 4,200 = 29% |
| 5 | Single agent's memory-time: 1,000 × 4 s + 2,000 × 5 s + 2,500 × 1 s = 16,500. Speedup 12 / 9 = 1.33; memory 25,200 / 16,500 = 1.53× | 1.33 / 1.53 = 0.87 |

So in this example the team is 1.33× faster but holds 1.53× the memory: it
keeps 1.78 contexts while 0.67 compute, its calls never overlap, and 29% of
its GPU work is coordination. It is worth running only if it solves more tasks.

## Reading the result

| # | Team costs memory, not compute | Team uses the GPU better |
|---|---|---|
| 1 | alive well above active | active close to alive |
| 2 | large | near 0 |
| 3 | low | high |
| 4 | large | small |
| 5 | below 1 | above 1 |

`report` also prints the accuracy change. Below 1 on metric 5 with no accuracy
gain means the team is not worth it on this machine.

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
