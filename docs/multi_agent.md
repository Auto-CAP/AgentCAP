# Multi-Agent Coding on One Serving Machine

## Summary

**What we show.** When one machine serves one model, a multi-agent coding
team uses the machine's GPU memory, not its compute. The team keeps several
agents' contexts in the KV cache, but most of those agents are waiting, on
tools or on each other, so their memory sits idle. The agents rarely call the
model at the same time, so the engine cannot batch them, and part of the
compute they do use goes to coordination rather than code.

**What people can learn.** A team's cost on the machine is the KV memory its
waiting agents hold. Serving teams better means handling those contexts:
offloading or dropping them while the agent waits, and bringing them back
before it resumes [1] [2] [6].

**How.** We run NL2Repo tasks with a team (a DSH lead with teammates, or an
agent with subagents) on one model served by one vLLM instance on one
machine, e.g. Qwen3.8-27B-FP8 on 2×H100 with tensor parallelism. Each claim is
one metric, computed from the team's run alone:

| Claim | Metric | GPU resource | Expected |
|---|---|---|---|
| The team keeps more contexts in memory than it computes with | 1. Active vs alive agents | KV memory vs compute | alive well above active |
| Much of that memory is idle while agents wait on each other | 2. Memory idle while waiting on other agents | KV memory | a large share |
| The agents rarely call the model together | 3. Overlap | batching | low |
| Part of the compute goes to coordination | 4. Coordination share | compute | a large share |

**What would prove it wrong.** Active close to alive and a high overlap: the
teammates compute together, the engine batches them, and the team uses the
GPU well.

## Data

Every metric comes from the per-call records in `results.jsonl`: which agent
made the call, its start and end time, its prompt tokens (and how many were
cached), its output tokens, and the tools it called.

## Example

The numbers are made up so they can be checked by hand; the tool gives the
same results. One task, 9 s. The lead spawns one worker and waits for it:

| Time (s) | Lead | Worker |
|---|---|---|
| 0–1 | call: 950 prompt + 50 output tokens; calls `spawn_teammate`, `wait_agent` | – |
| 1–3 | waits on the worker | call: 1,500 + 500; calls `bash` |
| 3–6 | waits on the worker | `bash` runs |
| 6–8 | waits on the worker | call: 2,500 (2,000 cached) + 500; reports back |
| 8–9 | call: 1,100 (1,000 cached) + 100; merges | done |

## Metrics

### 1. Active vs alive agents

An agent is *alive* from its first model call to its last, because its context
stays in the KV cache all that time. It is *active* only while one of its calls
runs. In the example, alive = (lead 9 s + worker 7 s) / 9 s = **1.78** and
active = (lead 2 s + worker 4 s) / 9 s = **0.67**: GPU memory holds 1.78
contexts while 0.67 compute. TokenCake observed the same: caches of agents
stalled on tool calls sit idle in GPU memory [1].

### 2. Memory idle while waiting on other agents

While the lead waits for the worker, its context sits in GPU memory and does
nothing. This metric is the share of the team's KV memory spent like that. We
count KV memory as tokens × seconds: after each call, an agent's context
(prompt + output) stays in memory until its next call. We know an agent is
waiting on another agent from the tool its last call used (`wait_agent`,
`spawn_teammate`, ...).

In the example the team holds 25,200 token·s (lead 1,000 × 8 s + 1,200 × 1 s,
worker 2,000 × 5 s + 3,000 × 2 s). The lead holds its 1,000 tokens for the 7 s
it waits in `wait_agent`, which is 7,000 token·s, so the metric is
7,000 / 25,200 = **28%**. A single agent never waits on another agent, so this
memory is spent only by a team. Keeping a waiting agent's KV can cost 41% of
serving goodput [2].

### 3. Overlap

The share of model-call time in which two or more agents of the task call the
model at once; only then can the engine batch them. In the example the calls
(0–1, 1–3, 6–8, 8–9 s) never overlap: **0%**, so the team's parallelism never
reaches the GPU. In production, sibling agent requests also rarely overlap
[3].

### 4. Coordination share

The share of the team's GPU work spent in calls that spawn, wait on, message
or merge other agents. GPU work is the prompt tokens not cached plus the output
tokens. In the example the lead's calls are coordination: 1,000 + 200 = 1,200
of 4,200 (the worker does 3,000), so **29%**. Multi-agent systems pay such
overhead on tool-heavy tasks [4], and a single agent matches them at equal
token budgets [5].

### Optional: context still cached after a wait

The share of an agent's previous prompt that the engine still held when the
agent called again. It shows whether waiting gets contexts evicted and
recomputed [6] [7]. It needs vLLM's `--enable-prompt-tokens-details`, which the
`k8s/serve_*.yaml` configs set.

## Result

| Metric | Expected | Example | NL2Repo |
|---|---|---|---|
| 1. Active vs alive agents | alive well above active | 0.67 active, 1.78 alive | pending |
| 2. Memory idle while waiting on other agents | a large share | 28% | pending |
| 3. Overlap | low | 0% | pending |
| 4. Coordination share | a large share | 29% | pending |

The example matches the claim on every metric. The NL2Repo column comes from
`report` on the team's run.

## How to run

```bash
python -m agent_cap.metrics report --results results/harbor/<team job>/results.jsonl --gpus 2
python -m agent_cap.metrics subagents --results results/harbor/<team job>/results.jsonl
```

* **`report`** prints the four metrics first, then the details.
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
6. Z. Pan et al. *KVFlow: Efficient Prefix Caching for Accelerating LLM-Based Multi-Agent Workflows.* [arXiv:2507.07400](https://arxiv.org/abs/2507.07400), 2025.
7. R. Abhyankar et al. *InferCept: Efficient Intercept Support for Augmented Large Language Model Inference.* [arXiv:2402.01869](https://arxiv.org/abs/2402.01869), 2024.
