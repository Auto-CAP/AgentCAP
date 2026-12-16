# Multi-Agent Coding on One Serving Machine

Setting: one model, served by one vLLM instance on one machine (e.g.
Qwen3.8-27B-FP8 on 2×H100 with tensor parallelism), runs a multi-agent coding
team on NL2Repo: a DSH lead with teammates, or an agent with subagents.

## Prior work

* Agents stalled on tool calls keep their KV cache in GPU memory, where it sits
  idle; under memory pressure this evicts the caches of agents about to run
  [1].
* Keeping a waiting agent's KV cache can cut serving goodput by 41%, while
  dropping it makes the agent's resume nearly 10× slower [2].
* Caches dropped during a wait must be recomputed: LRU eviction often discards
  an agent's KV shortly before it is reused [6], and recomputing the context
  after tool calls takes 37–40% of the model's forward time [7].
* In production, sibling agent requests rarely run at the same time [3].
* Multi-agent systems carry overhead on tool-heavy tasks [4], and at equal
  thinking-token budgets a single agent matches or beats them [5].

## What we found

In a DSH coding team:

* Each teammate runs in its own session, with its own context, so a lead with
  N teammates keeps up to N + 1 contexts in the KV cache.
* The lead hands out work and then waits: it calls `spawn_teammate`, then
  blocks in `wait_agent` until its teammates report back. All that time, its
  context stays in the KV cache.
* The teammates alternate model calls with `bash` and file writes, so they
  also spend part of their time waiting, on tools.

On NL2Repo we want to see which way each of these goes:

1. **Memory vs compute.** Either the team keeps many contexts in GPU memory
   while few of them compute, or most of its contexts are computing most of
   the time.
2. **What the memory waits on.** Either much of it is held while agents wait
   on each other, or it is held while they compute or wait on tools, as with a
   single agent.
3. **Batching.** Either the agents call the model one after another, so the
   GPU cannot batch them, or they call it together and the GPU batches them.
4. **Where compute goes.** Either a sizeable part goes to coordination
   (spawning, waiting on, merging other agents), or nearly all of it goes to
   the task.

Prior work points to the first way for 1, 3 and 4 [1] [3] [4]. Question 2
is specific to teams: prior work looks at agents waiting on tools.

## Metrics

All are computed from the team's own `results.jsonl` (each model call's agent,
start and end, tokens and tool calls); no single-agent run is needed.

| # | Metric | Definition | Why | Ref. |
|---|---|---|---|---|
| 1 | Active vs alive agents | Mean number of the task's agents with a model call running (*active*), and between their first and last call (*alive*: context kept in the KV cache) | Alive counts the contexts held in GPU memory, active those using compute; the gap is memory without compute | [1] |
| 2 | Memory idle while waiting on other agents | Share of the team's KV memory-time (context tokens × seconds kept) held while an agent waits on another agent, i.e. its last call used `wait_agent`, `spawn_teammate`, ... | This memory exists only because of the team: a single agent never waits on another agent | [1] [2] |
| 3 | Overlap | Share of model-call time in which two or more of the task's agents call the model at once | Only overlapping calls can be batched; without overlap the team's parallelism never reaches the GPU | [3] |
| 4 | Coordination share | Share of GPU work (uncached prompt tokens + output tokens) in calls that spawn, wait on, message or merge other agents | Compute spent on coordination is not spent on the task | [4] [5] |
| 5 | Context still cached after a wait (optional) | Share of an agent's previous prompt still cached when it calls again; needs vLLM's `--enable-prompt-tokens-details` | Shows whether waiting gets contexts evicted, so the GPU recomputes them | [6] [7] |

A worked example of each, by hand: [metrics.md §5](metrics.md#worked-example).

## Conclusion to share

Which way the four go. If they go the first way, a multi-agent coding team on
one serving machine costs GPU memory, not compute, and serving it well is a
memory problem: offload or drop a waiting agent's context, and bring it back
before the agent resumes [1] [2] [6]. If they go the second way, the team keeps
the GPU busy and batched, and splitting a task across agents also makes better
use of the machine. The NL2Repo numbers are pending.

## How to run

```bash
python -m agent_cap.metrics report --results results/harbor/<team job>/results.jsonl --gpus 2
python -m agent_cap.metrics subagents --results results/harbor/<team job>/results.jsonl
```

`report` prints the metrics; `subagents` breaks them down per agent and draws a
timeline of one task. Metrics 2 and 4 need the tool names each call made: DSH
and CAPAgent record them, and DSH runs made before that need a re-export with
`python -m agent_cap.harbor export`.

## References

1. Z. Bian et al. *TokenCake: A KV-Cache-centric Serving Framework for LLM-based Multi-Agent Applications.* EuroSys 2027, [arXiv:2510.18586](https://arxiv.org/abs/2510.18586).
2. M. Choi, A. Joshi. *Adaptive KV Retention for LLM Agents at Human-Approval Timescales.* [arXiv:2608.30830](https://arxiv.org/abs/2608.30830), 2026.
3. Y. Zheng et al. *Semantics, Workflows, and Infrastructure: Understanding Agent Serving at Production Scale.* [arXiv:2609.34432](https://arxiv.org/abs/2609.34432), 2026.
4. Y. Kim et al. *Towards a Science of Scaling Agent Systems.* [arXiv:2512.08296](https://arxiv.org/abs/2512.08296), 2025.
5. D. Tran, D. Kiela. *Single-Agent LLMs Outperform Multi-Agent Systems on Multi-Hop Reasoning Under Equal Thinking Token Budgets.* [arXiv:2604.02460](https://arxiv.org/abs/2604.02460), 2026.
6. Z. Pan et al. *KVFlow: Efficient Prefix Caching for Accelerating LLM-Based Multi-Agent Workflows.* [arXiv:2507.07400](https://arxiv.org/abs/2507.07400), 2025.
7. R. Abhyankar et al. *InferCept: Efficient Intercept Support for Augmented Large Language Model Inference.* [arXiv:2402.01869](https://arxiv.org/abs/2402.01869), 2024.
