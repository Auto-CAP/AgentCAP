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

## Questions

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

## What the answers are for

1. **What limits how many teams one machine serves.** If memory, more KV
   capacity raises the limit (FP8 KV cache, offloading KV to CPU memory, fewer
   teammates), and faster compute does not.
2. **Whether the engine should free a waiting lead's KV cache.** A wait on
   another agent starts with a known tool call (`wait_agent`) and ends when a
   teammate reports back, so the harness can tell the engine when to offload
   the lead's context and when to bring it back [1] [6].
3. **Whether more teammates fill the GPU.** If their calls do not overlap,
   extra teammates add memory but no batching; throughput then has to come from
   running more tasks at once.
4. **What the team structure itself costs in compute**, i.e. how much shorter
   hand-offs, fewer status messages or a prompt prefix shared by all teammates
   could save.

## Metrics

| # | Metric | Why this metric | Ref. |
|---|---|---|---|
| 1 | Active vs alive agents | Alive agents hold their context in GPU memory; active agents also use compute. The gap is memory without compute | [1] |
| 2 | Memory idle while waiting on other agents | Memory that exists only because of the team: a single agent never waits on another agent | [1] [2] |
| 3 | Overlap | Only calls that run at the same time can be batched | [3] |
| 4 | Coordination share | Compute spent on coordination is not spent on the task | [4] [5] |
| 5 | Context still cached after a wait (optional) | Shows whether waits get contexts evicted, so the GPU recomputes them | [6] [7] |

## How we measure

1. Serve the model with vLLM and `--enable-prompt-tokens-details`, so each
   response reports how many prompt tokens were cached. The
   `k8s/serve_*.yaml` configs set it.
2. Run the team on NL2Repo through Harbor with `--meter`:

   ```bash
   python -m agent_cap.harbor run --harness dsh --meter --ak teammates=2 \
     --benchmark nl2repo --dataset datasets/nl2repo \
     --model Qwen/Qwen3.8-27B-FP8 --base-url http://localhost:30000/v1
   ```

   The metering proxy records every model call: start time, duration, prompt
   tokens, cached tokens, output tokens. DSH's session logs give, for each
   call, the agent that made it and the tools it called. Both go into
   `results.jsonl`, one entry per call in `turn_stats`.
3. Compute the metrics:

   ```bash
   python -m agent_cap.metrics report --results results/harbor/<job>/results.jsonl --gpus 2
   python -m agent_cap.metrics subagents --results results/harbor/<job>/results.jsonl
   ```

   `report` prints the metrics; `subagents` breaks them down per agent and
   draws a timeline of one task. DSH runs made before tool names were recorded
   need a re-export with `python -m agent_cap.harbor export`.

## How each metric is computed

For each model call *i* of a task: the agent that made it, its start *s* and
end *e*, prompt tokens *p* (of which *c* cached), output tokens *o*, and the
tools it called. *s′* is the start of the same agent's next call. Sums run over
all tasks.

| # | Metric | Computation |
|---|---|---|
| 1 | Active vs alive agents | *Alive* = Σ over agents (end of its last call − start of its first) ÷ task time. *Active* = Σ over agents (time its calls run) ÷ task time. Task time runs from the task's first call to its last |
| 2 | Memory idle while waiting on other agents | After call *i*, the agent keeps *p* + *o* tokens until *s′* (for its last call, until *e*). Memory-time = Σ (*p* + *o*) × (*s′* − *s*). The wait from *e* to *s′* is on other agents if call *i* used a coordination tool (`wait_agent`, `spawn_teammate`, `send_message`, `Task`, ...) or no tool, otherwise on tools. Metric = Σ (*p* + *o*) × (*s′* − *e*) over waits on other agents ÷ memory-time |
| 3 | Overlap | Time with two or more calls running ÷ time with at least one call running |
| 4 | Coordination share | GPU work of a call = (*p* − *c*) + *o*. Coordination calls: those that use a coordination tool, or come from the lead (or a planner). Metric = their GPU work ÷ all GPU work |
| 5 | Context still cached after a wait | For consecutive calls *i*, *j* of one agent: Σ min(*c* of *j*, *p* of *i*) ÷ Σ *p* of *i* |

Each one worked out by hand on a small example:
[metrics.md §5](metrics.md#worked-example).

## Conclusion to share

Which way the four go. If they go the first way, a multi-agent coding team on
one serving machine costs GPU memory, not compute, and serving it well is a
memory problem: offload or drop a waiting agent's context, and bring it back
before the agent resumes [1] [2] [6]. If they go the second way, the team keeps
the GPU busy and batched, and splitting a task across agents also makes better
use of the machine. The NL2Repo numbers are pending.

## References

1. Z. Bian et al. *TokenCake: A KV-Cache-centric Serving Framework for LLM-based Multi-Agent Applications.* EuroSys 2027, [arXiv:2510.18586](https://arxiv.org/abs/2510.18586).
2. M. Choi, A. Joshi. *Adaptive KV Retention for LLM Agents at Human-Approval Timescales.* [arXiv:2608.30830](https://arxiv.org/abs/2608.30830), 2026.
3. Y. Zheng et al. *Semantics, Workflows, and Infrastructure: Understanding Agent Serving at Production Scale.* [arXiv:2609.34432](https://arxiv.org/abs/2609.34432), 2026.
4. Y. Kim et al. *Towards a Science of Scaling Agent Systems.* [arXiv:2512.08296](https://arxiv.org/abs/2512.08296), 2025.
5. D. Tran, D. Kiela. *Single-Agent LLMs Outperform Multi-Agent Systems on Multi-Hop Reasoning Under Equal Thinking Token Budgets.* [arXiv:2604.02460](https://arxiv.org/abs/2604.02460), 2026.
6. Z. Pan et al. *KVFlow: Efficient Prefix Caching for Accelerating LLM-Based Multi-Agent Workflows.* [arXiv:2507.07400](https://arxiv.org/abs/2507.07400), 2025.
7. R. Abhyankar et al. *InferCept: Efficient Intercept Support for Augmented Large Language Model Inference.* [arXiv:2402.01869](https://arxiv.org/abs/2402.01869), 2024.
