# Multi-Agent Coding on One Serving Machine

One model on one machine (vLLM, e.g. Qwen3.8-27B-FP8 on 2×H100), running a
DSH coding team on NL2Repo. Part 1 asks whether a faster GPU would make the
team finish sooner. Part 2 measures how the team uses the GPU's memory and
compute.

## What we found

- Each teammate has its own context: a lead with N teammates holds up to N + 1.
- The lead calls `spawn_teammate`, then waits in `wait_agent` with its context still cached.
- Teammates alternate model calls with `bash`.

## Part 1: Would a faster GPU make the team finish sooner?

**If the GPU were twice as fast, how much faster would a coding team finish?**

The answer says whether a faster GPU is worth it for multi-agent coding, and
which part of it matters: compute (prefill) or HBM bandwidth (decode).

### Prior work

- For a single coding agent, tools and containers take 55–60% of task time, not the GPU [1].
- Tool time sits directly on an agent's critical path [2].
- Serving systems give priority to agents on the critical path [3] [4], and faster serving does not always make tasks finish sooner [5].

We answer the question for a real multi-agent coding team: a DSH lead with
teammates on NL2Repo.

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
calls, 3 s of `bash`, 1 s to spawn teammate 2. Teammate 1 is not on it: it
reports 1 s before the lead needs it.

- **GPU share of the critical path:** 6 / 10 = 60%.
- **GPU 2× faster:** the calls take 3 s, the tools and the spawn still 4 s:
  7 s in all, **1.43× faster**.
- **Infinitely fast GPU:** 4 s, **2.5× faster at most**.

### Metrics

| Metric | What it tells |
|---|---|
| Task speedup with a 2× faster GPU | The answer to the question |
| Task speedup with an infinitely fast GPU | The most any GPU can give; the rest is tools and hand-offs |
| GPU share of the critical path, as prefill and decode | Where the GPU's part goes: compute (prefill) or HBM bandwidth (decode) |
| Task speedup with only prefill, or only decode, 2× faster | Which upgrade pays: more compute, or more HBM bandwidth (e.g. H100 → H200) |

### How it is computed

From the model calls the team made, recorded in `results.jsonl`: which agent
made each call, when it started, produced its first token and ended, and which
tools it called. No single-agent run is needed.

1. **Who waits on whom.** An agent's call follows its own previous call, after
   the tools that call ran. When the previous call handed work to others
   (`wait_agent`, `spawn_teammate`, ...), it follows the last call of each
   teammate that ended during the wait. A teammate's first call follows the
   call that spawned it.
2. **The critical path.** Walk back from the call that ends last, each time to
   the step that finished last before it. Its parts are model calls (prefill
   up to the first token, decode after it), tools, hand-offs between agents,
   and the harness's start-up and wrap-up.
3. **The faster GPU.** Replay the task with every model call k times shorter
   and everything else unchanged, keeping who waits on whom. The critical path
   can move to another chain. Speedup = the task's time ÷ its time in the
   replay.

The replay assumes calls run no slower in it than they did in the trace.
Prefill time includes any time a call queued in the engine.

### Validating the prediction

The replay is an estimate. To check it, run the same tasks on a second GPU:

1. Run the team on GPU A (e.g. H100) and on GPU B (e.g. H200): same tasks,
   same model and settings.
2. Compare:

   ```bash
   python -m agent_cap.metrics validate --results <GPU A job>/results.jsonl \
     --other <GPU B job>/results.jsonl
   ```

   It measures how much faster each call's prefill and decode ran on B
   (seconds per token), replays A's tasks with those speed-ups, and puts the
   predicted task speedup next to the one B measured.

- **If they agree**, the critical path explains the team's speedup, and the
  replay can stand in for GPUs you do not have.
- **If they do not**, something the replay leaves out matters: calls crowding
  together on the faster GPU, or the team taking other paths.

Compare over many tasks: each run takes its own path through a task, so single
tasks differ by chance. Before GPU B is available, give its speed-ups from the
spec sheet, e.g. `--prefill-factor 1 --decode-factor 1.43` for H100 → H200
(HBM bandwidth 3.35 → 4.8 TB/s, the same compute).

### Potential conclusions

1. **Either** the GPU is a small part of a team's critical path, and a faster
   GPU barely speeds the team up: tools and hand-offs decide, so faster
   sandboxes and fewer hand-offs matter more. **Or** it is most of it, and a
   faster GPU speeds the team up almost in proportion.
2. **Either** decode dominates the GPU's part, and HBM bandwidth is the upgrade
   that pays. **Or** prefill does, and compute is.

## Part 2: How the team uses GPU memory and compute

### Prior work

- Agents waiting on tools leave their KV cache idle in GPU memory [3].
- Keeping that cache can cut goodput by 41%; dropping it makes resuming ~10× slower [6].
- Caches are often dropped just before reuse [10]; recomputing them takes 37–40% of forward time [11].
- Sibling agent requests rarely run at the same time [7].
- Multi-agent systems add overhead on tool-heavy tasks [8] [9].

### Questions and metrics

![Contexts held and agents computing, second by second](figures/multi_agent_agents.png)

*The same made-up task: what each agent does, and how many contexts sit in GPU
memory (alive) while how many compute (active). Shaded: two calls at once.*

| # | Question | Metric | Ref. |
|---|---|---|---|
| 1 | Do many contexts sit in memory while few compute? | Active vs alive agents | [3] |
| 2 | Is that memory held while agents wait on each other? | Memory idle waiting on other agents | [3] [6] |
| 3 | Do agents call the model together, so the GPU can batch them? | Overlap | [7] |
| 4 | How much compute goes to coordination? | Coordination share | [8] [9] |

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
  for other agents, and the lead does not recompute its context [3] [10].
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

All four come from the model calls recorded in `results.jsonl`: which agent
made each call, when it started and ended, how many tokens it read and wrote,
and which tools it called. The examples use the figures above.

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
agents' KV caches, and run more tasks rather than more teammates [3] [10].
**Or** it is limited by compute, and more teammates use the GPU better.

## How we measure

1. Serve the model with vLLM and `--enable-prompt-tokens-details`, so responses
   report cached tokens (part 2 needs them; the `k8s/serve_*.yaml` configs set it).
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

4. To check part 1's prediction, run the same tasks on a second GPU and use
   `python -m agent_cap.metrics validate` (see
   [Validating the prediction](#validating-the-prediction)).

`report` prints part 1's metrics, then part 2's; exact definitions are in
[metrics.md §5](metrics.md#5-multi-agent-metrics). Both use the tools each
call made; DSH runs made before tool names were recorded need a re-export with
`python -m agent_cap.harbor export`.

## References

1. Y. Zheng et al. *AgentCgroup: Understanding and Controlling OS Resources of AI Agents.* [arXiv:2602.09345](https://arxiv.org/abs/2602.09345), 2026.
2. *Parallelizing Tool Execution and LLM Generation for Low-Latency Agent Serving.* [arXiv:2603.18897](https://arxiv.org/abs/2603.18897), 2026.
3. Z. Bian et al. *TokenCake: A KV-Cache-centric Serving Framework for LLM-based Multi-Agent Applications.* EuroSys 2027, [arXiv:2510.18586](https://arxiv.org/abs/2510.18586).
4. *HexAGenT: Efficient Agentic LLM Serving via Workflow- and Heterogeneity-Aware Scheduling.* [arXiv:2605.16637](https://arxiv.org/abs/2605.16637), 2026.
5. S. Qiu et al. *MAServeBench: Benchmarking Multi-Agent LLM Serving Systems with Hierarchical Collaboration Workloads.* [arXiv:2610.40293](https://arxiv.org/abs/2610.40293), 2026.
6. M. Choi, A. Joshi. *Adaptive KV Retention for LLM Agents at Human-Approval Timescales.* [arXiv:2608.30830](https://arxiv.org/abs/2608.30830), 2026.
7. Y. Zheng et al. *Semantics, Workflows, and Infrastructure: Understanding Agent Serving at Production Scale.* [arXiv:2609.34432](https://arxiv.org/abs/2609.34432), 2026.
8. Y. Kim et al. *Towards a Science of Scaling Agent Systems.* [arXiv:2512.08296](https://arxiv.org/abs/2512.08296), 2025.
9. D. Tran, D. Kiela. *Single-Agent LLMs Outperform Multi-Agent Systems on Multi-Hop Reasoning Under Equal Thinking Token Budgets.* [arXiv:2604.02460](https://arxiv.org/abs/2604.02460), 2026.
10. Z. Pan et al. *KVFlow: Efficient Prefix Caching for Accelerating LLM-Based Multi-Agent Workflows.* [arXiv:2507.07400](https://arxiv.org/abs/2507.07400), 2025.
11. R. Abhyankar et al. *InferCept: Efficient Intercept Support for Augmented Large Language Model Inference.* [arXiv:2402.01869](https://arxiv.org/abs/2402.01869), 2024.
