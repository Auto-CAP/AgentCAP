# Multi-Agent Coding on One Serving Machine

One model on one machine (vLLM, e.g. Qwen3.8-27B-FP8 on 2×H100), running a
DSH coding team on NL2Repo.

## Prior work

- Agents waiting on tools leave their KV cache idle in GPU memory [1].
- Keeping that cache can cut goodput by 41%; dropping it makes resuming ~10× slower [2].
- Caches are often dropped just before reuse [6]; recomputing them takes 37–40% of forward time [7].
- Sibling agent requests rarely run at the same time [3].
- Multi-agent systems add overhead on tool-heavy tasks [4] [5].

## What we found

- Each teammate has its own context: a lead with N teammates holds up to N + 1.
- The lead calls `spawn_teammate`, then waits in `wait_agent` with its context still cached.
- Teammates alternate model calls with `bash`.

![Timeline of a lead and one worker](figures/multi_agent_example.png)

*Made-up example: the lead spawns two teammates and waits for them. Shaded: two calls at once.*

## Questions and metrics

| # | Question | Metric | Ref. |
|---|---|---|---|
| 1 | Do many contexts sit in memory while few compute? | Active vs alive agents | [1] |
| 2 | Is that memory held while agents wait on each other? | Memory idle waiting on other agents | [1] [2] |
| 3 | Do agents call the model together, so the GPU can batch them? | Overlap | [3] |
| 4 | How much compute goes to coordination? | Coordination share | [4] [5] |

## What the answers are for

### 1. How many teams one machine can run

Every alive agent needs its context in the KV cache, whether it computes or
not. For example, if vLLM's KV cache holds 500k tokens and each context is 64k
tokens, at most 7 contexts fit: two teams of a lead and two teammates, even if
the GPU only ever computes for one agent at a time.

- If alive is well above active, memory, not compute, caps the number of
  teams. Make room in the KV cache (FP8 KV cache, offloading to CPU memory,
  fewer teammates); a faster GPU would not help.
- If alive is close to active, the memory is in use, and compute is the limit.

### 2. Whether to offload a waiting lead's KV cache

Once the lead calls `wait_agent`, it will not call the model until a teammate
reports back, but its context still occupies GPU memory.

- If the share is large, move the lead's KV cache to CPU memory when it calls
  `wait_agent`, and copy it back when a teammate reports. That frees GPU memory
  for other agents, and the lead does not recompute its context [1] [6].
- If the share is small, this is not worth building.

### 3. Whether more teammates make better use of the GPU

In each decode step the GPU reads the model weights once, for all running
requests together, so two requests in one step take about as long as one.
This is batching.

- If overlap is high, teammates call the model together and share steps: more
  teammates use the GPU better.
- If overlap is low, each step serves one agent: more teammates only add
  contexts to memory. To fill the GPU, run more tasks at once instead.

### 4. How much the team's coordination costs

Spawning teammates, waiting, reading their reports and merging are model calls
too: the GPU processes their prompts and generates their output, but they write
no code.

- If the share is large, shorten hand-offs and reports, check in less often, or
  use fewer teammates.
- If the share is small, coordination costs the GPU little.

## How each metric is computed

Each model call in `results.jsonl` gives: the agent, start $s$, end $e$,
prompt tokens $p$ (of which $c$ cached), output tokens $o$, and the tools it
called. $s'$ is the start of the same agent's next call; $T$ is the task's time.

**1. Active vs alive agents**

$$\text{alive} = \frac{1}{T}\sum_{\text{agents}} (\text{last } e - \text{first } s) \qquad \text{active} = \frac{1}{T}\sum_{\text{agents}} \text{time in calls}$$

Both are the average number of agents over the task, i.e. the area under the
line in panel b of the figure divided by the task's 10 s:

- alive: lead 10 s + teammate 1 7 s + teammate 2 7 s = 24 agent·s, over 10 s
  = **2.4**. On average, 2.4 contexts sit in the KV cache.
- active: lead 2 s + 4 s + 4 s in calls = 10 agent·s, over 10 s = **1.0**. On
  average, 1 agent is computing.

So only 1.0 / 2.4 = 42% of the contexts held are in use at any moment.

**2. Memory idle waiting on other agents**

After each call, the agent's context ($p + o$ tokens) stays cached until $s'$.

$$\text{metric} = \frac{\sum_{\text{waits on agents}} (p + o)(s' - e)}{\sum_{\text{calls}} (p + o)(s' - s)}$$

A wait is on another agent when the call before it used `wait_agent`,
`spawn_teammate`, ... or no tool. Example: 19%.

**3. Overlap**

$$\text{overlap} = \frac{\text{time with 2 or more calls running}}{\text{time with at least 1 call running}}$$

Example: 2 s of 8 s = 25% (shaded in the figure).

**4. Coordination share**

$$\text{share} = \frac{\sum_{\text{coordination calls}} (p - c + o)}{\sum_{\text{calls}} (p - c + o)}$$

Coordination calls are the lead's, and any call that uses a coordination tool.
Example: 20%.

The example's token counts, worked out by hand:
[metrics.md §5](metrics.md#worked-example).

## How we measure

1. Serve the model with vLLM `--enable-prompt-tokens-details`, so responses report cached tokens.
2. Run the team through Harbor with `--meter`, which records every model call:

   ```bash
   python -m agent_cap.harbor run --harness dsh --meter --ak teammates=2 \
     --benchmark nl2repo --dataset datasets/nl2repo \
     --model Qwen/Qwen3.8-27B-FP8 --base-url http://localhost:30000/v1
   ```

3. Compute the metrics:

   ```bash
   python -m agent_cap.metrics report --results results/harbor/<job>/results.jsonl --gpus 2
   ```

## Conclusion to share

### If the questions come out as prior work suggests

A multi-agent coding team on one serving machine is limited by GPU memory, not
by compute:

1. **Memory caps the number of teams.** Each teammate adds a context to the KV
   cache, while the GPU computes for only about one agent at a time (metric 1).
   A machine runs out of KV cache long before it runs out of compute.
2. **Waiting on each other wastes memory.** A lead in `wait_agent` holds its
   context the whole time its teammates work (metric 2). The harness knows when
   that wait starts and ends, so the engine can move the lead's KV cache to CPU
   memory and bring it back just in time, freeing GPU memory without
   recomputation [1] [6].
3. **More teammates do not fill the GPU.** Their calls rarely overlap, so
   extra teammates add contexts but no batching (metric 3). To use the GPU
   better, run more tasks at once instead.
4. **Coordination is a tax on the GPU.** Part of the compute goes to spawning,
   waiting and merging (metric 4); shorter hand-offs and reports cut it.

Serving multi-agent coding well is then a memory problem: offload waiting
agents' KV caches, make the KV cache larger (e.g. FP8 KV cache), and size a
machine by how many contexts it must hold rather than by its compute.

### If they do not

If most contexts compute and teammates often call the model together, the team
batches well: more teammates make better use of the GPU, compute is the limit,
and offloading waiting agents' KV caches matters little. The answers can also
be mixed, e.g. a lead that holds idle memory while its teammates batch well;
then both points apply.

### What is new

Prior work measures agents that wait on tools or on human approval [1] [2] [7]. A team adds a second
kind of waiting, agents waiting on each other, and metric 2 measures how much
GPU memory it holds.

## References

1. Z. Bian et al. *TokenCake: A KV-Cache-centric Serving Framework for LLM-based Multi-Agent Applications.* EuroSys 2027, [arXiv:2510.18586](https://arxiv.org/abs/2510.18586).
2. M. Choi, A. Joshi. *Adaptive KV Retention for LLM Agents at Human-Approval Timescales.* [arXiv:2608.30830](https://arxiv.org/abs/2608.30830), 2026.
3. Y. Zheng et al. *Semantics, Workflows, and Infrastructure: Understanding Agent Serving at Production Scale.* [arXiv:2609.34432](https://arxiv.org/abs/2609.34432), 2026.
4. Y. Kim et al. *Towards a Science of Scaling Agent Systems.* [arXiv:2512.08296](https://arxiv.org/abs/2512.08296), 2025.
5. D. Tran, D. Kiela. *Single-Agent LLMs Outperform Multi-Agent Systems on Multi-Hop Reasoning Under Equal Thinking Token Budgets.* [arXiv:2604.02460](https://arxiv.org/abs/2604.02460), 2026.
6. Z. Pan et al. *KVFlow: Efficient Prefix Caching for Accelerating LLM-Based Multi-Agent Workflows.* [arXiv:2507.07400](https://arxiv.org/abs/2507.07400), 2025.
7. R. Abhyankar et al. *InferCept: Efficient Intercept Support for Augmented Large Language Model Inference.* [arXiv:2402.01869](https://arxiv.org/abs/2402.01869), 2024.
