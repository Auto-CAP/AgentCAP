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

*Made-up example: the lead spawns a worker and waits for it.*

## Questions and metrics

| # | Question | Metric | Ref. |
|---|---|---|---|
| 1 | Do many contexts sit in memory while few compute? | Active vs alive agents | [1] |
| 2 | Is that memory held while agents wait on each other? | Memory idle waiting on other agents | [1] [2] |
| 3 | Do agents call the model together, so the GPU can batch them? | Overlap | [3] |
| 4 | How much compute goes to coordination? | Coordination share | [4] [5] |

## What the answers are for

1. Which one limits how many teams fit on one machine: memory or compute.
2. Whether the engine should offload a waiting lead's KV cache, and bring it back when teammates report [1] [6].
3. Whether more teammates fill the GPU, or only add memory.
4. How much compute better coordination could save.

## How each metric is computed

Each model call in `results.jsonl` gives: the agent, start $s$, end $e$,
prompt tokens $p$ (of which $c$ cached), output tokens $o$, and the tools it
called. $s'$ is the start of the same agent's next call; $T$ is the task's time.

**1. Active vs alive agents**

$$\text{alive} = \frac{1}{T}\sum_{\text{agents}} (\text{last } e - \text{first } s) \qquad \text{active} = \frac{1}{T}\sum_{\text{agents}} \text{time in calls}$$

Example: 1.78 alive, 0.67 active (figure, panel b).

**2. Memory idle waiting on other agents**

After each call, the agent's context ($p + o$ tokens) stays cached until $s'$.

$$\text{metric} = \frac{\sum_{\text{waits on agents}} (p + o)(s' - e)}{\sum_{\text{calls}} (p + o)(s' - s)}$$

A wait is on another agent when the call before it used `wait_agent`,
`spawn_teammate`, ... or no tool. Example: 28%.

**3. Overlap**

$$\text{overlap} = \frac{\text{time with 2 or more calls running}}{\text{time with at least 1 call running}}$$

Example: 0%.

**4. Coordination share**

$$\text{share} = \frac{\sum_{\text{coordination calls}} (p - c + o)}{\sum_{\text{calls}} (p - c + o)}$$

Coordination calls are the lead's, and any call that uses a coordination tool.
Example: 29%.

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

- **If many contexts sit idle (1, 2) and calls rarely overlap (3):** a coding
  team costs GPU memory, not compute. Serving it well means offloading a
  waiting agent's context and bringing it back before it resumes [1] [2] [6].
- **If most contexts compute and calls often overlap:** the team batches well
  and uses the GPU better.

NL2Repo numbers: pending.

## References

1. Z. Bian et al. *TokenCake: A KV-Cache-centric Serving Framework for LLM-based Multi-Agent Applications.* EuroSys 2027, [arXiv:2510.18586](https://arxiv.org/abs/2510.18586).
2. M. Choi, A. Joshi. *Adaptive KV Retention for LLM Agents at Human-Approval Timescales.* [arXiv:2608.30830](https://arxiv.org/abs/2608.30830), 2026.
3. Y. Zheng et al. *Semantics, Workflows, and Infrastructure: Understanding Agent Serving at Production Scale.* [arXiv:2609.34432](https://arxiv.org/abs/2609.34432), 2026.
4. Y. Kim et al. *Towards a Science of Scaling Agent Systems.* [arXiv:2512.08296](https://arxiv.org/abs/2512.08296), 2025.
5. D. Tran, D. Kiela. *Single-Agent LLMs Outperform Multi-Agent Systems on Multi-Hop Reasoning Under Equal Thinking Token Budgets.* [arXiv:2604.02460](https://arxiv.org/abs/2604.02460), 2026.
6. Z. Pan et al. *KVFlow: Efficient Prefix Caching for Accelerating LLM-Based Multi-Agent Workflows.* [arXiv:2507.07400](https://arxiv.org/abs/2507.07400), 2025.
7. R. Abhyankar et al. *InferCept: Efficient Intercept Support for Augmented Large Language Model Inference.* [arXiv:2402.01869](https://arxiv.org/abs/2402.01869), 2024.
