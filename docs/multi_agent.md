# Multi-Agent Coding on One Serving Machine

One model on one machine (vLLM, e.g. Qwen3.8-27B-FP8 on 2×H100), running a
DSH coding team on NL2Repo.

## Question

**If the GPU were twice as fast, how much faster would a coding team finish?**

The answer says whether a faster GPU is worth it for multi-agent coding, and
which part of it matters: compute (prefill) or HBM bandwidth (decode).

## Prior work

- For a single coding agent, tools and containers take 55–60% of task time, not the GPU [1].
- Tool time sits directly on an agent's critical path [2].
- Serving systems give priority to agents on the critical path [3] [4], and faster serving does not always make tasks finish sooner [5].

We answer the question for a real multi-agent coding team: a DSH lead with
teammates on NL2Repo.

## Why a team is different

A single agent is one chain of steps: every model call delays the end of the
task. In a team, agents run in parallel, and only one chain decides when the
task ends: the **critical path**.

- A faster GPU only helps the model calls on the critical path. Calls off it
  finish earlier, but the task does not end sooner.
- Once the GPU is faster, another chain, one with more tool time, can become
  the critical path.

## Example

![Critical path of a lead and two teammates](figures/multi_agent_example.png)

*Made-up example: the lead spawns two teammates and waits for them.*

The critical path runs lead → teammate 2 → lead and takes 10 s: 6 s of model
calls, 3 s of `bash`, 1 s to spawn teammate 2. Teammate 1 is not on it: it
reports 1 s before the lead needs it.

- **GPU share of the critical path:** 6 / 10 = 60%.
- **GPU 2× faster:** the calls take 3 s, the tools and the spawn still 4 s:
  7 s in all, **1.43× faster**.
- **Infinitely fast GPU:** 4 s, **2.5× faster at most**.

## Metrics

| Metric | What it tells |
|---|---|
| Task speedup with a 2× faster GPU | The answer to the question |
| Task speedup with an infinitely fast GPU | The most any GPU can give; the rest is tools and hand-offs |
| GPU share of the critical path, as prefill and decode | Where the GPU's part goes: compute (prefill) or HBM bandwidth (decode) |
| Task speedup with only prefill, or only decode, 2× faster | Which upgrade pays: more compute, or more HBM bandwidth (e.g. H100 → H200) |

## How it is computed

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

## How we measure

1. Serve the model with vLLM.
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

`report` prints these metrics first. Below them it prints other multi-agent
metrics (memory held by waiting agents, overlap, coordination), defined in
[metrics.md §5](metrics.md#5-multi-agent-metrics). DSH runs made before tool
names were recorded need a re-export with `python -m agent_cap.harbor export`.

## Potential conclusions

1. **Either** the GPU is a small part of a team's critical path, and a faster
   GPU barely speeds the team up: tools and hand-offs decide, so faster
   sandboxes and fewer hand-offs matter more. **Or** it is most of it, and a
   faster GPU speeds the team up almost in proportion.
2. **Either** decode dominates the GPU's part, and HBM bandwidth is the upgrade
   that pays. **Or** prefill does, and compute is.

## References

1. Y. Zheng et al. *AgentCgroup: Understanding and Controlling OS Resources of AI Agents.* [arXiv:2602.09345](https://arxiv.org/abs/2602.09345), 2026.
2. *Parallelizing Tool Execution and LLM Generation for Low-Latency Agent Serving.* [arXiv:2603.18897](https://arxiv.org/abs/2603.18897), 2026.
3. Z. Bian et al. *TokenCake: A KV-Cache-centric Serving Framework for LLM-based Multi-Agent Applications.* EuroSys 2027, [arXiv:2510.18586](https://arxiv.org/abs/2510.18586).
4. *HexAGenT: Efficient Agentic LLM Serving via Workflow- and Heterogeneity-Aware Scheduling.* [arXiv:2605.16637](https://arxiv.org/abs/2605.16637), 2026.
5. S. Qiu et al. *MAServeBench: Benchmarking Multi-Agent LLM Serving Systems with Hierarchical Collaboration Workloads.* [arXiv:2610.40293](https://arxiv.org/abs/2610.40293), 2026.
