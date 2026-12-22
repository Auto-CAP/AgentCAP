# Router Benchmark Plan: Can Existing Routers Find the Best Agent Team?

A plan for the revised AgentCARD submission. AgentCARD finds the best
planner and executor pair by running every pair. A router is meant to make
that choice per task without running them all. We ask how well existing
routers do it on real agentic tasks, with API and self-hosted models.

## Prior work

- Router benchmarks (RouterBench [1], RouterArena [2], LLMRouter's xRouteBench [3], LLMRouterBench [11]) route one query to one model. Their tasks are single-turn questions, with no tools and no agent teams.
- TwinRouterBench [12] is the closest: it routes each step of a single agent's run (SWE-bench Verified, BFCL, PinchBench) to one of four model tiers. It has no teams or roles, and prices API tokens only.
- Outcomes are recorded once per query and model and replayed; none of these benchmarks measures how much a rerun changes the outcome, so their oracles count lucky successes.
- Multi-agent routers (MasRouter [4], EvoRouter [5], MeterRouter [6], MASA [7]) are evaluated on MMLU, GSM8K, HumanEval, MBPP and similar. Cost is API token price or a FLOPs proxy.
- Across 21 single-model routers, the top five differ by 0.22 points and all stay 10.6 to 29.4 points below the per-query oracle [8]. A static lookup by task type recovers most of what routing gains [9].
- We found no benchmark that scores the choice of a model per role of an agent team on real tasks, or that puts self-hosted and hybrid deployments, with their GPU cost, in the candidate set.

## What AgentCARD already has

- 148 planner and executor pairs over 5 agentic benchmarks (MCP-Atlas, SWE-bench, MedAgentBench, FinanceBench, IMO-AnswerBench), with API, self-hosted and hybrid costs.
- A per-task record for every run: the outcome in `output-data_*.jsonl`, and tokens and latency per request in `detailed-results_*.jsonl`.
- A first hint: the team picked on half of a benchmark's tasks is the best team on the other half in 4 of 5 benchmarks (Appendix C.5).

The paper reports only per-benchmark averages. The benchmark below needs the
per-task records, so it depends on the run directories of the paper's
experiments still being available.

## The routing problem

- **Unit.** One task. The router sees the task text (and the benchmark name, in one variant) and picks one team before the run.
- **Candidates.** The teams run on that benchmark: a planner model, an executor model, and where each is deployed. For example, SWE-bench has 64.
- **Replay.** Every task was already run with every candidate, so a router's choice is scored by looking up that run. No new model calls.

Routers that switch models in the middle of a run cannot be replayed this way
and are left out (see Limits).

## Routers compared

| Group | Routers | Code | How it is applied |
|---|---|---|---|
| Per-query, many models | kNN, MLP, SVM, matrix factorization, Elo, RouterDC, GraphRouter, Hybrid-LLM, CausalLM | LLMRouter library [3], MIT | Each team is one candidate "model" |
| Per-query, two models | RouteLLM (mf, bert, sw_ranking, causal_llm) [10] | Apache-2.0 | Strong and weak executor, planner fixed |
| Multi-agent | MasRouter [4], EvoRouter [5] | Apache-2.0 | Workflow fixed to plan-execute; the router picks the model per role; rewards come from the replay table |
| Ours, simple | Bottleneck-role rule | new | Per domain: a strong model for the bottleneck role (Shapley analysis on the training tasks), a cheap model for the other |

MeterRouter, ProgRouter, MASA and Star have no public code and are not
included.

## Reference points

| Name | Definition |
|---|---|
| Best single model | Best team with one model in both roles |
| Best fixed team | The team with the highest accuracy on the training tasks of a benchmark (AgentCARD's static selection) |
| Random at equal cost | The most accurate random mix of teams with the router's cost per task, chosen on the training tasks without looking at the task |
| Per-task oracle | For each task, the cheapest team that solves it |

## Questions and metrics

| # | Question | Metric |
|---|---|---|
| 1 | Is there anything for a router to gain? | Headroom |
| 2 | How much of it do routers capture? | Gap closed |
| 3 | Do routers save money at the same accuracy? | Cost to match |
| 4 | Do routers pick the frontier's hybrid teams? | Deployment and role choices |

## How each metric is computed

Example: 4 test tasks and 3 teams. Team A ($0.01 per task) solves tasks 1 and
4, team B ($0.04) solves 1 and 2, team C ($0.10) solves 1, 2 and 3.

### 1. Headroom

Oracle accuracy (share of tasks that at least one team solves) minus the best
fixed team's accuracy. A second number is the oracle's cost: each task run
with the cheapest team that solves it.

Example: the best fixed team is C, 3 of 4 at $0.10. The oracle solves 4 of 4
(A for task 4) at $0.04 per task. Headroom: **25 points**, at **2.5× lower
cost**.

### 2. Gap closed

(Router accuracy minus best fixed accuracy) divided by headroom, with the
router's cost per task no higher than the best fixed team's. The router's own
inference cost is included.

Example: a router picks A, B, C, C. It solves tasks 1, 2 and 3: 3 of 4, the
same as C. Gap closed: **0%**.

### 3. Cost to match

Sweep the router's cost setting. Take the cheapest setting whose accuracy
reaches the best fixed team's, and divide its cost per task by the best fixed
team's.

Example: the same router costs (0.01 + 0.04 + 0.10 + 0.10) / 4 = $0.0625 per
task: **0.625×** the cost of C at the same accuracy.

### 4. Deployment and role choices

For the teams a router picks: the share whose executor is self-hosted, the
share that are hybrid, and how often the router changes the planner or the
executor away from the best fixed team. Compared with the role AgentCARD's
Shapley analysis marks as the bottleneck of that benchmark.

Example, if C's executor is self-hosted: the picks A, B, C, C have a
self-hosted executor **50%** of the time, and change the executor from the best
fixed team C **50%** of the time and the planner never.

## Protocol

- **Splits.** Within each benchmark, 5 random halves for training and testing, as in Appendix C.5. A second setting trains on four benchmarks and tests on the fifth.
- **Inputs.** Task text only, and task text plus the benchmark name. The second tests whether a router does more than recognise the domain.
- **Costs.** Each run is priced three ways from its recorded tokens: all API, all self-hosted, hybrid.
- **Noise.** Agent runs vary between repeats, and an oracle built from single runs counts lucky successes. Repeat a sample of tasks 3 times per team and build the oracle from mean success.

## Steps

1. Export one table from the existing run directories: benchmark, task, task text, planner, executor, deployment, success, cost, tokens per role, latency (`python -m agent_cap.routing export`).
2. Compute headroom per benchmark (`python -m agent_cap.routing headroom`). **If headroom is near zero on every benchmark, stop here**: the finding is that a fixed team per domain is enough.
3. Convert the table to the LLMRouter data format and run its routers. This is replay, with no API cost.
4. Add RouteLLM, then adapt MasRouter and EvoRouter to the fixed workflow.
5. Add the bottleneck-role rule.
6. Run the repeats for noise, and fill the pairs that are missing from a benchmark's grid.

## Running steps 1 and 2

```bash
python -m agent_cap.routing export --runs <run directories> --configs configs/ \
  --prices prices.yaml --out router_table.jsonl --csv
python -m agent_cap.routing headroom --table router_table.jsonl
```

**`export`** searches the directories for team runs and writes one row per
task and team: outcome, cost, tokens per role, latency, task text.

- It reads both run layouts: the team runner's `metadata_*.json`, `output-data_*.jsonl` and `detailed-results_*.jsonl`, and the `results.jsonl` of `python -m agent_cap.agents`.
- API prices are taken from the experiment configs (`--configs`). Self-hosted models need an entry in the price file, in $ per million tokens (the numbers here are placeholders):

  ```yaml
  my-local-model: {input: 0.10, output: 0.46, cached_input: 0, self_hosted: true}
  ```

- The same model behind an API and self-hosted are two teams: `executor=m` and `executor=m@self-hosted`. A price entry `m@self-hosted` prices the second one.
- It lists the models that have no price and the rows that have no outcome, cost or task text.
- `--runs NAME=PATH` names the benchmark of the runs under a path, and `--task-text` supplies task texts, for runs that do not record them.
- To price the same runs another way (all API, all self-hosted), export again with another price file.

The run directories are only read. The table is derived from them and can be
rebuilt at any time, so `export` guards against what would change results
without anyone noticing:

- A run found twice (overlapping paths, a copied directory) counts once. Otherwise it would pass for a repeated run.
- A task whose requests do not add up to its recorded token totals gets no cost instead of a wrong one. Unreadable lines are listed with file and line number.
- `router_table.manifest.json` records each run's path, digest, accuracy and cost, the prices used, the commit, and everything left out. **Compare its per-run accuracy with the paper's tables before using the table.**
- `headroom.json` and `router_eval.json` name the digest of the table they came from. Both commands warn when the table no longer matches its manifest.

**`headroom`** prints, per benchmark, what step 2 needs. For the example above:

```
bench: 4 tasks, 3 teams, 1 run(s) per team and task
  tasks no team solves / every team solves / routable: 0.0% / 25.0% / 75.0%
  best fixed team, chosen and scored on all tasks: planner=p,executor=c@self-hosted (picked 1/1)
  best single model                  -
  mean over teams                58.3%
  best fixed team                75.0%
  per-task oracle               100.0%
  headroom                      +25.0 points
  cost per task: best fixed $0.1000, oracle $0.0400 (0.40x)
```

- By default the fixed team is chosen on half of the tasks and scored on the other half, over 5 random splits (`--splits`, `--train-fraction`); `--splits 0` chooses and scores on all tasks, as in the example.
- *Routable* tasks are those that some teams solve and others do not: the only tasks where a router's choice changes the outcome.
- Teams that ran fewer than 95% of a benchmark's tasks are left out, and then the tasks that a remaining team lacks or whose cost is unknown (`--min-coverage`). When more than 5% of the tasks have no cost, they are kept and the cost is reported as unknown.
- A team run several times on a task counts with its mean success. With one run per team and task, the tool warns that the headroom is an upper bound.

## Scoring a router

```bash
python -m agent_cap.routing evaluate --table router_table.jsonl --choices knn.jsonl masrouter.jsonl
```

**`evaluate`** computes metrics 2 to 4 by looking up each choice in the table.
A choice file has one JSON row per task:

```json
{"router": "knn", "setting": "0.5", "split": 0, "task_id": "t1", "team": "planner=a,executor=b", "router_cost_usd": 0.0001}
```

- Only `task_id` and `team` are required. `team` is a team label of the table, or `{"planner": "a", "executor": "b"}`; `@self-hosted` may be left out where only one deployment was run. `benchmark` is needed when the table has several.
- `setting` is one position of the router's cost knob. Gap closed uses the most accurate setting within the best fixed team's cost, cost to match the cheapest one that reaches its accuracy.
- `split` is one train/test split. **The tasks with a choice are the test tasks**; the best fixed team and the random mix are chosen on the rest. A file with a choice for every task leaves none, and the report says that the fixed team was picked in hindsight.
- `router_cost_usd` is the router's own cost for the task, added to the team's.

For the example above, with the picks A, B, C, C:

```
bench / myrouter
  4 test tasks, 1 split(s), 1 setting(s)
                               accuracy  cost/task
  best fixed team                 75.0%    $0.1000
  random at the same cost         64.6%    $0.0625
  router                          75.0%    $0.0625
  per-task oracle                100.0%
  gap closed: 0.0%
  cost to match: 0.625x
  picks: self-hosted executor 50.0%, hybrid 50.0%
  changed from the best fixed team: planner 0.0%, executor 50.0%
  the router chose for every task, so the best fixed team is picked in hindsight on the test tasks
```

When the table has all four teams of a pair of models (weak and strong in each
role), the report adds the bottleneck role from the Shapley values.

## Potential conclusions

1. **Either** the per-task oracle is far above the best fixed team, so routing agent teams can pay, **or** it is close, and one team per domain is enough.
2. **Either** existing routers close a good part of that gap, **or** they do no better than the best fixed team, as found for single-model routing [8].
3. **Either** multi-agent routers beat per-query routers once the workflow is fixed, **or** their advantage came from choosing the workflow.
4. **Either** routers find the hybrid teams on the frontier, **or** they stay with API teams and leave the saving from self-hosting unused.
5. **Either** a learned router beats the bottleneck-role rule, **or** the rule is enough.

## Limits

- Per-step routers (ProgRouter, Relay-Router, Switchcraft) change the run itself and need live runs, not replay.
- A benchmark has a few hundred tasks, which is little training data for a learned router. This is itself a property of agentic routing.
- MasRouter and EvoRouter were built to choose the workflow too. Fixing it needs code changes we have not made yet; EvoRouter also needs its own training data layout.
- The candidate set of a benchmark is the pairs AgentCARD ran, not every possible pair.

## References

1. Q. J. Hu et al. *RouterBench: A Benchmark for Multi-LLM Routing System.* [arXiv:2403.12031](https://arxiv.org/abs/2403.12031), 2024. Code: [withmartian/routerbench](https://github.com/withmartian/routerbench).
2. *RouterArena: An Open Platform for Comprehensive Comparison of LLM Routers.* [ICLR 2026](https://proceedings.iclr.cc/paper_files/paper/2026/file/4987bb24bc53c198785922d1bd9e18cf-Paper-Conference.pdf).
3. *LLMRouter: Unified Infrastructure for Developing, Evaluating, and Deploying LLM Routers.* [arXiv:2608.06867](https://arxiv.org/abs/2608.06867), 2026. Code: [ulab-uiuc/LLMRouter](https://github.com/ulab-uiuc/LLMRouter).
4. Y. Yue et al. *MasRouter: Learning to Route LLMs for Multi-Agent Systems.* ACL 2025, [arXiv:2502.11133](https://arxiv.org/abs/2502.11133). Code: [yanweiyue/masrouter](https://github.com/yanweiyue/masrouter).
5. *EvoRouter: Cost-Efficient Multi-Agent Routing via Insight-Guided On-Policy Distillation.* [arXiv:2610.35690](https://arxiv.org/abs/2610.35690), 2026. Code: [CenYangtze/EvoRouter](https://github.com/CenYangtze/EvoRouter).
6. *MeterRouter: Budget-Aware Dynamic Routing for Multi-Agent Systems.* [arXiv:2611.34327](https://arxiv.org/abs/2611.34327), 2026.
7. *MASA: Multi-Agent Asynchronous Structural Adaptation for Efficient Heterogeneous Agent Systems.* [arXiv:2611.40631](https://arxiv.org/abs/2611.40631), 2026.
8. *The Routing Plateau: Understanding the Accuracy Limits of LLM Routers.* [arXiv:2606.07587](https://arxiv.org/abs/2606.07587), 2026.
9. *Most of the LLM Routing Gap Is Task Type.* [arXiv:2608.23023](https://arxiv.org/abs/2608.23023), 2026.
10. I. Ong et al. *RouteLLM: Learning to Route LLMs with Preference Data.* ICLR 2025, [arXiv:2406.18665](https://arxiv.org/abs/2406.18665). Code: [lm-sys/RouteLLM](https://github.com/lm-sys/RouteLLM).
11. *LLMRouterBench: A Massive Benchmark and Unified Framework for LLM Routing.* [arXiv:2601.07206](https://arxiv.org/abs/2601.07206), 2026.
12. *TwinRouterBench: Generating Training Data and Evaluating LLM Routers in Agent Workflows.* [arXiv:2605.18859](https://arxiv.org/abs/2605.18859), 2026.
