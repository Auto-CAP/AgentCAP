# Run the H100 vs H200 comparison

The same coding team runs the same tasks on two GPUs, one GPU after the other.
This page has the commands; [multi_agent.md](multi_agent.md) says what is
measured and why.

Run everything from the root of the repository, on the machine that has
`kubectl` and Docker (or Podman).

## Once

Skip what you already have. Python must be 3.12 or newer: with an older one, pip
leaves Harbor out without an error.

```bash
python3 -m venv .venv && .venv/bin/pip install -e ".[harbor]"
git clone https://github.com/multimodal-art-projection/NL2RepoBench
.venv/bin/python -m agent_cap.harbor adapt nl2repo --source NL2RepoBench --out datasets/nl2repo
bash scripts/build_nl2repo_dsh_base.sh --apply   # optional: tasks start faster
```

## 1. Start the server

In terminal 1:

```bash
export GPU=h100x2
kubectl -n eidf230ns create -f k8s/serve_qwen38_27b_fp8_vllm_${GPU}_compare.yaml
kubectl -n eidf230ns logs -l app=vllm-qwen38-cmp-$GPU --tail=-1 -f
```

Wait for the line `compare: h100x2 is up`, press Ctrl-C, and leave this running:

```bash
bash k8s/port_forward_llm.sh vllm-qwen38-cmp-$GPU 30000
```

## 2. Run the team

In terminal 2, one task first, to see that everything works:

```bash
export GPU=h100x2
export MODEL=Qwen/Qwen3.8-27B-FP8 CONTEXT_WINDOW=262144 MAX_TOKENS=65536 TAG=qwen38-$GPU STAMP=cmp1
bash scripts/queue_nl2repo_dsh.sh mathverify
```

Then all tasks:

```bash
bash scripts/queue_nl2repo_dsh.sh team2-full
```

## 3. Stop the server

Press Ctrl-C in terminal 1, then free the GPUs:

```bash
kubectl -n eidf230ns delete job,svc -l app=vllm-qwen38-cmp-$GPU
```

## 4. Do the same on the H200

Repeat steps 1 to 3 with `export GPU=h200x2` in both terminals, and run the
`export MODEL=...` line again. This server's log also lists what differs from
the H100 server: only the GPU, its driver and the CPU should.

## 5. Compare

```bash
R=results/harbor
.venv/bin/python -m agent_cap.metrics validate \
  --results $R/nl2repo-qwen38-h100x2-dsh-team2-full-cmp1/results.jsonl \
  --other $R/nl2repo-qwen38-h200x2-dsh-team2-full-cmp1/results.jsonl
.venv/bin/python -m agent_cap.metrics report --gpus 2 \
  --results $R/nl2repo-qwen38-h100x2-dsh-team2-full-cmp1/results.jsonl
```

`validate` prints how much faster the team was on the H200, and how well the
H100 run predicted it. `report` prints where the time went. Read the warnings
at the end of both before the numbers.

To try this after the single task, replace `full` with `mathverify` in the paths.

## DeepSeek instead of Qwen

The same steps, H100 first, with these changes:

| | Qwen3.8-27B | DeepSeek-V4.1-Flash |
| :--- | :--- | :--- |
| `GPU` | `h100x2`, then `h200x2` | `h100x4`, then `h200x4` |
| File | `serve_qwen38_27b_fp8_vllm_${GPU}_compare.yaml` | `serve_dsv41_flash_1214_sglang_${GPU}_compare.yaml` |
| App and service | `vllm-qwen38-cmp-$GPU` | `sglang-dsv41-cmp-$GPU` |
| `report` | `--gpus 2` | `--gpus 4` |

```bash
export MODEL=deepseek-ai/DeepSeek-V4.1-Flash-1214 CONTEXT_WINDOW=131072 MAX_TOKENS=32768 CONCURRENCY=2 TAG=dsv41-$GPU STAMP=cmp1
```

Keep `CONCURRENCY=2`: these servers run 6 requests at once, which is two teams
of three agents.

## If something is wrong

- **No log, or the pod is `Pending`:** no GPUs are free yet. See
  `kubectl -n eidf230ns get pods -l app=vllm-qwen38-cmp-$GPU`.
- **The run prints `waiting for ... at http://localhost:30000/v1`:** the server
  is not up, or the port forward of step 1 is not running.
- **Running a comparison again:** use a new `STAMP`, e.g. `cmp2`.
