#!/usr/bin/env bash
# Concurrency sweep for the memory-bound claim (docs/metrics.md section 5).
#
# Runs the same tasks as a single agent and as a team at each concurrency level,
# sampling the engine's /metrics during every run, then reports for each
# configuration where tasks per GPU-hour stop growing and whether KV memory,
# compute or something else is exhausted at that point.
#
#   MODEL=Qwen/Qwen3.8-27B-FP8 BASE_URL=http://localhost:30000/v1 GPUS=2 PEAK_TFLOPS=1979 \
#   TASK_NAMES=math-verify,... CONCURRENCIES="1 2 4 8 16" bash scripts/sweep_concurrency.sh
#
# Start vLLM with --enable-prompt-tokens-details (cached tokens) and, if your
# version has it, --enable-mfu-metrics (FLOPs for MFU). Use the same task set for
# every run (TASK_NAMES, or N_TASKS for the first N), with at least as many tasks
# as the highest concurrency.
set -uo pipefail
cd "$(dirname "$0")/.."

MODEL="${MODEL:-Qwen/Qwen3.8-27B-FP8}"
BASE_URL="${BASE_URL:-http://localhost:30000/v1}"
BENCHMARK="${BENCHMARK:-nl2repo}"
DATASET="${DATASET:-datasets/nl2repo}"
HARNESS="${HARNESS:-dsh}"                     # dsh | capagent
TEAMMATES="${TEAMMATES:-2}"
CONFIGS="${CONFIGS:-single team${TEAMMATES}}"  # dsh: single, teamN; capagent: single, plan-execute, supervisor
CONCURRENCIES="${CONCURRENCIES:-1 2 4 8}"
TASK_NAMES="${TASK_NAMES:-}"
N_TASKS="${N_TASKS:-16}"
GPUS="${GPUS:-1}"
PEAK_TFLOPS="${PEAK_TFLOPS:-}"                 # per GPU at the GEMM precision: H100 SXM 1979 (FP8), 989 (BF16)
INTERVAL="${INTERVAL:-2}"
RESET_PREFIX_CACHE="${RESET_PREFIX_CACHE:-0}"  # 1: POST /reset_prefix_cache before each run (vLLM dev mode)
STAMP="${STAMP:-$(date +%Y%m%d_%H%M%S)}"
read -r -a EXTRA <<< "${EXTRA_ARGS:-}"         # e.g. "--ak context_window=262144 --ak max_tokens=65536"

ENGINE_URL="${ENGINE_URL:-${BASE_URL%/v1}}"
if [ -n "$TASK_NAMES" ]; then TASKS=(--task-names "$TASK_NAMES"); else TASKS=(--n-tasks "$N_TASKS"); fi
results=()

for cfg in $CONFIGS; do
    cfg_args=()
    case "$HARNESS:$cfg" in
        dsh:single) cfg_args=(--harness dsh --meter) ;;
        dsh:team*) cfg_args=(--harness dsh --meter --ak "teammates=${cfg#team}") ;;
        capagent:single) cfg_args=(--harness capagent) ;;
        capagent:*) cfg_args=(--harness capagent --strategy "$cfg") ;;
        *) echo "unknown config $HARNESS:$cfg" >&2; exit 2 ;;
    esac
    for c in $CONCURRENCIES; do
        job="sweep-${cfg}-c${c}-${STAMP}"
        if [ "$RESET_PREFIX_CACHE" = "1" ]; then
            curl -s -X POST "${ENGINE_URL}/reset_prefix_cache" >/dev/null || true
        fi
        echo "[$(date '+%F %T')] ${job}" >&2
        python -m agent_cap.harbor run "${cfg_args[@]}" \
            --benchmark "$BENCHMARK" --dataset "$DATASET" "${TASKS[@]}" \
            --model "$MODEL" --base-url "$BASE_URL" --concurrency "$c" \
            --engine-metrics --engine-metrics-url "$ENGINE_URL" --engine-metrics-interval "$INTERVAL" \
            --job-name "$job" --export-dir "results/harbor/${job}" "${EXTRA[@]}"
        results+=("results/harbor/${job}/results.jsonl")
    done
done

summary=(--results "${results[@]}" --gpus "$GPUS" --out "results/harbor/sweep-${STAMP}.csv" --plot)
[ -n "$PEAK_TFLOPS" ] && summary+=(--peak-tflops "$PEAK_TFLOPS")
python -m agent_cap.metrics sweep "${summary[@]}"
