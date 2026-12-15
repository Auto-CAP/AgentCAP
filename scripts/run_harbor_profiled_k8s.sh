#!/usr/bin/env bash
# Run a Harbor benchmark against a profiled vLLM pod on Kubernetes, then automatically
# pull the GPU kernel traces from the pod's PVC and attribute them to results.jsonl
# (writing agentcard.kernels into each row + kernels_summary.json beside the TEAS files).
#
# Supports two profiling modes:
#   PROFILE_MODE=rolling (default, for concurrent multi-task runs e.g. CONCURRENCY=4):
#     Periodically opens bounded /start_profile windows (ROLLING_MAX_ITERATIONS steps every
#     ROLLING_INTERVAL_SEC seconds) across the entire job so every task is sampled across
#     its lifecycle without OOMing vLLM or slowing throughput.
#   PROFILE_MODE=task (for CONCURRENCY=1 runs):
#     Uses Harbor's built-in --profile-kernels torch --profile-scope task per-trial windows.
#
# Examples:
#   # Full 103-task Single + Team2 profiled NL2Repo run on 2x H100:
#   bash scripts/run_harbor_profiled_k8s.sh single-full team2-full
#
#   # Single task (per-task window, concurrency 1):
#   PROFILE_MODE=task CONCURRENCY=1 TASK_MAX_ITERATIONS=500 \
#     bash scripts/run_harbor_profiled_k8s.sh mathverify
set -uo pipefail
cd "$(dirname "$0")/.."

export PATH="$PWD/.venv/bin:$HOME/bin:$PATH"
export AGENTCAP_METER_HOST="${AGENTCAP_METER_HOST:-host.containers.internal}"

MODEL="${MODEL:-Qwen/Qwen3.8-27B-FP8}"
TAG="${TAG:-$(echo "${MODEL##*/}" | tr '[:upper:]./' '[:lower:]--' | tr -cd 'a-z0-9-')}"
BASE_URL="${BASE_URL:-http://localhost:30000/v1}"
ENGINE_URL="${ENGINE_URL:-${BASE_URL%/v1}}"
DATASET="${DATASET:-datasets/nl2repo}"
CONCURRENCY="${CONCURRENCY:-4}"
CONTEXT_WINDOW="${CONTEXT_WINDOW:-262144}"
MAX_TOKENS="${MAX_TOKENS:-65536}"
TEAMMATES="${TEAMMATES:-2}"

K8S_NS="${K8S_NS:-eidf230ns}"
K8S_APP="${K8S_APP:-vllm-qwen38-27b-fp8-h100-prof}"
REMOTE_TRACE_DIR="${REMOTE_TRACE_DIR:-/workspace/traces/qwen38_27b_fp8}"
PORTFWD_TMUX_WINDOW="${PORTFWD_TMUX_WINDOW:-qwen38:portfwd}"
TASK_NAMES="${TASK_NAMES:-}"

PROFILE_MODE="${PROFILE_MODE:-rolling}"               # rolling | task
PROFILE_ENGINE="${PROFILE_ENGINE:-vllm}"              # vllm | sglang
PROFILE_ADMIN_KEY="${PROFILE_ADMIN_KEY:-}"            # Bearer token for SGLang 1.0 --admin-api-key
ROLLING_INTERVAL_SEC="${ROLLING_INTERVAL_SEC:-420}"   # 7 min between rolling samples
ROLLING_MAX_ITERATIONS="${ROLLING_MAX_ITERATIONS:-10}"
ROLLING_WINDOW_WAIT_SEC="${ROLLING_WINDOW_WAIT_SEC:-30}"
TASK_MAX_ITERATIONS="${TASK_MAX_ITERATIONS:-500}"

AUTO_RELEASE_GPUS="${AUTO_RELEASE_GPUS:-0}"

STAMP="${STAMP:-$(date +%Y%m%d_%H%M%S)}"
LOG_DIR="jobs/${TAG}_prof_queue_${STAMP}"
mkdir -p "$LOG_DIR"

log() {
    echo "[$(date '+%F %T')] $*" | tee -a "$LOG_DIR/queue.log"
}

get_pod() {
    kubectl -n "$K8S_NS" get pods -l "app=${K8S_APP}" --field-selector=status.phase=Running \
        -o jsonpath='{.items[0].metadata.name}' 2>/dev/null || true
}

wait_for_server() {
    until curl -sf "$BASE_URL/models" | grep -qF "$MODEL"; do
        log "waiting for $MODEL at $BASE_URL ..."
        sleep 30
    done
}

wait_for_docker() {
    systemctl --user is-active --quiet podman.socket 2>/dev/null || systemctl --user start podman.socket 2>/dev/null || true
    local attempt out
    for attempt in $(seq 1 12); do
        if timeout 15 docker info >/dev/null 2>&1 && timeout 8 docker info >/dev/null 2>&1; then
            return 0
        fi
        out=$(timeout 15 docker info 2>&1 | tail -n 10 || true)
        log "docker info preflight attempt $attempt failed/slow; retrying in 5s... ($out)"
        sleep 5
    done
    log "FATAL: docker info preflight did not stabilize after 12 attempts"
    return 1
}

rolling_sampler() {
    local job_name=$1
    local stop_flag=$2
    local win="${ROLLING_START_INDEX:-0}"
    # Wait briefly for containers to start issuing LLM requests before first sample.
    for _ in $(seq 1 90); do
        [ -f "$stop_flag" ] && return 0
        sleep 1
    done
    while [ ! -f "$stop_flag" ]; do
        win=$((win + 1))
        local prefix payload
        prefix=$(printf "%s__w%04d" "$job_name" "$win")
        if [ "$PROFILE_ENGINE" = "sglang" ]; then
            payload="{\"profile_prefix\":\"${prefix}\",\"num_steps\":${ROLLING_MAX_ITERATIONS},\"activities\":[\"GPU\"],\"with_stack\":false,\"record_shapes\":false}"
        else
            payload="{\"profile_prefix\":\"${prefix}\",\"max_iterations\":${ROLLING_MAX_ITERATIONS}}"
        fi
        local auth_hdr=()
        [ -n "$PROFILE_ADMIN_KEY" ] && auth_hdr=(-H "Authorization: Bearer ${PROFILE_ADMIN_KEY}")
        local code
        code=$(curl -s -o /dev/null -w "%{http_code}" -X POST "${ENGINE_URL}/start_profile" \
            -H "Content-Type: application/json" "${auth_hdr[@]}" \
            -d "$payload" 2>/dev/null || echo "000")
        if [ "$code" = "409" ]; then
            curl -sf -X POST "${ENGINE_URL}/stop_profile" "${auth_hdr[@]}" >/dev/null 2>&1 || true
            sleep 1
            code=$(curl -s -o /dev/null -w "%{http_code}" -X POST "${ENGINE_URL}/start_profile" \
                -H "Content-Type: application/json" "${auth_hdr[@]}" \
                -d "$payload" 2>/dev/null || echo "000")
        fi
        log "[sampler] window=${prefix} start HTTP=${code} (engine=${PROFILE_ENGINE}, steps=${ROLLING_MAX_ITERATIONS})"
        for _ in $(seq 1 "$ROLLING_WINDOW_WAIT_SEC"); do
            [ -f "$stop_flag" ] && break
            sleep 1
        done
        local scode
        scode=$(curl -s -o /dev/null -w "%{http_code}" -X POST "${ENGINE_URL}/stop_profile" "${auth_hdr[@]}" 2>/dev/null || echo "000")
        log "[sampler] window=${prefix} stop HTTP=${scode}"
        local rest=$((ROLLING_INTERVAL_SEC - ROLLING_WINDOW_WAIT_SEC))
        [ "$rest" -lt 10 ] && rest=10
        for _ in $(seq 1 "$rest"); do
            [ -f "$stop_flag" ] && return 0
            sleep 1
        done
    done
}

pull_and_attribute() {
    local job_name=$1
    local start_epoch=$2
    local out_dir="results/harbor/${job_name}"
    local results_jsonl="${out_dir}/results.jsonl"
    local local_traces="${out_dir}/traces"

    if [ ! -f "$results_jsonl" ]; then
        log "WARN: ${results_jsonl} missing; skipping trace attribution"
        return 0
    fi

    local pod
    pod=$(get_pod)
    if [ -z "$pod" ]; then
        log "WARN: no running pod for app=${K8S_APP}; cannot copy traces"
        return 1
    fi

    mkdir -p "$local_traces"
    log "PULLING traces from pod/${pod}:${REMOTE_TRACE_DIR} -> ${local_traces}"
    if [ "$PROFILE_MODE" = "rolling" ]; then
        kubectl -n "$K8S_NS" exec "$pod" -- bash -c "
            shopt -s nullglob
            cd '${REMOTE_TRACE_DIR}'
            files=( ${job_name}__*.trace.json.gz ${job_name}__*.trace.json )
            if [ \${#files[@]} -gt 0 ]; then
                tar -cf - \"\${files[@]}\"
            fi
        " | tar -xf - -C "$local_traces" 2>/dev/null || true
    else
        kubectl -n "$K8S_NS" exec "$pod" -- bash -c "
            cd '${REMOTE_TRACE_DIR}'
            mapfile -t files < <(find . -maxdepth 1 \( -name '*.trace.json.gz' -o -name '*.trace.json' \) -newermt '@${start_epoch}' -printf '%f\n')
            if [ \${#files[@]} -gt 0 ]; then
                tar -cf - \"\${files[@]}\"
            fi
        " | tar -xf - -C "$local_traces" 2>/dev/null || true
    fi

    local n_traces
    n_traces=$(find "$local_traces" -maxdepth 1 \( -name '*.trace.json.gz' -o -name '*.trace.json' \) | wc -l)
    log "COPIED ${n_traces} trace file(s) to ${local_traces}"
    if [ "$n_traces" -eq 0 ]; then
        log "WARN: 0 traces copied for ${job_name}"
        return 0
    fi

    log "ATTRIBUTING kernels -> ${results_jsonl} + ${out_dir}/kernels_summary.json"
    python -m agent_cap.profiling attribute \
        --results "$results_jsonl" \
        --traces "$local_traces" 2>&1 | tee -a "$LOG_DIR/queue.log"
    local arc=${PIPESTATUS[0]}
    log "ATTRIBUTE ${job_name} DONE rc=${arc}"
    return "$arc"
}

run_job() {
    local name=$1; shift
    local max_preflight_retries=2
    local attempt=0
    local rc=1
    local start_epoch
    start_epoch=$(date +%s)

    while true; do
        attempt=$((attempt + 1))
        wait_for_server
        if ! wait_for_docker; then
            log "ABORT queue: docker preflight failed before $name"
            exit 1
        fi

        local extra_prof=()
        local stop_flag="$LOG_DIR/.stop_sampler_${name}"
        local sampler_pid=""
        rm -f "$stop_flag"

        if [ "$PROFILE_MODE" = "task" ]; then
            extra_prof=(
                --profile-kernels torch
                --profile-engine "$PROFILE_ENGINE"
                --profile-url "$ENGINE_URL"
                --profile-scope task
                --profile-max-iterations "$TASK_MAX_ITERATIONS"
            )
        else
            rolling_sampler "$name" "$stop_flag" &
            sampler_pid=$!
        fi

        if [ -d "jobs/$name" ]; then
            log "RESUME $name (attempt $attempt, profile_mode=$PROFILE_MODE)"
            harbor jobs resume --job-path "jobs/$name" 2>&1 | tee -a "$LOG_DIR/$name.log"
            rc=${PIPESTATUS[0]}
            if [ "$rc" -eq 0 ]; then
                log "EXPORT $name -> results/harbor/$name"
                python -m agent_cap.harbor export --job-dir "jobs/$name" --dataset nl2repo \
                    --out "results/harbor/$name" --model "$MODEL" 2>&1 | tee -a "$LOG_DIR/$name.log"
                rc=${PIPESTATUS[0]}
            fi
        else
            log "START $name (attempt $attempt, profile_mode=$PROFILE_MODE)"
            python -m agent_cap.harbor run --harness dsh --meter \
                --benchmark nl2repo --dataset "$DATASET" \
                --model "$MODEL" --base-url "$BASE_URL" \
                --ak context_window="$CONTEXT_WINDOW" \
                --ak max_tokens="$MAX_TOKENS" \
                --job-name "$name" "${extra_prof[@]}" "$@" 2>&1 | tee "$LOG_DIR/$name.log"
            rc=${PIPESTATUS[0]}
        fi

        if [ -n "$sampler_pid" ]; then
            touch "$stop_flag"
            wait "$sampler_pid" 2>/dev/null || true
            rm -f "$stop_flag"
            local stop_hdr=()
            [ -n "$PROFILE_ADMIN_KEY" ] && stop_hdr=(-H "Authorization: Bearer ${PROFILE_ADMIN_KEY}")
            curl -sf -X POST "${ENGINE_URL}/stop_profile" "${stop_hdr[@]}" >/dev/null 2>&1 || true
        fi

        log "END $name rc=$rc"
        if [ "$rc" -eq 0 ]; then
            pull_and_attribute "$name" "$start_epoch" || true
            return 0
        fi

        if [ "$attempt" -le "$max_preflight_retries" ] \
            && [ ! -d "jobs/$name" ] \
            && grep -q "Docker daemon is not running" "$LOG_DIR/$name.log"; then
            log "RETRY $name after transient Docker preflight failure (attempt $attempt/$max_preflight_retries)"
            sleep 5
            continue
        fi

        log "ABORT queue after $name failed (rc=$rc)"
        exit "$rc"
    done
}

STAGES=("$@")
if [ "${#STAGES[@]}" -eq 0 ]; then
    STAGES=(single-full team2-full)
fi

for stage in "${STAGES[@]}"; do
    case "$stage" in
        mathverify)
            run_job "nl2repo-${TAG}-dsh-team${TEAMMATES}-prof-mathverify-${STAMP}" \
                --ak teammates="$TEAMMATES" --task-names math-verify --concurrency 1
            ;;
        single-full)
            if [ -n "$TASK_NAMES" ]; then
                run_job "nl2repo-${TAG}-dsh-single-prof-full-${STAMP}" \
                    --concurrency "$CONCURRENCY" --task-names "$TASK_NAMES"
            else
                run_job "nl2repo-${TAG}-dsh-single-prof-full-${STAMP}" \
                    --concurrency "$CONCURRENCY"
            fi
            ;;
        team2-full)
            if [ -n "$TASK_NAMES" ]; then
                run_job "nl2repo-${TAG}-dsh-team${TEAMMATES}-prof-full-${STAMP}" \
                    --ak teammates="$TEAMMATES" --concurrency "$CONCURRENCY" --task-names "$TASK_NAMES"
            else
                run_job "nl2repo-${TAG}-dsh-team${TEAMMATES}-prof-full-${STAMP}" \
                    --ak teammates="$TEAMMATES" --concurrency "$CONCURRENCY"
            fi
            ;;
        *)
            log "FATAL: unknown stage '$stage' (expected: mathverify, single-full, team2-full)"
            exit 2
            ;;
    esac
done

log "PROFILED QUEUE DONE"

if [ "$AUTO_RELEASE_GPUS" = "1" ]; then
    log "AUTO_RELEASE_GPUS=1 — releasing 2x H100 GPUs (app=${K8S_APP})"
    kubectl -n "$K8S_NS" delete job -l "app=${K8S_APP}" --ignore-not-found 2>&1 | tee -a "$LOG_DIR/queue.log"
    kubectl -n "$K8S_NS" delete svc "${K8S_APP}" --ignore-not-found 2>&1 | tee -a "$LOG_DIR/queue.log"
    tmux kill-window -t "${PORTFWD_TMUX_WINDOW}" 2>/dev/null || true
    log "GPUs released."
fi
