#!/usr/bin/env bash
# Sequential NL2Repo queue for any OpenAI-compatible model via DeepSeek Harness (Harbor):
#   1. mathverify  : math-verify, DSH agent team (lead + 2 teammates, concurrency 1)
#   2. team2-full  : all 103 tasks, DSH agent team (lead + 2 teammates)
#   3. single-full : all 103 tasks, single DSH agent (baseline)
#
# Examples:
#   MODEL=Qwen/Qwen3.8-27B-FP8 CONTEXT_WINDOW=262144 MAX_TOKENS=65536 \
#     bash scripts/queue_nl2repo_dsh.sh
#   MODEL=zai-org/GLM-5.3-Flash CONTEXT_WINDOW=131072 MAX_TOKENS=32768 \
#     bash scripts/queue_nl2repo_dsh.sh mathverify
#
# Aborts immediately if a run fails (retrying up to 2x only on transient Docker preflight timeouts).
set -uo pipefail
cd "$(dirname "$0")/.."

# Ensure consistent .venv (python + harbor) and ~/bin (docker -> podman shim) regardless of tmux shell init.
export PATH="$PWD/.venv/bin:$HOME/bin:$PATH"

MODEL="${MODEL:?set MODEL (e.g. Qwen/Qwen3.8-27B-FP8 or zai-org/GLM-5.3-Flash)}"
TAG="${TAG:-$(echo "${MODEL##*/}" | tr '[:upper:]./' '[:lower:]--' | tr -cd 'a-z0-9-')}"
BASE_URL="${BASE_URL:-http://localhost:30000/v1}"
DATASET="${DATASET:-datasets/nl2repo}"
CONCURRENCY="${CONCURRENCY:-4}"
CONTEXT_WINDOW="${CONTEXT_WINDOW:-131072}"
MAX_TOKENS="${MAX_TOKENS:-32768}"
TEAMMATES="${TEAMMATES:-2}"

# Rootless podman (docker compose -> podman API): host.containers.internal reaches
# this VM, where AgentCAP's metering proxy listens.
export AGENTCAP_METER_HOST="${AGENTCAP_METER_HOST:-host.containers.internal}"

STAMP="${STAMP:-$(date +%Y%m%d_%H%M%S)}"
LOG_DIR="jobs/${TAG}_queue_${STAMP}"
mkdir -p "$LOG_DIR"

log() {
    echo "[$(date '+%F %T')] $*" | tee -a "$LOG_DIR/queue.log"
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

run() {
    local name=$1; shift
    local max_preflight_retries=2
    local attempt=0
    local rc=1

    while true; do
        attempt=$((attempt + 1))
        wait_for_server
        if ! wait_for_docker; then
            log "ABORT queue: docker preflight failed before $name"
            exit 1
        fi
        log "START $name (attempt $attempt)"
        python -m agent_cap.harbor run --harness dsh --meter \
            --benchmark nl2repo --dataset "$DATASET" \
            --model "$MODEL" --base-url "$BASE_URL" \
            --ak context_window="$CONTEXT_WINDOW" \
            --ak max_tokens="$MAX_TOKENS" \
            --job-name "$name" "$@" 2>&1 | tee "$LOG_DIR/$name.log"
        rc=${PIPESTATUS[0]}
        log "END $name rc=$rc"

        if [ "$rc" -eq 0 ]; then
            return 0
        fi

        # Retry only if Harbor failed in preflight before creating the job directory.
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
    STAGES=(mathverify team2-full single-full)
fi

for stage in "${STAGES[@]}"; do
    case "$stage" in
        mathverify)
            run "nl2repo-${TAG}-dsh-team${TEAMMATES}-mathverify-${STAMP}" --ak teammates="$TEAMMATES" --task-names math-verify
            ;;
        team2-full)
            run "nl2repo-${TAG}-dsh-team${TEAMMATES}-full-${STAMP}" --ak teammates="$TEAMMATES" --concurrency "$CONCURRENCY"
            ;;
        single-full)
            run "nl2repo-${TAG}-dsh-single-full-${STAMP}" --concurrency "$CONCURRENCY"
            ;;
        *)
            log "FATAL: unknown stage '$stage' (expected: mathverify, team2-full, single-full)"
            exit 2
            ;;
    esac
done

log "QUEUE DONE"
