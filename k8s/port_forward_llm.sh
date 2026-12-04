#!/usr/bin/env bash
# Keep a kubectl port-forward to the LLM service alive (auto-restart on drop or hung tunnel).
# Usage: bash k8s/port_forward_llm.sh <service-name> [local_port]
set -u
SVC="${1:?usage: port_forward_llm.sh <service-name> [local_port]}"
PORT="${2:-8000}"
NAMESPACE="${NAMESPACE:-eidf230ns}"
HEALTH_INTERVAL="${HEALTH_INTERVAL:-3}"
HEALTH_TIMEOUT="${HEALTH_TIMEOUT:-3}"
HEALTH_MAX_FAILS="${HEALTH_MAX_FAILS:-2}"

PF_PID=""
cleanup() {
    if [ -n "$PF_PID" ] && kill -0 "$PF_PID" 2>/dev/null; then
        kill "$PF_PID" 2>/dev/null || true
    fi
}
trap cleanup EXIT INT TERM

probe_tunnel() {
    curl -sf --max-time "$HEALTH_TIMEOUT" "http://127.0.0.1:$PORT/health" >/dev/null 2>&1 \
        || curl -sf --max-time "$HEALTH_TIMEOUT" "http://127.0.0.1:$PORT/v1/models" >/dev/null 2>&1
}

echo "port-forwarding svc/$SVC -> 127.0.0.1:$PORT (watchdog ${HEALTH_INTERVAL}s/${HEALTH_MAX_FAILS}x, ctrl-c to stop)"
SVC_PORT=""
while true; do
    if [ -z "$SVC_PORT" ]; then
        SVC_PORT="$(kubectl -n "$NAMESPACE" get svc "$SVC" -o jsonpath='{.spec.ports[0].port}' 2>/dev/null)"
    fi
    if [ -n "$SVC_PORT" ]; then
        kubectl -n "$NAMESPACE" port-forward "svc/$SVC" "$PORT:$SVC_PORT" 2>&1 | sed "s/^/[pf $SVC] /" &
        PF_PID=$!
        # Wait briefly for listener startup before healthchecking.
        for _ in $(seq 1 10); do
            kill -0 "$PF_PID" 2>/dev/null || break
            probe_tunnel && break
            sleep 0.5
        done
        fails=0
        while kill -0 "$PF_PID" 2>/dev/null; do
            sleep "$HEALTH_INTERVAL"
            kill -0 "$PF_PID" 2>/dev/null || break
            if probe_tunnel; then
                fails=0
            else
                fails=$((fails + 1))
                echo "[pf $SVC] healthcheck failed ($fails/$HEALTH_MAX_FAILS)"
                if [ "$fails" -ge "$HEALTH_MAX_FAILS" ]; then
                    echo "[pf $SVC] hung tunnel detected; restarting port-forward"
                    kill -9 "$PF_PID" 2>/dev/null || true
                    # Also kill the underlying kubectl child if still alive
                    pkill -9 -f "[k]ubectl -n $NAMESPACE port-forward svc/$SVC $PORT:$SVC_PORT" 2>/dev/null || true
                    break
                fi
            fi
        done
        wait "$PF_PID" 2>/dev/null || true
        PF_PID=""
    fi
    echo "[pf $SVC] dropped, restarting in 0.5s..."
    sleep 0.5
done
