#!/usr/bin/env bash
# Shared local RTX 5060 Ti 16GB GPU runner with strict Ferrite-MoE priority.
# Rules (per board #230 & #231):
#  1. Wait while /tmp/local_5060ti.want_ferrite exists so Ferrite-MoE always goes first.
#  2. Acquire flock -w 300 /tmp/local_5060ti.lock ONLY around GPU commands.
#  3. Process must exit upon completion so VRAM drops back <200 MiB immediately.
set -euo pipefail

LOCK_FILE="/tmp/local_5060ti.lock"
WANT_FERRITE="/tmp/local_5060ti.want_ferrite"
LOCK_WAIT="${FERRITE_DIT_LOCK_WAIT:-300}"
CMD_TIMEOUT="${FERRITE_DIT_GPU_TIMEOUT:-90}"

if [ "$#" -eq 0 ]; then
    echo "Usage: $0 <command> [args...]" >&2
    exit 2
fi

waited=0
while [ -f "$WANT_FERRITE" ]; do
    if [ "$waited" -eq 0 ]; then
        echo "[gpu_run] yielding to Ferrite-MoE ($WANT_FERRITE present)..." >&2
    fi
    sleep 2
    waited=$((waited + 2))
    if [ "$waited" -ge "$LOCK_WAIT" ]; then
        echo "[gpu_run] timed out waiting ${LOCK_WAIT}s for $WANT_FERRITE" >&2
        exit 124
    fi
done

run_guarded() {
    # Re-check priority flag once inside the lock; release briefly if Ferrite-MoE arrived.
    if [ -f "$WANT_FERRITE" ]; then
        return 75
    fi
    timeout --signal=TERM --kill-after=10 "$CMD_TIMEOUT" "$@"
}

for attempt in 1 2 3 4 5; do
    rc=0
    flock -w "$LOCK_WAIT" "$LOCK_FILE" bash -c '
        WANT="$1"; TMO="$2"; shift 2
        if [ -f "$WANT" ]; then exit 75; fi
        timeout --signal=TERM --kill-after=10 "$TMO" "$@"
    ' _ "$WANT_FERRITE" "$CMD_TIMEOUT" "$@" || rc=$?
    if [ "$rc" -eq 75 ]; then
        echo "[gpu_run] yielding inside lock to Ferrite-MoE (attempt $attempt)..." >&2
        while [ -f "$WANT_FERRITE" ]; do sleep 2; done
        continue
    fi
    exit "$rc"
done

echo "[gpu_run] exceeded yield retries waiting for Ferrite-MoE" >&2
exit 124
