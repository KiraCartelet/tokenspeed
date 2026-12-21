#!/usr/bin/env bash
# Copyright (c) 2026 LightSeek Foundation
#
# Permission is hereby granted, free of charge, to any person obtaining a copy
# of this software and associated documentation files (the "Software"), to deal
# in the Software without restriction, including without limitation the rights
# to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
# copies of the Software, and to permit persons to whom the Software is
# furnished to do so, subject to the following conditions:
#
# The above copyright notice and this permission notice shall be included in
# all copies or substantial portions of the Software.
#
# THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
# IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
# FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
# AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
# LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
# OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
# SOFTWARE.


# Usage: agentic_bench.sh [--c8-only] CONFIG...
#   CONFIG: <layout>_<profile>, layout attn_tp2 (one eager TP=2 engine),
#   attn_tp2_graph (decode NPU graphs), attn_tp2_graph_mixed,
#   attn_tp2_graph_lookup or attn_tp2_graph_lookup8 (four or eight positions),
#   or dp2_tp1 (two eager TP=1 engines behind a cache-aware router).
#   Use a profile from profiles.sh
#   (ample, tight, or the cache experiments tightl2, tightseq6, tight192,
#   tightjitter, amplejitter); e.g. attn_tp2_ample attn_tp2_tightl2.
#   --c8-only replays only concurrency 8 (conversations 16-31, the same ones
#   as the full sweep's concurrency-8 level) instead of 1, 2, 4 and 8.
# Prepares assets, then per config: start the server, replay, stop it.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "${SCRIPT_DIR}/model_config.sh"
source "${SCRIPT_DIR}/profiles.sh"
USAGE="Usage: bash $0 [--c8-only] CONFIG...   (CONFIG: {attn_tp2,attn_tp2_graph,attn_tp2_graph_mixed,attn_tp2_graph_lookup,attn_tp2_graph_lookup8,dp2_tp1}_{${QWEN_PROFILES// /,}})"
SWEEP=full
EXPECTED_CONCURRENCIES=(1 2 4 8)
if [[ "${1:-}" == --c8-only ]]; then
    SWEEP=c8
    EXPECTED_CONCURRENCIES=(8)
    shift
fi
if (( $# == 0 )); then
    echo "$USAGE" >&2
    exit 2
fi

CONFIGS=("$@")
TOTAL_TOKENS=()
MAX_NUM_SEQS=()
HOST_CACHES=()
REQUEST_RATES=()
for CONFIG in "${CONFIGS[@]}"; do
    case "${CONFIG%_*}" in
        attn_tp2 | attn_tp2_graph | attn_tp2_graph_mixed | attn_tp2_graph_lookup | attn_tp2_graph_lookup8 | dp2_tp1) ;;
        *) echo "Unknown layout in ${CONFIG}. ${USAGE}" >&2; exit 2 ;;
    esac
    if ! qwen_profile "${CONFIG##*_}"; then
        echo "Unknown profile in ${CONFIG}. ${USAGE}" >&2
        exit 2
    fi
    TOTAL_TOKENS+=("$QWEN_PROFILE_TOTAL_TOKENS")
    MAX_NUM_SEQS+=("$QWEN_PROFILE_MAX_NUM_SEQS")
    HOST_CACHES+=("$QWEN_PROFILE_HOST_CACHE")
    REQUEST_RATES+=("$QWEN_PROFILE_REQUEST_RATE")
done
for COMMAND in curl setsid; do
    if ! command -v "$COMMAND" > /dev/null; then
        echo "Missing required command: $COMMAND" >&2
        exit 1
    fi
done
QWEN_EXPECTED_CHIPS=2
source "${SCRIPT_DIR}/npu_env.sh"
python3 -c "import torch_npu" || {
    echo "Activate the TokenSpeed NPU Python environment first" >&2
    exit 1
}

# Check before preparing, and never benchmark an unrelated server.
python3 - "$QWEN_PORT" <<'PY'
import socket
import sys

with socket.socket() as sock:
    try:
        sock.bind(("127.0.0.1", int(sys.argv[1])))
    except OSError as exc:
        raise SystemExit(f"Port {sys.argv[1]} is unavailable: {exc}") from exc
PY

bash "${SCRIPT_DIR}/prepare.sh"
SWEEP_DIR="$(mktemp -d "${SCRIPT_DIR}/outputs/$(date -u +%Y%m%d_%H%M%S)_XXXXXX")"
SERVER_PID=

stop_server() {
    if [[ -n "$SERVER_PID" ]]; then
        # Workers can outlive the launcher; always signal the entire group.
        kill -TERM -- "-${SERVER_PID}" 2>/dev/null || true
        for _ in {1..40}; do
            kill -0 -- "-${SERVER_PID}" 2>/dev/null || break
            sleep 0.5
        done
        kill -KILL -- "-${SERVER_PID}" 2>/dev/null || true
        wait "$SERVER_PID" 2>/dev/null || true
        SERVER_PID=
    fi
}

trap stop_server EXIT
trap 'exit 130' INT
trap 'exit 143' TERM

echo "Sweep outputs: ${SWEEP_DIR}"
for INDEX in "${!CONFIGS[@]}"; do
    CONFIG=${CONFIGS[$INDEX]}
    SERVER_LOG="${SWEEP_DIR}/${CONFIG}.server.log"
    SERVER_ARGS=("${TOTAL_TOKENS[$INDEX]}" "${MAX_NUM_SEQS[$INDEX]}" "${HOST_CACHES[$INDEX]}")
    echo "=== ${CONFIG} (--max-total-tokens ${TOTAL_TOKENS[$INDEX]}," \
        "--max-num-seqs ${MAX_NUM_SEQS[$INDEX]}, host cache ${HOST_CACHES[$INDEX]}," \
        "request rate ${REQUEST_RATES[$INDEX]}, sweep ${SWEEP}) ===" | tee -a "${SWEEP_DIR}/configs.txt"
    if [[ "$CONFIG" == dp2_tp1_* ]]; then
        setsid bash "${SCRIPT_DIR}/configs/dp2_tp1.sh" "${SERVER_ARGS[@]}" \
            "${SWEEP_DIR}/${CONFIG}" > "$SERVER_LOG" 2>&1 &
    else
        # A TP=2 engine refuses unbalanced chips; this also lets the previous
        # config's server release its memory first.
        python3 "${SCRIPT_DIR}/check_chip_memory.py" --timeout-s 120
        LAYOUT=${CONFIG%_*}
        EXTRA_FLAGS=()
        if [[ "$LAYOUT" == attn_tp2_graph_mixed ]]; then
            LAYOUT=attn_tp2_graph
            EXTRA_FLAGS=(--enable-mixed-batch)
        elif [[ "$LAYOUT" == attn_tp2_graph_lookup || "$LAYOUT" == attn_tp2_graph_lookup8 ]]; then
            if [[ "$LAYOUT" == attn_tp2_graph_lookup8 ]]; then
                WIDTH=8
            else
                WIDTH=4
            fi
            LAYOUT=attn_tp2_graph
            EXTRA_FLAGS=(--speculative-algorithm PROMPT_LOOKUP
                --speculative-num-steps "$((WIDTH - 1))" --speculative-num-draft-tokens "$WIDTH")
        fi
        setsid bash "${SCRIPT_DIR}/configs/${LAYOUT}.sh" "${SERVER_ARGS[@]}" "${EXTRA_FLAGS[@]}" \
            > "$SERVER_LOG" 2>&1 &
    fi
    SERVER_PID=$!
    START=$SECONDS
    until curl --fail --silent --max-time 5 -o /dev/null \
        "http://127.0.0.1:${QWEN_PORT}/readiness"; do
        if ! kill -0 "$SERVER_PID" 2>/dev/null; then
            echo "Server exited before becoming ready:" >&2
            tail -100 "$SERVER_LOG" >&2
            exit 1
        fi
        if (( SECONDS - START >= 3600 )); then
            echo "Timed out waiting for the server after 3600s:" >&2
            tail -100 "$SERVER_LOG" >&2
            exit 1
        fi
        sleep 5
    done
    echo "Server ready after $((SECONDS - START))s"
    bash "${SCRIPT_DIR}/run_benchmark.sh" \
        "${SCRIPT_DIR}/.venv-evalscope/bin/evalscope" \
        "${SCRIPT_DIR}/data/agentic_dataset.json" \
        "$SWEEP_DIR" "$CONFIG" "$SWEEP" "${REQUEST_RATES[$INDEX]}"
    stop_server
    if [[ "$CONFIG" == dp2_tp1_* ]]; then
        # Requests each replica finished (warmup included): the router's split.
        for ENGINE in 0 1; do
            FINISHED=$(grep -c "Req: chatcmpl-.* Finish" \
                "${SWEEP_DIR}/${CONFIG}.engine${ENGINE}.log" || true)
            echo "${CONFIG},engine${ENGINE},${FINISHED}" >> "${SWEEP_DIR}/routing.csv"
        done
        cat "${SWEEP_DIR}/routing.csv"
    fi
done

python3 "${SCRIPT_DIR}/collect_outputs.py" "$SWEEP_DIR" \
    --configs "${CONFIGS[@]}" --expected-concurrencies "${EXPECTED_CONCURRENCIES[@]}"
cat "${SWEEP_DIR}/summary.csv"
