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


# Usage: agentic_bench.sh CONFIG...
#   CONFIG: <layout>_<profile>, layout attn_tp2 (one eager TP=2 engine),
#   attn_tp2_graph (decode NPU graphs), attn_tp2_graph_mixed or dp2_tp1 (two eager
#   TP=1 engines behind a cache-aware router), profile ample or tight;
#   e.g. attn_tp2_ample attn_tp2_graph_ample.
# Prepares assets, then per config: start the server, replay, stop it.
set -euo pipefail

USAGE="Usage: bash $0 CONFIG...   (CONFIG: {attn_tp2,attn_tp2_graph,attn_tp2_graph_mixed,dp2_tp1}_{ample,tight})"
if (( $# == 0 )); then
    echo "$USAGE" >&2
    exit 2
fi

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "${SCRIPT_DIR}/model_config.sh"
CONFIGS=("$@")
TOTAL_TOKENS=()
for CONFIG in "${CONFIGS[@]}"; do
    case "${CONFIG%_*}" in
        attn_tp2 | attn_tp2_graph | attn_tp2_graph_mixed | dp2_tp1) ;;
        *) echo "Unknown layout in ${CONFIG}. ${USAGE}" >&2; exit 2 ;;
    esac
    case "${CONFIG##*_}" in
        ample) TOTAL_TOKENS+=("$QWEN_AMPLE_TOTAL_TOKENS") ;;
        tight) TOTAL_TOKENS+=("$QWEN_TIGHT_TOTAL_TOKENS") ;;
        *) echo "Unknown profile in ${CONFIG}. ${USAGE}" >&2; exit 2 ;;
    esac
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
    echo "=== ${CONFIG} (--max-total-tokens ${TOTAL_TOKENS[$INDEX]}) ==="
    if [[ "$CONFIG" == dp2_tp1_* ]]; then
        setsid bash "${SCRIPT_DIR}/configs/dp2_tp1.sh" "${TOTAL_TOKENS[$INDEX]}" \
            "${SWEEP_DIR}/${CONFIG}" > "$SERVER_LOG" 2>&1 &
    else
        LAYOUT=${CONFIG%_*}
        EXTRA_FLAGS=()
        if [[ "$LAYOUT" == attn_tp2_graph_mixed ]]; then
            LAYOUT=attn_tp2_graph
            EXTRA_FLAGS=(--enable-mixed-batch)
        fi
        setsid bash "${SCRIPT_DIR}/configs/${LAYOUT}.sh" "${TOTAL_TOKENS[$INDEX]}" "${EXTRA_FLAGS[@]}" \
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
        "$SWEEP_DIR" "$CONFIG"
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
    --configs "${CONFIGS[@]}" --expected-concurrencies 1 2 4 8
cat "${SWEEP_DIR}/summary.csv"
