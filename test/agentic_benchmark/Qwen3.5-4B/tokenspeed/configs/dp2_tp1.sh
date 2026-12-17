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


# Usage: dp2_tp1.sh MAX_TOTAL_TOKENS MAX_NUM_SEQS HOST_CACHE LOG_PREFIX
# Two independent TP=1 engines, one per chip of ASCEND_RT_VISIBLE_DEVICES, on
# QWEN_PORT + 10 and + 20 (their control servers take + 11 and + 21), behind a
# cache-aware smg router on QWEN_PORT. Engine logs go to
# LOG_PREFIX.engine{0,1}.log. Run it in its own process group (setsid) so a
# group signal stops the router and both engines.
set -euo pipefail

if (( $# != 4 )); then
    echo "Usage: bash $0 MAX_TOTAL_TOKENS MAX_NUM_SEQS HOST_CACHE LOG_PREFIX" >&2
    exit 2
fi
MAX_TOTAL_TOKENS=$1
MAX_NUM_SEQS=$2
HOST_CACHE=$3
LOG_PREFIX=$4
CONFIG_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "${CONFIG_DIR}/../model_config.sh"
IFS=, read -ra CHIPS <<< "${ASCEND_RT_VISIBLE_DEVICES:-}"
if (( ${#CHIPS[@]} != 2 )); then
    echo "ASCEND_RT_VISIBLE_DEVICES must list two chips, one per replica" >&2
    exit 2
fi
ENGINE_PORTS=($((QWEN_PORT + 10)) $((QWEN_PORT + 20)))
ENGINE_PIDS=()
for INDEX in 0 1; do
    ASCEND_RT_VISIBLE_DEVICES=${CHIPS[$INDEX]} bash "${CONFIG_DIR}/serve_engine.sh" \
        1 eager "$MAX_TOTAL_TOKENS" "$MAX_NUM_SEQS" "$HOST_CACHE" "${ENGINE_PORTS[$INDEX]}" \
        > "${LOG_PREFIX}.engine${INDEX}.log" 2>&1 &
    ENGINE_PIDS+=($!)
done

START=$SECONDS
for INDEX in 0 1; do
    until curl --fail --silent --max-time 5 -o /dev/null \
        "http://127.0.0.1:${ENGINE_PORTS[$INDEX]}/readiness"; do
        if ! kill -0 "${ENGINE_PIDS[$INDEX]}" 2>/dev/null; then
            echo "Engine ${INDEX} exited before becoming ready:" >&2
            tail -50 "${LOG_PREFIX}.engine${INDEX}.log" >&2
            kill "${ENGINE_PIDS[@]}" 2>/dev/null || true
            exit 1
        fi
        if (( SECONDS - START >= 1800 )); then
            echo "Timed out waiting for engine ${INDEX}" >&2
            kill "${ENGINE_PIDS[@]}" 2>/dev/null || true
            exit 1
        fi
        sleep 5
    done
    echo "Engine ${INDEX} ready on port ${ENGINE_PORTS[$INDEX]}"
done

# The default metrics port is fixed; take a free one on this shared host.
PROMETHEUS_PORT=$(python3 -c "import socket; s = socket.socket(); s.bind(('127.0.0.1', 0)); print(s.getsockname()[1])")
# cache_aware keeps a text radix tree of its own routing history (the engines
# publish no KV events for a hybrid model): a follow-up turn matches its
# conversation's earlier prompt far above --cache-threshold and stays on that
# replica, and a new conversation goes to the less loaded one. The TTL must
# outlast the gap between turns; health and request timeouts must outlast the
# longest prefill step and the longest turn.
exec python3 -m smg launch \
    --host 127.0.0.1 \
    --port "$QWEN_PORT" \
    --worker-urls "http://127.0.0.1:${ENGINE_PORTS[0]}" "http://127.0.0.1:${ENGINE_PORTS[1]}" \
    --policy cache_aware \
    --cache-ttl-secs 3600 \
    --health-check-timeout-secs 300 \
    --request-timeout-secs 3600 \
    --disable-circuit-breaker \
    --disable-retries \
    --disable-tokenizer-autoload \
    --prometheus-host 127.0.0.1 \
    --prometheus-port "$PROMETHEUS_PORT" \
    --log-level warn
