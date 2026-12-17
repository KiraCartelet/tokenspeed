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


# Usage: serve_engine.sh TP EXECUTION MAX_TOTAL_TOKENS MAX_NUM_SEQS HOST_CACHE PORT [extra flags...]
# One ts serve instance of Qwen3.5-4B in BF16. EXECUTION is eager (the path
# validated by examples/homework1-4) or graph (decode replays NPU graphs
# captured for batch sizes 1, 2, 4 and 8, padding the others; prefill stays
# eager). HOST_CACHE is off (Device prefix cache only) or on (Host L2 KVStore
# at twice the Device pool, the direct IO path of examples/homework3).
# ASCEND_RT_VISIBLE_DEVICES must name exactly TP chips. `ts serve` also binds
# PORT + 1 for its control server.
set -euo pipefail

if (( $# < 6 )); then
    echo "Usage: bash $0 TP EXECUTION MAX_TOTAL_TOKENS MAX_NUM_SEQS HOST_CACHE PORT [extra flags...]" >&2
    exit 2
fi
TP=$1
EXECUTION=$2
MAX_TOTAL_TOKENS=$3
MAX_NUM_SEQS=$4
HOST_CACHE=$5
PORT=$6
shift 6
case "$EXECUTION" in
    eager) EXECUTION_FLAGS=(--enforce-eager) ;;
    graph) EXECUTION_FLAGS=(--cudagraph-capture-sizes 1 2 4 8 --max-cudagraph-capture-size 8) ;;
    *) echo "EXECUTION must be eager or graph, got: ${EXECUTION}" >&2; exit 2 ;;
esac
case "$HOST_CACHE" in
    off) HOST_CACHE_FLAGS=(--disable-kvstore) ;;
    on) HOST_CACHE_FLAGS=(--kvstore-ratio 2 --kvstore-io-backend direct) ;;
    *) echo "HOST_CACHE must be off or on, got: ${HOST_CACHE}" >&2; exit 2 ;;
esac

CONFIG_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "${CONFIG_DIR}/../model_config.sh"
QWEN_EXPECTED_CHIPS=$TP
source "${CONFIG_DIR}/../npu_env.sh"

# A long prefill step emits nothing, and the gateway's deep health probe (5 s
# by default) then marks the only worker unhealthy and rejects requests. Both
# sides must wait longer than a step.
export TOKENSPEED_HEALTH_CHECK_TIMEOUT=300

exec python3 -m tokenspeed.cli serve \
    --model "$QWEN_MODEL_ID" \
    --revision "$QWEN_MODEL_REVISION" \
    --tokenizer "$QWEN_TOKENIZER_PATH" \
    --tokenizer-path "$QWEN_TOKENIZER_PATH" \
    --language-model-only \
    --device npu \
    --dtype bfloat16 \
    --kv-cache-dtype auto \
    --world-size "$TP" \
    --nprocs-per-node "$TP" \
    --attn-tp-size "$TP" \
    --dense-tp-size "$TP" \
    --attention-backend mha \
    --sampling-backend greedy \
    --disable-prefill-graph \
    --disable-pdl \
    "${EXECUTION_FLAGS[@]}" \
    --disable-autotune \
    --max-model-len "$QWEN_MAX_MODEL_LEN" \
    --max-num-seqs "$MAX_NUM_SEQS" \
    --max-total-tokens "$MAX_TOTAL_TOKENS" \
    --chunked-prefill-size 2048 \
    --prefix-granularity 128 \
    --enable-prefix-caching \
    "${HOST_CACHE_FLAGS[@]}" \
    --seed 42 \
    --health-check-timeout-secs 300 \
    --host 127.0.0.1 \
    --port "$PORT" \
    "$@"
