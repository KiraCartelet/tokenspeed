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


# Usage: serve_engine.sh TP MAX_TOTAL_TOKENS PORT [extra server flags...]
# One ts serve instance of Qwen3.5-4B with the eager BF16 path validated by
# examples/homework1-4. ASCEND_RT_VISIBLE_DEVICES must name exactly TP chips.
# `ts serve` also binds PORT + 1 for its control server.
set -euo pipefail

if (( $# < 3 )); then
    echo "Usage: bash $0 TP MAX_TOTAL_TOKENS PORT [extra server flags...]" >&2
    exit 2
fi
TP=$1
MAX_TOTAL_TOKENS=$2
PORT=$3
shift 3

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
    --enforce-eager \
    --disable-autotune \
    --max-model-len "$QWEN_MAX_MODEL_LEN" \
    --max-num-seqs 8 \
    --max-total-tokens "$MAX_TOTAL_TOKENS" \
    --chunked-prefill-size 2048 \
    --prefix-granularity 128 \
    --enable-prefix-caching \
    --disable-kvstore \
    --seed 42 \
    --health-check-timeout-secs 300 \
    --host 127.0.0.1 \
    --port "$PORT" \
    "$@"
