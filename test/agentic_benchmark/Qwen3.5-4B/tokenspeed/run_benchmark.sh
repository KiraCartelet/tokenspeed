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


# Replay the multi-turn sweep against a running server; leaves it running.
set -euo pipefail

if (( $# != 4 )); then
    echo "Usage: bash $0 EVALSCOPE_BIN DATASET_PATH SWEEP_DIR CONFIG_NAME" >&2
    exit 2
fi

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "${SCRIPT_DIR}/model_config.sh"
EVALSCOPE_BIN=$1
DATASET_PATH=$2
SWEEP_DIR=$3
CONFIG_NAME=$4
mkdir -p "$SWEEP_DIR"

python3 - "$DATASET_PATH" "$QWEN_MODEL_ID" "$QWEN_MODEL_REVISION" \
    "$QWEN_FIRST_TURN_LENGTH" "$QWEN_SUBSEQUENT_TURN_LENGTH" <<'PY'
import json
import sys
from pathlib import Path

data = json.loads(Path(sys.argv[1]).read_text(encoding="utf-8"))
expected = {
    "model_path": sys.argv[2],
    "tokenizer_revision": sys.argv[3],
    "first_turn_length": int(sys.argv[4]),
    "subsequent_turn_length": int(sys.argv[5]),
    "chat_template_included": True,
}
if any(data.get("metadata", {}).get(key) != value for key, value in expected.items()):
    raise SystemExit("Dataset tokenizer or token budgets do not match; run prepare.sh")
if len(data["conversations"]) < 70:
    raise SystemExit("The sweep requires conversations 0-31 and warmup 68-69")
PY

# Thinking is off so the replayed history matches what the model generated
# (the Qwen3.5 template drops earlier reasoning from the history).
EXTRA_ARGS='{"ignore_eos": true, "chat_template_kwargs": {"enable_thinking": false}}'
COMMON_ARGS=(
    --model "$QWEN_MODEL_ID"
    --tokenizer-path "$QWEN_TOKENIZER_PATH"
    --url "http://127.0.0.1:${QWEN_PORT}/v1/chat/completions"
    --api openai
    --dataset swe_smith
    --dataset-path "$DATASET_PATH"
    --max-tokens "$QWEN_MAX_TOKENS"
    --multi-turn
    --extra-args "$EXTRA_ARGS"
)

# Warmup conversations 68-69 do not overlap the measured conversations 0-31.
"$EVALSCOPE_BIN" perf "${COMMON_ARGS[@]}" \
    --number 2 \
    --parallel 2 \
    --dataset-offset 68 \
    --outputs-dir "${SWEEP_DIR}/.warmup/${CONFIG_NAME}" \
    2>&1 | tee "${SWEEP_DIR}/${CONFIG_NAME}.warmup.log"

# EvalScope advances the dataset offset between levels: 0, 4, 8, 16.
"$EVALSCOPE_BIN" perf "${COMMON_ARGS[@]}" \
    --number 4 4 8 16 \
    --parallel 1 2 4 8 \
    --name "$CONFIG_NAME" \
    --outputs-dir "$SWEEP_DIR" \
    --no-timestamp \
    2>&1 | tee "${SWEEP_DIR}/${CONFIG_NAME}.benchmark.log"
