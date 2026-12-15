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


# Usage: profile_tp.sh TP EXECUTION
#   TP: 1 | 2 (ASCEND_RT_VISIBLE_DEVICES lists TP chips); EXECUTION: eager (the
#   benchmark server's mode) | graph (decode graphs captured and replayed).
# Captures prefill/decode traces with profile_tp.py, then parses and summarizes
# them. Needs prepare.sh to have built the dataset; the NPU must be free of the
# benchmark server (this runs its own in-process engine).
set -euo pipefail

if (( $# != 2 )) || [[ "$1" != 1 && "$1" != 2 ]] || [[ "$2" != eager && "$2" != graph ]]; then
    echo "Usage: bash $0 TP EXECUTION   (TP: 1 | 2; EXECUTION: eager | graph)" >&2
    exit 2
fi
TP=$1
EXECUTION=$2
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "${SCRIPT_DIR}/model_config.sh"
QWEN_EXPECTED_CHIPS=$TP
source "${SCRIPT_DIR}/npu_env.sh"
python3 -c "import torch_npu" || {
    echo "Activate the TokenSpeed NPU Python environment first" >&2
    exit 1
}
DATASET="${SCRIPT_DIR}/data/agentic_dataset.json"
if [[ ! -s "$DATASET" || ! -s "${QWEN_TOKENIZER_PATH}/tokenizer_config.json" ]]; then
    echo "Dataset or tokenizer missing; run ${SCRIPT_DIR}/prepare.sh" >&2
    exit 1
fi

mkdir -p "${SCRIPT_DIR}/outputs"
OUTPUT="${SCRIPT_DIR}/outputs/tp_profile_tp${TP}_${EXECUTION}_$(date -u +%Y%m%d_%H%M%S)"
export QWEN_TP_PROFILE_DIR="$OUTPUT"
echo "Profile outputs: ${OUTPUT}"
python3 "${SCRIPT_DIR}/profile_tp.py" \
    --tp "$TP" \
    --execution "$EXECUTION" \
    --output "$OUTPUT" \
    --model "$QWEN_MODEL_ID" \
    --revision "$QWEN_MODEL_REVISION" \
    --tokenizer "$QWEN_TOKENIZER_PATH" \
    --dataset "$DATASET" \
    --max-model-len "$QWEN_MAX_MODEL_LEN" \
    --max-total-tokens "$QWEN_TIGHT_TOTAL_TOKENS" \
    --decode-steps 8 \
    --port $((QWEN_PORT + 100)) \
    2>&1 | tee "${OUTPUT}.log"
python3 "${SCRIPT_DIR}/summarize_tp_profile.py" "$OUTPUT"
