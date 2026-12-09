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


# Download assets and build the dataset. Needs network; no NPU.
set -euo pipefail

if (( $# != 0 )); then
    echo "Usage: bash $0" >&2
    exit 2
fi

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "${SCRIPT_DIR}/model_config.sh"
EVALSCOPE_COMMIT=acd09b44384d53174768bb1063f675420f76fae9
SOURCE_REVISION=2779acd48a05c211f2f82eee71bdbdf688d984ca
PERF_VENV="${SCRIPT_DIR}/.venv-evalscope"
# Same retokenizing builder as the Qwen3.8 benchmark: keeps the CI dataset's
# conversation order and turn counts and only changes the token budgets.
BUILD_DATASET="${SCRIPT_DIR}/../../Qwen3.8-Flash-Next/tokenspeed/build_dataset.py"

# Keep EvalScope's dependencies separate from the serving environment.
if [[ ! -x "${PERF_VENV}/bin/evalscope" ]]; then
    python3 -m venv --without-pip "$PERF_VENV"
    python3 -m pip --python "${PERF_VENV}/bin/python" install \
        "evalscope[perf] @ git+https://github.com/modelscope/evalscope.git@${EVALSCOPE_COMMIT}"
fi
mkdir -p "${SCRIPT_DIR}/data/source" "${SCRIPT_DIR}/outputs"
"${PERF_VENV}/bin/python" - "${SCRIPT_DIR}/data/source" "$SOURCE_REVISION" \
    "$QWEN_MODEL_ID" "$QWEN_MODEL_REVISION" "$QWEN_TOKENIZER_PATH" <<'PY'
import sys

from huggingface_hub import hf_hub_download, snapshot_download

source_dir, source_revision, model_id, model_revision, tokenizer_dir = sys.argv[1:]
hf_hub_download(
    repo_id="lightseekorg/agentic-dataset",
    filename="agentic_dataset.json",
    repo_type="dataset",
    revision=source_revision,
    local_dir=source_dir,
)
# The server loads weights offline from the Hugging Face cache.
snapshot_download(repo_id=model_id, revision=model_revision)
# EvalScope counts tokens with this local copy so it cannot resolve another
# repository or revision.
snapshot_download(
    repo_id=model_id,
    revision=model_revision,
    local_dir=tokenizer_dir,
    allow_patterns=[
        "tokenizer*", "chat_template*", "special_tokens_map*", "config.json",
        "vocab*", "merges*",
    ],
)
PY
"${PERF_VENV}/bin/python" "$BUILD_DATASET" \
    --source-path "${SCRIPT_DIR}/data/source/agentic_dataset.json" \
    --output-path "${SCRIPT_DIR}/data/agentic_dataset.json" \
    --model-path "$QWEN_MODEL_ID" \
    --tokenizer-path "$QWEN_TOKENIZER_PATH" \
    --tokenizer-revision "$QWEN_MODEL_REVISION" \
    --source-revision "$SOURCE_REVISION" \
    --first-turn-length "$QWEN_FIRST_TURN_LENGTH" \
    --subsequent-turn-length "$QWEN_SUBSEQUENT_TURN_LENGTH"
test -s "${SCRIPT_DIR}/data/agentic_dataset.json"
