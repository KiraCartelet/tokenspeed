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
set -eo pipefail
repo=$(cd "$(dirname "$0")/../.." && pwd)
: "${HW5_RUNTIME:?Set the path to the extracted TokenSpeed source}"
: "${HW5_VENV:?Set the path to the Python environment}"
: "${HW5_SOURCE_REVISION:?Identify the source archive}"
: "${ASCEND_RT_VISIBLE_DEVICES:?Select two chips in ascending order}"
source "$HW5_VENV/bin/activate"
source /usr/local/Ascend/cann-9.0.0/set_env.sh
export HF_HUB_OFFLINE=1 OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2
export PYTHONPATH="$repo:$HW5_RUNTIME/python:$HW5_RUNTIME/tokenspeed-kernel/python:$HW5_RUNTIME/tokenspeed-kernel-npu/python"
set -u
out=$1
capacity=$2
reference=$3
model=$4
mkdir "$out"
export HW5_EVIDENCE_DIR="$out/weights"
if [[ "$reference" == --create-reference ]]; then
    export HW5_PRECISION=bf16
    history=(--history live)
else
    export HW5_PRECISION=w8a16_mlp
    history=(--history reference --reference "$reference")
fi
python -m examples.homework5_quantization.run --model "$model" --tp 2 \
    --host-cache off --host-gb 0 --snapshot-gb 0 --device-tokens "$capacity" \
    --max-context 16384 --chunk-size 2048 --concurrency 4 --new-tokens 128 \
    --repeats 1 --suite probes --dataset unused --purpose performance \
    --precision "$HW5_PRECISION" --output "$out/run.jsonl" "${history[@]}" >"$out/engine.log" 2>&1
