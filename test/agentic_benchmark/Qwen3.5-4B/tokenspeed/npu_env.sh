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


# Ascend environment shared by the launchers. Source, don't execute; set
# QWEN_EXPECTED_CHIPS to the number of chips the caller runs on first.
if [[ -z "${ASCEND_RT_VISIBLE_DEVICES:-}" ]]; then
    echo "Set ASCEND_RT_VISIBLE_DEVICES to ${QWEN_EXPECTED_CHIPS} free chip(s), e.g. 0,1 (one card)" >&2
    exit 2
fi
IFS=, read -ra QWEN_CHIPS <<< "$ASCEND_RT_VISIBLE_DEVICES"
if (( ${#QWEN_CHIPS[@]} != QWEN_EXPECTED_CHIPS )); then
    echo "ASCEND_RT_VISIBLE_DEVICES must list exactly ${QWEN_EXPECTED_CHIPS} chip(s)" >&2
    exit 2
fi
if [[ -z "${ASCEND_TOOLKIT_HOME:-}" ]]; then
    # CANN's script reads unset variables.
    set +u
    source "${ASCEND_SET_ENV:-/usr/local/Ascend/cann-9.0.0/set_env.sh}"
    set -u
fi
QWEN_REPO_ROOT="$(cd "${QWEN_BENCH_DIR}/../../../.." && pwd)"
export PYTHONPATH="${QWEN_REPO_ROOT}/python:${QWEN_REPO_ROOT}/tokenspeed-kernel/python:${QWEN_REPO_ROOT}/tokenspeed-kernel-npu/python${PYTHONPATH:+:${PYTHONPATH}}"
# The shared host runs other jobs; keep CPU thread pools small.
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2
# Serve the pinned revision from the local Hugging Face cache.
export HF_HUB_OFFLINE=1
