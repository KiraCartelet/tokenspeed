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


# Usage: attn_tp2_graph.sh MAX_TOTAL_TOKENS MAX_NUM_SEQS HOST_CACHE [extra server flags...]
# attn_tp2.sh with decode NPU graphs: one TP=2 engine on the two chips of
# ASCEND_RT_VISIBLE_DEVICES, on QWEN_PORT.
set -euo pipefail

if (( $# < 3 )); then
    echo "Usage: bash $0 MAX_TOTAL_TOKENS MAX_NUM_SEQS HOST_CACHE [extra server flags...]" >&2
    exit 2
fi
CONFIG_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "${CONFIG_DIR}/../model_config.sh"
exec bash "${CONFIG_DIR}/serve_engine.sh" 2 graph "$1" "$2" "$3" "$QWEN_PORT" "${@:4}"
