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


# Shared by the server, the dataset build and the replay. Change the token
# budgets here only; run_benchmark.sh rejects a dataset built with others.
QWEN_BENCH_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
QWEN_MODEL_ID=Qwen/Qwen3.5-4B
QWEN_MODEL_REVISION=851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a
QWEN_TOKENIZER_PATH="${QWEN_BENCH_DIR}/data/tokenizer/${QWEN_MODEL_REVISION}"
# Not a multiple of the 128-token prefix granularity: the next turn reuses the
# prompt only up to the generation prompt's empty think block (4 tokens), and
# a hybrid model resumes only from the last 128-aligned GDN state checkpoint.
# A first prompt of 4,096 + 2 tokens would put that checkpoint past the shared
# prefix and make every second turn recompute from scratch.
QWEN_FIRST_TURN_LENGTH=4000
QWEN_SUBSEQUENT_TURN_LENGTH=512
QWEN_MAX_TOKENS=128
QWEN_MAX_MODEL_LEN=16384
# Cache pool sizes (--max-total-tokens) of the two capacity profiles. The pool
# is split into 1,024-token LCM blocks, and every running request and every
# cached prefix boundary also holds whole blocks for its GDN recurrent state,
# so a token count alone overstates capacity. "ample" (512 blocks, 8 GB per
# rank) keeps all 8 conversations and their prefixes resident; "tight" (128
# blocks) evicts at concurrency 8 and recomputes prefixes.
QWEN_AMPLE_TOTAL_TOKENS=524288
QWEN_TIGHT_TOTAL_TOKENS=131072
# Cache experiment E3 (profiles.sh): 192 blocks.
QWEN_TIGHT192_TOTAL_TOKENS=196608
# Cache experiment E4 (profiles.sh): mean 1 s exponential gap before each turn.
QWEN_JITTER_REQUEST_RATE=1
QWEN_PORT=${QWEN_PORT:-8000}
