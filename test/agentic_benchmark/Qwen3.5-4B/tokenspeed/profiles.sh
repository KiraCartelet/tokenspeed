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


# Capacity profiles: the `<profile>` part of a benchmark CONFIG name. Source
# after model_config.sh; `qwen_profile PROFILE` sets
#   QWEN_PROFILE_TOTAL_TOKENS  --max-total-tokens (1,024-token LCM blocks)
#   QWEN_PROFILE_MAX_NUM_SEQS  --max-num-seqs
#   QWEN_PROFILE_HOST_CACHE    off | on (Host L2 KVStore)
#   QWEN_PROFILE_REQUEST_RATE  none | EvalScope --rate: each conversation
#                              sleeps an exponential gap of mean 1 / rate
#                              seconds before every turn (tool latency)
# and fails on an unknown profile. Names carry no underscore so CONFIG splits
# at its last one. The tight* variants are the cache experiments E1-E4.
qwen_profile() {
    case "$1" in
        ample) _qwen_set "$QWEN_AMPLE_TOTAL_TOKENS" 8 off none ;;
        tight) _qwen_set "$QWEN_TIGHT_TOTAL_TOKENS" 8 off none ;;
        # E1: evicted prefixes spill to Host L2 instead of being recomputed.
        tightl2) _qwen_set "$QWEN_TIGHT_TOTAL_TOKENS" 8 on none ;;
        # E2: admit at most 6 of the 8 conversations so the resident ones keep
        # their prefixes (does capping admission stop the eviction cascade?).
        tightseq6) _qwen_set "$QWEN_TIGHT_TOTAL_TOKENS" 6 off none ;;
        # E3: 192 blocks, between tight (128) and the 8-conversation working set.
        tight192) _qwen_set "$QWEN_TIGHT192_TOTAL_TOKENS" 8 off none ;;
        # E4: desynchronize the conversations with a mean 1 s tool gap; the
        # ample variant is its no-eviction reference.
        tightjitter) _qwen_set "$QWEN_TIGHT_TOTAL_TOKENS" 8 off "$QWEN_JITTER_REQUEST_RATE" ;;
        amplejitter) _qwen_set "$QWEN_AMPLE_TOTAL_TOKENS" 8 off "$QWEN_JITTER_REQUEST_RATE" ;;
        *) return 1 ;;
    esac
}

_qwen_set() {
    QWEN_PROFILE_TOTAL_TOKENS=$1
    QWEN_PROFILE_MAX_NUM_SEQS=$2
    QWEN_PROFILE_HOST_CACHE=$3
    QWEN_PROFILE_REQUEST_RATE=$4
}

QWEN_PROFILES="ample tight tightl2 tightseq6 tight192 tightjitter amplejitter"
