#!/usr/bin/env python3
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


"""Check that decode-graph execution generates the same tokens as eager.

Runs the benchmark's engine settings once per execution mode on the same
SWE-Smith prompts (greedy) at batch sizes that hit captured sizes and padded
ones, and reports the first diverging token of every request.
"""

import argparse
import json
from pathlib import Path


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tp", type=int, choices=[1, 2], required=True)
    parser.add_argument("--execution", choices=["eager", "graph"], required=True)
    parser.add_argument("--scheduling", choices=["separate", "mixed"], required=True)
    parser.add_argument("--model", required=True)
    parser.add_argument("--revision", required=True)
    parser.add_argument("--tokenizer", required=True)
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--max-model-len", type=int, required=True)
    parser.add_argument("--max-total-tokens", type=int, required=True)
    parser.add_argument("--prompt-tokens", type=int, required=True)
    parser.add_argument("--new-tokens", type=int, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    from transformers import AutoTokenizer

    from tokenspeed.runtime.entrypoints.engine import Engine

    tokenizer = AutoTokenizer.from_pretrained(args.tokenizer)
    conversations = json.loads(args.dataset.read_text())["conversations"]
    prompts = [
        tokenizer.encode(
            conversation[0]["messages"][0]["content"], add_special_tokens=False
        )[: args.prompt_tokens]
        for conversation in conversations[40:48]
    ]
    engine = Engine(
        model=args.model,
        revision=args.revision,
        tokenizer=args.tokenizer,
        device="npu",
        dtype="bfloat16",
        kv_cache_dtype="auto",
        world_size=args.tp,
        nprocs_per_node=args.tp,
        attn_tp_size=args.tp,
        dense_tp_size=args.tp,
        language_model_only=True,
        attention_backend="mha",
        sampling_backend="greedy",
        disable_prefill_graph=True,
        disable_pdl=True,
        enforce_eager=args.execution == "eager",
        **(
            dict(cudagraph_capture_sizes=[1, 2, 4, 8], max_cudagraph_capture_size=8)
            if args.execution == "graph"
            else {}
        ),
        disable_autotune=True,
        max_model_len=args.max_model_len,
        max_num_seqs=8,
        max_total_tokens=args.max_total_tokens,
        chunked_prefill_size=2048,
        enable_mixed_batch=args.scheduling == "mixed",
        prefix_granularity=128,
        # Keep batches cold so the larger ones span multiple prefill rounds.
        enable_prefix_caching=False,
        disable_kvstore=True,
        seed=42,
        log_level="info",
    )
    results = {}
    try:
        # With 1024-token prompts, batches above two can mix pending prompts
        # with already decoding requests, then return to pure decode.
        for batch in (1, 3, 4, 5, 8):
            outputs = engine.generate(
                input_ids=prompts[:batch],
                sampling_params={
                    "max_new_tokens": args.new_tokens,
                    "temperature": 0,
                    "ignore_eos": True,
                },
            )
            results[batch] = [output["output_ids"] for output in outputs]
            if len(results[batch]) != batch or any(
                len(ids) != args.new_tokens for ids in results[batch]
            ):
                raise RuntimeError(f"Incomplete generation for batch {batch}")
    finally:
        engine.shutdown()
    args.output.write_text(json.dumps(results))


if __name__ == "__main__":
    main()
