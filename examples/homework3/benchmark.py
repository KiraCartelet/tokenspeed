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

"""Ascend two-tier cache experiment through the ordinary Engine scheduler."""

import argparse
import json
import os
import time
from pathlib import Path

if os.environ.get("HW3_OBSERVE"):
    from observe import install

    install()


def main():
    from transformers import AutoTokenizer

    from tokenspeed.runtime.entrypoints.engine import Engine

    p = argparse.ArgumentParser()
    p.add_argument("--model", required=True)
    p.add_argument("--tp", type=int, choices=[1, 2], required=True)
    p.add_argument("--mode", choices=["off", "on", "snapshot"], required=True)
    p.add_argument("--host-ratio", type=float, required=True)
    p.add_argument("--device-tokens", type=int, required=True)
    p.add_argument("--length", type=int, required=True)
    p.add_argument("--output", required=True)
    p.add_argument("--suite", choices=["smoke", "matrix"], required=True)
    args = p.parse_args()
    output = Path(args.output).open("x")

    def emit(kind, **row):
        output.write(json.dumps(dict(kind=kind, **row), ensure_ascii=False) + "\n")
        output.flush()

    config = dict(
        model=args.model,
        device="npu",
        dtype="bfloat16",
        world_size=args.tp,
        nprocs_per_node=args.tp,
        attn_tp_size=args.tp,
        dense_tp_size=args.tp,
        language_model_only=True,
        attention_backend="mha",
        sampling_backend="greedy",
        disable_prefill_graph=True,
        disable_pdl=True,
        enforce_eager=True,
        disable_autotune=True,
        max_model_len=2048,
        max_num_seqs=4,
        max_total_tokens=args.device_tokens,
        chunked_prefill_size=2048,
        prefix_granularity=128,
        enable_prefix_caching=True,
        disable_kvstore=args.mode == "off",
        kvstore_io_backend="direct",
        kvstore_ratio=args.host_ratio,
        retraction_snapshot_ratio=0 if args.mode == "off" else 1,
        debug_force_retraction_interval=4 if args.mode == "snapshot" else 0,
        seed=42,
        log_level="warning",
        enable_log_request_stats=True,
    )
    tok = AutoTokenizer.from_pretrained(args.model, local_files_only=True)
    prompts = []
    topics = [
        "请介绍中国唐代诗人李白的代表作品。",
        "请用Python写一个计算斐波那契数列的函数。",
        "请解释光合作用的化学过程。",
        "请说明如何制作番茄炒鸡蛋。",
        "请解释计算机虚拟内存和页表的关系。",
        "请介绍太阳系的八大行星。",
        "请说明钢琴和小提琴的发声原理。",
        "请解释二叉搜索树的插入算法。",
        "请描述海洋潮汐形成的原因。",
        "请介绍中国传统春节习俗。",
        "请说明矩阵乘法的计算规则。",
        "请解释缓存命中与缓存未命中。",
    ]
    for i, topic in enumerate(topics):
        seed = tok.encode(
            f"对话{i}：{topic} 请给出准确的解释。", add_special_tokens=False
        )
        prompts.append(
            (seed * ((args.length + len(seed) - 1) // len(seed)))[: args.length]
        )
    emit("config", args=vars(args), engine=config)
    engine = Engine(**config)

    def run(pattern, index, sessions):
        start = time.perf_counter()
        rows = [dict(output_ids=[], times=[]) for _ in sessions]
        for event in engine.generate(
            input_ids=[prompts[i] for i in sessions],
            sampling_params=dict(max_new_tokens=16, temperature=0, ignore_eos=True),
            stream=True,
        ):
            row = rows[event.get("index", 0)]
            ids = event.get("output_ids", [])
            row["output_ids"].extend(ids)
            row["times"].extend([time.perf_counter() - start] * len(ids))
            row["meta"] = event["meta_info"]
        elapsed = time.perf_counter() - start
        for row in rows:
            if len(row["output_ids"]) != 16:
                raise AssertionError(row)
            row["ttft_ms"] = row["times"][0] * 1000
        emit(
            "request",
            pattern=pattern,
            index=index,
            sessions=sessions,
            input_ids=[prompts[i] for i in sessions],
            rows=rows,
            wall_s=elapsed,
            tokens_per_s=16 * len(sessions) / elapsed,
        )
        print(f"RESULT {pattern} {index} {sessions} {elapsed:.3f}s", flush=True)

    def flush():
        # Finished generation may still have an asynchronous prefix writeback.
        # Wait for its ACK outside the timed workload before clearing both tiers.
        deadline = time.perf_counter() + 30
        while not engine.flush_cache().success:
            if time.perf_counter() >= deadline:
                raise TimeoutError("cache transfers did not drain before flush")
            time.sleep(0.02)

    try:
        run("warmup", 0, [11])
        flush()
        if args.suite == "smoke":
            for i, ids in enumerate(([0], [1], [0], [0, 1])):
                run("correctness", i, ids)
        else:
            for pattern, order in (
                ("high", [0, 1, 2, 0, 1, 2, 0, 1, 2]),
                ("low", [3, 4, 5, 6, 7, 8]),
            ):
                flush()
                for i, session in enumerate(order):
                    run(pattern, i, [session])
        emit("done")
    finally:
        engine.shutdown()
        output.close()


if __name__ == "__main__":
    main()
