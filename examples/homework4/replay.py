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

"""Replay a fixed two-round token protocol through TokenSpeed's streaming Engine."""

import argparse
import json
import os
import time
from functools import lru_cache
from pathlib import Path


def main():
    from transformers import AutoTokenizer

    from tokenspeed.runtime.entrypoints.engine import Engine

    parser = argparse.ArgumentParser()
    parser.add_argument("model")
    parser.add_argument("tier", choices=["device", "host"])
    parser.add_argument("output", type=Path)
    parser.add_argument("--quality-only", action="store_true")
    parser.add_argument("--repeat-format", action="store_true")
    parser.add_argument("--prime", action="store_true")
    parser.add_argument("--soak", action="store_true")
    args = parser.parse_args()
    tok = AutoTokenizer.from_pretrained(args.model, local_files_only=True)

    def encode(text):
        return tok.encode(text, add_special_tokens=False)

    memo = lru_cache(maxsize=64)(encode)
    clock = time.perf_counter
    engine = Engine(
        model=args.model,
        device="npu",
        dtype="bfloat16",
        world_size=2,
        nprocs_per_node=2,
        attn_tp_size=2,
        dense_tp_size=2,
        language_model_only=True,
        attention_backend="mha",
        sampling_backend="greedy",
        disable_prefill_graph=True,
        disable_pdl=True,
        enforce_eager=True,
        disable_autotune=True,
        max_model_len=2048,
        max_num_seqs=4,
        max_total_tokens=131072 if Path(args.model).name == "Qwen3.5-27B" else 16384,
        chunked_prefill_size=2048,
        prefix_granularity=128,
        enable_prefix_caching=True,
        disable_kvstore=args.tier == "device",
        kvstore_io_backend="direct",
        kvstore_ratio=2,
        retraction_snapshot_ratio=int(args.tier == "host"),
        seed=42,
        log_level="warning",
    )
    policy = (
        "你是订单查询助手。查询前保留订单编号，查询后依据工具提供的状态答复，不得猜测。\n"
        * 12
    )
    params = dict(max_new_tokens=12, temperature=0, ignore_eos=True)
    try:
        with args.output.open("x", buffering=1) as out:

            def emit(**fields):
                print(json.dumps(fields, ensure_ascii=False), file=out)

            emit(
                kind="config",
                model=args.model,
                tier=args.tier,
                devices=os.environ.get("ASCEND_RT_VISIBLE_DEVICES"),
            )
            list(
                engine.generate(
                    input_ids=[encode("热身")], sampling_params=params, stream=True
                )
            )

            def replay(n, epoch, cached, phase):
                start = clock()
                tokenizer = memo if cached else encode
                histories = [[] for _ in range(n)]
                lookup = {
                    str(1000 + epoch * 4 + i): ("已签收", "运输中")[i % 2]
                    for i in range(n)
                }
                tool_time = 0
                for turn in range(2):
                    ready = clock()
                    for i, (order, status) in enumerate(lookup.items()):
                        if turn == 0:
                            histories[i].extend(tokenizer(policy))
                            suffix = f"用户：查询订单{order}。请给出查询操作。\n助手："
                        else:
                            suffix = f"\n工具 lookup({order})：{status}。\n用户：订单{order}是什么状态？\n助手："
                        histories[i].extend(tokenizer(suffix))
                    sent = clock()
                    ids = [[] for _ in histories]
                    stamps = [[] for _ in histories]
                    for event in engine.generate(
                        input_ids=histories, sampling_params=params, stream=True
                    ):
                        i = event.get("index", 0)
                        chunk = event.get("output_ids", [])
                        ids[i].extend(chunk)
                        stamps[i].extend([clock() - ready] * len(chunk))
                    end = clock()
                    for i in range(n):
                        if len(ids[i]) != 12:
                            raise ValueError(f"Incomplete output: {ids[i]}")
                        emit(
                            kind="request",
                            phase=phase,
                            n=n,
                            epoch=epoch,
                            cached=cached,
                            turn=turn,
                            session=i,
                            input=histories[i],
                            output=ids[i],
                            text=tok.decode(ids[i]),
                            times=stamps[i],
                            host_s=sent - ready,
                            batch_s=end - ready,
                            engine_s=end - sent,
                        )
                        histories[i].extend(ids[i])
                    if turn == 0:
                        t = clock()
                        time.sleep(0.05)
                        tool_time = clock() - t
                emit(
                    kind="wave",
                    phase=phase,
                    n=n,
                    epoch=epoch,
                    cached=cached,
                    wall_s=clock() - start,
                    tool_s=tool_time,
                )

            if args.quality_only:
                from quality import run_quality

                run_quality(engine, tok, emit, repeat_format=args.repeat_format)
                emit(kind="done")
                return

            for n in (1, 4):
                for epoch in range(3):
                    for cached in ((False, True) if epoch % 2 == 0 else (True, False)):
                        deadline = clock() + 30
                        while not engine.flush_cache().success:
                            if clock() > deadline:
                                raise TimeoutError("cache flush")
                            time.sleep(0.02)
                        memo.cache_clear()
                        if args.prime:
                            t = clock()
                            list(
                                engine.generate(
                                    input_ids=[encode(policy)],
                                    sampling_params=dict(
                                        max_new_tokens=1, temperature=0, ignore_eos=True
                                    ),
                                    stream=True,
                                )
                            )
                            emit(
                                kind="prime",
                                epoch=epoch,
                                n=n,
                                cached=cached,
                                seconds=clock() - t,
                            )
                        replay(n, epoch, cached, "matrix")
            if args.soak:
                start = clock()
                epoch = 0
                while epoch < 10 or clock() - start < 60:
                    replay(4, epoch, True, "soak")
                    epoch += 1
            emit(kind="done")
    finally:
        engine.shutdown()


if __name__ == "__main__":
    main()
