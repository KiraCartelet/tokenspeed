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

"""Run one explicitly configured Engine experiment and retain every token."""

import argparse
import json
import os
import subprocess
import time
from pathlib import Path
from test.agentic_benchmark.qwen35_quantization.workloads import (
    load_cases,
    model_manifest,
    render,
    sha256,
)

# multiprocessing spawn reimports this module in each scheduler worker.
if "QWEN35_QUANT_PRECISION" in os.environ:
    from test.agentic_benchmark.qwen35_quantization.runtime import install

    install(
        precision=os.environ["QWEN35_QUANT_PRECISION"],
        evidence_dir=os.environ["QWEN35_QUANT_EVIDENCE_DIR"],
    )


def main():
    from transformers import AutoTokenizer

    from tokenspeed.runtime.entrypoints.engine import Engine

    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model", required=True)
    p.add_argument("--precision", choices=["bf16", "w8a16_mlp"], required=True)
    p.add_argument("--tp", type=int, choices=[1, 2], required=True)
    p.add_argument("--host-cache", choices=["off", "on", "snapshot"], required=True)
    p.add_argument("--device-tokens", type=int, required=True)
    p.add_argument("--host-gb", type=float, required=True)
    p.add_argument("--snapshot-gb", type=float, required=True)
    p.add_argument("--max-context", type=int, required=True)
    p.add_argument("--chunk-size", type=int, required=True)
    p.add_argument("--concurrency", type=int, choices=[1, 4], required=True)
    p.add_argument("--new-tokens", type=int, required=True)
    p.add_argument("--repeats", type=int, required=True)
    p.add_argument("--suite", choices=["probes", "swe_smith"], required=True)
    p.add_argument("--dataset", required=True)
    p.add_argument("--purpose", choices=["quality", "performance"], required=True)
    p.add_argument("--history", choices=["live", "reference"], required=True)
    p.add_argument(
        "--reference", help="Complete BF16 JSONL to replay fixed assistant history"
    )
    p.add_argument(
        "--case-ids", nargs="+", help="Explicit smoke subset; omission runs all cases"
    )
    p.add_argument("--output", required=True)
    args = p.parse_args()
    if (
        min(
            args.repeats,
            args.new_tokens,
            args.concurrency,
            args.device_tokens,
            args.chunk_size,
            args.max_context,
        )
        < 1
    ):
        p.error("Counts and capacities must be positive")
    if os.environ.get("QWEN35_QUANT_PRECISION") != args.precision:
        p.error("Set QWEN35_QUANT_PRECISION to --precision before starting Python")
    if args.host_cache == "off" and (args.host_gb != 0 or args.snapshot_gb != 0):
        p.error("Host-off requires both Host and snapshot budgets zero")
    if args.host_cache != "off" and (args.host_gb <= 0 or args.snapshot_gb <= 0):
        p.error("Host-on requires explicit positive budgets")
    if args.host_cache == "snapshot" and args.purpose == "performance":
        p.error("Forced snapshot is correctness-only")
    if args.purpose == "quality" and args.suite == "swe_smith":
        p.error(
            "SWE replay has no task oracle; use performance and a separate executable task evaluation"
        )
    if (args.history == "reference") != bool(args.reference):
        p.error("Reference history requires --reference; live history rejects it")
    if args.purpose == "quality" and args.history != "live":
        p.error("Quality must use the model's actual generated history")
    if len(os.environ.get("ASCEND_RT_VISIBLE_DEVICES", "").split(",")) != args.tp:
        p.error("Visible chip count must match --tp")
    cases = load_cases(suite=args.suite, dataset=args.dataset)
    all_ids = [c["id"] for c in cases]
    if args.case_ids:
        if len(set(args.case_ids)) != len(args.case_ids) or set(args.case_ids) - set(
            all_ids
        ):
            p.error("Duplicate or unknown case IDs")
        cases = [c for c in cases if c["id"] in args.case_ids]
    reference = {}
    if args.reference:
        rows = [
            json.loads(line) for line in Path(args.reference).read_text().splitlines()
        ]
        if rows[-1]["kind"] != "done":
            p.error("Reference run is incomplete")
        reference = {
            (r["repeat"], r["case_id"], r["turn"]): r
            for r in rows
            if r["kind"] == "request"
        }
    tokenizer = AutoTokenizer.from_pretrained(args.model, local_files_only=True)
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
        max_model_len=args.max_context,
        max_num_seqs=args.concurrency,
        max_total_tokens=args.device_tokens,
        chunked_prefill_size=args.chunk_size,
        max_prefill_tokens=args.chunk_size,
        prefix_granularity=128,
        enable_prefix_caching=True,
        disable_kvstore=args.host_cache == "off",
        kvstore_io_backend="direct",
        kvstore_size=args.host_gb,
        retraction_snapshot_host_gb=args.snapshot_gb,
        retraction_snapshot_ratio=0 if args.host_cache == "off" else None,
        debug_force_retraction_interval=4 if args.host_cache == "snapshot" else 0,
        seed=42,
        log_level="info",
        enable_log_request_stats=True,
    )
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("x") as f:

        def emit(kind, **row):
            f.write(json.dumps({"kind": kind, **row}, ensure_ascii=False) + "\n")
            f.flush()

        emit(
            "config",
            args=vars(args),
            engine=config,
            case_ids=[c["id"] for c in cases],
            full_suite=not bool(args.case_ids),
            source_sha256=sha256(args.dataset) if args.suite == "swe_smith" else None,
            model_config_sha256=sha256(Path(args.model) / "config.json"),
            model_weights=model_manifest(args.model),
            tokenizer_sha256=sha256(Path(args.model) / "tokenizer.json"),
            template_sha256=sha256(Path(args.model) / "chat_template.jinja"),
            experiment_sources={
                file.name: sha256(file) for file in Path(__file__).parent.glob("*.py")
            },
            revision=os.environ.get("QWEN35_QUANT_SOURCE_REVISION")
            or subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
            visible_devices=os.environ.get("ASCEND_RT_VISIBLE_DEVICES"),
        )
        engine = Engine(**config)
        try:
            if args.precision == "w8a16_mlp":
                evidence = Path(os.environ["QWEN35_QUANT_EVIDENCE_DIR"])
                weights = [
                    json.loads(line)
                    for path in evidence.glob("weights-*.jsonl")
                    for line in path.read_text().splitlines()
                ]
                model_config = json.loads(
                    (Path(args.model) / "config.json").read_text()
                )
                expected_layers = (
                    2 * model_config["text_config"]["num_hidden_layers"] * args.tp
                )
                if len(weights) != expected_layers:
                    raise RuntimeError(
                        f"Expected {expected_layers} quantized MLP shards, got {len(weights)}"
                    )
                emit(
                    "quantization",
                    converted_shards=len(weights),
                    before_bytes=sum(w["before_bytes"] for w in weights),
                    after_bytes=sum(w["after_bytes"] for w in weights),
                    kernels=sorted({w["kernel"] for w in weights}),
                )
            warmup = render(
                tokenizer, [{"role": "user", "content": "计算 1+1，只输出答案。"}]
            )
            engine.generate(
                input_ids=warmup,
                sampling_params={
                    "max_new_tokens": args.new_tokens,
                    "temperature": 0,
                    "ignore_eos": args.purpose == "performance",
                },
            )
            for repeat in range(args.repeats):
                deadline = time.monotonic() + 60
                while not engine.flush_cache().success:
                    if time.monotonic() > deadline:
                        raise RuntimeError("Cache flush did not complete")
                    time.sleep(0.1)
                for wave_start in range(0, len(cases), args.concurrency):
                    wave = cases[wave_start : wave_start + args.concurrency]
                    histories = {c["id"]: [] for c in wave}
                    session_times = {c["id"]: 0.0 for c in wave}
                    wave_started = time.perf_counter()
                    for turn in range(max(len(c["turns"]) for c in wave)):
                        active = [c for c in wave if turn < len(c["turns"])]
                        prompts = []
                        for case in active:
                            history = histories[case["id"]]
                            history.extend(case["turns"][turn]["messages"])
                            ids = render(tokenizer, history)
                            if len(ids) + args.new_tokens > args.max_context:
                                raise ValueError(
                                    f"Context overflow: {case['id']} turn {turn}; refusing truncation"
                                )
                            if reference:
                                ref = reference[(repeat, case["id"], turn)]
                                if ids != ref["input_ids"]:
                                    raise ValueError("Reference prompt mismatch")
                            prompts.append(ids)
                        buffers = [
                            {"output_ids": [], "arrival_s": [], "meta": {}}
                            for _ in active
                        ]
                        start = time.perf_counter()
                        for event in engine.generate(
                            input_ids=prompts,
                            sampling_params={
                                "max_new_tokens": args.new_tokens,
                                "temperature": 0,
                                "ignore_eos": args.purpose == "performance",
                            },
                            stream=True,
                        ):
                            row = buffers[event.get("index", 0)]
                            ids = event.get("output_ids", [])
                            row["output_ids"].extend(ids)
                            row["arrival_s"].extend(
                                [time.perf_counter() - start] * len(ids)
                            )
                            row["meta"] = event["meta_info"]
                        wall = time.perf_counter() - start
                        emit(
                            "batch",
                            repeat=repeat,
                            wave=wave_start,
                            turn=turn,
                            wall_s=wall,
                            tokens=sum(len(r["output_ids"]) for r in buffers),
                            scenarios=[c["scenario"] for c in active],
                        )
                        for case, prompt, row in zip(
                            active, prompts, buffers, strict=True
                        ):
                            ids = row["output_ids"]
                            if not ids or (
                                args.purpose == "performance"
                                and len(ids) != args.new_tokens
                            ):
                                raise RuntimeError("Empty or incomplete generation")
                            if row["meta"]["prompt_tokens"] != len(prompt):
                                raise RuntimeError("Server input length mismatch")
                            answer = tokenizer.decode(
                                ids, skip_special_tokens=True
                            ).strip()
                            expected = case["turns"][turn]["expected"]
                            times = row["arrival_s"]
                            session_times[case["id"]] = start + times[-1] - wave_started
                            emit(
                                "request",
                                repeat=repeat,
                                case_id=case["id"],
                                scenario=case["scenario"],
                                turn=turn,
                                input_ids=prompt,
                                **row,
                                answer=answer,
                                expected=expected,
                                passed=(
                                    answer == expected
                                    if args.purpose == "quality"
                                    else None
                                ),
                                ttft_ms=times[0] * 1000,
                                latency_ms=times[-1] * 1000,
                                tpot_ms=(
                                    (times[-1] - times[0]) * 1000 / (len(times) - 1)
                                    if len(times) > 1
                                    else None
                                ),
                            )
                            history_ids = (
                                reference[(repeat, case["id"], turn)]["output_ids"]
                                if reference
                                else ids
                            )
                            histories[case["id"]].append(
                                {
                                    "role": "assistant",
                                    "content": tokenizer.decode(
                                        history_ids, skip_special_tokens=True
                                    ),
                                }
                            )
                    for case in wave:
                        emit(
                            "session",
                            repeat=repeat,
                            case_id=case["id"],
                            wall_s=session_times[case["id"]],
                        )
            engine.shutdown()
            engine = None
            emit("done", requests=sum(len(c["turns"]) for c in cases) * args.repeats)
        except Exception as exc:
            emit("error", error=repr(exc))
            raise
        finally:
            if engine is not None:
                engine.shutdown()


if __name__ == "__main__":
    main()
