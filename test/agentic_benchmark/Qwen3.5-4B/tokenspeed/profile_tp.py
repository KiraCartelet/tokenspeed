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


"""Profile Qwen3.5-4B forwards on Ascend to account for TP communication.

Runs an in-process Engine with the benchmark's server settings and captures
three scenarios typical of the agentic workload with torch_npu's profiler:

* ``prefill_append``: a turn-3-like prefill of ~660 new tokens on a cached
  ~4.6K-token conversation prefix;
* ``decode_bs1`` / ``decode_bs4``: decode steps with 1 and 4 running
  conversations of ~4.6K tokens;
* ``prefill_cold`` (``--include-cold-prefill``): one full 2,048-token chunk.

Scheduler processes are spawned and re-import this file, so the module-level
``install`` call patches them too: every HCCL collective is counted with its
payload, and the forwards selected by ``<output>/capture.json`` are wrapped in
the profiler, each synchronized and recorded as one profiler step. Traces are
written unparsed; ``summarize_tp_profile.py`` parses and reports them. The
synchronization serializes host scheduling with the device, so step times are
for accounting, not for latency claims.
"""

import argparse
import json
import os
import time
from dataclasses import dataclass, field
from pathlib import Path

PROFILE_DIR_ENV = "QWEN_TP_PROFILE_DIR"
CONTROL_FILE = "capture.json"


@dataclass
class CaptureState:
    """Per-scheduler-process capture progress."""

    label: str | None = None
    seen: int = 0
    captured: int = 0
    profiler: object | None = None
    calls: list[list] | None = None
    finished: set[str] = field(default_factory=set)


def install(root: Path) -> None:
    import torch
    import torch_npu

    from tokenspeed.runtime.distributed.comm_backend.hccl import HcclBackend
    from tokenspeed.runtime.execution.model_executor import ModelExecutor

    state = CaptureState()

    def nbytes(value) -> int:
        if isinstance(value, torch.Tensor):
            return value.numel() * value.element_size()
        return sum(nbytes(item) for item in value)

    def counted(name: str, method, tensor_index: int):
        # The group follows the payload tensor in every wrapped signature.
        def call(self, *args, **kwargs):
            if state.calls is not None and len(args[tensor_index + 1]) > 1:
                state.calls.append([name, nbytes(args[tensor_index])])
            return method(self, *args, **kwargs)

        return call

    # all_gather goes through all_gather_single; wrapping both would double count.
    HcclBackend.all_reduce = counted("all_reduce", HcclBackend.all_reduce, 0)
    HcclBackend.all_gather_single = counted(
        "all_gather_single", HcclBackend.all_gather_single, 1
    )
    HcclBackend.reduce_scatter = counted(
        "reduce_scatter", HcclBackend.reduce_scatter, 0
    )
    original = ModelExecutor.execute_forward_op
    control = root / CONTROL_FILE

    def forward(self, forward_op, *args, **kwargs):
        spec = json.loads(control.read_text()) if control.exists() else None
        if spec is None or spec["label"] in state.finished:
            return original(self, forward_op, *args, **kwargs)
        if spec["label"] != state.label:
            state.label, state.seen, state.captured = spec["label"], 0, 0
        phase = "prefill" if forward_op.num_extends() else "decode"
        batch = len(forward_op.request_ids)
        if phase != spec["phase"] or batch < spec["min_batch"]:
            return original(self, forward_op, *args, **kwargs)
        state.seen += 1
        if state.seen <= spec["skip"]:
            return original(self, forward_op, *args, **kwargs)
        rank = self.config.global_rank
        label_dir = root / spec["label"]
        if state.profiler is None:
            torch.npu.synchronize()
            state.profiler = torch_npu.profiler.profile(
                activities=[
                    torch_npu.profiler.ProfilerActivity.CPU,
                    torch_npu.profiler.ProfilerActivity.NPU,
                ],
                schedule=torch_npu.profiler.schedule(
                    wait=0, warmup=0, active=spec["count"], repeat=1
                ),
                on_trace_ready=torch_npu.profiler.tensorboard_trace_handler(
                    str(label_dir / f"rank{rank}"), analyse_flag=False
                ),
                experimental_config=torch_npu.profiler._ExperimentalConfig(
                    profiler_level=torch_npu.profiler.ProfilerLevel.Level1,
                    aic_metrics=torch_npu.profiler.AiCMetrics.AiCoreNone,
                ),
            )
            state.profiler.start()
        step = state.captured
        state.calls = []
        start = time.perf_counter()
        with torch.profiler.record_function(f"TP_PROFILE_STEP{step}_{phase}"):
            result = original(self, forward_op, *args, **kwargs)
            torch.npu.synchronize()
        record = dict(
            rank=rank,
            step=step,
            phase=phase,
            batch=batch,
            tokens=sum(forward_op.input_lengths),
            host_forward_ms=(time.perf_counter() - start) * 1000.0,
            collectives=state.calls,
        )
        state.calls = None
        (label_dir / f"rank{rank}-step{step}.json").write_text(json.dumps(record))
        state.profiler.step()
        state.captured += 1
        if state.captured == spec["count"]:
            state.profiler.stop()
            state.profiler = None
            state.finished.add(spec["label"])
            (label_dir / f"rank{rank}.done").touch()
        return result

    ModelExecutor.execute_forward_op = forward


if os.environ.get(PROFILE_DIR_ENV):
    install(Path(os.environ[PROFILE_DIR_ENV]))


def chat_ids(tokenizer, messages: list[dict]) -> list[int]:
    text = tokenizer.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=True, enable_thinking=False
    )
    return tokenizer.encode(text, add_special_tokens=False)


def history(conversation: list[dict], turns: int, reply: str) -> list[dict]:
    """The first ``turns`` user turns with a fixed reply after each but the last."""
    messages = []
    for index, turn in enumerate(conversation[:turns]):
        if index:
            messages.append({"role": "assistant", "content": reply})
        messages.extend(turn["messages"])
    return messages


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tp", type=int, choices=[1, 2], required=True)
    # eager matches the benchmark server; graph replays captured decode graphs
    # (prefill stays eager either way).
    parser.add_argument("--execution", choices=["eager", "graph"], required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--model", required=True)
    parser.add_argument("--revision", required=True)
    parser.add_argument("--tokenizer", required=True)
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--max-model-len", type=int, required=True)
    parser.add_argument("--max-total-tokens", type=int, required=True)
    parser.add_argument("--decode-steps", type=int, required=True)
    # No HTTP server binds it; the engine derives its internal ports from it.
    parser.add_argument("--port", type=int, required=True)
    parser.add_argument("--include-cold-prefill", action="store_true")
    args = parser.parse_args()
    if os.environ.get(PROFILE_DIR_ENV) != str(args.output):
        parser.error(f"Set {PROFILE_DIR_ENV}={args.output} so the schedulers see it")

    from transformers import AutoTokenizer

    from tokenspeed.runtime.entrypoints.engine import Engine

    tokenizer = AutoTokenizer.from_pretrained(args.tokenizer)
    conversations = json.loads(args.dataset.read_text())["conversations"]
    # A 128-token reply, the benchmark's output length, cut from the longest
    # message of a conversation that is never prompted here.
    longest = max(
        (m["content"] for turn in conversations[-1] for m in turn["messages"]), key=len
    )
    reply = tokenizer.decode(tokenizer.encode(longest, add_special_tokens=False)[:128])

    def turn_ids(index: int, turns: int) -> list[int]:
        return chat_ids(tokenizer, history(conversations[index], turns, reply))

    control = args.output / CONTROL_FILE
    args.output.mkdir(parents=True)
    (args.output / "config.json").write_text(
        json.dumps(
            {
                **vars(args),
                "output": str(args.output),
                "dataset": str(args.dataset),
                # Collective implementation knobs, e.g. HCCL_OP_EXPANSION_MODE.
                "hccl_env": {
                    k: v for k, v in os.environ.items() if k.startswith("HCCL_")
                },
            }
        )
    )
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
        prefix_granularity=128,
        enable_prefix_caching=True,
        disable_kvstore=True,
        seed=42,
        port=args.port,
        log_level="warning",
    )

    def generate(prompts: list[list[int]], new_tokens: int) -> None:
        engine.generate(
            input_ids=prompts,
            sampling_params={
                "max_new_tokens": new_tokens,
                "temperature": 0,
                "ignore_eos": True,
            },
        )

    def capture(label, phase, min_batch, skip, count, prompts, new_tokens):
        print(f"[profile] {label}: {len(prompts)} prompt(s)", flush=True)
        control.write_text(
            json.dumps(
                dict(
                    label=label,
                    phase=phase,
                    min_batch=min_batch,
                    skip=skip,
                    count=count,
                )
            )
        )
        generate(prompts, new_tokens)
        deadline = time.monotonic() + 1800
        done = [args.output / label / f"rank{rank}.done" for rank in range(args.tp)]
        while not all(path.exists() for path in done):
            if time.monotonic() > deadline:
                raise TimeoutError(f"{label}: ranks did not finish capturing")
            time.sleep(1)
        control.unlink()

    try:
        # Warm kernels for every captured shape on conversations that are not
        # captured, so first-use compilation stays out of the traces.
        generate([turn_ids(0, 2)], 8)
        generate([turn_ids(0, 3)], 1)
        # Turn 3 of conversation 1: its turns 1-2 prompt is cached first.
        generate([turn_ids(1, 2)], 1)
        capture("prefill_append", "prefill", 1, 0, 1, [turn_ids(1, 3)], 1)
        capture("decode_bs1", "decode", 1, 4, args.decode_steps, [turn_ids(2, 2)], 32)
        capture(
            "decode_bs4",
            "decode",
            4,
            2,
            args.decode_steps,
            [turn_ids(index, 2) for index in range(3, 7)],
            32,
        )
        if args.include_cold_prefill:
            capture("prefill_cold", "prefill", 1, 0, 1, [turn_ids(7, 1)[:2049]], 1)
    finally:
        engine.shutdown()


if __name__ == "__main__":
    main()
