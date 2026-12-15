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

import csv
import json
import runpy
from pathlib import Path

import pytest

SCRIPT = (
    Path(__file__).resolve().parents[2]
    / "test/agentic_benchmark/Qwen3.5-4B/tokenspeed/summarize_tp_profile.py"
)
KERNEL_FIELDS = [
    "Step Id",
    "Name",
    "Type",
    "Accelerator Core",
    "Start Time(us)",
    "Duration(us)",
]
STEP_FIELDS = [
    "Device_id",
    "Step",
    "Computing",
    "Communication(Not Overlapped)",
    "Overlapped",
    "Communication",
    "Free",
]


def write_csv(path: Path, fields: list[str], rows: list[dict]) -> None:
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def write_rank(label_dir: Path, rank: int, collectives: list[list[tuple]]) -> None:
    """Two decode steps; ``collectives[step]`` lists (start_us, duration_us)."""
    output = label_dir / f"rank{rank}" / "host_1_1_ascend_pt" / "ASCEND_PROFILER_OUTPUT"
    output.mkdir(parents=True)
    kernels = [
        {
            "Step Id": step,
            "Name": "gemm",
            "Type": "MatMul",
            "Accelerator Core": "AI_CORE",
            "Start Time(us)": 0,
            "Duration(us)": 100,
        }
        for step in range(2)
    ]
    for step, items in enumerate(collectives):
        for start, duration in items:
            kernels.append(
                {
                    "Step Id": step,
                    "Name": "hcom_allReduce__1",
                    "Type": "hcom_allReduce_",
                    "Accelerator Core": "HCCL",
                    "Start Time(us)": start,
                    "Duration(us)": duration,
                }
            )
    write_csv(output / "kernel_details.csv", KERNEL_FIELDS, kernels)
    # 60 ms compute, 30 ms exposed communication, 10 ms idle per step.
    write_csv(
        output / "step_trace_time.csv",
        STEP_FIELDS,
        [
            {
                "Device_id": rank,
                "Step": step,
                "Computing": 60000,
                "Communication(Not Overlapped)": 30000,
                "Overlapped": 10000,
                "Communication": 40000,
                "Free": 10000,
            }
            for step in range(2)
        ],
    )
    for step in range(2):
        (label_dir / f"rank{rank}-step{step}.json").write_text(
            json.dumps(
                dict(
                    rank=rank,
                    step=step,
                    phase="decode",
                    batch=4,
                    tokens=4,
                    host_forward_ms=120.0,
                    collectives=[["all_reduce", 20480], ["all_reduce", 20480]],
                )
            )
        )
    (label_dir / f"rank{rank}.done").touch()


def test_summary_splits_transfer_from_peer_wait_and_flags_decode(tmp_path):
    label_dir = tmp_path / "decode_bs4"
    # Rank 1 arrives 2 ms late at the first collective of each step, so rank 0
    # waits 2 ms; the second collective is simultaneous.
    write_rank(label_dir, 0, [[(1000, 2500), (5000, 500)]] * 2)
    write_rank(label_dir, 1, [[(3000, 500), (5000, 500)]] * 2)

    summary = runpy.run_path(str(SCRIPT))["summarize_label"](label_dir)

    assert summary["collectives_per_forward"] == {"all_reduce": 2}
    assert summary["payload_kib_per_forward"] == {"all_reduce": 40}
    assert summary["transfer_ms_per_step"] == pytest.approx(1.0)
    assert summary["per_rank"][0]["peer_wait_ms_per_step"] == pytest.approx(2.0)
    assert summary["per_rank"][1]["peer_wait_ms_per_step"] == pytest.approx(0.0)
    assert summary["skew_ms"]["max_abs"] == pytest.approx(2.0)
    assert summary["skew_ms"]["rank1_late_fraction"] == pytest.approx(0.5)
    rank0 = summary["per_rank"][0]
    assert rank0["device_step_ms"] == pytest.approx(100.0)
    assert rank0["comm_exposed_share"] == pytest.approx(0.3)
    assert rank0["overlap_ratio"] == pytest.approx(0.25)
    assert "large" in summary["decode_verdict"]


def test_summary_rejects_traces_without_recognized_collectives(tmp_path):
    label_dir = tmp_path / "decode_bs1"
    write_rank(label_dir, 0, [[], []])
    write_rank(label_dir, 1, [[], []])

    with pytest.raises(ValueError, match="no collective kernel was recognized"):
        runpy.run_path(str(SCRIPT))["summarize_label"](label_dir)
