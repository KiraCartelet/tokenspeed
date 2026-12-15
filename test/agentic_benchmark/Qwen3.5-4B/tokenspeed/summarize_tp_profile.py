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


"""Account for TP communication in traces written by ``profile_tp.py``.

Per scenario and rank, averaged over the captured forwards:

* device step time split by Ascend's step trace into compute, communication
  not hidden by compute, overlap and idle (``Free``: device waits for host);
* collectives per forward and their payload, counted at the HCCL wrapper;
* per collective, the transfer time (the shorter rank's kernel; the later rank
  waits least) and each rank's wait for its peer (its kernel time beyond that);
* arrival skew: rank 1's collective start minus rank 0's (positive: rank 1 is
  late and rank 0 waits).

The decode verdict follows the plan: communication plus waiting above 20% of
the device step means TP=2 carries a large structural cost.
"""

import argparse
import csv
import json
import math
import statistics
from collections import Counter
from pathlib import Path

DECODE_COMM_SHARE_THRESHOLD = 0.2


def read_csv(path: Path) -> list[dict]:
    with path.open(newline="", encoding="utf-8") as stream:
        return list(csv.DictReader(stream))


def profiler_output(rank_dir: Path) -> Path:
    """Return the parsed ASCEND_PROFILER_OUTPUT, parsing the raw trace once."""
    runs = sorted(rank_dir.glob("*_ascend_pt"))
    if len(runs) != 1:
        raise ValueError(f"{rank_dir}: expected one *_ascend_pt trace, found {runs}")
    output = runs[0] / "ASCEND_PROFILER_OUTPUT"
    if not (output / "kernel_details.csv").exists():
        from torch_npu.profiler.profiler import analyse

        analyse(str(runs[0]))
    for name in ("kernel_details.csv", "step_trace_time.csv"):
        if not (output / name).exists():
            raise ValueError(f"{output}: missing {name} after parsing")
    return output


def is_collective(kernel: dict) -> bool:
    name = kernel["Name"].lower()
    core = kernel.get("Accelerator Core", "").upper()
    kind = kernel.get("Type", "").lower()
    return (
        name.startswith("hcom")
        or kind.startswith("hcom")
        or core
        in (
            "HCCL",
            "COMMUNICATION",
        )
    )


def rank_steps(rank_dir: Path) -> tuple[list[dict], Counter]:
    """Device accounting per captured forward, in capture order (milliseconds),
    and the kernel (Type, Accelerator Core) counts for diagnosing the parse."""
    output = profiler_output(rank_dir)
    trace = sorted(
        read_csv(output / "step_trace_time.csv"), key=lambda row: int(row["Step"])
    )
    collectives: dict[str, list[tuple[float, float]]] = {}
    kernel_kinds = Counter()
    for kernel in read_csv(output / "kernel_details.csv"):
        kernel_kinds[(kernel.get("Type", ""), kernel.get("Accelerator Core", ""))] += 1
        if is_collective(kernel):
            collectives.setdefault(kernel["Step Id"], []).append(
                (float(kernel["Start Time(us)"]), float(kernel["Duration(us)"]))
            )
    steps = []
    for row in trace:
        value = {
            key: float(row[key]) / 1000.0
            for key in row
            if key not in ("Device_id", "Step")
        }
        steps.append(
            dict(
                compute_ms=value["Computing"],
                comm_ms=value["Communication"],
                comm_exposed_ms=value["Communication(Not Overlapped)"],
                overlap_ms=value["Overlapped"],
                free_ms=value["Free"],
                total_ms=value["Computing"]
                + value["Communication(Not Overlapped)"]
                + value["Free"],
                collectives=sorted(collectives.get(row["Step"], [])),
            )
        )
    return steps, kernel_kinds


def mean(values) -> float:
    values = list(values)
    return statistics.fmean(values) if values else 0.0


def percentile(values: list[float], percent: float) -> float:
    ordered = sorted(values)
    if not ordered:
        return 0.0
    return ordered[max(0, math.ceil(len(ordered) * percent / 100) - 1)]


def summarize_label(label_dir: Path) -> dict:
    ranks = sorted(
        int(path.name[4:]) for path in label_dir.glob("rank*") if path.is_dir()
    )
    host = {
        rank: sorted(
            (
                json.loads(path.read_text())
                for path in label_dir.glob(f"rank{rank}-step*.json")
            ),
            key=lambda record: record["step"],
        )
        for rank in ranks
    }
    device = {}
    for rank in ranks:
        device[rank], kinds = rank_steps(label_dir / f"rank{rank}")
        host_calls = sum(len(record["collectives"]) for record in host[rank])
        if host_calls and not any(step["collectives"] for step in device[rank]):
            listed = ", ".join(str(kind) for kind, _ in kinds.most_common(12))
            raise ValueError(
                f"{label_dir}: rank {rank} issued {host_calls} collectives but no "
                f"collective kernel was recognized; kernel kinds: {listed}"
            )
        if len(device[rank]) != len(host[rank]):
            raise ValueError(
                f"{label_dir}: rank {rank} has {len(device[rank])} traced steps "
                f"and {len(host[rank])} host records"
            )
    first = host[ranks[0]]
    calls = Counter()
    payload = Counter()
    for record in first:
        for name, size in record["collectives"]:
            calls[name] += 1
            payload[name] += size
    steps = len(first)
    summary = dict(
        label=label_dir.name,
        ranks=ranks,
        steps=steps,
        phase=first[0]["phase"],
        batch=mean(record["batch"] for record in first),
        tokens=mean(record["tokens"] for record in first),
        collectives_per_forward={name: count / steps for name, count in calls.items()},
        payload_kib_per_forward={
            name: size / steps / 1024 for name, size in payload.items()
        },
        per_rank={},
    )
    for rank in ranks:
        rows = device[rank]
        total = mean(row["total_ms"] for row in rows)
        exposed = mean(row["comm_exposed_ms"] for row in rows)
        comm = mean(row["comm_ms"] for row in rows)
        summary["per_rank"][rank] = dict(
            host_forward_ms=mean(record["host_forward_ms"] for record in host[rank]),
            device_step_ms=total,
            compute_ms=mean(row["compute_ms"] for row in rows),
            comm_ms=comm,
            comm_exposed_ms=exposed,
            overlap_ms=mean(row["overlap_ms"] for row in rows),
            free_ms=mean(row["free_ms"] for row in rows),
            comm_exposed_share=exposed / total if total else 0.0,
            overlap_ratio=(
                mean(row["overlap_ms"] for row in rows) / comm if comm else 0.0
            ),
            free_share=mean(row["free_ms"] for row in rows) / total if total else 0.0,
            collective_kernels_per_step=mean(len(row["collectives"]) for row in rows),
        )
    if len(ranks) == 2:
        transfer = []
        wait = {rank: [] for rank in ranks}
        skew = []
        for left, right in zip(device[ranks[0]], device[ranks[1]]):
            a, b = left["collectives"], right["collectives"]
            if len(a) != len(b):
                raise ValueError(
                    f"{label_dir}: ranks traced different collective counts"
                )
            step_transfer = 0.0
            step_wait = {rank: 0.0 for rank in ranks}
            for (start0, dur0), (start1, dur1) in zip(a, b):
                own = min(dur0, dur1)
                step_transfer += own
                step_wait[ranks[0]] += dur0 - own
                step_wait[ranks[1]] += dur1 - own
                skew.append((start1 - start0) / 1000.0)
            transfer.append(step_transfer / 1000.0)
            for rank in ranks:
                wait[rank].append(step_wait[rank] / 1000.0)
        summary["transfer_ms_per_step"] = mean(transfer)
        for rank in ranks:
            summary["per_rank"][rank]["peer_wait_ms_per_step"] = mean(wait[rank])
        summary["skew_ms"] = dict(
            mean=mean(skew),
            p50_abs=percentile([abs(value) for value in skew], 50),
            p95_abs=percentile([abs(value) for value in skew], 95),
            max_abs=max((abs(value) for value in skew), default=0.0),
            rank1_late_fraction=mean(value > 0 for value in skew),
        )
        if summary["phase"] == "decode":
            worst = max(
                summary["per_rank"][rank]["comm_exposed_share"] for rank in ranks
            )
            summary["decode_verdict"] = (
                "TP=2 structural cost is large (exposed communication incl. "
                f"waiting {worst:.0%} > {DECODE_COMM_SHARE_THRESHOLD:.0%})"
                if worst > DECODE_COMM_SHARE_THRESHOLD
                else f"exposed communication incl. waiting {worst:.0%} "
                f"<= {DECODE_COMM_SHARE_THRESHOLD:.0%}"
            )
    return summary


def render(summaries: list[dict]) -> str:
    lines = [
        "| scenario | rank | batch | tokens | host fwd ms | device step ms | compute ms "
        "| comm ms | exposed comm ms (share) | overlap | free ms (share) | peer wait ms |",
        "|---|---|---|---|---|---|---|---|---|---|---|---|",
    ]
    for summary in summaries:
        for rank, row in summary["per_rank"].items():
            lines.append(
                f"| {summary['label']} | {rank} | {summary['batch']:.0f} "
                f"| {summary['tokens']:.0f} | {row['host_forward_ms']:.1f} "
                f"| {row['device_step_ms']:.1f} | {row['compute_ms']:.1f} "
                f"| {row['comm_ms']:.1f} | {row['comm_exposed_ms']:.1f} "
                f"({row['comm_exposed_share']:.0%}) | {row['overlap_ratio']:.0%} "
                f"| {row['free_ms']:.1f} ({row['free_share']:.0%}) "
                f"| {row.get('peer_wait_ms_per_step', 0.0):.1f} |"
            )
    lines.append("")
    for summary in summaries:
        calls = ", ".join(
            f"{name} x{count:.0f} ({summary['payload_kib_per_forward'][name]:.0f} KiB)"
            for name, count in sorted(summary["collectives_per_forward"].items())
        )
        lines.append(f"- {summary['label']}: collectives/forward: {calls or 'none'}")
        if "skew_ms" in summary:
            skew = summary["skew_ms"]
            lines.append(
                f"  transfer {summary['transfer_ms_per_step']:.2f} ms/step; skew |p50| "
                f"{skew['p50_abs']:.3f} ms, |p95| {skew['p95_abs']:.3f} ms, max "
                f"{skew['max_abs']:.3f} ms, rank 1 late {skew['rank1_late_fraction']:.0%}"
            )
        if "decode_verdict" in summary:
            lines.append(f"  verdict: {summary['decode_verdict']}")
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path, help="profile_tp.py --output directory")
    args = parser.parse_args()
    labels = sorted(
        path
        for path in args.root.iterdir()
        if path.is_dir() and any(path.glob("rank*.done"))
    )
    if not labels:
        raise SystemExit(f"{args.root}: no completed captures")
    summaries = [summarize_label(path) for path in labels]
    (args.root / "summary.json").write_text(json.dumps(summaries, indent=2))
    report = render(summaries)
    (args.root / "summary.md").write_text(report + "\n")
    print(report)


if __name__ == "__main__":
    main()
