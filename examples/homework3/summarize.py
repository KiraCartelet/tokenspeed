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

"""Summarize completed runs and fail closed on incomplete/corrupt evidence."""

import argparse
import json
import statistics
from collections import Counter
from pathlib import Path


def read(path):
    return [json.loads(line) for line in path.read_text().splitlines() if line]


def summarize(path):
    data = read(path)
    if not data or data[-1]["kind"] != "done":
        raise ValueError(f"incomplete run: {path.name}")
    requests = [x for x in data if x["kind"] == "request"]
    phases = {}
    for phase in sorted({x["pattern"] for x in requests} - {"warmup"}):
        cases = [x for x in requests if x["pattern"] == phase]
        rows = [r for c in cases for r in c["rows"]]
        phases[phase] = dict(
            requests=len(rows),
            mean_ttft_ms=statistics.mean(r["ttft_ms"] for r in rows),
            mean_wall_ms=statistics.mean(c["wall_s"] * 1000 for c in cases),
            output_tokens_per_s=sum(len(r["output_ids"]) for r in rows)
            / sum(c["wall_s"] for c in cases),
            cached_tokens=[r["meta"].get("cached_tokens", 0) for r in rows],
            prefix_hits=sum(r["meta"].get("cached_tokens", 0) > 0 for r in rows),
            prefix_misses=sum(r["meta"].get("cached_tokens", 0) == 0 for r in rows),
        )
    ranks = []
    forward_traces = []
    for observed in sorted(path.with_name(path.stem + "-observe").glob("*.jsonl")):
        events = read(observed)
        allocations = [e for e in events if e["kind"] == "allocation"]
        forward = [e for e in events if e["kind"] == "forward"]
        if not forward:
            continue
        forward_traces.append(
            [
                (e["requests"], e["prefixes"], e.get("lengths"), e.get("replay"))
                for e in forward
            ]
        )
        capacities = [e for e in events if e["kind"] == "capacity"]
        counts = Counter(e["kind"] for e in events)
        stats = dict(
            rank=forward[0]["rank"],
            operations=dict(counts),
            max_allocated_bytes=max(e.get("allocated_bytes", 0) for e in forward),
            max_reserved_bytes=max(e.get("reserved_bytes", 0) for e in forward),
            startup_inclusive_peak_bytes=max(
                e.get("peak_allocated_bytes", 0) for e in forward
            ),
            final_capacity=capacities[-1],
            min_available_blocks=min(e["available"] for e in capacities),
            max_active_blocks=max(e["num_active_pages"] for e in capacities),
            max_suspended=max(e["suspended"] for e in capacities),
            host_entry_replacements=sum(
                e.get("replaced_host_blocks", 0) for e in events
            ),
            max_populated_host_payload_bytes=max(
                (e.get("populated_host_payload_bytes", 0) for e in events), default=0
            ),
            restore_blob_image_bytes=sum(
                e.get("blob_image_bytes", 0) for e in events if e["kind"] == "restore"
            ),
            snapshot_blob_image_bytes=sum(
                e.get("blob_image_bytes", 0) for e in events if e["kind"] == "snapshot"
            ),
        )
        if allocations:
            stats["allocation"] = {
                k: v
                for k, v in allocations[0].items()
                if k not in ("monotonic", "kind", "groups")
            }
        for direction in ("d2h", "h2d"):
            copies = [
                e
                for e in events
                if e["kind"] == "transfer" and e["direction"] == direction
            ]
            stats[direction] = dict(
                bytes=sum(e["bytes"] for e in copies),
                device_ms=sum(e["device_ms"] for e in copies),
                submit_ms=sum(e["submit_ms"] for e in copies),
                copies=len(copies),
            )
        for operation in ("loadback", "restore", "snapshot"):
            times = [
                e["wall_ms"]
                for e in events
                if e["kind"] == "ack_latency" and e["operation"] == operation
            ]
            stats[f"{operation}_ack_latency_ms"] = dict(
                count=len(times),
                mean=statistics.mean(times) if times else None,
                maximum=max(times) if times else None,
            )
        saved = {}
        moved = 0
        examples = []
        for e in events:
            if e["kind"] == "snapshot":
                for group, device, host in e["transfers"]:
                    saved[(group, host)] = device
            elif e["kind"] == "restore":
                for group, device, host in e["transfers"].get("1", []):
                    previous = saved.get((group, host))
                    if previous is not None and previous != device:
                        moved += 1
                        if len(examples) < 3:
                            examples.append(
                                dict(
                                    group=group,
                                    old_device_block=previous,
                                    new_device_block=device,
                                    host_block=host,
                                )
                            )
        stats["restores_into_different_device_blocks"] = moved
        stats["block_reuse_examples"] = examples
        final = capacities[-1]
        stats["idle_resources_released"] = (
            final["num_active_pages"] == 0
            and final["host_pinned"] == 0
            and final["suspended"] == 0
            and final["snapshot_free"] == max(e["snapshot_free"] for e in capacities)
        )
        ranks.append(stats)
    return dict(
        args=data[0]["args"],
        phases=phases,
        ranks=ranks,
        rank_positions_identical=(
            len(ranks) == data[0]["args"]["tp"]
            and {r["rank"] for r in ranks} == set(range(data[0]["args"]["tp"]))
            and all(t == forward_traces[0] for t in forward_traces)
        ),
    )


def compare(reference, candidate):
    a = [x for x in read(reference) if x["kind"] == "request"]
    b = [x for x in read(candidate) if x["kind"] == "request"]
    if len(a) != len(b):
        raise ValueError("request count differs")
    equal = total = 0
    differences = []
    for x, y in zip(a, b):
        if (x["pattern"], x["index"], x["sessions"], x.get("input_ids")) != (
            y["pattern"],
            y["index"],
            y["sessions"],
            y.get("input_ids"),
        ):
            raise ValueError("comparison requires identical workload and token inputs")
        if len(x["rows"]) != len(x["sessions"]) or len(y["rows"]) != len(y["sessions"]):
            raise ValueError("missing request output")
        for session, u, v in zip(x["sessions"], x["rows"], y["rows"]):
            total += 1
            matched = u["output_ids"] == v["output_ids"]
            equal += matched
            if not matched:
                differences.append(
                    dict(
                        pattern=x["pattern"],
                        index=x["index"],
                        session=session,
                        reference=u["output_ids"],
                        candidate=v["output_ids"],
                    )
                )
    return dict(
        reference=reference.stem,
        candidate=candidate.stem,
        equal=equal,
        total=total,
        differences=differences,
    )


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--root", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args()
    files = sorted(args.root.glob("*-v2-*.jsonl"))
    result = dict(runs={}, comparisons=[])
    for f in files:
        result["runs"][f.stem] = summarize(f)
    for f in files:
        if "-snapshot-smoke" in f.stem:
            ref = f.with_name(f.name.replace("-snapshot-smoke", "-off-smoke"))
        elif "-on-" in f.stem:
            ref = f.with_name(f.name.split("-on-")[0] + "-off-2-matrix.jsonl")
        else:
            continue
        if ref.exists():
            result["comparisons"].append(compare(ref, f))
    args.output.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n")
    print(json.dumps(result["comparisons"], ensure_ascii=False))


if __name__ == "__main__":
    main()
