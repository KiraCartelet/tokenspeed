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

"""Reject incomplete/mismatched comparisons and emit honest CSV tables."""

import argparse
import csv
import json
import math
from pathlib import Path


def load_run(path):
    rows = [json.loads(s) for s in Path(path).read_text().splitlines()]
    if not rows or rows[0]["kind"] != "config" or rows[-1]["kind"] != "done":
        raise ValueError(f"Incomplete run: {path}")
    requests = [r for r in rows if r["kind"] == "request"]
    keys = [(r["repeat"], r["case_id"], r["turn"]) for r in requests]
    if len(set(keys)) != len(keys) or len(keys) != rows[-1]["requests"]:
        raise ValueError("Missing or duplicate requests")
    if any(r["kind"] == "error" for r in rows):
        raise ValueError("Run contains an error")
    return rows[0], dict(zip(keys, requests, strict=True)), rows


def percentile(values, fraction):
    values = sorted(v for v in values if v is not None)
    return values[max(0, math.ceil(len(values) * fraction) - 1)] if values else None


def compare(base, candidate):
    bc, br, brows = load_run(base)
    qc, qr, qrows = load_run(candidate)
    for field in (
        "case_ids",
        "source_sha256",
        "model_config_sha256",
        "model_weights",
        "tokenizer_sha256",
        "template_sha256",
        "experiment_sources",
        "revision",
    ):
        if bc[field] != qc[field]:
            raise ValueError(f"Comparison mismatch: {field}")
    for field in (
        "tp",
        "device_tokens",
        "max_context",
        "chunk_size",
        "concurrency",
        "new_tokens",
        "repeats",
        "suite",
        "purpose",
    ):
        if bc["args"][field] != qc["args"][field]:
            raise ValueError(f"Comparison mismatch: {field}")
    if br.keys() != qr.keys():
        raise ValueError("Request IDs differ")
    results = []
    for scenario in sorted({r["scenario"] for r in br.values()}):
        keys = [k for k, r in br.items() if r["scenario"] == scenario]
        same_inputs = sum(br[k]["input_ids"] == qr[k]["input_ids"] for k in keys)
        same_outputs = sum(br[k]["output_ids"] == qr[k]["output_ids"] for k in keys)
        for label, config, reqs, rows in (
            ("baseline", bc, br, brows),
            ("candidate", qc, qr, qrows),
        ):
            selected = [reqs[k] for k in keys]
            batches = [
                r
                for r in rows
                if r["kind"] == "batch" and set(r["scenarios"]) == {scenario}
            ]
            if any(
                r["kind"] == "batch"
                and scenario in r["scenarios"]
                and set(r["scenarios"]) != {scenario}
                for r in rows
            ):
                raise ValueError(
                    "Mixed-scenario batches cannot produce per-scenario throughput"
                )
            wall = sum(r["wall_s"] for r in batches)
            tokens = sum(r["tokens"] for r in batches)
            quality = [r["passed"] for r in selected if r["passed"] is not None]
            results.append(
                {
                    "scenario": scenario,
                    "role": label,
                    "precision": config["args"]["precision"],
                    "host_cache": config["args"]["host_cache"],
                    "requests": len(keys),
                    "same_input_requests": same_inputs,
                    "same_output_requests": same_outputs,
                    "exact_answer_pass_rate": (
                        sum(quality) / len(quality) if quality else None
                    ),
                    "swe_task_pass_rate": None,
                    "ttft_p50_ms": percentile([r["ttft_ms"] for r in selected], 0.5),
                    "ttft_p95_ms": percentile([r["ttft_ms"] for r in selected], 0.95),
                    "tpot_p50_ms": percentile([r["tpot_ms"] for r in selected], 0.5),
                    "output_tokens_per_s": tokens / wall if wall else None,
                    "matched_workload": same_inputs == len(keys),
                    "equal_quality_speedup_validated": False,
                }
            )
    return results


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--baseline", required=True)
    p.add_argument("--candidate", required=True)
    p.add_argument("--output", required=True)
    args = p.parse_args()
    rows = compare(args.baseline, args.candidate)
    with Path(args.output).open("x", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    main()
