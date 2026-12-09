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


"""Collect a Qwen3.5-4B Ascend agentic sweep into summary and per-turn CSVs."""

import argparse
import csv
import json
import math
import sqlite3
from collections import defaultdict
from pathlib import Path

NUM_CHIPS = 2
SUMMARY_COLUMNS = [
    "config",
    "Conc.",
    "Requests",
    "TTFT P50 (ms)",
    "TTFT P95 (ms)",
    "TPOT (ms)",
    "Latency (tps/user)",
    "Output (tok/s)",
    "Throughput (tps/chip)",
    "Approx Cache Hit",
]
TURN_COLUMNS = [
    "config",
    "Conc.",
    "Turn",
    "Requests",
    "Avg Prompt Tokens",
    "TTFT P50 (ms)",
    "TTFT P95 (ms)",
]


def nearest_rank(values: list[float], percent: float) -> float:
    ordered = sorted(values)
    return ordered[max(0, math.ceil(percent / 100 * len(ordered)) - 1)]


def load_requests(db_path: Path) -> list[tuple[int, int, float]]:
    """Return (turn, prompt_tokens, ttft_ms) for each successful request.

    The turn is 1-based: the number of assistant replies already in the
    replayed history, plus one.
    """
    connection = sqlite3.connect(f"{db_path.resolve().as_uri()}?mode=ro", uri=True)
    try:
        rows = connection.execute(
            "SELECT request, prompt_tokens, first_chunk_latency "
            "FROM result WHERE success = 1"
        ).fetchall()
    finally:
        connection.close()
    requests = []
    for request, prompt_tokens, first_chunk_latency in rows:
        messages = json.loads(request)["messages"]
        turn = 1 + sum(message["role"] == "assistant" for message in messages)
        requests.append((turn, prompt_tokens, first_chunk_latency * 1000.0))
    return requests


def collect(
    sweep_dir: Path, *, configs: list[str], expected_concurrencies: list[int]
) -> tuple[list[dict], list[dict]]:
    """Return summary and per-turn rows, rejecting failed or incomplete sweeps."""
    summary_rows = []
    turn_rows = []
    for config in configs:
        seen = set()
        for summary_path in sorted(
            (sweep_dir / config).rglob("benchmark_summary.json")
        ):
            summary = json.loads(summary_path.read_text(encoding="utf-8"))
            if summary["Failed Requests"]:
                raise ValueError(f"{summary_path}: benchmark contains failed requests")
            concurrency = int(summary["Concurrency"])
            if concurrency in seen:
                raise ValueError(f"{summary_path}: duplicate concurrency {concurrency}")
            seen.add(concurrency)
            requests = load_requests(summary_path.parent / "benchmark_data.db")
            if not requests:
                raise ValueError(f"{summary_path}: no successful requests")
            ttfts = [ttft for _, _, ttft in requests]
            tpot_ms = float(summary["TPOT (ms)"])
            summary_rows.append(
                {
                    "config": config,
                    "Conc.": concurrency,
                    "Requests": len(requests),
                    "TTFT P50 (ms)": round(nearest_rank(ttfts, 50), 1),
                    "TTFT P95 (ms)": round(nearest_rank(ttfts, 95), 1),
                    "TPOT (ms)": round(tpot_ms, 2),
                    "Latency (tps/user)": round(1000.0 / tpot_ms, 2),
                    "Output (tok/s)": round(summary["Output Throughput (tok/s)"], 2),
                    "Throughput (tps/chip)": round(
                        summary["Total Throughput (tok/s)"] / NUM_CHIPS, 2
                    ),
                    "Approx Cache Hit": round(summary["KV Cache Hit Rate (%)"], 2),
                }
            )
            by_turn = defaultdict(list)
            for turn, prompt_tokens, ttft in requests:
                by_turn[turn].append((prompt_tokens, ttft))
            for turn, items in sorted(by_turn.items()):
                turn_ttfts = [ttft for _, ttft in items]
                turn_rows.append(
                    {
                        "config": config,
                        "Conc.": concurrency,
                        "Turn": turn,
                        "Requests": len(items),
                        "Avg Prompt Tokens": round(
                            sum(tokens for tokens, _ in items) / len(items)
                        ),
                        "TTFT P50 (ms)": round(nearest_rank(turn_ttfts, 50), 1),
                        "TTFT P95 (ms)": round(nearest_rank(turn_ttfts, 95), 1),
                    }
                )
        if seen != set(expected_concurrencies):
            raise ValueError(
                f"Expected concurrencies {sorted(set(expected_concurrencies))}, "
                f"found {sorted(seen)} in {sweep_dir / config}"
            )

    def order(row):
        return (row["config"], row["Conc."], row.get("Turn", 0))

    return sorted(summary_rows, key=order), sorted(turn_rows, key=order)


def write_csv(path: Path, columns: list[str], rows: list[dict]) -> None:
    with path.open("w", newline="", encoding="utf-8") as output:
        writer = csv.DictWriter(output, fieldnames=columns)
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("sweep_dir", type=Path)
    parser.add_argument("--configs", nargs="+", required=True)
    parser.add_argument("--expected-concurrencies", type=int, nargs="+", required=True)
    args = parser.parse_args()
    summary_rows, turn_rows = collect(
        args.sweep_dir,
        configs=args.configs,
        expected_concurrencies=args.expected_concurrencies,
    )
    write_csv(args.sweep_dir / "summary.csv", SUMMARY_COLUMNS, summary_rows)
    write_csv(args.sweep_dir / "turns.csv", TURN_COLUMNS, turn_rows)


if __name__ == "__main__":
    main()
