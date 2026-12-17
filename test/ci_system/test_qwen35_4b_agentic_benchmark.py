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
import sqlite3
import subprocess
import sys
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]
BENCH_DIR = REPO_ROOT / "test/agentic_benchmark/Qwen3.5-4B/tokenspeed"
CONFIG = "attn_tp2_ample"
CONCURRENCIES = [1, 2]


def history(turn: int) -> str:
    messages = [{"role": "user", "content": "task"}]
    for _ in range(turn - 1):
        messages += [
            {"role": "assistant", "content": "cmd"},
            {"role": "user", "content": "output"},
        ]
    return json.dumps({"messages": messages})


@pytest.fixture
def sweep(tmp_path):
    for concurrency in CONCURRENCIES:
        run_dir = tmp_path / CONFIG / "Qwen3.5-4B" / f"parallel_{concurrency}"
        run_dir.mkdir(parents=True)
        (run_dir / "benchmark_summary.json").write_text(
            json.dumps(
                {
                    "Concurrency": concurrency,
                    "Failed Requests": 0,
                    "TPOT (ms)": 80.0,
                    "Output Throughput (tok/s)": 12.0,
                    "Total Throughput (tok/s)": 400.0,
                    "KV Cache Hit Rate (%)": 90.123,
                }
            )
        )
        connection = sqlite3.connect(run_dir / "benchmark_data.db")
        connection.execute(
            "CREATE TABLE result (request TEXT, prompt_tokens INTEGER, "
            "first_chunk_latency REAL, success INTEGER)"
        )
        connection.executemany(
            "INSERT INTO result VALUES (?, ?, ?, ?)",
            [
                (history(1), 8000, 4.0, 1),
                (history(1), 8100, 6.0, 1),
                (history(2), 8700, 0.5, 1),
                (history(2), 8800, 9.9, 0),
            ],
        )
        connection.commit()
        connection.close()
    # Warmup artifacts must not become measured results.
    warmup = tmp_path / ".warmup" / CONFIG / "benchmark_summary.json"
    warmup.parent.mkdir(parents=True)
    warmup.write_text("{}")
    return tmp_path


def collect(sweep_dir: Path) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [
            sys.executable,
            str(BENCH_DIR / "collect_outputs.py"),
            str(sweep_dir),
            "--configs",
            CONFIG,
            "--expected-concurrencies",
            *(str(concurrency) for concurrency in CONCURRENCIES),
        ],
        capture_output=True,
        text=True,
        check=False,
    )


def read_csv(path: Path) -> list[dict]:
    with path.open(newline="", encoding="utf-8") as file:
        return list(csv.DictReader(file))


def test_collector_reports_latency_percentiles_and_per_turn_ttft(sweep):
    result = collect(sweep)

    assert result.returncode == 0, result.stderr
    summary = read_csv(sweep / "summary.csv")
    assert [int(row["Conc."]) for row in summary] == CONCURRENCIES
    assert summary[0] == {
        "config": CONFIG,
        "Conc.": "1",
        "Requests": "3",
        # Nearest rank over the successful TTFTs 500, 4000, 6000 ms.
        "TTFT P50 (ms)": "4000.0",
        "TTFT P95 (ms)": "6000.0",
        "TPOT (ms)": "80.0",
        "Latency (tps/user)": "12.5",
        "Output (tok/s)": "12.0",
        "Throughput (tps/chip)": "200.0",
        "Approx Cache Hit": "90.12",
    }
    turns = [row for row in read_csv(sweep / "turns.csv") if row["Conc."] == "1"]
    assert [
        (row["Turn"], row["Requests"], row["Avg Prompt Tokens"]) for row in turns
    ] == [
        ("1", "2", "8050"),
        ("2", "1", "8700"),
    ]


def test_collector_rejects_failed_or_missing_runs(sweep):
    summary_path = next(sweep.glob(f"{CONFIG}/*/parallel_2/benchmark_summary.json"))
    summary = json.loads(summary_path.read_text())
    summary["Failed Requests"] = 1
    summary_path.write_text(json.dumps(summary))
    assert "failed requests" in collect(sweep).stderr

    summary_path.unlink()
    assert "Expected concurrencies" in collect(sweep).stderr


def profile(name: str) -> subprocess.CompletedProcess[str]:
    script = (
        f'source "{BENCH_DIR}/model_config.sh"; source "{BENCH_DIR}/profiles.sh"; '
        f'qwen_profile {name} && echo "$QWEN_PROFILE_TOTAL_TOKENS '
        '$QWEN_PROFILE_MAX_NUM_SEQS $QWEN_PROFILE_HOST_CACHE $QWEN_PROFILE_REQUEST_RATE"'
    )
    return subprocess.run(
        ["bash", "-c", script], capture_output=True, text=True, check=False
    )


@pytest.mark.parametrize(
    ("name", "settings"),
    [
        ("tight", "131072 8 off none"),
        # Each cache experiment changes exactly one setting of tight.
        ("tightl2", "131072 8 on none"),
        ("tightseq6", "131072 6 off none"),
        ("tight192", "196608 8 off none"),
        ("tightjitter", "131072 8 off 1"),
        ("amplejitter", "524288 8 off 1"),
    ],
)
def test_cache_experiment_profiles(name, settings):
    result = profile(name)
    assert result.returncode == 0, result.stderr
    assert result.stdout.strip() == settings


def test_unknown_profile_fails():
    assert profile("tight_l2").returncode != 0
