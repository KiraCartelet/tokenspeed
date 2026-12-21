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

"""Verify paired capacity-only trials against a common token-level reference."""

import json
import math
import os
import re
import statistics
from pathlib import Path

ROOT = Path(os.environ.get("QWEN35_QUANT_RESULTS", ".")).resolve()
# Per-rank MLP savings, block MiB, tokens per block, converted projections.
MODELS = {
    "08": (131899392, 6, 1024, 48),
    "4": (1131708416, 16, 1024, 64),
    "9": (2414870528, 16, 1024, 64),
    "27": (8553496576, 48, 1536, 128),
}


def check(condition, reason):
    if not condition:
        raise ValueError(reason)


def read(path):
    rows = [json.loads(line) for line in path.read_text().splitlines()]
    check(
        rows[0]["kind"] == "config" and rows[-1] == {"kind": "done", "requests": 88},
        path,
    )
    requests = [r for r in rows if r["kind"] == "request"]
    keyed = {(r["case_id"], r["turn"]): r for r in requests}
    check(
        len(keyed) == len(requests) == 88 and all(r["repeat"] == 0 for r in requests),
        path,
    )
    return rows, keyed


def verify(path, ref, capacity, model):
    saving, mib, grain, count = MODELS[model]
    block = mib * 1024**2
    rows, req = read(path / "run.jsonl")
    cfg = rows[0]
    start = 49152 if model == "27" else 32768
    check(
        cfg["args"]["device_tokens"] == cfg["engine"]["max_total_tokens"] == capacity,
        path,
    )
    for k in ["tokenizer_sha256", "case_ids"]:
        check(cfg[k] == ref[0][0][k], k)
    args = cfg["args"]
    size = "0.8" if model == "08" else model
    check(Path(args["model"]).name == f"Qwen3.5-{size}B", "Wrong model")
    check(
        args["precision"] == "w8a16_mlp"
        and args["history"] == "reference"
        and args["purpose"] == "performance"
        and args["new_tokens"] == 128
        and args["host_cache"] == "off"
        and args["concurrency"] == 4
        and args["tp"] == 2
        and cfg["full_suite"],
        path,
    )
    check(req.keys() == ref[1].keys(), "Request set")
    for k, r in req.items():
        check(
            r["input_ids"] == ref[1][k]["input_ids"]
            and r["scenario"] == ref[1][k]["scenario"],
            k,
        )
        check(len(r["input_ids"]) == r["meta"]["prompt_tokens"], k)
        check(
            len(r["output_ids"])
            == r["meta"]["completion_tokens"]
            == len(r["arrival_s"])
            == 128,
            k,
        )
        check(math.isclose(r["ttft_ms"], r["arrival_s"][0] * 1000), k)
    batches = [r for r in rows if r["kind"] == "batch"]
    waves = {(i, t) for i in (0, 4, 8, 12) for t in range(10 if i in (4, 12) else 1)}
    check(
        len(batches) == 22 and {(b["wave"], b["turn"]) for b in batches} == waves,
        "Waves",
    )
    for b in batches:
        ids = cfg["case_ids"][b["wave"] : b["wave"] + 4]
        check(
            b["tokens"] == 512
            and b["wall_s"] > 0
            and b["scenarios"] == [req[c, b["turn"]]["scenario"] for c in ids],
            "Batch mix",
        )
    logs = (path / "engine.log").read_text()
    timing = {
        key: (float(q), float(t))
        for key, q, t in re.findall(
            r"Req: (\S+) Finish! RequestStats.*?queue_ms=([\d.]+), prefill_ms=([\d.]+)",
            logs,
        )
    }
    for r in req.values():
        r["queue"], r["prefill"] = timing[r["meta"]["id"]]
    n = capacity // grain
    check(logs.count(f"Allocated cache arena: {(n+1)*block} bytes") == 2, "Arena size")
    for rank in range(2):
        check(
            f"ATTN TP RANK {rank}] Cache profile: parent_bytes={block}, P=128, parents={n}, token_capacity={n*grain},"
            in logs,
            "Plan",
        )
    files = list((path / "weights").glob("weights-*.jsonl"))
    check(len(files) == 2, "Rank evidence")
    for f in files:
        weights = [json.loads(line) for line in f.read_text().splitlines()]
        check(len(weights) == len({w["prefix"] for w in weights}) == count, "Layers")
        saved = sum(w["before_bytes"] - w["after_bytes"] for w in weights)
        check(
            saved == saving
            and capacity in (start, (start // grain + saved // block) * grain),
            "Weight budget",
        )
    return cfg, req, batches


def metrics(runs, scenario=None, turn=None):
    data = [
        r
        for _, req, _ in runs
        for r in req.values()
        if (scenario is None or r["scenario"] == scenario)
        and (turn is None or r["turn"] == turn)
    ]
    wall = sum(
        b["wall_s"]
        for _, _, batches in runs
        for b in batches
        if (scenario is None or b["scenarios"] == [scenario] * 4)
        and (turn is None or b["turn"] == turn)
    )
    lat = sorted(r["ttft_ms"] for r in data)
    cached = [r["meta"]["cached_tokens"] for r in data]
    # Four first-to-last token windows overlap iff the last start precedes the first end.
    windows = []
    for _, req, batches in runs:
        for b in batches:
            if scenario is not None and b["scenarios"] != [scenario] * 4:
                continue
            if turn is not None and b["turn"] != turn:
                continue
            group = [
                r["arrival_s"]
                for r in req.values()
                if r["scenario"] == b["scenarios"][0] and r["turn"] == b["turn"]
            ]
            check(len(group) == 4, "Four-way wave")
            windows.append(max(0, min(a[-1] for a in group) - max(a[0] for a in group)))
    return dict(
        queue_ms=statistics.mean(r["queue"] for r in data),
        prefill_ms=statistics.mean(r["prefill"] for r in data),
        overlapping_batches=sum(x > 0 for x in windows),
        batches=len(windows),
        overlap_seconds=sum(windows),
        count=len(data),
        wall_s=wall,
        throughput=len(data) * 128 / wall,
        ttft_mean=statistics.mean(lat),
        ttft_median=statistics.median(lat),
        ttft_p95=lat[math.ceil(0.95 * len(lat)) - 1],
        tpot_median=statistics.median(r["tpot_ms"] for r in data),
        zero_cached=cached.count(0),
        cached_tokens=sum(cached),
        prompt_tokens=sum(len(r["input_ids"]) for r in data),
    )


def first_answer(row):
    ids = row["output_ids"]
    return ids[: ids.index(248046) + 1] if 248046 in ids else ids


def analyze(model):
    folder = ROOT / f"cache{model}"
    saved, mib, grain, _ = MODELS[model]
    extra = saved // (mib * 1024**2)
    start = 49152 if model == "27" else 32768
    expanded = (start // grain + extra) * grain

    def trial(name, i):
        if model == "27":
            return ("base32" if name == "fixed" else "plus32") + "ab"[i - 1]
        return f"{name}{i}"

    ref = read(ROOT / "reference.jsonl")
    arms = {
        name: [verify(folder / trial(name, i), ref, cap, model) for i in (1, 2)]
        for name, cap in [("fixed", start), ("expanded", expanded)]
    }
    result = dict(
        saved_bytes=saved,
        block_mib=mib,
        extra_blocks=extra,
        fixed_capacity=start // grain * grain,
        expanded_capacity=expanded,
    )
    baseline = None
    for i, (a, b) in enumerate(zip(*arms.values()), 1):
        check(a[0]["visible_devices"] == b[0]["visible_devices"], "Pair chips")
        for config, _, _ in [a, b]:
            cfg = json.loads(json.dumps(config))
            for k in ("output", "device_tokens"):
                cfg["args"].pop(k)
            cfg.pop("visible_devices")
            cfg["engine"].pop("max_total_tokens")
            if baseline is None:
                baseline = cfg
            check(cfg == baseline, "Unexpected difference between runs")
        result[f"pair{i}"] = dict(
            devices=a[0]["visible_devices"],
            equal_through_first_end=sum(
                first_answer(a[1][k]) == first_answer(b[1][k]) for k in a[1]
            ),
            equal_outputs=sum(
                a[1][k]["output_ids"] == b[1][k]["output_ids"] for k in a[1]
            ),
            equal_long=sum(
                a[1][k]["output_ids"] == b[1][k]["output_ids"]
                for k in a[1]
                if k[0].startswith("long_multi")
            ),
        )
    for name, runs in arms.items():
        result[name] = {
            "overall": metrics(runs),
            "scenarios": {
                s: metrics(runs, s)
                for s in ("short_single", "short_multi", "long_single", "long_multi")
            },
            "by_pair": [
                {"overall": metrics([r]), "long": metrics([r], "long_multi")}
                for r in runs
            ],
            "long_turns": [metrics(runs, "long_multi", t) for t in range(10)],
        }
    (folder / "summary.json").write_text(json.dumps(result, indent=2) + "\n")
    return result


if __name__ == "__main__":
    import sys

    for model in sys.argv[1:] or MODELS:
        stats = analyze(model)
        print(model, stats["pair1"], stats["pair2"])
