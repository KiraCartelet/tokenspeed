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

"""Summarize complete runs only. Compare every token against the paired baseline."""

import argparse
import json
import math
from pathlib import Path
from statistics import median


def stats(values):
    ordered = sorted(values)
    return [
        round(median(ordered), 3),
        round(ordered[math.ceil(0.95 * len(ordered)) - 1], 3),
    ]


def analyze(folder):
    records = {}
    for p in sorted(folder.glob("*.jsonl")):
        if p.name == "resources.jsonl":
            continue
        data = [json.loads(line) for line in p.read_text().splitlines()]
        if (
            not data
            or data[-1].get("kind") != "done"
            or not any(r.get("phase") == "matrix" for r in data)
        ):
            continue
        records[p.stem] = data
    result = []
    for tag, data in records.items():
        model = data[0]["model"].split("-")[-1]
        reference = records.get(model + "-device", [])
        base = {
            (r["n"], r["epoch"], r["turn"], r["session"]): r
            for r in reference
            if r["kind"] == "request" and r["phase"] == "matrix" and not r["cached"]
        }
        for cached in (False, True):
            for n in (1, 4):
                rows = [
                    r
                    for r in data
                    if r.get("phase") == "matrix"
                    and r["n"] == n
                    and r["cached"] == cached
                ]
                req = [r for r in rows if r["kind"] == "request"]
                waves = [r for r in rows if r["kind"] == "wave"]
                total = sum(r["wall_s"] for r in waves)
                paired = (
                    [(r, base[(n, r["epoch"], r["turn"], r["session"])]) for r in req]
                    if base
                    else []
                )
                final = [r for r in req if r["turn"] == 1]
                result.append(
                    dict(
                        tag=tag,
                        cached=cached,
                        n=n,
                        requests=len(req),
                        identical=sum(
                            a["input"] == b["input"] and a["output"] == b["output"]
                            for a, b in paired
                        ),
                        compared=len(paired),
                        status_mentions=sum(
                            ("已签收", "运输中")[r["session"] % 2] in r["text"]
                            for r in final
                        ),
                        finals=len(final),
                        input_tps=round(sum(len(r["input"]) for r in req) / total, 2),
                        output_tps=round(sum(len(r["output"]) for r in req) / total, 2),
                        ttft_ms=stats([1000 * r["times"][0] for r in req]),
                        itl_ms=stats(
                            [
                                1000 * (b - a)
                                for r in req
                                for a, b in zip(r["times"], r["times"][1:])
                            ]
                        ),
                        request_s=stats([r["times"][-1] for r in req]),
                        wave_s=stats([r["wall_s"] for r in waves]),
                        host_ms=stats(
                            [1000 * r["host_s"] for r in req if r["session"] == 0]
                        ),
                        engine_s=sum(r["engine_s"] for r in req if r["session"] == 0),
                        tool_s=sum(r["tool_s"] for r in waves),
                        prime_s=sum(
                            r["seconds"]
                            for r in data
                            if r["kind"] == "prime"
                            and r["n"] == n
                            and r["cached"] == cached
                        ),
                    )
                )
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("folder", type=Path)
    print(json.dumps(analyze(parser.parse_args().folder), indent=2))
