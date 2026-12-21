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

"""CPU regression tests for quantization and experiment evidence integrity."""

import json
from test.agentic_benchmark.qwen35_quantization.quantize import (
    dequantize_rows,
    is_mlp_weight,
    quantize_rows,
)
from test.agentic_benchmark.qwen35_quantization.summarize import compare, load_run
from test.agentic_benchmark.qwen35_quantization.workloads import load_cases

import pytest
import torch


def test_zero_outlier_and_error_bound():
    weight = torch.tensor(
        [[0, 0, 0, 0], [-9, 0.01, 0.1, 9], [1, -1, 2, -2]], dtype=torch.bfloat16
    )
    q, scale = quantize_rows(weight)
    error = (dequantize_rows(q, scale) - weight.float()).abs()
    # Scale rounding can slightly saturate the extrema; bound it separately.
    saturation = (weight.float().abs().amax(1) - 127 * scale.float()).clamp_min(0)
    assert torch.all(error <= scale.float()[:, None] / 2 + saturation[:, None] + 1e-6)
    assert torch.equal(q[0], torch.zeros(4, dtype=torch.int8))
    assert torch.isfinite(scale).all()
    with pytest.raises(ValueError, match="Nonfinite"):
        quantize_rows(torch.tensor([[float("nan")]]))


def test_tp_shards_and_layout():
    torch.manual_seed(42)
    weight = torch.randn(16, 32).bfloat16()
    x = torch.randn(3, 32)
    output = torch.zeros(3, 16)
    for xs, ws in zip(x.chunk(2, dim=1), weight.chunk(2, dim=1), strict=True):
        q, scale = quantize_rows(ws)
        output += xs @ dequantize_rows(q, scale).T
    torch.testing.assert_close(output, x @ weight.float().T, rtol=0.02, atol=0.07)
    assert is_mlp_weight("model.layers.0.mlp.gate_up_proj")
    assert not is_mlp_weight("model.layers.0.linear_attn.in_proj")
    assert not is_mlp_weight("visual.blocks.0.mlp.down_proj")


def test_swe_preserves_all_source_text_and_turns(tmp_path):
    messages = [{"role": "user", "content": "x" * 50000}]
    source = {"conversations": [[{"messages": messages}] * 12]}
    path = tmp_path / "data.json"
    path.write_text(json.dumps(source))
    cases = load_cases(suite="swe_smith", dataset=str(path))
    assert len(cases[0]["turns"]) == 12
    assert all(t["messages"] == messages for t in cases[0]["turns"])


def test_probes_cover_four_scenarios():
    cases = load_cases(suite="probes", dataset="unused")
    assert len(cases) == 16
    assert {c["scenario"] for c in cases} == {
        "short_single",
        "short_multi",
        "long_single",
        "long_multi",
    }
    assert all(
        len(c["turns"]) == (10 if "multi" in c["scenario"] else 1) for c in cases
    )


def test_incomplete_and_duplicate_evidence_rejected(tmp_path):
    path = tmp_path / "run.jsonl"
    path.write_text(json.dumps({"kind": "config"}) + "\n")
    with pytest.raises(ValueError, match="Incomplete"):
        load_run(path)
    req = {"kind": "request", "repeat": 0, "case_id": "a", "turn": 0}
    path.write_text(
        "\n".join(
            json.dumps(r)
            for r in [{"kind": "config"}, req, req, {"kind": "done", "requests": 2}]
        )
    )
    with pytest.raises(ValueError, match="duplicate"):
        load_run(path)


def test_changed_output_budget_rejected(tmp_path):
    config = {
        "kind": "config",
        "case_ids": [],
        "source_sha256": None,
        "model_config_sha256": "m",
        "tokenizer_sha256": "t",
        "revision": "r",
        "args": {
            "tp": 2,
            "device_tokens": 1024,
            "max_context": 1024,
            "chunk_size": 128,
            "concurrency": 1,
            "new_tokens": 128,
            "repeats": 1,
            "suite": "probes",
            "purpose": "performance",
        },
    }
    a, b = tmp_path / "a", tmp_path / "b"
    config.update(
        model_weights={"weights": "hash"},
        template_sha256="template",
        experiment_sources={"code": "hash"},
    )
    a.write_text(json.dumps(config) + '\n{"kind":"done","requests":0}\n')
    config["args"]["new_tokens"] = 16
    b.write_text(json.dumps(config) + '\n{"kind":"done","requests":0}\n')
    with pytest.raises(ValueError, match="new_tokens"):
        compare(a, b)


def test_only_main_decoder_mlp():
    from test.agentic_benchmark.qwen35_quantization.quantize import is_mlp_weight

    for suffix in ("gate_proj", "up_proj", "down_proj", "gate_up_proj"):
        module = f"layers.0.mlp.{suffix}"
        assert is_mlp_weight(f"model.language_model.{module}")
        for root in ("mtp", "model.mtp", "model.visual"):
            assert not is_mlp_weight(f"{root}.{module}")


def test_cache_throughput_and_overlap():
    from test.agentic_benchmark.qwen35_quantization.analyze import metrics

    requests = {
        i: dict(
            scenario="long_multi",
            turn=0,
            queue=1,
            prefill=2,
            ttft_ms=i + 1,
            meta={"cached_tokens": 2},
            tpot_ms=3,
            input_ids=[1, 2, 3],
            arrival_s=[i / 10, 1.0],
        )
        for i in range(4)
    }
    batches = [dict(wall_s=2, scenarios=["long_multi"] * 4, turn=0)]
    runs = [(None, requests, batches)]
    stats = metrics(runs, "long_multi")
    assert stats["throughput"] == 256
    assert stats["overlap_seconds"] == pytest.approx(0.7)
    requests[3]["arrival_s"] = [1, 2]
    assert metrics(runs)["overlapping_batches"] == 0
