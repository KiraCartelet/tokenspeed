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

"""Measure actual checkpoint INT8 weight error on CPU, not model accuracy."""

import argparse
import json
from pathlib import Path
from test.agentic_benchmark.qwen35_quantization.quantize import (
    dequantize_rows,
    is_mlp_weight,
    quantize_rows,
)
from test.agentic_benchmark.qwen35_quantization.workloads import sha256

import torch
from safetensors import safe_open


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model", required=True)
    p.add_argument("--output", required=True)
    p.add_argument("--tp", type=int, choices=[1, 2], required=True)
    args = p.parse_args()
    torch.set_num_threads(2)
    root = Path(args.model)
    index = json.loads((root / "model.safetensors.index.json").read_text())[
        "weight_map"
    ]
    total_error = total_norm = 0.0
    before = after = 0
    entries = []
    with Path(args.output).open("x") as output:
        for name, file in sorted(index.items()):
            if not name.endswith(".weight") or not is_mlp_weight(
                name.removesuffix(".weight")
            ):
                continue
            with safe_open(root / file, framework="pt", device="cpu") as f:
                full = f.get_tensor(name)
            axis = 1 if name.endswith("down_proj.weight") else 0
            if full.shape[axis] % args.tp:
                raise ValueError(f"Cannot shard {name}")
            for rank, weight in enumerate(full.chunk(args.tp, dim=axis)):
                q, scale = quantize_rows(weight)
                error = dequantize_rows(q, scale) - weight.float()
                error2 = float(error.square().sum())
                norm2 = float(weight.float().square().sum())
                total_error += error2
                total_norm += norm2
                original_bytes = weight.numel() * weight.element_size()
                quantized_bytes = q.numel() + scale.numel() * scale.element_size()
                before += original_bytes
                after += quantized_bytes
                entries.append(
                    {
                        "name": name,
                        "rank": rank,
                        "shape": list(weight.shape),
                        "relative_l2": (error2 / norm2) ** 0.5 if norm2 else 0.0,
                        "max_abs_error": float(error.abs().max()),
                        "before_bytes": original_bytes,
                        "after_bytes": quantized_bytes,
                    }
                )
        if not entries:
            raise ValueError("No MLP weights selected")
        result = {
            "scope": "CPU checkpoint weight diagnostic; NOT task accuracy or NPU speed",
            "model": root.name,
            "model_config_sha256": sha256(root / "config.json"),
            "tp": args.tp,
            "precision": "w8a16_mlp",
            "relative_l2": (total_error / total_norm) ** 0.5,
            "mlp_bf16_bytes": before,
            "mlp_int8_scale_bytes": after,
            "mlp_storage_ratio": after / before,
            "shards": entries,
            "complete": True,
        }
        json.dump(result, output, indent=2)
        output.write("\n")
    print(json.dumps({k: v for k, v in result.items() if k != "shards"}, indent=2))


if __name__ == "__main__":
    main()
