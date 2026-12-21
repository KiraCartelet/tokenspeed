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

"""Validate the native W8A16 op before allowing model performance claims."""

import argparse
import json
import os
from pathlib import Path
from test.agentic_benchmark.qwen35_quantization.ascend_kernel import SIGNATURE
from test.agentic_benchmark.qwen35_quantization.quantize import (
    dequantize_rows,
    quantize_rows,
)

import torch
import torch_npu
from tokenspeed_kernel.selection import select_kernel


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output", required=True)
    args = p.parse_args()
    if not os.environ.get("ASCEND_RT_VISIBLE_DEVICES"):
        p.error("Set assigned ASCEND_RT_VISIBLE_DEVICES explicitly")
    torch.set_num_threads(2)
    torch.manual_seed(42)
    kernel = select_kernel("qwen35_mlp", "w8a16", SIGNATURE, solution="ascend")
    results = []
    with Path(args.output).open("x") as f, torch.inference_mode():
        for m, k, n in [
            (1, 1024, 3584),
            (4, 1024, 3584),
            (128, 1024, 3584),
            (1, 1792, 1024),
            (127, 1792, 1024),
        ]:
            x = torch.randn(m, k, dtype=torch.bfloat16)
            weight = torch.randn(n, k, dtype=torch.bfloat16) / (k**0.5)
            q, scale = quantize_rows(weight)
            ref = x.float() @ dequantize_rows(q, scale).T
            actual = (
                kernel(x.npu(), q.T.contiguous().npu(), scale.npu(), None).cpu().float()
            )
            torch.testing.assert_close(actual, ref, rtol=0.01, atol=0.02)
            results.append(
                {
                    "shape_mkn": [m, k, n],
                    "max_abs_error": float((actual - ref).abs().max()),
                    "relative_l2": float((actual - ref).norm() / ref.norm()),
                    "passed": True,
                }
            )
        json.dump(
            {"kernel": kernel.name, "tests": results, "complete": True}, f, indent=2
        )
        f.write("\n")


if __name__ == "__main__":
    main()
