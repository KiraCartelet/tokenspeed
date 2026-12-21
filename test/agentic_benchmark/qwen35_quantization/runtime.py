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

"""Explicit experiment-only linear-method installation in each worker.

The ordinary Engine, scheduler, TP collectives and cache path are reused.
No repository runtime file is modified. Importing this module has no effect;
the runner explicitly calls install in both parent and spawned workers.
"""

import json
import os
from functools import partial
from pathlib import Path
from test.agentic_benchmark.qwen35_quantization.ascend_kernel import SIGNATURE
from test.agentic_benchmark.qwen35_quantization.quantize import (
    is_mlp_weight,
    quantize_rows,
)

import torch
from tokenspeed_kernel.selection import select_kernel

from tokenspeed.runtime.layers.dense.unquant import UnquantizedLinearMethod

_installed = False


class WeightOnlyMethod(UnquantizedLinearMethod):
    def __init__(self, *, evidence_dir: str):
        self.scale: torch.Tensor | None = None
        self.kernel = None
        self.evidence_dir = Path(evidence_dir)

    def process_weights_after_loading(self, layer):
        if not is_mlp_weight(layer.prefix):
            return
        if layer.weight.device.type != "npu":
            raise ValueError("Quantization must run after the NPU shard is loaded")
        if self.scale is not None:
            raise ValueError("Repeated weight conversion is unsupported")
        before = layer.weight.numel() * layer.weight.element_size()
        q, self.scale = quantize_rows(layer.weight)
        # Retain the already-declared parameter, but release its BF16 storage.
        layer.weight.data = q.t().contiguous()
        self.kernel = select_kernel("qwen35_mlp", "w8a16", SIGNATURE, solution="ascend")
        self.evidence_dir.mkdir(parents=True, exist_ok=True)
        with (self.evidence_dir / f"weights-{os.getpid()}.jsonl").open("a") as f:
            f.write(
                json.dumps(
                    {
                        "prefix": layer.prefix,
                        "shape_kn": list(layer.weight.shape),
                        "before_bytes": before,
                        "after_bytes": q.numel()
                        + self.scale.numel() * self.scale.element_size(),
                        "kernel": self.kernel.name,
                        "scale_scope": "per-output-channel within the loaded TP shard",
                    }
                )
                + "\n"
            )

    def apply(self, layer, x, bias=None):
        if self.scale is None:
            return super().apply(layer, x, bias=bias)
        if self.kernel is None:
            raise RuntimeError("Quantized kernel not initialized")
        return self.kernel(x, layer.weight, self.scale, bias)


def install(*, precision: str, evidence_dir: str):
    """Install W8A16 MLP conversion, or preserve BF16, before Engine creation."""
    global _installed
    if precision == "bf16":
        return
    if precision != "w8a16_mlp":
        raise ValueError(f"Unsupported precision: {precision}")
    if _installed:
        return
    from tokenspeed.runtime.layers import linear

    linear.UnquantizedLinearMethod = partial(
        WeightOnlyMethod, evidence_dir=evidence_dir
    )
    _installed = True
