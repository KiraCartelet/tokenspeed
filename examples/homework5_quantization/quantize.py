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

"""Symmetric per-output-channel INT8 reference used by the experiment."""

import torch


def quantize_rows(weight: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Return INT8 [N,K] weights and BF16 [N] scales for a finite matrix.

    Scale rounding happens before quantization, so the reference and the NPU
    kernel use exactly the same scale. Zero rows use scale one.
    """
    if weight.ndim != 2 or not weight.is_floating_point():
        raise ValueError("Expected a floating point [N,K] matrix")
    if not torch.isfinite(weight).all():
        raise ValueError("Nonfinite weight")
    peak = weight.float().abs().amax(dim=1)
    scale = torch.where(peak == 0, torch.ones_like(peak), peak / 127)
    scale = scale.to(torch.bfloat16)
    if (scale == 0).any():
        raise ValueError("BF16 scale underflow")
    quantized = (weight.float() / scale.float()[:, None]).round().clamp(-127, 127)
    return quantized.to(torch.int8), scale


def dequantize_rows(weight: torch.Tensor, scale: torch.Tensor) -> torch.Tensor:
    """Return FP32 reference weights from INT8 [N,K] and BF16 [N]."""
    if weight.dtype != torch.int8 or scale.shape != (weight.shape[0],):
        raise ValueError("Invalid weight/scale layout")
    return weight.float() * scale.float()[:, None]


def is_mlp_weight(name: str) -> bool:
    """Select only dense MLP projections, excluding MTP and vision modules."""
    return (
        ".mlp." in name
        and "mtp" not in name.split(".")
        and "visual" not in name
        and name.rsplit(".", 1)[-1]
        in {"gate_proj", "up_proj", "gate_up_proj", "down_proj"}
    )
