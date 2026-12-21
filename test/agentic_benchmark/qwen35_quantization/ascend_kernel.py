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

"""Out-of-tree INT8 kernel, registered through tokenspeed-kernel."""

import torch
from tokenspeed_kernel.platform import CapabilityRequirement
from tokenspeed_kernel.registry import Priority, register_kernel
from tokenspeed_kernel.signature import dense_tensor_format, format_signature

SIGNATURE = format_signature(
    activation=dense_tensor_format(torch.bfloat16),
    weight=dense_tensor_format(torch.int8),
    scale=dense_tensor_format(torch.bfloat16),
)


@register_kernel(
    "qwen35_mlp",
    "w8a16",
    name="ascend_qwen35_mlp_w8a16",
    solution="ascend",
    capability=CapabilityRequirement(vendors=frozenset({"ascend"})),
    signatures={SIGNATURE},
    priority=Priority.PLUGIN,
)
def ascend_qwen35_mlp_w8a16(x, weight, scale, bias):
    """Multiply BF16 [M,K] by INT8 [K,N] with BF16 [N] scales.

    Bias is optional and is converted to FP32 as required for BF16 input.
    Returns BF16 [M,N]. Unsupported devices fail; there is no BF16 fallback.
    """
    import torch_npu

    if x.device.type != "npu" or x.dtype != torch.bfloat16:
        raise ValueError("W8A16 requires BF16 NPU activation")
    if weight.dtype != torch.int8 or scale.dtype != torch.bfloat16:
        raise ValueError("W8A16 requires INT8 weight and BF16 scale")
    if x.ndim != 2 or weight.ndim != 2 or x.shape[1] != weight.shape[0]:
        raise ValueError("Incompatible matrix shapes")
    if scale.shape != (weight.shape[1],):
        raise ValueError("Expected one scale per output channel")
    return torch_npu.npu_weight_quant_batchmatmul(
        x,
        weight,
        scale,
        bias=None if bias is None else bias.float(),
    )
