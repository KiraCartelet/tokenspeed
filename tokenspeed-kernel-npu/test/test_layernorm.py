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

import pytest
import torch

torch_npu = pytest.importorskip("torch_npu")

from tokenspeed_kernel_npu.ops.layernorm import rmsnorm

pytestmark = pytest.mark.skipif(
    not torch.npu.is_available(), reason="Ascend RMSNorm tests require an NPU"
)


def _reference(x: torch.Tensor, weight: torch.Tensor, eps: float) -> torch.Tensor:
    x_float = x.float()
    variance = x_float.square().mean(dim=-1, keepdim=True)
    return (x_float * torch.rsqrt(variance + eps) * weight.float()).to(x.dtype)


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float32])
def test_rmsnorm(dtype: torch.dtype) -> None:
    x = torch.randn(7, 1024, device="npu", dtype=dtype)
    weight = torch.randn(1024, device="npu", dtype=dtype)
    expected = _reference(x, weight, 1e-6)

    out = torch.empty_like(x)
    result = rmsnorm(x, weight, 1e-6, out=out)

    assert result is out
    torch.testing.assert_close(result, expected, atol=2e-2, rtol=2e-2)


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float32])
def test_add_rmsnorm_updates_residual(dtype: torch.dtype) -> None:
    x = torch.randn(7, 1024, device="npu", dtype=dtype)
    residual = torch.randn_like(x)
    weight = torch.randn(1024, device="npu", dtype=dtype)
    expected_residual = x + residual
    expected = _reference(expected_residual, weight, 1e-6)

    result, residual_out = rmsnorm(x, weight, 1e-6, residual=residual)

    assert residual_out is residual
    torch.testing.assert_close(residual, expected_residual, atol=0, rtol=0)
    torch.testing.assert_close(result, expected, atol=2e-2, rtol=2e-2)


@pytest.mark.parametrize("rows", [1, 8, 33])
@pytest.mark.parametrize("offset", [0.0, 1.0])
def test_paired_norm_preserves_eager_rounding(rows, offset):
    from tokenspeed_kernel_npu.ops.layernorm import qk_rmsnorm

    torch.manual_seed(42)
    packed = torch.randn(rows, 12 * 256).to("npu", torch.bfloat16)
    q, k, _ = packed.split([8 * 256, 2 * 256, 2 * 256], dim=1)
    qw, kw = torch.randn(2, 256).to("npu", torch.bfloat16)

    def reference(x, w):
        heads = x.reshape(rows, -1, 256)
        scale = torch.rsqrt(heads.float().square().mean(-1, keepdim=True) + 1e-6)
        return (
            heads * scale.to(x.dtype) * (w.float() + offset).to(w.dtype)
        ).reshape_as(x)

    result = qk_rmsnorm(q, k, qw, kw, 1e-6, weight_offset=offset)
    for value, expected in zip(result, (reference(q, qw), reference(k, kw))):
        torch.testing.assert_close(value, expected, atol=0, rtol=0)


def test_paired_norm_partial_rope():
    from tokenspeed_kernel_npu.ops.layernorm import paired_head_norm, qk_rmsnorm
    from tokenspeed_kernel_npu.ops.rotary_embedding import rotated_qk

    torch.manual_seed(42)
    q, k = torch.randn(8, 2560).to("npu", torch.bfloat16).split([2048, 512], dim=1)
    qw, kw = torch.randn(2, 256).to("npu", torch.bfloat16)
    table = torch.randn(37, 64).npu()
    positions = torch.tensor([1, 7, 4, 5, 19, 1, 31, 3], device="npu")
    x, y = qk_rmsnorm(q, k, qw, kw, 1e-6, weight_offset=1.0)
    expected = rotated_qk(
        positions=positions,
        q=x,
        k=y,
        head_size=256,
        cos_sin_cache=table,
    )
    result = paired_head_norm(
        q,
        k,
        qw,
        kw,
        1e-6,
        1.0,
        positions=positions,
        table=table,
    )
    for value, reference in zip(result, expected):
        torch.testing.assert_close(value, reference, atol=0, rtol=0)
