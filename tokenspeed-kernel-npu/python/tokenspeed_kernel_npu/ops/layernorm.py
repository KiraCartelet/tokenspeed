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

"""Ascend normalization operators."""

from __future__ import annotations

import torch
import torch_npu
from tokenspeed_kernel_npu._triton import tl, triton


def rmsnorm(
    x: torch.Tensor,
    weight: torch.Tensor,
    eps: float,
    residual: torch.Tensor | None = None,
    out: torch.Tensor | None = None,
) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
    """Apply RMSNorm, optionally adding and updating a residual tensor."""
    if x.shape[0] == 0:
        result = x if out is None else out
        return (result, residual) if residual is not None else result
    if residual is not None:
        result, _, residual_out = torch_npu.npu_add_rms_norm(
            x, residual, weight, epsilon=eps
        )
        residual.copy_(residual_out)
        return result, residual
    result, _ = torch_npu.npu_rms_norm(x, weight, epsilon=eps)
    if out is not None:
        out.copy_(result)
        result = out
    return result


@triton.jit
def _round_bf16(x):
    # Enforce eager rounding even when the compiler can elide adjacent casts.
    bits = x.to(tl.uint32, bitcast=True)
    rounded = (bits + 0x7FFF + ((bits >> 16) & 1)) & 0xFFFF0000
    return tl.where(x != x, x, rounded.to(tl.float32, bitcast=True))


@triton.jit
def _paired_head_norm(
    Q,
    K,
    QW,
    KW,
    QO,
    KO,
    QS,
    KS,
    QH: tl.constexpr,
    KH: tl.constexpr,
    D: tl.constexpr,
    Positions,
    Table,
    R: tl.constexpr,
    EPS: tl.constexpr,
    OFFSET: tl.constexpr,
):
    row = tl.program_id(0)
    head = tl.program_id(1)
    col = tl.arange(0, D)
    if head < QH:
        x = tl.load(Q + row * QS + head * D + col)
        w = tl.load(QW + col)
    else:
        x = tl.load(K + row * KS + (head - QH) * D + col)
        w = tl.load(KW + col)
    xf = x.to(tl.float32)
    scale = _round_bf16(tl.rsqrt(tl.sum(xf * xf, 0) / D + EPS))
    if OFFSET != 0.0:
        w = _round_bf16(w.to(tl.float32) + OFFSET)
    # Preserve the eager BF16 rounding point before multiplying the weight.
    normalized = _round_bf16(xf * scale.to(tl.float32))
    result = _round_bf16(normalized.to(tl.float32) * w.to(tl.float32))
    if R:
        position = tl.load(Positions + row)
        partner = tl.gather(result, tl.where(col < R, col ^ (R // 2), col), 0)
        first = Table + position * R + col % (R // 2)
        cosine = _round_bf16(tl.load(first).to(tl.float32))
        sine = _round_bf16(tl.load(first + R // 2).to(tl.float32))
        rotated = result * cosine + tl.where(col < R // 2, -partner, partner) * sine
        result = tl.where(col < R, _round_bf16(rotated), result)
    if head < QH:
        tl.store(QO + (row * QH + head) * D + col, result)
    else:
        tl.store(KO + (row * KH + head - QH) * D + col, result)


def can_pair_heads(q, k, q_weight, k_weight) -> bool:
    """Return whether both flattened projections support the short BF16 scan."""
    head_dim = q_weight.numel()
    return (
        head_dim in (128, 256)
        and q.ndim == k.ndim == 2
        and 0 < q.shape[0] == k.shape[0] <= 32
        and q_weight.shape == k_weight.shape == (head_dim,)
        and q.shape[1] >= head_dim
        and k.shape[1] >= head_dim
        and q.shape[1] % head_dim == k.shape[1] % head_dim == 0
        and q.stride(-1) == k.stride(-1) == 1
        and q_weight.is_contiguous()
        and k_weight.is_contiguous()
        and q.dtype == k.dtype == q_weight.dtype == k_weight.dtype == torch.bfloat16
    )


def paired_head_norm(
    q, k, q_weight, k_weight, eps, weight_offset, *, positions=None, table=None
):
    """Normalize paired BF16 heads and optionally rotate the leading channels."""
    head_dim = q_weight.numel()
    rotary_dim = 0 if table is None else table.shape[-1]
    q_out = torch.empty_like(q, memory_format=torch.contiguous_format)
    k_out = torch.empty_like(k, memory_format=torch.contiguous_format)
    q_heads, k_heads = q.shape[1] // head_dim, k.shape[1] // head_dim
    _paired_head_norm[(q.shape[0], q_heads + k_heads)](
        q,
        k,
        q_weight,
        k_weight,
        q_out,
        k_out,
        q.stride(0),
        k.stride(0),
        q_heads,
        k_heads,
        head_dim,
        positions,
        table,
        rotary_dim,
        eps,
        weight_offset,
        enable_fp_fusion=False,
    )
    return q_out, k_out


def qk_rmsnorm(
    q: torch.Tensor,
    k: torch.Tensor,
    q_weight: torch.Tensor,
    k_weight: torch.Tensor,
    eps: float,
    enable_pdl: bool = False,
    *,
    weight_offset: float = 0.0,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Apply per-head RMSNorm to query and key tensors."""
    del enable_pdl
    head_dim = q_weight.numel()
    if k_weight.numel() != head_dim:
        raise ValueError("q and k weights must have the same head dimension")
    if q.shape[-1] % head_dim or k.shape[-1] % head_dim:
        raise ValueError("q and k widths must be divisible by the head dimension")

    if can_pair_heads(q, k, q_weight, k_weight):
        return paired_head_norm(q, k, q_weight, k_weight, eps, weight_offset)

    if weight_offset:
        q_weight = (q_weight.float() + weight_offset).to(q_weight.dtype)
        k_weight = (k_weight.float() + weight_offset).to(k_weight.dtype)

    q_shape, k_shape = q.shape, k.shape
    q_heads = q.reshape(-1, q.shape[-1] // head_dim, head_dim)
    k_heads = k.reshape(-1, k.shape[-1] // head_dim, head_dim)
    q_scale = torch.rsqrt(q_heads.float().square().mean(-1, keepdim=True) + eps)
    k_scale = torch.rsqrt(k_heads.float().square().mean(-1, keepdim=True) + eps)
    q_out = (q_heads * q_scale.to(q.dtype) * q_weight).reshape(q_shape)
    k_out = (k_heads * k_scale.to(k.dtype) * k_weight).reshape(k_shape)
    return q_out, k_out


__all__ = ["qk_rmsnorm", "rmsnorm"]
