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

"""Checkpoint-aligned block solve for single-request Ascend GDN appends."""

import torch
from tokenspeed_kernel_npu._triton import tl, triton


@triton.jit
def _leading_padding(Bounds, Body, C: tl.constexpr):
    length = tl.load(Bounds + 1) - tl.load(Bounds)
    body = tl.load(Body + 1) - tl.load(Body)
    split = tl.minimum(length, tl.maximum(body, 0))
    # Zero updates at the front make the requested checkpoint a block
    # boundary. The device chooses the alignment without a host sync.
    return (C - split % C) % C


@triton.jit
def _pack_blocks(
    Q,
    K,
    V,
    G,
    Beta,
    Bounds,
    Body,
    QK,
    Keys,
    Values,
    Gates,
    Betas,
    q_stride,
    v_stride,
    H: tl.constexpr,
    HV: tl.constexpr,
    D: tl.constexpr,
    C: tl.constexpr,
    R: tl.constexpr,
    SCALE: tl.constexpr,
):
    block = tl.program_id(0)
    head = block % HV
    start = tl.load(Bounds)
    end = tl.load(Bounds + 1)
    row = tl.program_id(1) * R + tl.arange(0, R)
    pos = start + block // HV * C + row - _leading_padding(Bounds, Body, C)
    live = (pos >= start) & (pos < end)
    safe = tl.maximum(pos, 0)
    col = tl.arange(0, D)
    q_offset = safe * q_stride + head // (HV // H) * D
    v_offset = safe * v_stride + head * D
    q = tl.load(Q + q_offset[:, None] + col[None, :], live[:, None], 0.0).to(tl.float32)
    k = tl.load(K + q_offset[:, None] + col[None, :], live[:, None], 0.0).to(tl.float32)
    v = tl.load(V + v_offset[:, None] + col[None, :], live[:, None], 0.0).to(tl.float32)
    beta = tl.load(Beta + safe * HV + head, live, 0.0).to(tl.float32)
    gate = tl.load(G + safe * HV + head, live, 0.0).to(tl.float32)
    q = q * tl.rsqrt(tl.sum(q * q, 1) + 1e-6)[:, None]
    k = k * tl.rsqrt(tl.sum(k * k, 1) + 1e-6)[:, None]
    dst = (block * C + row)[:, None] * D + col[None, :]
    tl.store(QK + dst + block * C * D, q * SCALE)
    tl.store(QK + dst + (block + 1) * C * D, k)
    tl.store(Keys + dst, k)
    tl.store(Values + dst, v * beta[:, None])
    tl.store(Gates + block * C + row, gate)
    tl.store(Betas + block * C + row, beta)


@triton.jit
def _block_coefficients(
    Gram,
    Gates,
    Betas,
    Cross,
    Inverse,
    Attention,
    Decay,
    Carry,
    C: tl.constexpr,
    LEVELS: tl.constexpr,
):
    block = tl.program_id(0)
    row = tl.arange(0, C)
    log_decay = tl.cumsum(tl.load(Gates + block * C + row), 0)
    beta = tl.load(Betas + block * C + row)
    last = tl.sum(tl.where(row == C - 1, log_decay, 0.0), 0)
    offsets = row[:, None] * C + row[None, :]
    diff = log_decay[:, None] - log_decay[None, :]
    weights = tl.exp(tl.minimum(diff, 0.0))
    qk = tl.load(Gram + 2 * block * C * C + offsets)
    kk = tl.load(Gram + (2 * block + 1) * C * C + offsets)
    lower = tl.where(row[:, None] > row[None, :], -kk * weights * beta[:, None], 0.0)
    causal = tl.where(row[:, None] >= row[None, :], qk * weights, 0.0)
    # Each strict-lower entry belongs to exactly one merge of adjacent
    # subblocks. Start with independent 2x2 inverses on the diagonal.
    identity = (row[:, None] == row[None, :]).to(tl.float32)
    pairs = tl.where(row[:, None] // 2 == row[None, :] // 2, lower, 0.0)
    tl.store(Inverse + block * C * C + offsets, pairs + identity)
    for level in tl.static_range(1, LEVELS):
        group = row // (1 << level)
        left = group[:, None]
        right = group[None, :]
        cross = (left // 2 == right // 2) & (left > right)
        index = block + (level - 1) * tl.num_programs(0)
        tl.store(Cross + index * C * C + offsets, tl.where(cross, lower, 0.0))
    tl.store(Attention + block * C * C + offsets, causal)
    tl.store(Decay + block * C * 3 + row, tl.exp(log_decay))
    tl.store(Decay + block * C * 3 + C + row, tl.exp(log_decay) * beta)
    tl.store(Decay + block * C * 3 + 2 * C + row, tl.exp(last - log_decay))
    tl.store(Carry + block, tl.exp(last))


@triton.jit
def _unpack_blocks(
    Y, Out, Bounds, Body, HV: tl.constexpr, C: tl.constexpr, D: tl.constexpr
):
    token = tl.program_id(0)
    start = tl.load(Bounds)
    row = token + _leading_padding(Bounds, Body, C)
    if token + start < tl.load(Bounds + 1):
        head = tl.program_id(1) * 8 + tl.arange(0, 8)
        col = tl.arange(0, D)
        src = (row // C * HV + head) * C + row % C
        y = tl.load(Y + src[:, None] * D + col[None, :])
        tl.store(Out + ((start + token) * HV + head[:, None]) * D + col[None, :], y)


@triton.jit
def _write_boundary(
    States,
    Pool,
    Bounds,
    Body,
    Pages,
    stride,
    WIDTH: tl.constexpr,
    BLOCK: tl.constexpr,
    C: tl.constexpr,
):
    page = tl.load(Pages).to(tl.int64)
    split = tl.load(Body + 1) - tl.load(Body)
    length = tl.load(Bounds + 1) - tl.load(Bounds)
    if (page >= 0) & (split > 0) & (split < length):
        index = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
        value = tl.load(States + ((split + C - 1) // C) * WIDTH + index)
        tl.store(Pool + page * stride + index, value)


def block_prefill(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    g: torch.Tensor,
    beta: torch.Tensor,
    *,
    scale: float,
    initial_state: torch.Tensor,
    cu_seqlens: torch.Tensor,
    output_final_state: bool,
    checkpoint: tuple[torch.Tensor, torch.Tensor, torch.Tensor] | None,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    """Solve a single packed GDN append with normalized Q/K and FP32 state.

    The caller checks the same K-last layout and checkpoint contract as
    gdn_prefill. Every 64-token block computes both terms of its delta
    updates in parallel. Only the carry between blocks remains sequential.
    """
    _, tokens, heads, dim = q.shape
    hv = v.shape[2]
    size, rows = 64, 16
    levels = size.bit_length() - 1
    # At most one extra block covers any device-selected leading padding.
    body = cu_seqlens if checkpoint is None else checkpoint[0].contiguous()
    count = triton.cdiv(tokens + (size - 1 if checkpoint is not None else 0), size)
    blocks = count * hv

    def buffer(*shape: int) -> torch.Tensor:
        return torch.empty(shape, dtype=torch.float32, device=q.device)

    qk = buffer(blocks, 2 * size, dim)
    keys = buffer(blocks, size, dim)
    values = buffer(blocks, size, dim)
    gates = buffer(blocks, size)
    betas = buffer(blocks, size)
    _pack_blocks[(blocks, size // rows)](
        q,
        k,
        v,
        g.contiguous(),
        beta.contiguous(),
        cu_seqlens,
        body,
        qk,
        keys,
        values,
        gates,
        betas,
        q.stride(1),
        v.stride(1),
        heads,
        hv,
        dim,
        size,
        rows,
        scale,
        enable_fp_fusion=False,
    )
    gram = qk.bmm(keys.transpose(1, 2))
    cross = buffer(levels - 1, blocks, size, size)
    inverse = buffer(blocks, size, size)
    attention = buffer(blocks, size, size)
    decay = buffer(blocks, 3 * size)
    carry = buffer(count, hv, 1, 1)
    _block_coefficients[(blocks,)](
        gram, gates, betas, cross, inverse, attention, decay, carry, size, levels
    )
    del gram, gates, betas
    # For diagonal inverses A, D and coupling -X, the merged inverse has
    # lower-left block D @ X @ A. Forming powers of the full lower triangle
    # instead can overflow for repeated, almost parallel keys.
    for coupling in cross.unbind():
        inverse = inverse.baddbmm(inverse.bmm(coupling), inverse)
    del cross, coupling
    queries = qk[:, :size] * decay[:, :size, None]
    del qk
    u = inverse.bmm(values).view(count, hv, size, dim)
    w = inverse.bmm(keys * decay[:, size : 2 * size, None]).view(count, hv, size, dim)
    weighted_keys = (keys * decay[:, 2 * size :, None]).view(count, hv, size, dim)
    del keys, values, decay, inverse

    states = buffer(count + 1, hv, dim, dim)
    states[0].copy_(initial_state[0])
    deltas = buffer(count, hv, size, dim)
    # Split views once to keep device work queued while advancing the chain.
    for ui, wi, state, weight, delta, keys_i, dest in zip(
        u.unbind(),
        w.unbind(),
        states[:-1].unbind(),
        carry.unbind(),
        deltas.unbind(),
        weighted_keys.unbind(),
        states[1:].unbind(),
    ):
        torch.baddbmm(ui, wi, state.transpose(1, 2), alpha=-1, out=delta)
        torch.baddbmm(state * weight, delta.transpose(1, 2), keys_i, out=dest)

    prior = states[:-1].view(blocks, dim, dim).transpose(1, 2)
    y = queries.bmm(prior).baddbmm(attention, deltas.view(blocks, size, dim))
    out = torch.empty_like(v, memory_format=torch.contiguous_format)
    _unpack_blocks[(tokens, hv // 8)](y, out, cu_seqlens, body, hv, size, dim)
    if checkpoint is not None:
        _, pages, pool = checkpoint
        width = hv * dim * dim
        _write_boundary[(width // 4096,)](
            states, pool, cu_seqlens, body, pages, pool.stride(0), width, 4096, size
        )
    # The caller may keep the final state after the block workspace expires.
    return out, states[-1:].clone() if output_final_state else None
