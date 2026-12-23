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

"""Ascend GDN prefill and single-token decode kernels."""

import torch
from tokenspeed_kernel_npu._triton import tl, triton


@triton.jit
def _prefill_scan(
    Q,
    K,
    V,
    G,
    Beta,
    Initial,
    Bounds,
    Out,
    Final,
    BodyBounds,
    Pages,
    Pool,
    PAGE_STRIDE: tl.constexpr,
    CHECKPOINT: tl.constexpr,
    H: tl.constexpr,
    HV: tl.constexpr,
    DK: tl.constexpr,
    DV: tl.constexpr,
    BK: tl.constexpr,
    BV: tl.constexpr,
    SCALE: tl.constexpr,
    NORMALIZE: tl.constexpr,
    STORE_FINAL: tl.constexpr,
):
    # Each value row has an independent recurrence over the full key width.
    # Keep a tile of these rows local across the whole sequence.
    tile = tl.program_id(0)
    vh = tl.program_id(1)
    seq = tl.program_id(2)
    kh = vh // (HV // H)
    cols = tl.arange(0, BK)
    rows = tile * BV + tl.arange(0, BV)
    offsets = ((seq * HV + vh) * DV + rows[:, None]) * DK + cols[None, :]
    valid = (rows[:, None] < DV) & (cols[None, :] < DK)
    state = tl.load(Initial + offsets, valid, other=0).to(tl.float32)
    start = tl.load(Bounds + seq)
    end = tl.load(Bounds + seq + 1)
    split = end
    if CHECKPOINT:
        length = tl.load(BodyBounds + seq + 1) - tl.load(BodyBounds + seq)
        split = tl.minimum(end, start + tl.maximum(length, 0))
    # Keep the FP32 tile live across the prefix boundary. The tail needs
    # neither an intermediate state reload nor a second packed token array.
    for part in tl.static_range(2 if CHECKPOINT else 1):
        lo = start if part == 0 else split
        hi = split if part == 0 else end
        for t in range(lo, hi):
            qk_offsets = (t * H + kh) * DK + cols
            q = tl.load(Q + qk_offsets, cols < DK, other=0).to(tl.float32)
            k = tl.load(K + qk_offsets, cols < DK, other=0).to(tl.float32)
            if NORMALIZE:
                q = q * tl.rsqrt(tl.sum(q * q, 0) + 1e-6)
                k = k * tl.rsqrt(tl.sum(k * k, 0) + 1e-6)
            q = q * SCALE
            gate_offset = t * HV + vh
            v_offsets = gate_offset * DV + rows
            v = tl.load(V + v_offsets, rows < DV, other=0).to(tl.float32)
            decay = tl.exp(tl.load(G + gate_offset).to(tl.float32))
            gate = tl.load(Beta + gate_offset).to(tl.float32)
            state = state * decay
            delta = (v - tl.sum(state * k[None, :], 1)) * gate
            state = state + delta[:, None] * k[None, :]
            tl.store(Out + v_offsets, tl.sum(state * q[None, :], 1), rows < DV)
        if CHECKPOINT and part == 0:
            page = tl.load(Pages + seq).to(tl.int64)
            local = (vh * DV + rows[:, None]) * DK + cols[None, :]
            tl.store(
                Pool + page * PAGE_STRIDE + local,
                state,
                valid & (page >= 0) & (split > start) & (split < end),
            )
    if STORE_FINAL:
        tl.store(Final + offsets, state, valid)


def gdn_prefill(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    g: torch.Tensor,
    beta: torch.Tensor,
    *,
    scale: float | None,
    initial_state: torch.Tensor,
    cu_seqlens: torch.Tensor,
    qk_l2norm: bool,
    output_final_state: bool,
    checkpoint: tuple[torch.Tensor, torch.Tensor, torch.Tensor] | None = None,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    """Scan packed sequences and return outputs and optional final K-last states.

    Q/K are [1, tokens, heads, key_dim]; V is [1, tokens, value_heads,
    value_dim]. G contains log decay, beta the update gate. Initial states are
    [sequences, value_heads, value_dim, key_dim]. Device cu_seqlens partitions
    tokens; empty sequences preserve their initial state. Scale=None means
    key_dim**-0.5. The initial states are never modified.
    Optional checkpoint contains cumulative body lengths, one destination
    per sequence (negative skips), and the strided FP32 state pool.
    """
    return run_gdn_prefill(
        q,
        k,
        v,
        g,
        beta,
        scale=scale,
        initial_state=initial_state,
        cu_seqlens=cu_seqlens,
        qk_l2norm=qk_l2norm,
        output_final_state=output_final_state,
        checkpoint=checkpoint,
        allow_blocks=False,
    )


def run_gdn_prefill(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    g: torch.Tensor,
    beta: torch.Tensor,
    *,
    allow_blocks: bool,
    scale: float | None,
    initial_state: torch.Tensor,
    cu_seqlens: torch.Tensor,
    qk_l2norm: bool,
    output_final_state: bool,
    checkpoint: tuple[torch.Tensor, torch.Tensor, torch.Tensor] | None,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    """Apply the gdn_prefill contract, optionally using a block solve on long appends.

    allow_blocks permits reassociation of the FP32 updates on supported shapes.
    Other layouts use the sequential scan with the same checkpoint contract.
    """
    _, tokens, heads, key_dim = q.shape
    value_heads, value_dim = v.shape[-2:]
    sequences = cu_seqlens.numel() - 1
    if q.shape[0] != 1 or k.shape != q.shape or v.shape[:2] != (1, tokens):
        raise ValueError("GDN prefill requires packed Q/K/V with leading dimension 1")
    if value_heads % heads:
        raise ValueError("Value heads must be divisible by query heads")
    if initial_state.shape != (sequences, value_heads, value_dim, key_dim):
        raise ValueError("Invalid K-last initial state shape")
    if g.shape != (1, tokens, value_heads) or beta.shape != g.shape:
        raise ValueError("Invalid GDN gate shapes")
    if not tokens:
        out = torch.empty_like(v, memory_format=torch.contiguous_format)
        return out, initial_state.clone() if output_final_state else None
    # Reuse Q/K and gates across 64 independent value rows for the
    # Qwen3.5 4B and 27B TP2 geometries. The key reduction is unchanged.
    wide_tile = heads == 8 and value_heads in (16, 24) and key_dim == value_dim == 128
    bv = 64 if wide_tile else 16
    body, pages, pool = (cu_seqlens, cu_seqlens, initial_state)
    if checkpoint is not None:
        body, pages, pool = checkpoint
        if (
            any(t.device != q.device for t in checkpoint)
            or body.dtype not in (torch.int32, torch.int64)
            or pages.dtype not in (torch.int32, torch.int64)
            or body.shape != cu_seqlens.shape
            or pages.shape != (sequences,)
            or pool.shape[1:] != initial_state.shape[1:]
            or pool.dtype != torch.float32
            or initial_state.dtype != torch.float32
            or not pool[0].is_contiguous()
        ):
            raise ValueError("Invalid GDN checkpoint bounds, destinations or pool")
    # Two 64-row tiles per value head spill into a second wave on a
    # 40-vector-core device. For these appends the block solve amortizes
    # its launches. Cap the extra workspace at the measured 2048-token case.
    if (
        allow_blocks
        and wide_tile
        and value_heads == 24
        and sequences == 1
        and 512 <= tokens <= 2048
        and qk_l2norm
        and q.dtype == k.dtype == v.dtype == torch.bfloat16
        and initial_state.dtype == torch.float32
        and not torch.npu.matmul.allow_hf32
    ):
        from tokenspeed_kernel_npu.ops._gdn_block import block_prefill

        return block_prefill(
            q.contiguous(),
            k.contiguous(),
            v.contiguous(),
            g,
            beta,
            scale=key_dim**-0.5 if scale is None else scale,
            initial_state=initial_state,
            cu_seqlens=cu_seqlens.contiguous(),
            output_final_state=output_final_state,
            checkpoint=checkpoint,
        )
    out = torch.empty_like(v, memory_format=torch.contiguous_format)
    final = (
        torch.empty_like(initial_state, memory_format=torch.contiguous_format)
        if output_final_state
        else None
    )
    _prefill_scan[(triton.cdiv(value_dim, bv), value_heads, sequences)](
        q.contiguous(),
        k.contiguous(),
        v.contiguous(),
        g.contiguous(),
        beta.contiguous(),
        initial_state.contiguous(),
        cu_seqlens.contiguous(),
        out,
        final if output_final_state else out,
        body.contiguous(),
        pages.contiguous(),
        pool,
        pool.stride(0),
        checkpoint is not None,
        heads,
        value_heads,
        key_dim,
        value_dim,
        triton.next_power_of_2(key_dim),
        bv,
        key_dim**-0.5 if scale is None else scale,
        qk_l2norm,
        output_final_state,
        enable_fp_fusion=False,
    )
    return out, final


@triton.jit
def _decode_step(
    Q,
    K,
    V,
    A_log,
    Bias,
    A,
    B,
    Pool,
    Reads,
    Writes,
    Next,
    Out,
    qr: tl.constexpr,
    qh: tl.constexpr,
    qd: tl.constexpr,
    kr: tl.constexpr,
    kh_stride: tl.constexpr,
    kd: tl.constexpr,
    vr: tl.constexpr,
    vhs: tl.constexpr,
    vd: tl.constexpr,
    ar: tl.constexpr,
    ah: tl.constexpr,
    br: tl.constexpr,
    bh: tl.constexpr,
    ps0: tl.constexpr,
    ps1: tl.constexpr,
    ps2: tl.constexpr,
    ps3: tl.constexpr,
    H: tl.constexpr,
    HV: tl.constexpr,
    DK: tl.constexpr,
    DV: tl.constexpr,
    SCALE: tl.constexpr,
    NORMALIZE: tl.constexpr,
    STAGE: tl.constexpr,
    STEPS: tl.constexpr,
    BK: tl.constexpr,
    BV: tl.constexpr,
):
    tile = tl.program_id(0)
    vh = tl.program_id(1)
    seq = tl.program_id(2)
    kh = vh // (HV // H)
    cols = tl.arange(0, BK)
    rows = tile * BV + tl.arange(0, BV)
    live = tl.load(Reads + seq).to(tl.int64)
    valid = (rows[:, None] < DV) & (cols[None, :] < DK)
    offsets = vh * ps1 + rows[:, None] * ps2 + cols[None, :] * ps3
    state = tl.load(Pool + live * ps0 + offsets, valid & (live >= 0), other=0)
    # Match the native operator's BF16 state and normalized-Q/K inputs.
    state = state.to(tl.bfloat16).to(tl.float32)
    for step in range(STEPS):
        row = seq * STEPS + step
        q = tl.load(Q + row * qr + kh * qh + cols * qd, cols < DK, 0).to(tl.float32)
        k = tl.load(K + row * kr + kh * kh_stride + cols * kd, cols < DK, 0).to(
            tl.float32
        )
        if NORMALIZE:
            q = (q * tl.rsqrt(tl.sum(q * q, 0) + 1e-6)).to(tl.bfloat16).to(tl.float32)
            k = (k * tl.rsqrt(tl.sum(k * k, 0) + 1e-6)).to(tl.bfloat16).to(tl.float32)
        v = tl.load(V + row * vr + vh * vhs + rows * vd, rows < DV, 0).to(tl.float32)
        x = tl.load(A + row * ar + vh * ah).to(tl.float32) + tl.load(Bias + vh).to(
            tl.float32
        )
        # Stable softplus, including the negative tail where 1 + exp(x) rounds to 1.
        e = tl.exp(-tl.abs(x))
        correction = tl.where(e < 1e-3, e * (1.0 - 0.5 * e), tl.log(1.0 + e))
        dt = tl.maximum(x, 0.0) + correction
        state *= tl.exp(-tl.exp(tl.load(A_log + vh).to(tl.float32)) * dt)
        beta = (
            tl.sigmoid(tl.load(B + row * br + vh * bh).to(tl.float32))
            .to(tl.bfloat16)
            .to(tl.float32)
        )
        delta = (v - tl.sum(state * k[None, :], 1)) * beta
        state += delta[:, None] * k[None, :]
        y = tl.sum(state * q[None, :], 1) * SCALE
        tl.store(
            Out + (row * HV + vh) * DV + rows, tl.where(live >= 0, y, 0.0), rows < DV
        )
        rounded = state.to(tl.bfloat16)
        if STAGE:
            dense = ((row * HV + vh) * DV + rows[:, None]) * DK + cols[None, :]
            tl.store(Next + dense, rounded, valid & (live >= 0))
        else:
            dest = tl.load(Writes + row).to(tl.int64)
            tl.store(
                Pool + dest * ps0 + offsets, rounded, valid & (live >= 0) & (dest >= 0)
            )
        # A rejected branch can end at any step. Round as a separate
        # decode would before advancing to the next candidate.
        state = rounded.to(tl.float32)


@triton.jit(do_not_specialize=["s0", "s1", "s2", "s3"])
def _scatter_recurrent_state(
    Pool,
    Scratch,
    Reads,
    Writes,
    s0,
    s1,
    s2,
    s3,
    H: tl.constexpr,
    V: tl.constexpr,
    K: tl.constexpr,
    DENSE_ROWS: tl.constexpr,
    REMAP: tl.constexpr,
    BLOCK: tl.constexpr,
):
    row = tl.program_id(0)
    offsets = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
    read = tl.load(Reads + row).to(tl.int64)
    if read < 0:
        return
    # Prefill packs selected rows. Decode already has one destination per row.
    dest = read if REMAP else row
    page = tl.load(Writes + dest).to(tl.int64)
    if page < 0:
        return
    if DENSE_ROWS:
        pool_offsets = page * s0 + offsets
    else:
        pool_offsets = (
            page * s0
            + offsets // (V * K) * s1
            + offsets // K % V * s2
            + offsets % K * s3
        )
    scratch_offsets = row * (H * V * K) + offsets
    valid = offsets < H * V * K
    values = tl.load(Scratch + scratch_offsets, valid, other=0)
    tl.store(Pool + pool_offsets, values, valid)


def scatter_recurrent_state(
    pool: torch.Tensor,
    states: torch.Tensor,
    indices: torch.Tensor,
    writes: torch.Tensor,
    *,
    remap: bool,
) -> None:
    """Write contiguous [rows, heads, V, K] states to separate pool storage.

    Each negative index or destination suppresses the write. With remap,
    indices select requests in writes. Otherwise they are decode read pages
    and writes already follows batch order. Updates pool in place.
    """
    batch, heads, v, k = states.shape
    dense = pool.stride()[1:] == (v * k, k, 1)
    # A dense 128x128 head fits in one tile, including FP32 prefill states.
    block = 128 * 128 if dense else 1024
    _scatter_recurrent_state[(batch, triton.cdiv(heads * v * k, block))](
        pool,
        states,
        indices,
        writes,
        *pool.stride(),
        heads,
        v,
        k,
        dense,
        remap,
        block,
    )


def gdn_decode(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    *,
    A_log: torch.Tensor,
    a: torch.Tensor,
    dt_bias: torch.Tensor,
    b: torch.Tensor,
    initial_state: torch.Tensor,
    initial_state_indices: torch.Tensor,
    output_state_indices: torch.Tensor | None,
    scale: float | None,
    use_qk_l2norm: bool,
    intermediate_states_buffer: torch.Tensor | None = None,
) -> torch.Tensor:
    """Run decode or chain verification and update selected K-last pages.

    Q/K/V are BF16 [batch, steps, heads, width]. A and B are raw gate logits.
    State is [pages, value_heads, value_width, key_width]. Reads and writes
    round to BF16, with FP32 arithmetic inside each step.
    Negative read rows produce zero output and never write; negative write
    rows suppress writeback. Single steps may reuse read rows by passing
    None. Chains take disjoint [batch, steps] scratch rows, or a contiguous
    BF16 intermediate_states_buffer [batch, steps, value_heads, value_width,
    key_width] to receive prefixes without modifying the pool. Scale=None uses
    key_width**-0.5. Returns [batch, steps, value_heads, value_width] BF16 output.
    """
    batch, steps, heads, width = q.shape
    value_heads, value_width = v.shape[-2:]
    if steps < 1 or k.shape != q.shape or v.shape[:2] != (batch, steps):
        raise ValueError("Ascend GDN decode requires matching Q/K/V windows")
    if value_heads % heads or max(heads, value_heads, width, value_width) > 256:
        raise ValueError("Unsupported Ascend GDN head geometry")
    if q.dtype != torch.bfloat16 or k.dtype != q.dtype or v.dtype != q.dtype:
        raise ValueError("Ascend GDN decode requires BF16 Q/K/V")
    if initial_state.shape[1:] != (value_heads, value_width, width):
        raise ValueError("Invalid K-last state pool shape")
    if batch == 0:
        return torch.empty_like(v)
    writes = (
        initial_state_indices if output_state_indices is None else output_state_indices
    )
    if a.shape != (batch, steps, value_heads) or b.shape != a.shape:
        raise ValueError("Invalid GDN decode gate shapes")
    if A_log.shape != (value_heads,) or dt_bias.shape != A_log.shape:
        raise ValueError("Invalid GDN decay parameter shapes")
    if intermediate_states_buffer is not None:
        if (
            steps == 1
            or output_state_indices is not None
            or initial_state.dtype != torch.float32
            or intermediate_states_buffer.shape
            != (batch, steps, *initial_state.shape[1:])
            or intermediate_states_buffer.device != q.device
            or intermediate_states_buffer.dtype != torch.bfloat16
            or not intermediate_states_buffer.is_contiguous()
        ):
            raise ValueError(
                "Expected dense BF16 chain prefixes and a read-only FP32 pool"
            )
    elif steps > 1 and writes.shape != (batch, steps):
        raise ValueError("Verify requires a separate destination for each prefix")
    if initial_state_indices.shape != (batch,) or (
        steps == 1 and writes.shape != (batch,)
    ):
        raise ValueError(
            "Expected one read index per request and one write index per token"
        )
    reads, writes = initial_state_indices.contiguous(), writes.contiguous()
    out = torch.empty_like(v, memory_format=torch.contiguous_format)
    # A write page may be another row's source. Stage the new states for a
    # multi-row remap rather than synchronizing to inspect indices on the CPU.
    remap = batch > 1 and steps == 1
    scratch = intermediate_states_buffer
    if remap:
        scratch = torch.empty(
            (batch, value_heads, value_width, width), dtype=q.dtype, device=q.device
        )
    bv = (
        64
        if (steps > 1 and width == 128)
        or (heads, value_heads, width, value_width) == (8, 24, 128, 128)
        else 16
    )
    # Flattening preserves packed projections and handles strided
    # candidate slices whose batch and time axes cannot be merged as a view.
    q, k, v, a, b = (x.flatten(0, 1) for x in (q, k, v, a, b))
    _decode_step[(triton.cdiv(value_width, bv), value_heads, batch)](
        q,
        k,
        v,
        A_log.contiguous(),
        dt_bias.contiguous(),
        a,
        b,
        initial_state,
        reads,
        writes,
        scratch if scratch is not None else out,
        out,
        *q.stride(),
        *k.stride(),
        *v.stride(),
        *a.stride(),
        *b.stride(),
        *initial_state.stride(),
        heads,
        value_heads,
        width,
        value_width,
        width**-0.5 if scale is None else scale,
        use_qk_l2norm,
        scratch is not None,
        steps,
        triton.next_power_of_2(width),
        bv,
        enable_fp_fusion=False,
    )
    if remap:
        scatter_recurrent_state(initial_state, scratch, reads, writes, remap=False)
    return out
