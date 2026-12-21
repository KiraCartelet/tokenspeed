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

"""Request-local speculative proposals from the accepted token stream."""

import torch
from tokenspeed_kernel._triton import tl, triton


@triton.jit(do_not_specialize=["num_extends", "prefill_outputs"])
def _append_inputs(
    History,
    Frontiers,
    Slots,
    Active,
    Offsets,
    Inputs,
    Sampled,
    Accepted,
    Ends,
    Roots,
    num_extends,
    prefill_outputs,
    CAP: tl.constexpr,
    WIDTH: tl.constexpr,
    BLOCK: tl.constexpr,
):
    row = tl.program_id(0)
    tl.store(Ends + row, 0)
    tl.store(Roots + row, 0)
    if tl.load(Active + row) == 0:
        return
    slot = tl.load(Slots + row).to(tl.int64)
    history = History + slot * CAP
    start = tl.load(Frontiers + slot).to(tl.int32)
    offset = tl.load(Offsets + row)
    keep = tl.load(Accepted + row).to(tl.int32)
    prefill = row < num_extends
    count = tl.where(prefill, tl.load(Offsets + row + 1) - offset, keep)
    end = tl.minimum(start + count, CAP)
    for block in range(0, count, BLOCK):
        i = block + tl.arange(0, BLOCK)
        valid = start + i < end
        token = tl.load(Inputs + offset + i, valid, 0)
        tl.store(history + start + i, token, valid)
    if keep > 0:
        # Open prefill chunks have no sampled row. The last sampled token
        # starts the next chain and is not yet part of the committed cache.
        index = tl.where(prefill, row, prefill_outputs + (row - num_extends) * WIDTH)
        root = tl.load(Sampled + index + keep - 1)
        tl.store(Ends + row, end)
        tl.store(Roots + row, root)


@triton.jit
def _suffix_score(
    history,
    end,
    root,
    block,
    CAP: tl.constexpr,
    BLOCK: tl.constexpr,
    HEAD: tl.constexpr,
):
    pos = block + tl.arange(0, BLOCK)
    match = tl.load(history + pos, pos < end, -1) == root
    rank = tl.full((BLOCK,), 0, tl.int32)
    # Longer suffixes win, with recency breaking ties. Only the first
    # eight positions can cross the slot boundary. Clamping all offsets
    # would turn the six contiguous reads per block into gathers on Ascend.
    for d in tl.static_range(1, 7):
        needle = tl.load(history + tl.maximum(end - d, 0))
        offset = tl.maximum(pos - d, 0) if HEAD else pos - d
        earlier = tl.load(history + offset, pos < end, -1)
        match = match & (pos >= d) & (needle == earlier)
        rank = tl.where(match, d * CAP + pos, rank)
    return tl.max(rank, 0)


@triton.jit
def _lookup_blocks(
    History,
    Slots,
    Ends,
    Roots,
    Scores,
    CAP: tl.constexpr,
    PARTS: tl.constexpr,
    BLOCK: tl.constexpr,
):
    row = tl.program_id(0)
    part = tl.program_id(1)
    end = tl.load(Ends + row)
    root = tl.load(Roots + row)
    history = History + tl.load(Slots + row).to(tl.int64) * CAP
    best = 0
    if (part == 0) & (end > 0):
        best = _suffix_score(history, end, root, 0, CAP, 8, True)
    for block in range(8 + part * BLOCK, end, PARTS * BLOCK):
        score = _suffix_score(history, end, root, block, CAP, BLOCK, False)
        best = tl.maximum(best, score)
    tl.store(Scores + row * PARTS + part, best)


@triton.jit
def _copy_continuation(
    History,
    Slots,
    Ends,
    Roots,
    Scores,
    Out,
    CAP: tl.constexpr,
    PARTS: tl.constexpr,
    WIDTH: tl.constexpr,
    VECTOR: tl.constexpr,
):
    row = tl.program_id(0)
    history = History + tl.load(Slots + row).to(tl.int64) * CAP
    end = tl.load(Ends + row)
    root = tl.load(Roots + row)
    best = tl.max(tl.load(Scores + row * PARTS + tl.arange(0, PARTS)), 0)
    # For overlapping matches, the known suffix repeats with this period.
    # Repeating the root is a legal fallback when no two-token suffix matches.
    last = best % CAP
    period = tl.maximum(end - last, 1)
    step = tl.arange(0, VECTOR)
    src = last + step % period
    token = tl.load(history + src, (best > 0) & (step > 0), 0)
    tl.store(
        Out + row * WIDTH + step,
        tl.where((step == 0) | (best == 0), root, token),
        step < WIDTH,
    )


def prompt_lookup(
    history: torch.Tensor,
    frontiers: torch.Tensor,
    slots: torch.Tensor,
    active: torch.Tensor,
    offsets: torch.Tensor,
    inputs: torch.Tensor,
    sampled: torch.Tensor,
    accepted: torch.Tensor,
    *,
    num_extends: int,
    prefill_outputs: int,
    width: int,
) -> torch.Tensor:
    """Append committed inputs and propose a continuation for each live request.

    Args:
        history: Contiguous token IDs indexed by request slot and position.
        frontiers: Number of committed input tokens per slot before this step.
        slots: Slot index of each batch row.
        active: False for graph padding rows.
        offsets: Packed input start offsets, including the final end offset.
        inputs: Flat prefill and target verification inputs.
        sampled: Packed sampled tokens, excluding open prefill chunks.
        accepted: Per-request accepted output count, including the bonus token.
        num_extends: Number of prefill rows.
        prefill_outputs: Number of leading prefill rows with a sampled token.
        width: Tokens per decode row including the root.

    Returns:
        Int32 [batch, width] target inputs starting with the last sampled token.
    """
    batch = slots.numel()
    parts = 16
    capacity = history.shape[1]
    out = torch.empty((batch, width), device=inputs.device, dtype=torch.int32)
    if batch == 0:
        return out
    # Separate tensors keep alignment independent of the live batch size.
    ends = torch.empty(batch, device=inputs.device, dtype=torch.int32)
    roots = torch.empty_like(ends)
    scores = torch.empty((batch, parts), device=inputs.device, dtype=torch.int32)
    _append_inputs[(batch,)](
        history,
        frontiers,
        slots,
        active,
        offsets,
        inputs,
        sampled.flatten() if sampled.numel() else inputs,
        accepted,
        ends,
        roots,
        num_extends,
        prefill_outputs,
        capacity,
        width,
        1024,
    )
    _lookup_blocks[(batch, parts)](
        history, slots, ends, roots, scores, capacity, parts, 1024
    )
    _copy_continuation[(batch,)](
        history,
        slots,
        ends,
        roots,
        scores,
        out,
        capacity,
        parts,
        width,
        triton.next_power_of_2(width),
    )
    return out
