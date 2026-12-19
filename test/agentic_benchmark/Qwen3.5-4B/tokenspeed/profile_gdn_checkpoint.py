#!/usr/bin/env python3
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

"""Measure one Qwen3.5-4B TP2 GDN layer from gating through checkpoint write."""

import statistics
from dataclasses import dataclass

import torch
import torch_npu  # noqa: F401

from tokenspeed.runtime.layers.attention.backends.state.mamba import (
    MambaAttnBackend,
    MambaForwardMetadata,
    _build_prefill_checkpoint_batch,
)


@dataclass
class ScanProbe:
    """Exercise the runtime scan with synthetic inputs and real device metadata."""

    forward_metadata: MambaForwardMetadata
    _inline_gdn_checkpoint: bool

    _prefill_scan = MambaAttnBackend._prefill_scan
    run = MambaAttnBackend._run_prefill_recurrent


def measure(scan):
    start = torch.npu.Event(enable_timing=True)
    end = torch.npu.Event(enable_timing=True)
    start.record()
    for _ in range(12):
        scan()
    end.record()
    end.synchronize()
    return start.elapsed_time(end) / 12


def profile(sizes):
    tokens = sum(sizes)
    lengths = torch.tensor(sizes, dtype=torch.int32)
    bounds = torch.tensor([0] + sizes).cumsum(0, dtype=torch.int32).npu()
    metadata = MambaForwardMetadata(bounds, bounds)
    batch = _build_prefill_checkpoint_batch(
        lengths, torch.zeros_like(lengths), len(sizes), 128, "npu"
    )
    qkv = [
        torch.randn(1, tokens, heads, 128, device="npu", dtype=torch.bfloat16)
        for heads in (8, 8, 16)
    ]
    initial = torch.randn(len(sizes), 16, 128, 128, device="npu") * 0.01
    # One 1 MiB layer row per 16 MiB physical parent.
    pool = torch.zeros(len(sizes) + 1, 16, 16, 128, 128, device="npu")[:, 1]
    pages = torch.tensor(
        [i + 1 if n > 128 and n % 128 else -1 for i, n in enumerate(sizes)],
        device="npu",
        dtype=torch.int32,
    )
    kwargs = dict(
        seq_len=tokens,
        num_real_tokens=tokens,
        A_log=torch.zeros(16, device="npu"),
        dt_bias=torch.zeros(16, device="npu"),
        a=torch.randn(tokens, 16, device="npu", dtype=torch.bfloat16),
        b=torch.randn(tokens, 16, device="npu", dtype=torch.bfloat16),
        D=None,
        g_raw=None,
        f_a_out=None,
        f_b_weight=None,
        beta_raw=None,
        lower_bound=None,
    )

    def make_scan(inline):
        probe = ScanProbe(metadata, inline)
        return lambda: probe.run(*qkv, initial, pool, pages, batch, **kwargs)

    split, inline = make_scan(False), make_scan(True)
    expected = split()
    checkpoints = pool.clone()
    pool.zero_()
    torch.testing.assert_close(inline(), expected, atol=0, rtol=0)
    torch.testing.assert_close(pool, checkpoints, atol=0, rtol=0)
    samples = {split: [], inline: []}
    for i in range(9):
        for scan in ([split, inline] if i % 2 else [inline, split]):
            samples[scan].append(measure(scan))
    times = [statistics.median(samples[scan][1:]) for scan in (split, inline)]
    print(f"{sizes}  split={times[0]:.3f} ms  inline={times[1]:.3f} ms")


if __name__ == "__main__":
    torch.manual_seed(42)
    for sizes in ([660], [660, 701], [650, 701, 627], [660, 128, 64]):
        profile(sizes)
