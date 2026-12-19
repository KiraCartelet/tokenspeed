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

"""Real Ascend DMA ordering, compact packing and repeated slot reuse."""

import pytest
import torch
import torch_npu  # noqa: F401
from tokenspeed_kernel.ops.kvcache.host_transfer import (
    HostTransferWorkspace,
    build_host_transfer_geometry,
    transfer_cache_blocks,
)
from tokenspeed_kernel.ops.kvcache.triton import zero_page_fields


@pytest.mark.parametrize("pages, fields, size", [(68, 32, 32769), (2049, 32, 7)])
def test_zero_page_fields_large_grid(pages, fields, size):
    # 27B TP2 can request 68 pages x 32 KV fields x 32 tiles = 69632
    # programs. The second case exceeds the launch limit even at one tile.
    stride = (size + 31) // 16 * 16
    shape = (pages + 2, fields, stride)
    backing = torch.full(shape, 173, dtype=torch.uint8, device="npu")
    table = torch.tensor(
        [(i * stride, fields * stride, size) for i in range(fields)],
        device="npu",
        dtype=torch.int64,
    )
    ids = torch.arange(1, pages + 1, dtype=torch.int32, device="npu")
    zero_page_fields(backing.view(-1), ids, table, max_field_bytes=size)
    expected = torch.full(shape, 173, dtype=torch.uint8)
    expected[1:-1, :, :size] = 0
    assert torch.equal(backing.cpu(), expected)


@pytest.mark.parametrize("backend", ["auto", "dma"])
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float32])
def test_roundtrip_reuses_device_and_host_slots(backend, dtype):
    torch.npu.set_device(0)
    # KV group packs two blocks; recurrent/conv group packs one. Gaps in the
    # latter exercise compact Host fields versus padded device strides.
    buffers = (
        torch.zeros(1024, dtype=dtype, device="npu"),
        torch.zeros(1024, dtype=dtype, device="npu"),
    )
    rows = (
        (0, 0, 0, 64, 64, 0, 2, 64),
        (1, 1, 0, 128, 96, 0, 1, 64),
        (1, 1, 64, 128, 96, 64, 1, 32),
    )
    geometry = build_host_transfer_geometry(
        rows=rows,
        layer_slices=((0, 1), (1, 2)),
        group_packing=(2, 1),
        host_lcm_block_bytes=128,
        num_host_lcm_blocks=2,
        num_device_lcm_blocks=2,
        num_device_buffers=2,
    )
    host = torch.zeros(256, dtype=torch.uint8, pin_memory=True)
    write, read = torch.npu.Stream(), torch.npu.Stream()
    work = HostTransferWorkspace()
    device_bytes = [b.view(torch.uint8) for b in buffers]

    def copy(direction, pairs, stream):
        count, _ = work.load_block_transfers(pairs, geometry=geometry)
        transfer_cache_blocks(
            direction,
            buffers,
            host,
            geometry,
            work,
            stream,
            num_blocks=count,
            geometry_offset=0,
            num_geometry_rows=3,
            backend=backend,
            grid_cap=None,
            layer_ready_flags=None,
        )

    baseline = torch.npu.memory_allocated()
    for iteration in range(32):
        value = iteration + 1
        for b in device_bytes:
            b.fill_(value)
        write.wait_stream(torch.npu.current_stream())
        copy("d2h", [(0, 1, 1), (1, 1, 2)], write)
        # Reallocation may overwrite a source only after the store fence.
        torch.npu.current_stream().wait_stream(write)
        for b in device_bytes:
            b.fill_(0)
        read.wait_stream(torch.npu.current_stream())
        copy("h2d", [(0, 3, 1), (1, 2, 2)], read)
        torch.npu.current_stream().wait_stream(read)
        for buf, begin, end in ((0, 192, 256), (1, 256, 352)):
            assert torch.equal(
                device_bytes[buf][begin:end].cpu(),
                torch.full((end - begin,), value, dtype=torch.uint8),
            )
        assert not bool(device_bytes[0][64:128].cpu().any())
        assert not bool(device_bytes[1][352:384].cpu().any())
    torch.npu.synchronize()
    assert torch.npu.memory_allocated() <= baseline + 1024 * 1024
    with pytest.raises((IndexError, ValueError)):
        work.load_block_transfers([(1, 1, 3)], geometry=geometry)
