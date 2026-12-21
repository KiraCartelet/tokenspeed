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

"""Check the 67,584-block case including padding and untouched pages."""

import json

import torch
import torch_npu  # noqa: F401
from tokenspeed_kernel.ops.kvcache.triton import zero_page_fields


def main():
    rows = []
    for count in (1, 32, 33, 65):
        fields = 64
        size = 32771
        stride = 32784
        shape = (count + 2, fields, stride)
        backing = torch.full(shape, 173, dtype=torch.uint8, device="npu")
        pages = torch.arange(1, count + 1, dtype=torch.int32, device="npu")
        table = torch.tensor(
            [[i * stride, fields * stride, size] for i in range(fields)],
            dtype=torch.int64,
            device="npu",
        )
        zero_page_fields(backing.view(-1), pages, table, max_field_bytes=size)
        expected = torch.full(shape, 173, dtype=torch.uint8)
        expected[1:-1, :, :size] = 0
        if not torch.equal(backing.cpu(), expected):
            raise RuntimeError(f"Incorrect zeroing for {count} pages")
        rows.append(
            dict(
                pages=count, fields=fields, bytes_checked=expected.numel(), passed=True
            )
        )
    print(json.dumps(rows, indent=2))


if __name__ == "__main__":
    main()
