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


"""Wait until the visible Ascend chips have balanced free memory.

A TP engine refuses to start when one rank has less than 90% of another
rank's free device memory (``DistributedInitializer``), and on this shared
host other users' jobs, or a just-stopped server whose memory the driver has
not released yet, can tip a chip below that. Poll the chips named by
ASCEND_RT_VISIBLE_DEVICES and exit nonzero, naming each chip's free memory,
if they stay unbalanced past the timeout.
"""

import argparse
import sys
import time

import torch
import torch_npu  # noqa: F401  (registers torch.npu)

# Stricter than the engine's 0.9: its own startup allocations differ by rank.
MIN_RATIO = 0.92


def free_gib() -> list[float]:
    return [
        torch.npu.mem_get_info(index)[0] / 2**30
        for index in range(torch.npu.device_count())
    ]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--timeout-s", type=float, required=True)
    args = parser.parse_args()
    deadline = time.monotonic() + args.timeout_s
    while True:
        free = free_gib()
        ratio = min(free) / max(free)
        summary = ", ".join(
            f"chip {i}: {gib:.1f} GiB free" for i, gib in enumerate(free)
        )
        if ratio >= MIN_RATIO:
            print(f"Chip memory balanced ({summary})")
            return
        if time.monotonic() >= deadline:
            sys.exit(
                f"Chip memory unbalanced after {args.timeout_s:.0f}s ({summary}; "
                f"min/max {ratio:.2f} < {MIN_RATIO}). Other jobs hold memory on "
                "one chip: pick two chips of one card with similar free memory "
                "in `npu-smi info` for ASCEND_RT_VISIBLE_DEVICES."
            )
        time.sleep(5)


if __name__ == "__main__":
    main()
