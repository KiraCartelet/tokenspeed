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

"""Sample the active replay process tree and the shared physical card."""

import json
import os
import re
import subprocess
import sys
import time

import psutil

folder = sys.argv[1]
with open(
    folder + "/" + (sys.argv[2] if len(sys.argv) > 2 else "resources.jsonl"),
    "x",
    buffering=1,
) as out:
    missing = 0
    while missing < 12:
        roots = []
        user_procs = subprocess.check_output(
            ["ps", "-u", str(psutil.Process().uids().real), "-o", "pid=,args="],
            text=True,
        )
        for line in user_procs.splitlines():
            fields = line.split()
            if len(fields) > 3 and fields[2] in {
                "examples/homework4/replay.py",
                "examples/homework4/prime.py",
                "examples/homework4/quality-run/replay.py",
            }:
                roots.append(psutil.Process(int(fields[0])))
        if roots:
            missing = 0
            root = roots[0]
            try:
                processes = [root] + root.children(recursive=True)
                rss = sum(p.memory_info().rss for p in processes)
                cpu = sum(sum(p.cpu_times()[:2]) for p in processes)
                info = subprocess.check_output(["npu-smi", "info"], text=True)
                rows = re.findall(
                    r"\|\s*\d+\s+[01]\s+\|\s*[0-9A-Fa-f:.]+\s+\|\s*(\d+)\s+\d+\s*/\s*\d+\s+(\d+)\s*/\s*65536",
                    info,
                )
                print(
                    json.dumps(
                        dict(
                            time=time.time(),
                            pid=root.pid,
                            args=root.cmdline()[2:4],
                            file=root.cmdline()[4],
                            bytes_written=(
                                os.path.getsize(root.cmdline()[4])
                                if os.path.exists(root.cmdline()[4])
                                else 0
                            ),
                            rss=rss,
                            cpu_s=cpu,
                            chips=rows,
                        )
                    ),
                    file=out,
                )
            except (psutil.Error, subprocess.SubprocessError):
                pass
        else:
            missing += 1
        time.sleep(5)
