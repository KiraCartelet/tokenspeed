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

"""Reject output agreement from incomplete or different workloads."""

import json
import tempfile
import unittest
from pathlib import Path

from examples.homework3.summarize import compare, summarize


class EvidenceTest(unittest.TestCase):
    def test_comparison_checks_inputs_and_all_sessions(self):
        row = dict(
            kind="request",
            pattern="correctness",
            index=0,
            sessions=[0, 1],
            input_ids=[[1], [2]],
            rows=[dict(output_ids=[3]), dict(output_ids=[4])],
        )
        with tempfile.TemporaryDirectory() as tmp:
            a, b = Path(tmp) / "a.jsonl", Path(tmp) / "b.jsonl"
            a.write_text(json.dumps(row) + "\n")
            b.write_text(json.dumps(row) + "\n")
            self.assertEqual(compare(a, b)["equal"], 2)
            row["rows"][1]["output_ids"] = [5]
            b.write_text(json.dumps(row) + "\n")
            self.assertEqual(compare(a, b)["equal"], 1)
            row["input_ids"][1] = [9]
            b.write_text(json.dumps(row) + "\n")
            with self.assertRaises(ValueError):
                compare(a, b)

    def test_partial_output_is_not_a_pass(self):
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "partial.jsonl"
            p.write_text('{"kind":"config"}\n')
            with self.assertRaises(ValueError):
                summarize(p)


if __name__ == "__main__":
    unittest.main()
