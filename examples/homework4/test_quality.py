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

import unittest

from quality import run_quality


class FakeTokenizer:
    def apply_chat_template(self, messages, **kwargs):
        return messages[-1]["content"]

    def encode(self, prompt, **kwargs):
        return list(prompt.encode())

    def decode(self, ids, **kwargs):
        return bytes(ids).decode()


class FakeEngine:
    def __init__(self, replies):
        self.replies = iter(replies)

    def generate(self, **kwargs):
        return {"output_ids": list(next(self.replies).encode())}


class QualityTest(unittest.TestCase):
    def test_wrong_order_skips_tool_and_next_session_is_independent(self):
        rows = []
        engine = FakeEngine(
            [
                '{"name":"lookup","order":"0000"}',
                '{"name":"lookup","order":"5079"}',
                "已签收",
            ]
        )
        run_quality(
            engine, FakeTokenizer(), lambda **row: rows.append(row), repeat_format=False
        )
        self.assertIsNone(rows[0]["answer"])
        self.assertFalse(rows[0]["passed"])
        self.assertTrue(rows[1]["passed"])
