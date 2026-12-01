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

"""Perform a model-directed order lookup with exact arguments and final status."""

import json


def run_quality(engine, tok, emit, *, repeat_format):
    for order, status in [("3261", "运输中"), ("5079", "已签收")]:
        messages = [
            {
                "role": "system",
                "content": '你能调用 lookup 工具。查订单时先仅输出 JSON，例如 {"name":"lookup","order":"1024"}。收到工具结果后，仅输出状态。',
            },
            {"role": "user", "content": f"请查询订单 {order} 的状态。"},
        ]

        def respond():
            prompt = tok.apply_chat_template(
                messages,
                tokenize=False,
                add_generation_prompt=True,
                enable_thinking=False,
            )
            output = engine.generate(
                input_ids=tok.encode(prompt, add_special_tokens=False),
                sampling_params=dict(max_new_tokens=96, temperature=0),
            )
            return tok.decode(output["output_ids"], skip_special_tokens=True).strip()

        call = respond()
        try:
            parsed = json.loads(call)
        except ValueError:
            parsed = None
        valid = parsed == {"name": "lookup", "order": order}
        answer = None
        if valid:
            messages.extend(
                [
                    {"role": "assistant", "content": call},
                    {
                        "role": "tool",
                        "content": json.dumps(
                            {"order": order, "status": status}, ensure_ascii=False
                        ),
                    },
                ]
            )
            if repeat_format:
                messages.append(
                    {
                        "role": "user",
                        "content": "请逐字复制工具结果中 status 字段的值作为最终答复。不要添加引号、订单号、标点或其他文字。",
                    }
                )
            answer = respond()
        emit(
            kind="quality",
            order=order,
            expected=status,
            call=call,
            valid=valid,
            answer=answer,
            passed=answer == status,
        )
