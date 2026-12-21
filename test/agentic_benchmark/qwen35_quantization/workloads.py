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

"""Frozen workload definitions; source SWE-Smith turns are never shortened."""

import hashlib
import json
from pathlib import Path


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as f:
        for block in iter(lambda: f.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def model_manifest(model):
    """Fingerprint actual local checkpoint files, not only config.json."""
    root = Path(model)
    indices = sorted(root.glob("*.safetensors.index.json"))
    if len(indices) != 1:
        raise ValueError("Expected exactly one checkpoint index")
    names = sorted(set(json.loads(indices[0].read_text())["weight_map"].values()))
    return {name: sha256(root / name) for name in names}


def load_cases(*, suite: str, dataset: str) -> list[dict]:
    """Return complete replay conversations or separate exact-answer probes.

    SWE-Smith replay is performance-only: it contains no executable task tests.
    Synthetic probes have known answers and are never labelled SWE-Smith.
    """
    if suite == "swe_smith":
        source = json.loads(Path(dataset).read_text())
        result = []
        for i, conversation in enumerate(source["conversations"]):
            if not conversation:
                raise ValueError("Empty source conversation")
            turns = []
            for turn in conversation:
                messages = turn["messages"]
                if not messages or any(m["role"] != "user" for m in messages):
                    raise ValueError("Expected user-message deltas in replay source")
                turns.append({"messages": messages, "expected": None})
            result.append(
                {"id": f"swe-{i:03d}", "scenario": "swe_full_multiturn", "turns": turns}
            )
        return result
    if suite != "probes":
        raise ValueError(f"Unknown suite: {suite}")
    result = []
    for long in (False, True):
        # Full records form the long context; the answer must survive distractors.
        records = "\n".join(
            f"记录{i:04d}：档案编号为{i + 10000}。" for i in range(512 if long else 8)
        )
        for multi in (False, True):
            for seed in range(4):
                code = str(7301 + seed)
                first = f"请保存以下档案。\n{records}\n目标代号是{code}。只输出目标代号，不加任何解释或标点。"
                turns = [
                    {"messages": [{"role": "user", "content": first}], "expected": code}
                ]
                if multi:
                    for turn in range(1, 10):
                        text = f"第{turn + 1}轮核验：请复述最初给出的目标代号。只输出该代号，不加其他文字。"
                        turns.append(
                            {
                                "messages": [{"role": "user", "content": text}],
                                "expected": code,
                            }
                        )
                scenario = (
                    f"{'long' if long else 'short'}_{'multi' if multi else 'single'}"
                )
                result.append(
                    {"id": f"{scenario}-{seed}", "scenario": scenario, "turns": turns}
                )
    return result


def render(tokenizer, messages):
    """Render all messages without truncation using the fixed chat template."""
    text = tokenizer.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=True, enable_thinking=False
    )
    return tokenizer.encode(text, add_special_tokens=False)
