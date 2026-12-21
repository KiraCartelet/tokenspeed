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

"""Rebuild the four-model tables after verifying raw evidence."""

import hashlib
from test.agentic_benchmark.qwen35_quantization.analyze import MODELS, ROOT, analyze

out = []


def line(s=""):
    out.append(s)


def change(a, b):
    return f"{(b/a-1)*100:+.1f}%"


def pair(a, b, unit=1):
    return f"{a/unit:.2f} → {b/unit:.2f}"


def row(*cells):
    line("| " + " | ".join(map(str, cells)) + " |")


def table(*headers):
    line()
    row(*headers)
    row("---", *(["---:"] * (len(headers) - 1)))


def arms(s):
    return s["fixed"], s["expanded"]


def long(s):
    return [g["scenarios"]["long_multi"] for g in arms(s)]


def generate():
    out.clear()
    data = {("0.8" if m == "08" else m) + "B": analyze(m) for m in MODELS}
    line(
        """# Qwen3.5 双芯推理：将 W8A16 节省的显存用于 KV 与 GDN 缓存

2026 年 12 月 18 日 · TokenSpeed · Ascend TP2 · 并发 4

## 1　实验结论

在四个模型的合成对话回放中，扩大共享缓存均缩短了长多轮的首 token 等待，并提高了四类场景的合计吞吐。4B 和 9B 的长多轮平均等待降至半秒以内。两组均使用同一份 MLP W8A16 实现，表中差异衡量缓存扩容的收益。27B 的起始容量单独调整，详见第 5 节。

箭头左侧为起始组，右侧为扩容组。TTFT 表示从发起请求到收到首个 token 的时间。吞吐单位为输出 token/s。"""
    )
    table(
        "模型",
        "长多轮平均 TTFT（秒）",
        "变化",
        "长多轮吞吐",
        "变化",
        "四类合计吞吐",
        "变化",
    )
    for m, s in data.items():
        a, b = long(s)
        x, y = [g["overall"]["throughput"] for g in arms(s)]
        row(
            m,
            pair(a["ttft_mean"], b["ttft_mean"], 1000),
            change(a["ttft_mean"], b["ttft_mean"]),
            pair(a["throughput"], b["throughput"]),
            change(a["throughput"], b["throughput"]),
            pair(x, y),
            change(x, y),
        )
    line(
        """
## 2　显存如何分配

仅 MLP 的 gate、up、down 权重为 INT8，激活为 BF16。Attention 和 GDN 投影、KV、卷积历史及递归状态沿用原精度。每个 TP 进程先从实际权重记录中扣除 INT8 权重与 BF16 缩放因子的字节数，再将节省量除以物理块大小并向下取整。整块加入 KV 与三组 GDN 状态共享的缓存池，余量不再分配。两组都关闭 Host 回载，保留设备前缀缓存。"""
    )
    table(
        "模型",
        "每片节省 MiB",
        "块大小 MiB",
        "新增块",
        "每片实际池 MiB",
        "调度容量（tokens）",
    )
    for m, s in data.items():
        n = 32
        b = s["block_mib"]
        row(
            m,
            f'{s["saved_bytes"]/2**20:,.2f}',
            b,
            s["extra_blocks"],
            f'{(n+1)*b:,} → {(n+1+s["extra_blocks"])*b:,}',
            f'{s["fixed_capacity"]:,} → {s["expanded_capacity"]:,}',
        )
    line(
        """
实际池含一个保留块，调度容量不含该块。每片新增缓存都在节省的预算内。此处没有测量整进程峰值。各模型实际用到的最大缓存量也不一定等于分配量，因此本实验不能确定最小有效容量。

## 3　等待时间为何下降

以下均为长多轮。排队与预填充由引擎日志按请求 ID 连接到客户端记录。二者均为平均值，客户端计时另含少量传输开销。四路重叠表示同一批四个请求从首 token 到末 token 的时间窗存在共同交集，每个容量组共 20 批。"""
    )
    table(
        "模型",
        "排队（秒）",
        "预填充（秒）",
        "TTFT P95（秒）",
        "TPOT 中位数（毫秒）",
        "四路重叠批次",
        "缓存复用占比",
    )
    for m, s in data.items():
        a, b = long(s)
        row(
            m,
            *(pair(a[k], b[k], 1000) for k in ["queue_ms", "prefill_ms", "ttft_p95"]),
            pair(a["tpot_median"], b["tpot_median"]),
            f'{a["overlapping_batches"]} → {b["overlapping_batches"]}',
            " → ".join(f'{v["cached_tokens"]/v["prompt_tokens"]:.1%}' for v in [a, b]),
        )
    line("""
缓存复用占比按引擎报告的 cached_tokens 之和除以输入 token 总数。0.8B 的复用占比下降，但四路重叠增加且排队缩短，说明单看缓存命中不能解释吞吐。4B、9B、27B 扩容后，长多轮前缀复用占比均达到 97.7%，平均排队时间均低于 70 毫秒。共享池没有分别控制 KV 和 GDN，无法把改善拆分给两者。TPOT 是首 token 后每个输出 token 的平均生成间隔，吞吐增加时单请求的间隔仍可能变长。

## 4　场景和设备复核""")
    table("模型", "短单轮吞吐", "短多轮吞吐", "长单轮吞吐", "长多轮吞吐")
    for m, s in data.items():
        row(
            m,
            *(
                pair(*(g["scenarios"][t]["throughput"] for g in arms(s)))
                for t in ("short_single", "short_multi", "long_single", "long_multi")
            ),
        )
    line(
        """
四个模型的短单轮吞吐都略有下降，其中 27B 从 31.11 降至 27.99 token/s，降幅约 10%。短单轮每次仅一批，当前数据不足以区分负载波动和扩容开销。长期运行时应按实际业务中的长短请求比例重新加权。

同一模型使用两对芯片，各做一次成对比较。第一对先起始后扩容，第二对先扩容后起始。下表仍按起始 → 扩容排列，便于检查设备差异。"""
    )
    table(
        "模型",
        "芯片",
        "长多轮平均 TTFT（秒）",
        "长多轮吞吐",
        "合计吞吐",
        "完整输出一致",
        "截至首个结束符一致",
    )
    for m, s in data.items():
        for i in (1, 2):
            p = s[f"pair{i}"]
            x, y = [g["by_pair"][i - 1] for g in arms(s)]
            row(
                m,
                p["devices"],
                pair(x["long"]["ttft_mean"], y["long"]["ttft_mean"], 1000),
                pair(x["long"]["throughput"], y["long"]["throughput"]),
                pair(x["overall"]["throughput"], y["overall"]["throughput"]),
                f'{p["equal_outputs"]}/88',
                f'{p["equal_through_first_end"]}/88',
            )
    line("""
三个新增模型中，528 对请求截至首个结束符均一致，完整 128 个 token 一致的为 422 对。差异集中在强制继续生成的部分。0.8B 有一对在首个结束符口径下仍不同。

## 5　27B 的容量调整与实验边界

27B 最初沿用 32,768 tokens 上限。每块对应 1,536 tokens，只能分配 21 个可用块，实际容量 32,256。两次独立运行各完成 44 轮短对话后都停在首批长输入的预填充阶段。保留日志后终止了这两次运行。对应的 291,840-token 扩容组虽单独跑完，也未纳入对照。日志只能定位停滞位置，尚不能判定具体调度故障。

正式对照统一从 32 个物理块起步。27B 为 49,152 tokens，投入节省的显存后为 201 块。两组都使用同一份缓存清零网格修复补丁。未删任务、缩短输入或改变生成预算。

## 6　口径与复现

- 0.8B 复核前一轮原始数据，其余三个模型新跑。每模型 4 次，正式汇总共 16 次、1,408 条请求、180,224 个输出 token。单次 16 段对话，短、长单轮各 4 段，短、长多轮各 4 段，每段多轮 10 轮。首轮分别为 165 和 8,229 tokens。
- 共同回放 0.8B BF16 生成历史，逐条核对实际输入 ID。各模型使用自己的权重和模板。每轮固定生成 128 tokens，greedy、eager，分块 2048，上下文上限 16384。四类合计吞吐为总输出量除以所有批次生成墙钟时间之和，不含加载、预热与模板构建。两个设备组按时间合并，未将并行机器的吞吐相加。
- 每个模型每种容量的长多轮含 80 条请求。P95 使用最近秩。固定长度会在结束符后继续生成，故同时报告全部 128 个 token 和截至首个结束符的配对一致数。历史由基准提供，这不能证明自主对话质量或 SWE-Smith 任务通过率。
- 共享机器有其他负载，每对芯片每种容量只测一次。小幅差异应谨慎解读。部分引擎退出时提示仍有异步任务，正式样本均核验了完成标记、长度和日志；长期服务稳定性未测。

[复现说明](复现说明.md) · [分析脚本](analyze.py) · [0.8B 数据](cache08/summary.json) · [4B 数据](cache4/summary.json) · [9B 数据](cache9/summary.json) · [27B 数据](cache27/summary.json)
""")
    content = "\n".join(out)
    # The prose describes this historical run, not arbitrary new measurements.
    if (
        hashlib.sha256(content.encode()).hexdigest()
        != "f03048638aec83e8407050b98b7b4306ce90bca38327dfea8a970b9525e77c8a"
    ):
        raise ValueError(
            "Different results: use summary.json and review the conclusions"
        )
    (ROOT / "四模型缓存扩容实验报告.md").write_text(content)


if __name__ == "__main__":
    generate()
