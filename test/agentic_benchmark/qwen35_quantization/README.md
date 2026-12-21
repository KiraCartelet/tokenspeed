# 作业四 · Ascend 双芯 W8A16 与 KV/GDN 缓存扩容

实验只量化主干 MLP 的 gate、up、down 权重。激活保持 BF16，Attention、GDN 状态和 KV 缓存沿用原精度。两组均为 W8A16，扩容组按每片节省的权重字节数向下取整增加共享物理块。

## 运行时

2026-12-18 的实验使用 TokenSpeed c7f3baf5。后续 91682ad 改动了 GDN 分组，新版运行时需要重新核算容量。以下命令在仓库根目录执行，使用已安装项目依赖的 Ascend 环境。设置两个可用芯片和空闲通信端口。模型路径指向本地完整权重。

```bash
d=test/agentic_benchmark/qwen35_quantization
export QWEN35_QUANT_VENV="$PWD/.venv"
export QWEN35_QUANT_SOURCE_REVISION=$(git rev-parse c7f3baf5)
export QWEN35_QUANT_RUNTIME=$(mktemp -d)
git archive "$QWEN35_QUANT_SOURCE_REVISION" | tar -xf - -C "$QWEN35_QUANT_RUNTIME"
export ASCEND_RT_VISIBLE_DEVICES=0,1 HCCL_NPU_SOCKET_PORT_RANGE=54800-54899
export QWEN35_QUANT_RESULTS="$PWD/outputs/qwen35_quantization"
mkdir -p "$QWEN35_QUANT_RESULTS/cache4"
bash "$d/cache_pair.sh" "$QWEN35_QUANT_RESULTS/ref" 32768 --create-reference "$MODELS/Qwen3.5-0.8B"
cp "$QWEN35_QUANT_RESULTS/ref/run.jsonl" "$QWEN35_QUANT_RESULTS/reference.jsonl"
for spec in fixed1:32768 expanded1:101376; do
    bash "$d/cache_pair.sh" "$QWEN35_QUANT_RESULTS/cache4/${spec%:*}" "${spec#*:}" \
        "$QWEN35_QUANT_RESULTS/reference.jsonl" "$MODELS/Qwen3.5-4B" || break
done
```

MODELS 由调用者指定。也可将已交付的 reference.jsonl 放入 QWEN35_QUANT_RESULTS，跳过参考生成。所有模型共享这份固定历史。每次使用新输出目录。第二对芯片先跑 expanded2，再跑 fixed2。每次并发 4，16 个会话、88 轮，每轮输出 128 tokens。Host 关闭，设备前缀缓存开启。

| 目录 | 起始 tokens | 扩容 tokens | 每块 MiB | 新增块 |
|---|---:|---:|---:|---:|
| cache08 | 32768 | 53248 | 6 | 20 |
| cache4 | 32768 | 101376 | 16 | 67 |
| cache9 | 32768 | 179200 | 16 | 143 |
| cache27 | 49152 | 308736 | 48 | 169 |

27B 的 32768 上限只分配 21 块，两次在长输入预填充阶段停滞。正式比较使用 32 块和 201 块，目录依次为 base32a、plus32a、plus32b、base32b。两组均需在上面解出的独立运行时中应用清零网格补丁，避免影响主仓库。

```bash
patch -d "$QWEN35_QUANT_RUNTIME" -p1 < "$d/grid.patch"
export QWEN35_QUANT_SOURCE_REVISION=c7f3baf5+gridfix
```

## 检查和汇总

在 CPU 运行单测。原生算子和清零测试需要加载 CANN 环境、激活 venv 并将运行时的 python、tokenspeed-kernel/python 和 tokenspeed-kernel-npu/python 放入 PYTHONPATH。

```bash
python -m pytest -q test/agentic_benchmark/qwen35_quantization/test_experiment.py
python -m test.agentic_benchmark.qwen35_quantization.validate_npu --output kernel.json
python -m test.agentic_benchmark.qwen35_quantization.validate_grid
python -m test.agentic_benchmark.qwen35_quantization.analyze 4
```

analyze 不带参数时核查四个模型的完整数据，按模型生成 summary.json。吞吐使用总输出量除以各批次墙钟时间之和。固定输出长度的回放不能代替独立任务质量评测。原始日志、权重及参考数据未提交。report 模块仅用于从已交付的原始数据重建历史报告，生成内容与历史报告不同时拒绝套用旧结论。
