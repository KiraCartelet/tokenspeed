# 作业四 · Agent 双轮回放

四模型量化与缓存扩容对照见 [Qwen3.5 W8A16 与 KV/GDN 缓存实验](../../test/agentic_benchmark/qwen35_quantization/README.md)。该实验使用固定历史回放，独立于下方的双轮工具调用评测。

在配置好 CANN、项目 venv 与 models/Qwen3.5-* 的服务器从仓库根目录执行
`bash examples/homework4/run.sh 0,1 artifacts/hw4-new`。
每个输出目录只用于一次运行，原始 JSONL 保留实际输入、输出 token 和流式到达时间。
模型配置继承第三阶段，固定 TP=2、BF16、greedy、设备前缀缓存、0.8B/4B/9B 为 16384、27B 为 131072 的设备缓存预算。
设备号需要按服务器分配调整。

- device / host 分别关闭或开启 Host L2 与请求快照预算。工作负载不强制触发驱逐。
- 同一配置各测并发 1 和 4，每个负载 3 个波次。每波两轮，保留上一轮完整输出。
  工具由驱动按订单号确定性返回，统一模拟等待 50 ms。批内同时到达、批间闭环。
- 每一对关闭/开启主机分词缓存的测试交替顺序，使用相同冷设备缓存和输入。
  独立片段构成固定 token 协议，开启时以 LRU 复用片段编码。两侧分段边界相同。
- 在相同运行环境给 replay.py 增加 --prime，会在各个冷缓存波次前提交一次公共系统前缀。
  使用者可在服务启动或模板切换时执行同样的预填充。原始 prime 行记录其成本。
- --quality-only 运行独立的双订单交互，模型须输出可解析调用和正确参数后才执行工具。
  --soak 在矩阵结束后连续执行至少 60 秒且至少 80 个请求。
- 用服务器 Python 单独运行 resources.py 输出目录，采样回放进程树与共享卡。
  RSS 加总可能重复计算共享页。AICore、HBM 包含同卡其他进程。
- `python examples/homework4/summarize.py artifacts/hw4-new` 汇总带 done 标记的回放。
  分位数采用 nearest rank，详情见作业四报告。

质量用例另外提供 `--quality-only --repeat-format`，在工具结果之后再明确要求逐字返回状态。
此实验单列计分，不改动原始严格判据，也不计入性能加速比。
