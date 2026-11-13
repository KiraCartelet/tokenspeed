# 作业3：Ascend HBM—Host 分层缓存

本阶段沿用作业1/2仓库的模型、Ascend DMA和C++分层缓存实现，在真实NPU上验证其完整闭环，修复cache-only轮次的CPU忙等，并补充可复现实验、每rank观测及回归测试。没有另建脱离调度器的Python缓存，也不把既有功能记为本阶段新增实现。结果见 `RESULTS.md` 和 `summary.json`。

## 执行路径和缓存生命周期

- `runtime/layers/attention/kv_cache/recipes/qwen35.py` 声明所有层的KV、FP32递归状态、BF16卷积历史；缓存组由共同arena分配。
- C++调度器负责前缀匹配、设备/Host预算、淘汰和请求状态机。身份是内容前缀哈希、cache group和page offset；活跃请求另有request ID、请求槽和快照槽。权重更新前必须成功清空缓存。
- 完整前缀可以进入Host L2。请求结束后或容量压力下，无活跃引用的设备块可以回收；请求中途挂起则保存对齐前缀、私有尾部和槽位状态的完整image。
- Host L2由 `kvstore_ratio` 或优先级更高的 `kvstore_size`（十进制GB）限制；快照池由 `retraction_snapshot_ratio` / `retraction_snapshot_host_gb` 单独限制。本实验显式关闭或配置两者，避免“关L2但快照池仍开着”的混淆。
- Host为预分配pinned CPU内存，按缓存组的payload紧凑排布。设备padding不作为有效状态传输。空闲/缓存块使用既有分配器；淘汰按access epoch和物理位置排序，仅选择可淘汰的非固定条目，分配器还考虑完整LCM块的回收。
- 活跃前向或PD传输中的请求不可挂起。一般writeback固定源块直到ACK；同一计划内立即回收的image store以stream fence保证D2H先于清零、覆盖和新前向。Host目标在完成前不可用于恢复。
- `Retracted`不持有设备块，所有必要store完成后才能restore；`Restoring`持有新设备块但不能执行前向。恢复的源Host、目标设备、快照槽及请求槽在ACK前均受引用保护。
- 两个rank各自传输分片，ACK经过副本交集确认，不能因为一个rank先完成就推进恢复。验证材料逐rank记录相同request、前缀位置、输入长度、replay长度。
- L2未命中时按所有组共同可用的前缀重新prefill，不从残缺的递归状态继续。Host可淘汰的是可重算前缀；仍挂起的完整image不可被当作普通前缀淘汰。快照池装不下时既有调度器拒绝/中止，不能声称任意小预算均能恢复。

## 混合状态的边界

|状态|存储粒度|恢复方式|
|---|---|---|
|Attention K/V|本实验每128 token一个CacheBlock，按本rank的KV头分片|复制已计算前缀的全部有效KV块；尾部image保留最后未对齐块|
|GDN递归状态|每层本rank的 `[Hv/TP,V,K]` FP32检查点，三个state group|前缀命中读取共同边界的只读检查点，并写入新的工作块；中途image保存当前已计算位置|
|卷积历史|每层本rank的 `[conv_dim/TP,kernel-1]` BF16状态，与递归状态同组|和对应递归检查点同时恢复，不借用另一会话请求槽内的历史|
|其他槽位状态|`SlotStateExporter`组成的紧凑blob|从旧请求槽导出，导入恢复后的新槽；不是模型KV缓存块|

前缀复用和中途恢复的语义不同。1152-token请求的共同命中边界可为1024，此时必须执行 `[1024,1152)` 的128-token后缀；它的时间包含在TTFT中。记录的 `extend_replay_lens` 是额外重放窗口，不能与普通未缓存后缀混为一谈。本模型没有额外卷积窗口重算。中途image恢复的是已经计算的确切位置，继续消费尚未计算的下一个token，不重新计算整个prompt。

## 单rank调度修复

原控制循环在没有前向的cache-only轮次忙等；TP=1没有集合通信让步，可能让数据线程提交DMA和ACK延迟数秒。现在仅在这类轮次尾部sleep 1ms，先提交计划和反馈，再于下一轮轮首轮询ACK。真实前向、DP-idle前向不增加等待，暂停已有独立等待。`test_event_loop_in_flight.py`验证无前向计划与ACK顺序，以及DP-idle不走额外等待。事件计时的读取也放在前向线程边界，避免观测忙轮询。

## 实验口径

- 同一模型、同一TP、BF16权重、FP32 SSM、greedy、eager、相同设备预算、同一组实际token输入，对比off/on。作业2的TP1/TP2误差问题不由本实验自动解决。
- `off` 保留设备前缀缓存，但关闭Host L2和快照池；`on` 开启Host L2和快照池，正常容量管理；`snapshot`额外打开仅用于功能测试的强制retraction。正式性能不使用强制retraction。
- 高复用为三会话A/B/C循环三轮；低复用为六个不同会话各执行一次。主题包括诗人、编程、光合作用等，A/B输出必须不同以增强串用检查。每请求输入1152、生成16 token，每引擎先预热一次，阶段间等待异步writeback的ACK并成功flush（最多等待30秒，等待不计入请求时延）。
- 同一有限设备池不能保留整个工作集时，off仍可逐请求运行，通过前缀未命中重算；这属于容量不足的重算路径，不伪造OOM。另保存过小预算被拒绝的探测记录。
- `observe.py`在两个rank记录实际DMA范围字节数和设备event时间，不在传输后添加同步。设备时间是同一流两个event间隔，包含逐范围提交造成的空隙，不是纯链路带宽。ACK延迟从提交到完成被轮询，包含调度轮询等待。
- 输出吞吐和TTFT是客户端wall time，包含调度、IPC、必要后缀重算及观测开销。高复用的重复访问不是独立的多轮统计试验；低复用是六个不同样本，不给出未经测量的置信区间。
- `allocation`给出设备cache及Host L2、snapshot、blob实际分配字节；`capacity`给出active/cached/empty/available LCM块、挂起请求、snapshot空闲块、Host固定块。空闲时检查active=0、host_pinned=0、所有snapshot块归还。
- `available`包括可淘汰的缓存块，不等于`empty`。HBM allocator allocated/reserved及启动以来peak与块容量分别报告；预分配池总HBM不下降并不否定块回收。峰值包含加载/预热，不是某个请求的独占峰值。
- Host payload占用与已分配pinned池分开；淘汰统计为观测到的Host内容替换，包含LCM块改绑缓存组时失效的子块。flush不计为预算淘汰。prefix hit/miss由实际返回的cached_tokens定义，Host命中另外用LoadBack操作证明，不能将L1命中都称为Host命中。
- 字节传输统计主要计算KV/SSM/conv payload；槽位blob另列image字节数（含对齐/标记），不能当作同等长度的实际DMA流量。原始JSONL与日志只放私人实验材料，公共仓库保存脚本和汇总。

## 复现

在配置好CANN和私人 `.venv`、且已放置模型的checkout运行。先检查chip占用；不修改共享环境、不停止其他用户任务。

```bash
# MODEL_SIZE TP DEVICES MODE HOST_RATIO DEVICE_TOKENS LENGTH SUITE TAG
bash examples/homework3/run.sh 0.8B 2 0,1 off 2 16384 1152 smoke 08b-v2-tp2-off-smoke
bash examples/homework3/run.sh 0.8B 2 0,1 snapshot 2 16384 1152 smoke 08b-v2-tp2-snapshot-smoke
bash examples/homework3/run.sh 0.8B 2 0,1 off 2 16384 1152 matrix 08b-v2-tp2-off-2-matrix
bash examples/homework3/run.sh 0.8B 2 0,1 on 2 16384 1152 matrix 08b-v2-tp2-on-2-matrix
bash examples/homework3/run.sh 0.8B 2 0,1 on 0.5 16384 1152 matrix 08b-v2-tp2-on-0.5-matrix
# 换成4B并重复；0.8B另做TP1的off/snapshot对照。
python -m pytest -q tokenspeed-kernel-npu/test/test_hw3_host_cache.py
python -m unittest examples.homework3.test_summarize -v
python examples/homework3/summarize.py --root artifacts/hw3 --output artifacts/hw3/summary.json
```

`run.sh`启用观测；输出采用独占创建，重跑必须换TAG，不能覆盖既有证据。`benchmark.py`保存实际input IDs。汇总拒绝未完成运行、不同输入、丢失会话输出；TP位置一致性必须有完整数量的rank日志。
