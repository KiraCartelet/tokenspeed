# GDN convolution state on SWE-Smith

In the 27B same-device comparison, output throughput rose from 58.95 to
95.74 tokens/s (+62.4%). Mean conversation time fell from 199.14 to
120.96 s. All 173 follow-up requests in each run reused a prefix.
The optimized run processed 1.0% more uncached input. The 4B comparison
on different chip pairs measured 168.09 and 269.14 tokens/s (+60.1%).

## What the workload exposed

A hit resumes the GDN recurrence and its three-token convolution window.
The window still shifts once per generated token per layer. On Qwen3.5-27B
TP2 each rank has 48 such layers, each with 5,120 channels. Reading one
history position across channels used a stride of three elements, and
reading one filter tap used a stride of four. The hardware paid for these
strides on every decode step, even with perfect checkpoint retention.

Times are in milliseconds on one Ascend 910 card, rank 0 of TP2. The two profiles
used the same chips (2,3). Prefill appends 681 tokens to a cached second
turn. Decode averages four graph steps at batch eight on 2,048-token
prompts. Kernel times sum the layer calls in CANN kernel_details.csv.
Step time includes exposed communication and idle intervals. Profiling
synchronizes each measured forward and runs with Host L2 disabled.

| Region | Current | Optimized |
| --- | ---: | ---: |
| Decode step | 90.9 | 49.3 |
| Short convolution update | 32.98 | 0.42 |
| Delta rule | 8.97 | 2.57 |
| Recurrent state scatter | 2.98 | 2.90 |
| Matrix multiplication | 25.81 | 25.81 |
| Prefill step | 666.2 | 417.9 |
| Prefill device compute | 472.7 | 334.8 |
| Short convolution | 108.67 | 7.37 |
| Delta rule scan | 174.88 | 135.33 |
| Matrix multiplication | 85.05 | 84.83 |

Rank 1 measured 92.8 and 49.3 ms per decode step and 634.5 and 458.6 ms
for the append. Communication skew makes one synchronized prefill step
a poor proxy for request latency.

## Why the layout and checkpoint kernels go together

The convolution window keeps its logical shape of [pages, channels, 3].
The arena places adjacent channels together, and the model loads the
four filter taps with the same channel order. In a separate batch-eight
graph probe the 256-channel update took 670 microseconds with the old
layout, 700 with just the filter changed, 198 with just the history
changed and 14 with both. A 1,024-channel tile brought it to 5.7.
The wider tile only applies to the unit-stride single-token update.

An intermediate version accelerated decode but the PyTorch fallback for
restoring and checkpointing noncontiguous windows caused large view copies.
One 681-token trace attributed 176 ms to the IndexPut view-copy kernel
alone. The final version copies only requested pages, gathers or zeros
the recurrent inputs in the same launch, and assembles prefix windows in
256-channel tiles. The 48 calls to each kernel took 10.76 and 7.94 ms
respectively. Masked history reads stay inside the source page even when
the append spans thousands of tokens. The scheduler, eviction policy, page
sizes, FP32 checkpoint precision and Host L2 transfer sizes are unchanged.

The scan and decode recurrence also share Q/K inputs across 64 independent
value rows on the 8-query-head, 24-value-head TP2 geometry. One 670-token
scan went from 3.61 to 2.78 ms per layer. A packed batch of 658, 672 and
677 tokens went from 10.56 to 5.55 ms. Outputs, continuation states and
checkpoints matched the original 16-row computation exactly. A separate
experiment moving Q/K normalization to a batched reduction changed FP32
state values and was excluded.

## Closed-loop results

Each run covers SWE-Smith sessions 16 through 31, 189 requests and 24,192
generated tokens. Current includes the existing graph, operator, GDN packing,
inline checkpoint and Host L2 reuse changes. Tiles changes only the 27B
recurrence. Layout adds the window and weight changes. Direct also uses
the page-aware restore and checkpoint writers.

| Model | Chips | Version | Uncached tokens | Hit | Output tok/s | TTFT P50 / P95 ms | TPOT ms | Mean session s |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 27B | 6,7 | Current | 180,534 | 87.08% | 58.95 | 2260.6 / 6758.4 | 109.86 | 199.14 |
| 27B | 6,7 | Layout | 181,230 | 87.0% | 80.69 | 2135.8 / 6458.9 | 75.2 | 144.38 |
| 27B | 6,7 | Direct | 182,284 | 86.94% | 95.74 | 1551.8 / 5552.5 | 64.73 | 120.96 |
| 27B | 4,5 | Tiles | 181,651 | 86.91% | 64.27 | 2173.6 / 6406.4 | 100.31 | 182.10 |
| 27B | 4,5 | Direct | 178,413 | 87.11% | 95.58 | 1412.2 / 4511.0 | 65.98 | 121.29 |
| 27B | 2,3 | Layout | 181,214 | 86.97% | 81.82 | 2096.8 / 6204.2 | 74.23 | 142.20 |
| 4B | 0,1 | Current | 178,457 | 87.0% | 168.09 | 888.3 / 2498.3 | 37.9 | 69.37 |
| 4B | 2,3 | Direct | 181,679 | 86.91% | 269.14 | 645.6 / 1543.4 | 22.65 | 43.13 |

On chips 6,7 the 27B replay took 410.37 and 252.70 s. Considering only
follow-up turns, median TTFT went from 1972.1 to 1395.8 ms and P95
from 4511.3 to 3547.2 ms. Uncached input sums the request prompt length
minus its reported cached tokens. In the 27B same-chip runs the reported
cached totals of 1,217,024 and 1,213,312 tokens match the totals obtained
by keeping every previous completed prompt's last 128-aligned checkpoint
and matching its token prefix against each new request.

Each client feeds its own generated text
back into the next request, so batching, histories and prompt lengths vary.
Each table entry represents one replay. Comparisons across chip pairs,
including 4B, are indicative.

A separate fixed-input check on chips 0,1 replayed the first three turns of
ten sessions from the 27B reference run with Host L2 disabled. Two sessions
ran individually and eight together. All 30 requests matched on cached
length and all 3,840 greedy output token IDs matched. Closed-loop runs
can produce different text as the request schedule changes.

## Reproduction

Use the [Ascend replay](README.md#gdn-checkpoint-experiment-on-ascend) and
the model-specific dataset. The starting point was `19920e76`, followed by
`eefd43c6` for the wider recurrent tiles and `fadeeede` for the complete
window layout and transfer change. Layout-only was a diagnostic build
using the original PyTorch indexing. For 27B, prepare a separate copy of the harness
with Qwen/Qwen3.5-27B and revision
`81a287ca484a5e71148f5beb7f367bb5286d70f9` in model_config.sh.
Use the 4B harness as supplied for 4B. Run
`bash agentic_bench.sh --c8-only attn_tp2_graph_tightl2` with
`SMG_TOKENSPEED_SERVICER_WARMUP=fast` and two visible chips.

Use BF16, TP2, greedy decoding, eight slots, a 2,048-token prefill chunk,
128-token prefix granularity, a 131,072-token budget and direct Host L2
at ratio two. For 27B this yields 85 device and 170 host parents of
48 MiB per rank. For 4B it yields 128 and 256 parents of 16 MiB.
The workload targets 4,000 tokens initially, 512 new user tokens per turn
and 128 generated tokens per request. It has no external tool delay.
