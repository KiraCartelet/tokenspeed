# Hybrid attention on multi-turn SWE-Smith requests

Qwen3.5-27B generated 109.53 tokens/s (+11.2%)
and 4B generated 315.66 tokens/s (+15.2%).
Each comparison uses the same two Ascend chips for both versions.
The baseline is `10a7972b`, including the earlier GDN layout, convolution
and Host L2 work. The final version includes `983aa575` and `878b5f5c`.

## Closed-loop replay

Each run completed 16 conversations, 189 requests and 24,192 generated tokens.
TTFT and time per output token (TPOT) are in milliseconds. Follow-up
percentiles exclude the 16 first turns. Session time measures first request
start through last response completion, averaged over conversations.

| Run | Output tok/s | TPOT | TTFT P50 | TTFT P95 | Follow-up P50 | Follow-up P95 | Session s |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 27B baseline | 98.48 | 64.53 | 1314.9 | 4649.0 | 1138.6 | 3001.7 | 118.71 |
| 27B before restore change | 113.15 | 55.69 | 1193.5 | 4363.3 | 1019.8 | 2541.8 | 102.38 |
| 27B final | 109.53 | 58.09 | 966.2 | 3884.3 | 887.8 | 2532.5 | 105.33 |
| 4B baseline | 273.96 | 22.12 | 606.0 | 2333.2 | 604.1 | 1369.1 | 42.43 |
| 4B final | 315.66 | 19.62 | 484.0 | 1497.8 | 480.3 | 1270.1 | 36.85 |

The intermediate 27B build includes the new state writer and attention
changes with the original input restoration. Its throughput gain was
14.9%. The final build traded 3.2% of that observed throughput for
19.0% lower median TTFT and 11.0% lower P95 TTFT. Decode compute differed
by less than 0.1 ms per step in the traces. The extra change runs during
prefill only, so this single comparison cannot establish a decode slowdown.

A separate 4B pair measured 326.78 tokens/s before the restore change
and 322.62 after it. Both runs on this pair lost one follow-up prefix.
The final run had a hit rate of 86.43% and processed 186,323 uncached
tokens.
These are single replays on a shared machine. Small differences between
variants are sensitive to scheduling and conversation order.

| Run | Prompt tokens | Uncached | Hit rate | Reusable tokens missed | Follow-ups with zero hits |
| --- | ---: | ---: | ---: | ---: | ---: |
| 27B baseline | 1,396,922 | 181,818 | 86.98% | 0 | 0 |
| 27B final | 1,390,868 | 179,732 | 87.08% | 0 | 0 |
| 4B baseline | 1,372,230 | 189,766 | 86.17% | 9,088 | 1 |
| 4B final | 1,379,570 | 178,034 | 87.09% | 0 | 0 |

For each request we tokenized the actual chat prompt and found the longest
prefix retained by an unlimited pool of completed prompt checkpoints, rounded
down to the 128-token boundary. We compared that prefix with the server's
reported hit. The final 27B run processed 1.15% fewer uncached tokens.
Both 27B versions hit every available checkpoint. This also holds for the
intermediate 27B run, which processed 774 more uncached tokens than baseline.
On 4B, avoiding one lost prefix contributed to a 6.2% decrease in uncached
tokens. A faster server changes when the next turn arrives relative to other
sessions and their evictions. The allocator and eviction rules stayed fixed.

## Where the time went

The GDN continuation must reach its working page after every append, even
on a perfect prefix hit. Four boolean selections per layer forced the host
to discover the number of live rows before launching the next operation.
The new writer maps packed rows to requests and requests to pages on device.
It skips negative entries before dereferencing them and keeps page zero
valid. Decode uses the same tiled writer after staging a batch so that a
page swap cannot overwrite another row's input. Dense states use one
128 by 128 head per tile. Restoring the incoming states skips convolution
transfers outside the small history window and uses linear page offsets.

Attention layers previously gathered a rotary table for three identical
text position axes on every layer. Ascend language-only execution now uses
one position per token. Multimodal serving keeps its original axes. The
gate after full attention reads a contiguous 256-channel head from the
interleaved projection. GDN gates and gated normalization process more
heads per vector program without changing the reduction across channels.

The table shows rank 0 milliseconds per forward on 27B TP2. The second
column of measurements combines text positions, gate tiling and the wider
decode scatter. The third adds packed prefill writes. The fourth also
optimizes input restoration. Kernel times sum calls across layers.

| Region | Baseline | Positions, gates and decode | Add prefill writer | Final |
| --- | ---: | ---: | ---: | ---: |
| Decode step | 52.88 | 43.90 | 45.82 | 48.02 |
| Decode device compute | 40.60 | 34.41 | 34.62 | 34.54 |
| Decode matrix multiplication | 25.96 | 25.95 | 25.95 | 25.91 |
| Decode AICPU indexing | 2.94 | 0.00 | 0.00 | 0.00 |
| Decode state write | 2.74 | 0.87 | 0.91 | 0.88 |
| Decode delta rule | 2.53 | 2.42 | 2.53 | 2.42 |
| Append step | 454.69 | 397.61 | 318.82 | 310.87 |
| Append device compute | 335.20 | 297.65 | 290.26 | 280.68 |
| Append device idle | 62.42 | 70.77 | 17.79 | 14.11 |
| Append exposed communication | 57.07 | 29.20 | 10.78 | 16.09 |
| Append delta rule | 135.31 | 135.31 | 135.42 | 135.41 |
| Append matrix multiplication | 84.87 | 84.79 | 84.56 | 84.61 |
| Append attention gate | 18.26 | 4.83 | 4.76 | 4.78 |
| Append gated RMSNorm | 14.55 | 3.83 | 3.85 | 3.78 |
| Append GDN gate | 7.39 | 2.50 | 2.45 | 2.46 |
| Append state restore | 10.75 | 10.77 | 10.80 | 0.81 |

The 681-token append trace recorded 384 Nonzero device tasks before the
packed writer and 0 after it. Calls to `aclrtSynchronizeStream` fell from 193
to 1 and calls to `aclrtSynchronizeStreamWithTimeout` fell from 229 to 37.
Host waits overlap device work. The idle and communication numbers include
rank skew, so the step difference cannot all be credited to one kernel.
Rank 1 measured 432.97 and 309.27 ms for the baseline and final append.
Its decode step averaged 56.92 and 46.55 ms. Matrix multiplication still
dominates decode. The sequential GDN scan accounts for 48.2% of append
device compute.

A separate BF16 weight-layout trial measured 97.70 tokens/s on 27B on
a different pair and was excluded. Precomputing Q/K normalization and
decay with FP32 intermediates reduced a 681-token isolated scan from
2.83 to 2.58 ms for 24 local value heads, but increased it from 1.40
to 1.49 ms for 16. This extra allocation was also excluded.

## Validation and reproduction

Use the [same replay and model revisions](GDN_CONV.md#reproduction),
with `bash agentic_bench.sh --c8-only attn_tp2_graph_tightl2`, BF16,
TP2, graph decode, eight slots, direct Host L2 at ratio two and the tight
131,072-token pool. The scaled SWE-Smith workload has no external tool
delay. Each new prompt incorporates generated text, so inputs can diverge
after changes in batch composition.

For a fixed-input check, use the first three saved prompts of ten sessions
per model, two sessions individually and the remaining eight as a batch.
Replay the tokenized prompts with greedy sampling, 128 outputs per request
and Host L2 disabled. All 30 cached lengths and 3,840 output token IDs
matched the baseline on each model.

For the operator breakdown use the in-process `profile_tp.py` harness
with Host L2 disabled. Keep its turn-three append, omit the batch-one
decode capture and set the final decode capture to batch eight, skip two,
record four steps. For conversation indices 3 through 10 use
`(turn_ids(index, 2) * 2)[:8192]` as a synthetic long context.
The profiler synchronizes every captured forward. Use CANN
`step_trace_time.csv` for step components, `api_statistic.csv` for
stream calls and `kernel_details.csv` for kernel sums.
