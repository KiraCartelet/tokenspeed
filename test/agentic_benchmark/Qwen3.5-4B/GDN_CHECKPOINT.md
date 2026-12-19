# GDN prefix checkpoints on SWE-Smith

The [benchmark commands](README.md#gdn-checkpoint-experiment-on-ascend)
replay 16 conversations with 189 requests at concurrency eight on two Ascend
910C chips. This study uses Qwen3.5-4B, TP2, BF16, decode graphs, greedy
sampling, a 128-token prefix boundary, tight device cache and direct Host L2.
Every turn generates 128 tokens. The client resends generated history without
an added tool delay. These measurements cover immediate follow-up requests.
They do not measure eviction during external tool execution.

## Hypothesis

A resumable prefix needs KV history and a matching GDN checkpoint. With
three state groups, each snapshot consumes 48 MiB per rank. Two groups
reduce this to 32 MiB with identical FP32 state precision and unchanged pool
budgets. This should reduce the number of tokens that need prefill.

Even a cache hit usually ends with an unaligned append. The old scan packs
a batch into bodies and tails, evaluates gates twice across the two segments,
writes the checkpoint, resumes from intermediate state and merges outputs.
The Ascend implementation now stores each tile at the prefix boundary and
continues with that tile in FP32, in original token order. It uses the same
scheduler allocations and leaves convolution, final continuation writeback,
Host L2 and eviction unchanged.

## Controlled layer comparison

One TP rank, median milliseconds per recurrent layer. Each row passed
zero-tolerance comparisons of token output, continuation state and pool.

| Append lengths | Split | Inline |
| --- | ---: | ---: |
| 660 | 2.735 | 1.471 |
| 660, 701 | 6.408 | 3.078 |
| 650, 701, 627 | 8.122 | 4.483 |
| 660, 128, 64 | 6.285 | 2.969 |

A separate 660-token scan-only diagnostic with precomputed gates and a
simple fixed-destination copy took 1.33 vs 1.32 ms. The larger savings
appear when the runtime handles gates, packing, indexed state writes and
output assembly. The measurement does not separate those costs individually.

## End-to-end comparison

All three runs completed 189 requests and 24,192 output tokens each.

| Configuration | Approx. hit | Prefill tokens | Output tok/s | TTFT P50/P95 ms | TPOT ms | Mean session s |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Three groups | 63.65% | 501,772 | 110.49 | 1417.5 / 5354.0 | 55.54 | 106.32 |
| Two groups | 85.58% | 198,733 | 155.12 | 1080.7 / 3458.1 | 39.36 | 75.25 |
| Two groups + inline | 86.33% | 189,739 | 164.05 | 910.5 / 2324.5 | 38.38 | 71.10 |

Prefill tokens sum the server's rank-zero `#new-token` counters in the
measurement window, excluding warmup and the connection probe. They include
new text and recomputation. Session time runs from the first request's
start through the last response, grouped by initial user message. Across
173 follow-up requests, nearest-rank P95 TTFT was 5.264, 2.994 and 2.172 s.

Packing reduced prefill volume by 60.4%. Full 2,048-token batches fell from
123 to 21. Multi-request batches remained common (66 of 331 vs 68 of 127),
so the checkpoint packing and merging cost still matters after fixing capacity.
Inline writes improved observed throughput by another 5.8% and reduced P95
TTFT by 32.8% relative to the two-group run. Combined throughput rose 48.5%
over the three-group baseline.

These are single sequential runs on a shared host. Closed-loop histories,
batching and cache hits changed. Input totals were 1,380,360, 1,378,634 and
1,387,944 tokens. The inline run also processed 4.5% fewer prefill tokens
than the two-group control. Only the layer comparison isolates the scan
change. All runs retained warmup cache entries because the servicer could
not flush them. The first 129-token warmup took 3.17 s with inline writes
vs 0.23 s in the two-group control, consistent with a cold compilation cost.
Serving metrics exclude warmup.
