# Prompt lookup for hybrid models on SWE-Smith

With eight concurrent sessions, request-local prompt lookup raised output
throughput by **46.6% on Qwen3.5-4B** and **22.8% on Qwen3.5-27B**. Greedy
output can differ from ordinary decode. See [Output checks](#output-checks)
before enabling it.

## What the workload suggested

A prefix hit recovers both KV and a GDN checkpoint. It still leaves a
target forward for every generated token. On this workload many later
turns repeat paths, tool syntax, code and previous replies. Those spans
can occur anywhere in the request, including after the first mismatch
that ended prefix reuse.

An offline diagnostic reconstructed replies from the 173 follow-up
prompts and retokenized them. Looking up a suffix of 12, 8, 5, 3 or 2
tokens in the preceding text suggested 2.76 tokens per four-position
window on 4B and 2.54 on 27B. These are retrospective estimates. The
serving implementation reads only the current request through its
accepted position.

## How it works

1. On a prefix hit the existing request-history mechanism seeds the slot
   with the skipped tokens. Append every prefill chunk and only the accepted
   inputs from verification. The bonus token starts the next window.
2. Search the row in parallel on device. The longest matching suffix of
   two through seven tokens wins, with ties going to the latest occurrence.
   Propose the three tokens that followed it. An overlapping match repeats
   its known period. With no match, repeat the root as a fallback.
3. Run one target forward with the root and proposals. Paged attention
   applies a right-aligned causal mask. Each GDN tile loads the initial
   state once, runs all four steps and writes a rounded state per position.
   Convolution windows use the same physical channel order as their cache pages.
4. Greedy verification keeps the matching prefix and one target prediction.
   The existing scheduler advances the KV frontier and selects the convolution
   and recurrent rows for that same length. Rejected suffixes cannot become
   lookup history. There is no draft model or cross-request search.

For a width of four, GDN scratch holds five rows per active capacity slot
and layer, including the initial state. With BF16 convolution, FP32 SSM
storage and eight slots this is about 983 MiB per rank on 4B and 2,936 MiB
on 27B, before allocator overhead. The recipe accounts for this workspace
even when there are no draft layers. History adds four bytes per token
of capacity per request slot. A fixed device-memory budget can therefore
leave less room for KV. The tight token cap was held constant here.

## End-to-end comparison

The incremental baseline is `cc5b2d28`. It includes the earlier GDN
layout and operator work. Baseline and final runs used the same pair of
Ascend chips for each model, TP2, BF16, greedy sampling, decode graphs,
tight Host L2 and SWE-Smith sessions 16 through 31. Each run completed
189 requests with 128 output tokens each, totaling 24,192 output tokens.

| Model and run | Output tok/s | TTFT P50 ms | TTFT P95 ms | TPOT ms | Approx. cache hit | Mean session s |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 4B baseline | 338.11 | 489.2 | 1570.3 | 18.23 | 86.94% | 34.28 |
| 4B lookup | 495.82 | 166.4 | 548.9 | 12.78 | 87.05% | 22.50 |
| 27B baseline | 115.94 | 1178.7 | 3241.4 | 54.66 | 87.01% | 100.58 |
| 27B lookup | 142.40 | 497.9 | 2257.6 | 41.93 | 87.04% | 74.29 |

| Model and run | First turn P50 ms | Follow-up P50 ms | Follow-up P95 ms | Tokens per verification |
| --- | ---: | ---: | ---: | ---: |
| 4B baseline | 1190 | 484 | 982 | 1.00 |
| 4B lookup | 589 | 161 | 315 | 2.86 |
| 27B baseline | 3237 | 1010 | 2501 | 1.00 |
| 27B lookup | 3214 | 494 | 1010 | 2.52 |

The latency split uses time to first token for 16 first turns and 173
follow-ups. The verification ratio divides the 127 decode tokens per
request by the total number of request verification steps, aggregated over
all measured requests. It excludes warm-up and health checks. Median
follow-up TTFT includes queuing behind other sessions. Reducing their
decode work can shorten the wait for the next prefill. The benchmark
has no external tool execution delay.

Repeat runs of the final code on other chip pairs gave 481.89 and
149.37 output tokens/s on 4B and 27B respectively. These are individual
closed-loop replays on a shared host. Earlier generated replies become
later prompt text, so the branches need not have identical input tokens.

## Why the GDN layout matters

| Diagnostic build | 4B tok/s | 27B tok/s |
| --- | ---: | ---: |
| Chain verification with strided convolution scratch and serial search per row | 255.76 | 89.14 |
| Channel-contiguous cache and scratch with wider convolution tiles | 408.18 | 141.31 |
| Parallel search and wider recurrent tiles on 4B, final integration | 495.82 | 142.40 |

The first build verified multiple tokens but lost throughput on both
models. A four-step batch-eight NPU trace on 4B showed 29.64 ms per
forward in convolution updates. Matching scratch to cache layout and using
wide channel tiles reduced that to 0.25 ms. In the next trace, widening
the 4B recurrent tile reduced the GDN kernel sum from 4.81 to 2.36 ms.
These are rank-zero device kernel sums from separate synchronized
decode traces with Host L2 disabled. The diagnostic builds ran on
different chip pairs. Small end-to-end differences between them are
sensitive to the machine and session order.

## Output checks

The Ascend unit tests compare every intermediate GDN state and output
with four successive single-token updates, including padding and packed
projections. They match exactly. A separate paged attention check compares
each position with single-query attention across a page boundary.

A fixed-input diagnostic used three turns each from ten sessions, 128
output tokens per turn and Host L2 disabled. All 30 prefix hit lengths
matched ordinary decode on each model. The complete output token sequences
matched on 21/30 requests for 4B and 23/30 for 27B. With the same
four-position forward forced to advance only one token, agreement with
normal lookup was 28/30 and 25/30. All differences in this control were
in the concurrently scheduled group. Changing the query shape, arithmetic
and batch composition can affect greedy decisions. This experiment does
not isolate the cause of every mismatch or measure tool execution accuracy.
Keep lookup opt-in when exact replay matters.

Low repetition can leave only the root accepted while paying the full
verification cost. The results cover this SWE-Smith replay only.

## Reproduction

Use the [same assets and revisions](GDN_CONV.md#reproduction) and two
visible Ascend chips. Run from the model's `tokenspeed` benchmark directory.

```bash
export SMG_TOKENSPEED_SERVICER_WARMUP=fast
bash agentic_bench.sh --c8-only attn_tp2_graph_tightl2 attn_tp2_graph_lookup_tightl2
```

The lookup layout adds `--speculative-algorithm PROMPT_LOOKUP`,
`--speculative-num-steps 3` and `--speculative-num-draft-tokens 4`.
It uses the harness's existing greedy sampling backend. Do not supply a
draft checkpoint. Compare the per-layout entries in `summary.csv` and
`turns.csv`. Use the last 189 completed chat requests in the server log
for verification counts. Divide 127 by each logged `Accept_num_tokens_avg`
and round to recover the number of verification steps for that request.
