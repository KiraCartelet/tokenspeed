# Prompt lookup for hybrid models on SWE-Smith

With eight concurrent sessions, **prompt lookup and the hybrid verification
changes together** raised output throughput by **46.6% on Qwen3.5-4B** and
**22.8% on Qwen3.5-27B**. The [controlled replays](#attribution) show how
the two components interact. History proposals reduce the number of
verification steps. The convolution layout and tile size affect the cost
of each step. Greedy outputs can change. See [Output checks](#output-checks)
before enabling lookup.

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

In the original four-position measurements below, GDN scratch held five
rows per capacity slot and layer, including the initial state. With BF16 convolution, FP32 SSM
storage and eight slots this is about 983 MiB per rank on 4B and 2,936 MiB
on 27B, before allocator overhead. The recipe accounts for this workspace
even when there are no draft layers. History adds four bytes per token
of capacity per request slot. A fixed device-memory budget can therefore
leave less room for KV. The tight token cap was held constant here.
See [verification workspace](#verification-workspace) for the current Ascend layout.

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

## Attribution

### Full SWE-Smith replays

We repeated the comparison at `2afe1ddd` with the settings above. Each
row compares runs on one pair of Ascend chips. Each run completed 189
requests and generated 24,192 tokens. A step below counts one request
advancing through decode or verification. A batched forward can advance
several requests. The first token comes from prefill, leaving 24,003
tokens to generate in decode.

| Model and pair | Change | Output tok/s | Gain | Request steps | Approx. cache hit |
| --- | --- | ---: | ---: | ---: | ---: |
| 4B A | Greedy → lookup | 333.51 → 490.83 | +47.2% | 24,003 → 8,309 | 86.93% → 86.89% |
| 4B B | Greedy → lookup | 330.69 → 489.49 | +48.0% | 24,003 → 8,380 | 86.14% → 87.17% |
| 27B C | Greedy → lookup | 114.32 → 147.58 | +29.1% | 24,003 → 9,229 | 87.06% → 87.07% |
| 4B B | Repeat → lookup | 273.89 → 489.49 | +78.7% | 23,720 → 8,380 | 87.09% → 87.17% |
| 27B D | Repeat → lookup | 92.56 → 148.13 | +60.0% | 23,839 → 9,274 | 87.09% → 87.05% |

**Greedy** uses ordinary single-token decode on the same revision. The
first three rows measure the net effect of enabling the feature. Pair A
processed 179,894 uncached input tokens with greedy and 179,817 with
lookup. On C the counts were 180,163 and 179,606. The larger change in
prefix reuse on B makes A the cleaner 4B comparison.

**Repeat** runs the history search and four-position verifier with the
same KV, GDN and convolution kernels as lookup. It always proposes three
copies of the current token, the usual fallback for a missing suffix.
Greedy verification accepts any correct copies. In the diagnostic build,
`_copy_continuation` uses `best < 7 * CAP` in place of `best == 0` in
the final selection. Every score is at most `6 * CAP + CAP - 1`.
The last two rows measure the value of the selected candidates at fixed
verification width. On pair B, greedy finished in 73.16 s. Repeat took
88.33 s because it paid for four positions while advancing just 1.01
tokens per step. Lookup advanced 2.86 and finished in 49.42 s. The
percentages have different denominators.

### Convolution control

We also restored only the old `speculative_num_draft_tokens <= 1`
condition in `QwenGDNRecipe` when choosing `channels_last`. This gives
four-position verification strided convolution cache and scratch and
selects the 256-channel tile in place of the 1,024-channel tile. This
comparison includes the dependent tile selection. The recurrent kernel,
search and scratch capacity stay fixed.

| Model and pair | Proposals | Strided tok/s | Contiguous tok/s | Tokens per step, strided → contiguous |
| --- | --- | ---: | ---: | ---: |
| 4B B | Repeat | 131.44 | 273.89 | 1.01 → 1.01 |
| 4B B | Lookup | 268.31 | 489.49 | 2.94 → 2.86 |
| 27B C | Lookup | 95.84 | 147.58 | 2.61 → 2.60 |

On 4B, using history more than doubled throughput even with strided
convolution. Both strided lookup and contiguous repeat fell below greedy
on pair B (330.69 tok/s). On 27B, changing the layout barely moved
tokens per step while lifting throughput from below greedy (114.32 tok/s)
to 147.58 tok/s. These effects interact, so there is no unique percentage
of the net gain attributable to each change.
Each configuration represents one closed-loop replay on a shared host.
Earlier replies can change later prompts and scheduling.

### Fixed prompts and outputs on 4B

To hold prompts and cache hits fixed, we took turns 1, 3, 8 and 10 from
each of the 16 baseline sessions, split into two groups of eight by
first arrival. We warmed the device prefix cache with Host L2 disabled.
Every measured request reused exactly `floor((input_length - 1) / 128) * 128`
tokens. Within each layout both choices shared the same captured decode graphs.
A device scalar switched the final candidate selection between repeat
and lookup. Each batch ran twice per choice, alternating ABBA and BAAB
across batches. We divided all output tokens by total synchronous
generation time per choice.

| Verification layout | Repeat tok/s | Lookup tok/s | Batches faster with lookup |
| --- | ---: | ---: | ---: |
| Strided | 158.94 | 367.37 | 8/8 |
| Contiguous | 383.86 | 803.23 | 8/8 |

Ordinary greedy decode with the same schedule and no treatment change
gave 497.25 and 497.19 tok/s. These warm-cache rates apply only to this
diagnostic. Across layouts all 256 paired outputs and verification counts
matched. For 58 of 64 distinct prompts, repeat and lookup produced the
same 128 tokens. Lookup matched ordinary greedy output on 43 of 64.

We then held **both the input and the output token IDs** fixed. An
independent replay proposed from the accepted prefix only, scored the
three proposals against the recorded continuation and advanced by the
matching prefix plus one. Its step counts matched every measured
verification request under both layouts. Replaying each of the 64
ordinary greedy outputs once required 7,989 steps with repeat and 2,978
with lookup (−62.7%). The reduction was 50.2% on the 16 first turns and
67.0% on the 48 follow-ups. This isolates the reduction in work on
identical text. It does not measure wall time or establish output parity.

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

## Verification workspace

On the same SWE-Smith replay, four-position verification at `2a58d089`
already includes prompt lookup, channel-contiguous convolution, two GDN
groups, graph decode, TP2 and tight Host L2. With that baseline, **4B
gains 8.3% at unchanged width**. Eight positions trade higher throughput
for higher TTFT. **27B gains 18.2% with the opt-in block solve**.

The earlier run on 4B spent about 25 s in append batches and 25 s in
decode. These are dispatch intervals between successive forward calls
after warmup. They include host and scheduling time. With roughly 87%
of input tokens already cached, there are two substantial costs left.
Verification writes states for candidates that may be rejected, and a
turn still needs a scan of the newly appended text.

### Keep only the states that verification can publish

The Ascend recurrence reads the committed FP32 page in place. Its original
FP32 update already rounded to BF16 before the next token. Store that
rounded value for each prefix. After sampling, expand only the accepted
row into the FP32 destination page. Convolution keeps its own seed row.
For request `r`, width `T` and accepted length `a`, convolution selects
`r * (T + 1) + a` and recurrence selects `r * T + a - 1`. KV advances by
the same length. Neither cache precision nor Host L2 transfer format changes.

| Per rank at eight slots, MiB | Original T=4 | New T=4 | Original T=8 | New T=8 |
| --- | ---: | ---: | ---: | ---: |
| 4B | 982.5 | 406.5 | 1768.5 | 808.5 |
| 27B | 2936.25 | 1208.25 | 5285.25 | 2405.25 |

These are payload sizes from the allocation recipe. Multiply layers and
slots by `(T + 1) * conv_bytes + T * elements_per_state * 2` for the new
layout. The original reserves `(T + 1)` FP32 states. Eight positions fit
inside the previous four-position budget. A fixed token cap prevents the
freed space from automatically becoming additional KV pages.

The history kernel checks positions 0–7 separately. It can then read six
shifted contiguous ranges without clamping every lane. The longest 2–7
token match and most recent tie break stay unchanged.

For attribution we replayed 64 fixed 4B prompts from turns 1, 3, 8 and 10
of 16 sessions in batches of eight, with warm device prefixes and Host L2
disabled. At width eight, original, state-only and state plus lookup runs
took 10.414, 9.611 and 9.288 s (786.62, 852.34 and 882.03 tok/s).
All input digests, cached lengths, 2,145 request-level verification steps
and 8,192 output token IDs matched. This comparison holds width constant.
It does not establish equality across widths or prefill algorithms.

### Checkpoint-aligned block solve

The optional Ascend kernel processes one 512–2048 token append with eight
local Q/K heads and 24 value heads, each 128 elements wide. It requires
BF16 inputs, Q/K normalization and FP32 matmul with HF32 disabled. Other
cases keep the sequential scan. On a 40-vector-core device the sequential 27B tile
layout has 48 work items per token, compared with 32 for 4B.

Let `s_i` be the cumulative log decay in a block. For all positions in a
64-token block, the delta vectors solve a unit lower triangular system.
Its strict lower entries are `beta_i * exp(s_i - s_j) * dot(k_i, k_j)`
for `j < i`. Solve for the input and incoming-state terms together.
Only the carry between blocks is sequential. Up to 63 leading identity
updates align the requested checkpoint to a block edge without reading
the split back on the host. The final partial block also uses identity
updates, so it leaves the live state at the last real token.

The inverse starts with 2×2 diagonal blocks. For each adjacent pair with
diagonal inverses A and D and lower-left coupling −X, the missing inverse
block is D X A. Five merges cover 64 positions. A prototype based on
powers of the entire lower triangle overflowed on repeated keys. Both
models then emitted repeated punctuation. Those runs are excluded.
Regression tests cover that input, a split at token 513, the continuation
and untouched pool pages.

On one rank the 24-head block solve took about 1.5 ms for 674 tokens
and 3.0 ms for 2,048 tokens. The sequential scan took 2.8 and 8.5 ms.
The corresponding temporary allocations peaked at about 97 and 262 MiB
above the input allocation in the isolated block test. Peak allocator
usage in the server can differ. On 4B the 674-token case slowed from
1.41 to 1.57 ms. Enabling blocks only for long 4B appends measured
550.22 tok/s, inside the range of the two sequential runs. We therefore
keep 4B on the sequential scan.

The block solve changes floating-point order. Across 140 comparisons
using actual 4B layer inputs, the stable prototype's maximum absolute
differences were 0.0078125 for BF16 outputs and 0.0000496 for FP32 state.

For a separate 27B check, we replayed the same 16 first-turn inputs in
two groups of eight with prefix caching disabled. Each prompt had
4,000–4,002 tokens and each answer had 128. We alternated the order of
the two solves between groups, holding eight-position verification fixed.
The first generated token agreed on 16/16 prompts. Only 7/16 complete
answers agreed, with the earliest difference at token 18. These results
do not establish quality equivalence. Use the default sequential scan
when exact replay is required.

### Closed-loop results

Each row has 16 sessions, 189 successful requests and 24,192 output
tokens. The two models used separate fixed chip pairs. The same pair is
used within each model below. Width includes the root. Steps sum the
request-level verification counts. The repeat uses the public lookup8
layout. All rows include greedy target verification and Host L2.

| Model | State and lookup | Width | Prefill | Steps | Output tok/s | TTFT P50 / P95 ms | TPOT ms | Hit |
| --- | --- | ---: | --- | ---: | ---: | ---: | ---: | ---: |
| 4B | Original | 4 | Sequential | 8,419 | 480.29 | 176.0 / 550.3 | 12.94 | 87.00% |
| 4B | Original | 8 | Sequential | 5,963 | 500.65 | 234.0 / 635.3 | 11.69 | 86.96% |
| 4B | New | 4 | Sequential | 8,183 | 520.33 | 173.2 / 546.4 | 11.80 | 86.95% |
| 4B | New | 8 | Sequential | 5,743 | 554.69 | 208.5 / 748.4 | 10.91 | 87.08% |
| 4B | New, repeat | 8 | Sequential | 5,515 | 546.11 | 225.5 / 620.9 | 10.54 | 86.79% |
| 27B | Original | 4 | Sequential | 9,255 | 149.23 | 512.1 / 2363.0 | 40.29 | 87.03% |
| 27B | Original | 8 | Sequential | 7,436 | 143.19 | 686.8 / 2347.0 | 40.06 | 86.98% |
| 27B | New | 8 | Sequential | 6,972 | 162.34 | 530.0 / 2188.2 | 37.49 | 87.02% |
| 27B | New | 8 | Block | 7,259 | 176.46 | 515.4 / 1457.7 | 34.22 | 87.03% |

On 27B the block solve improves throughput by 8.7% over the new
eight-position sequential run despite more verification steps. The
follow-up TTFT P95 went from 1,038 to 1,144 ms even as overall P95 fell.
On another pair, running the stable prototype first and sequential
second gave 178.25 and 157.64 tok/s (+13.1%). The number of uncached
tokens also changed (179,800 vs 183,449). The client appends actual
model replies to later requests. Scheduling, accepted lengths and input
text can change. These short runs do not measure tool accuracy or delays. The workload
uses the same model revisions and tokenizer templates throughout.

To reproduce with the matching model revision and local assets, run
from the same benchmark directory. The kernel override is opt-in for
the 27B experiment. The four-position layout keeps its original flags. The measurements
precede the final changes to buffer lifetimes and null-page checks.

```bash
export SMG_TOKENSPEED_SERVICER_WARMUP=fast
bash agentic_bench.sh --c8-only attn_tp2_graph_lookup_tightl2 attn_tp2_graph_lookup8_tightl2
TOKENSPEED_KERNEL_OVERRIDE_ATTENTION_GDN_CHUNK_PREFILL=ascend_gdn_block_prefill \
  bash agentic_bench.sh --c8-only attn_tp2_graph_lookup8_tightl2
```
