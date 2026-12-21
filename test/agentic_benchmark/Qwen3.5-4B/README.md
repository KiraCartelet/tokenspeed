# Qwen3.5-4B agentic baseline on Ascend

Baseline for multi-turn agent serving of
[Qwen/Qwen3.5-4B](https://huggingface.co/Qwen/Qwen3.5-4B) on two Ascend 910C
chips (TP=2). The server uses the eager BF16 path validated in
`examples/homework1`–`homework4`, so results compare with those numbers.

## Workload

The CI SWE-Smith conversations (`lightseekorg/agentic-dataset`, the same
revision as the other agentic benchmarks) are retokenized with the Qwen3.5
tokenizer by the Qwen3.8 benchmark's `build_dataset.py`. Conversation order and
turn counts (10–15) are kept. Budgets are scaled down for NPU prefill speed;
all of them live in `tokenspeed/model_config.sh`:

| Setting | Value |
| --- | --- |
| First prompt, chat template included | 4,000 tokens |
| Growth per later turn | at most 512 tokens |
| Output per turn | 128 tokens, `ignore_eos=true` |
| Thinking | off (`chat_template_kwargs.enable_thinking=false`) |

EvalScope `--multi-turn` replays each conversation closed-loop: every turn
resends the full history plus the real generated replies, so prompts grow to
roughly 13K tokens and each turn shares its prefix with the previous one. There
is no tool latency between turns.

The reusable prefix of a turn ends 4 tokens before the previous prompt ends:
the generation prompt carries an empty `<think>\n\n</think>\n\n` block that
the history rendering drops. Qwen3.5 resumes only from a 128-aligned GDN state
checkpoint at the end of the previous prompt, so a prompt that ends fewer than 4
tokens past a multiple of 128 is not reused at all. The first-turn budget avoids
that alignment; in other turns it remains, as in real traffic.

| Phase | Concurrency | Conversations | Dataset offset |
| --- | --- | --- | --- |
| Warmup | 2 | 2 | 68 |
| Benchmark | 1 / 2 / 4 / 8 | 4 / 4 / 8 / 16 | 0 / 4 / 8 / 16 |

## Server

`tokenspeed/configs/serve_engine.sh TP EXECUTION MAX_TOTAL_TOKENS MAX_NUM_SEQS HOST_CACHE PORT` launches
`python3 -m tokenspeed.cli serve` with: BF16, `mha` attention, greedy
sampling, EXECUTION `eager` (no graphs) or `graph` (decode replays NPU graphs
captured for batch sizes 1, 2, 4 and 8, padding the others; prefill stays
eager), 2,048-token chunked prefill,
128-token prefix granularity, device prefix cache on, Host KVStore `off` or `on`
(twice the Device pool, direct IO), MAX_NUM_SEQS sequences and a 16,384-token
model length. The gateway health probe timeout
is raised to 300 s: a 2,048-token prefill step takes about 30 s on this path,
and the default 5 s probe would mark the only worker unhealthy mid-sweep.

Profiles (`tokenspeed/profiles.sh`) select the cache pool, sequence limit, Host
cache and client pacing. The pool is cut into 1,024-token LCM blocks; besides
KV, each running request and each cached prefix boundary holds whole blocks for
the GDN recurrent state of the 24 linear attention layers, so capacity is
smaller than the token count suggests. With this TP=2 BF16 model and FP32
recurrent state, one checkpoint uses two 16 MiB parents per rank. Each
parent holds 12 layers. The earlier three-group layout required 48 MiB
per checkpoint. Both layouts pack eight KV pages per parent.

| Profile | Tokens (blocks) | Max seqs | Host cache | Turn gap | Purpose |
| --- | --- | --- | --- | --- | --- |
| `ample` | 524,288 (512) | 8 | off | none | All 8 concurrent conversations and their prefixes stay resident |
| `tight` | 131,072 (128) | 8 | off | none | Concurrency 8 evicts and recomputes prefixes |
| `tightl2` (E1) | 131,072 (128) | 8 | on | none | Evicted prefixes reload from Host L2 instead of recomputing |
| `tightseq6` (E2) | 131,072 (128) | 6 | off | none | Capping admission keeps the resident conversations' prefixes |
| `tight192` (E3) | 196,608 (192) | 8 | off | none | Locates the capacity cliff between 128 and 512 blocks |
| `tightjitter` (E4) | 131,072 (128) | 8 | off | Exp(mean 1 s) | Desynchronized turns, as tool latency would make them |
| `amplejitter` (E4) | 524,288 (512) | 8 | off | Exp(mean 1 s) | No-eviction reference for `tightjitter` |

The turn gap is EvalScope's `--rate 1`: each conversation sleeps an exponential
gap of mean 1 s before every turn (NumPy seeded, so runs repeat the same gaps).
The gap is outside each request's latency but inside the test duration, so
compare jitter runs on latency and cache hit and with `amplejitter`, not with
gap-free throughput.

The pool size is per engine. Two layouts use the same two chips:

| Layout | Launcher | Shape |
| --- | --- | --- |
| `attn_tp2` | `configs/attn_tp2.sh MAX_TOTAL_TOKENS MAX_NUM_SEQS HOST_CACHE` | One eager TP=2 engine on `QWEN_PORT` (the baseline) |
| `attn_tp2_graph` | `configs/attn_tp2_graph.sh MAX_TOTAL_TOKENS MAX_NUM_SEQS HOST_CACHE` | The same engine with decode NPU graphs |
| `attn_tp2_graph_lookup` | `configs/attn_tp2_graph.sh MAX_TOTAL_TOKENS MAX_NUM_SEQS HOST_CACHE --speculative-algorithm PROMPT_LOOKUP --speculative-num-steps 3 --speculative-num-draft-tokens 4` | [Request-local prompt lookup](PROMPT_LOOKUP.md) with greedy target verification. |
| `attn_tp2_graph_lookup8` | `configs/attn_tp2_graph.sh MAX_TOTAL_TOKENS MAX_NUM_SEQS HOST_CACHE --speculative-algorithm PROMPT_LOOKUP --speculative-num-steps 7 --speculative-num-draft-tokens 8` | [Eight-position verification](PROMPT_LOOKUP.md#verification-workspace) with the same history policy. |
| `attn_tp2_graph_mixed` | `configs/attn_tp2_graph.sh MAX_TOTAL_TOKENS MAX_NUM_SEQS HOST_CACHE --enable-mixed-batch` | Experimental mixed prefill/decode, graph replay only for pure decode |
| `dp2_tp1` | `configs/dp2_tp1.sh MAX_TOTAL_TOKENS MAX_NUM_SEQS HOST_CACHE LOG_PREFIX` | Two eager TP=1 engines on `QWEN_PORT` + 10 and + 20, one per chip, behind an smg router on `QWEN_PORT` |

The `dp2_tp1` router uses the `cache_aware` policy. The engines publish no KV
events for a hybrid model, so the router routes by a text radix tree of its own
routing history: a later turn matches its conversation's earlier prompt and
stays on that replica, which holds its prefix cache; a new conversation goes to
the less loaded replica. The placement TTL (3,600 s) outlasts the gap between
turns. Each replica holds its own copy of the weights and a full-width cache
(each block takes twice the bytes of a TP=2 rank's), and serves about half of
the conversations, so `tight` presses a replica less than the TP=2 engine.
The router adds an HTTP hop in front of each engine's own gateway.

## Run

The benchmark starts its own server on port 8000. If that port is in use,
set `QWEN_PORT` to a free port for the launcher; the readiness probe and
EvalScope client use the same port.

Activate the TokenSpeed NPU environment and pick two free chips of one card
(the host is shared; check `npu-smi info` first). A TP=2 engine refuses to start when
one chip has less than 90% of the other's free memory; before each TP=2 config
`check_chip_memory.py` waits up to 120 s for the two chips to balance (within
92%) and otherwise stops with each chip's free memory:

```bash
export ASCEND_RT_VISIBLE_DEVICES=0,1
bash test/agentic_benchmark/Qwen3.5-4B/tokenspeed/prepare.sh       # network, no NPU
bash test/agentic_benchmark/Qwen3.5-4B/tokenspeed/agentic_bench.sh attn_tp2_ample dp2_tp1_ample
```

Configs are `<layout>_<profile>`, e.g. `attn_tp2_ample`,
`attn_tp2_graph_ample` or `dp2_tp1_tight`. A leading `--c8-only` replays only
concurrency 8 on conversations 16–31, the same conversations as the full
sweep's concurrency-8 level, so its results compare with that row.

### Cache experiments E1–E4

At concurrency 8, E1–E4 vary one setting of `attn_tp2_tight` at a time.
Compare runs with the same state layout, warm-up setting and scheduler.
The server log's `Cache profile` line lists the active groups.

```bash
bash test/agentic_benchmark/Qwen3.5-4B/tokenspeed/agentic_bench.sh --c8-only \
    attn_tp2_tight attn_tp2_tightl2 attn_tp2_tightseq6 attn_tp2_tight192 \
    attn_tp2_tightjitter attn_tp2_amplejitter
```

Each config restarts the server, so a run includes one servicer warm-up per
config. `configs.txt` in the output directory records each config's settings.

`tokenspeed/compare_execution.py` checks that graph decode generates the same
greedy tokens as eager: run it once per `--execution` with the same
`--scheduling separate` or `--scheduling mixed` and prompts and
compare the two outputs (batch sizes 1, 3, 4, 5 and 8 cover captured and padded
replays).

### Mixed scheduling smoke test

The non-speculative MHA path shares one model forward, not one attention
kernel. The prologue writes both spans. MHA runs prefill on the leading
tokens and paged decode on the trailing one-token requests, avoiding padding
each decode query to the longest prompt. GDN uses its existing variable-length
scan for both. A mixed step still takes prefill time; a speedup is not guaranteed.

After preparation, from the repository root with two free chips selected:

```bash
source test/agentic_benchmark/Qwen3.5-4B/tokenspeed/model_config.sh
QWEN_EXPECTED_CHIPS=2
source "$QWEN_BENCH_DIR/npu_env.sh"
mkdir -p "$QWEN_BENCH_DIR/outputs"
out=$(mktemp -d "$QWEN_BENCH_DIR/outputs/mixed_check_XXXXXX")
echo "$out"
for mode in eager graph; do
  python "$QWEN_BENCH_DIR/compare_execution.py" --tp 2 --execution "$mode" \
    --scheduling mixed --model "$QWEN_MODEL_ID" --revision "$QWEN_MODEL_REVISION" \
    --tokenizer "$QWEN_TOKENIZER_PATH" --dataset "$QWEN_BENCH_DIR/data/agentic_dataset.json" \
    --max-model-len "$QWEN_MAX_MODEL_LEN" --max-total-tokens "$QWEN_AMPLE_TOTAL_TOKENS" \
    --prompt-tokens 1024 --new-tokens 64 --output "$out/$mode.json" \
    > "$out/$mode.log" 2>&1 || break
done
grep -m1 -F 'Mix batch.' "$out/eager.log" &&
grep -m1 -F 'Mix batch.' "$out/graph.log" &&
cmp "$out/eager.json" "$out/graph.json"
```

Require actual `Mix batch.` dispatches in both logs and investigate any
divergence before benchmarking. This cold check does not test prefix reuse.
For the multi-turn comparison run `bash "$QWEN_BENCH_DIR/agentic_bench.sh"
attn_tp2_graph_ample attn_tp2_graph_mixed_ample`. Both use a 2,048-token
budget. Check for mixed rounds during measured traffic, not just warmup.

`prepare.sh` installs EvalScope into `tokenspeed/.venv-evalscope`, downloads the
dataset, weights and tokenizer, and builds `tokenspeed/data/agentic_dataset.json`.
`agentic_bench.sh` reruns it (cached), then per config starts the server, waits
for `/readiness`, runs `run_benchmark.sh`, and stops the server. For `dp2_tp1`
it also appends to `routing.csv` how many requests each replica finished
(EvalScope warmup included).

To replay against a server you started yourself with `configs/attn_tp2.sh`:

```bash
BENCH_DIR="$PWD/test/agentic_benchmark/Qwen3.5-4B/tokenspeed"
SWEEP_DIR=$(mktemp -d "$BENCH_DIR/outputs/manual_XXXXXX")
bash "$BENCH_DIR/run_benchmark.sh" "$BENCH_DIR/.venv-evalscope/bin/evalscope" \
    "$BENCH_DIR/data/agentic_dataset.json" "$SWEEP_DIR" attn_tp2_ample full none
python3 "$BENCH_DIR/collect_outputs.py" "$SWEEP_DIR" \
    --configs attn_tp2_ample --expected-concurrencies 1 2 4 8
```

## Results

Outputs go to `tokenspeed/outputs/<UTC timestamp>_<suffix>/`: per-config server
(router), engine (`dp2_tp1`), warmup and benchmark logs, EvalScope JSON/SQLite
artifacts, `summary.csv`, `turns.csv` and, for `dp2_tp1`, `routing.csv`. Failed requests or a missing concurrency fail the collection.

| `summary.csv` column | Definition |
| --- | --- |
| `Requests` | Successful turn requests |
| `TTFT P50/P95 (ms)` | Nearest-rank percentiles over all turns |
| `TPOT (ms)`, `Latency (tps/user)` | EvalScope TPOT and `1000 / TPOT` |
| `Output (tok/s)` | EvalScope output throughput |
| `Throughput (tps/chip)` | EvalScope total (input + output) throughput / 2 |
| `Approx Cache Hit` | EvalScope `KV Cache Hit Rate (%)` |

`turns.csv` breaks TTFT down by turn index (1 + assistant replies in the
history) with the mean prompt length, showing how latency grows with context.

## TP communication profile

`tokenspeed/profile_tp.sh TP EXECUTION` measures how much of a forward TP=2 spends on
collectives, to decide between TP=2 and two TP=1 replicas. It runs an
in-process engine with the server settings above (stop the benchmark server
first) and captures, with torch_npu's profiler at Level1:

| Scenario | Forwards captured |
| --- | --- |
| `prefill_append` | 1: ~680 new tokens on a cached ~4.6K-token prefix (a turn-3 prefill) |
| `decode_bs1` | 8 decode steps, 1 conversation of ~4.6K tokens |
| `decode_bs4` | 8 decode steps, 4 conversations of ~4.6K tokens |

Every shape is warmed on other conversations first. Each captured forward is
synchronized and recorded as one profiler step, so host and device work do not
overlap across steps; the numbers are an accounting, not latency measurements.
`profile_tp.py --include-cold-prefill` adds one full 2,048-token chunk (a large
trace on the current per-token GDN prefill).

```bash
export ASCEND_RT_VISIBLE_DEVICES=0,1
bash test/agentic_benchmark/Qwen3.5-4B/tokenspeed/profile_tp.sh 2 eager
bash test/agentic_benchmark/Qwen3.5-4B/tokenspeed/profile_tp.sh 2 graph
export ASCEND_RT_VISIBLE_DEVICES=0      # TP=1 reference on one chip
bash test/agentic_benchmark/Qwen3.5-4B/tokenspeed/profile_tp.sh 1 eager
```

Traces go to `tokenspeed/outputs/tp_profile_tp<TP>_<EXECUTION>_<UTC time>/`, unparsed;
`summarize_tp_profile.py` parses them once and writes `summary.json` and
`summary.md` there (rerun it on the directory to re-report). Per scenario and
rank it reports:

| Field | Meaning |
| --- | --- |
| device step, compute, comm, overlap, free | Ascend step trace; free is device idle waiting for the host |
| exposed comm (share) | Communication not hidden by compute, waiting included, over the device step |
| collectives/forward | HCCL calls and payload counted at the comm backend (none under graph replay, which bypasses it) |
| transfer | Per collective, the shorter of the two ranks' kernel times, summed per step |
| peer wait | Each rank's collective time beyond that transfer: waiting for a late peer |
| skew | Rank 1's collective start minus rank 0's; positive means rank 1 is late |

The decode verdict flags TP=2 when exposed communication including waiting
exceeds 20% of the device step. Compare the TP=1 run's device step and free time
to see what a replica would cost per step without collectives.

## GDN checkpoint experiment on Ascend

See the [checkpoint results](GDN_CHECKPOINT.md) for the three cache configurations.
The [GDN convolution study](GDN_CONV.md) measures channel layout, recurrent
tiling and checkpoint handling on Qwen3.5-27B and 4B.
The [hybrid attention study](HYBRID_TURNS.md) breaks down state transfers,
text positions and gating after a prefix hit.

Use the same pair of chips and the same installed scheduler for each run.
Compare the three-group recipe at `8e4e8761`, the two-group recipe at
`91682adc`, and the two-group recipe with inline checkpoint writes.
Each configuration uses the existing optimized kernels and decode graphs.
The tight pool has 128 device and 256 host parents per rank.

```bash
export SMG_TOKENSPEED_SERVICER_WARMUP=fast
bash test/agentic_benchmark/Qwen3.5-4B/tokenspeed/agentic_bench.sh \
    --c8-only attn_tp2_graph_tightl2
```

For an isolated comparison on one chip, run the following from the repository
root in the NPU environment, with one chip visible and the assets prepared.

```bash
export ASCEND_RT_VISIBLE_DEVICES=0
source test/agentic_benchmark/Qwen3.5-4B/tokenspeed/model_config.sh
QWEN_EXPECTED_CHIPS=1
source "$QWEN_BENCH_DIR/npu_env.sh"
python3 "$QWEN_BENCH_DIR/profile_gdn_checkpoint.py"
```

The probe reuses identical synthetic inputs and 16 MiB parent strides for
both implementations. It checks every output, continuation and checkpoint
against the split scan with zero tolerance. NPU events time one layer from
gating through recurrent checkpoint write and output assembly. The final
continuation scatter, convolution, TP communication and scheduling are
outside this interval. Each number is the median of eight 12-call means,
alternating execution order after warmup.
