# TokenSpeed-Kernel-NPU

TokenSpeed-Kernel-NPU contains the Ascend-specific operators used by
TokenSpeed. Keeping these implementations in a standalone package mirrors the
AMD package layout and keeps the TokenSpeed runtime vendor-neutral.

The initial Ascend path provides paged MHA, RMSNorm, Q/K RMSNorm, rotary
embedding, and the Triton-Ascend import adapter required by CANN 9.0.0.

For development from this repository:

```bash
test/ci_system/install_triton_ascend.sh
```

The validated stack is CANN 9.0.0, PyTorch 2.9.0, `torch_npu` 2.9.0.post2,
Transformers 5.12.0, Triton 3.2.0, and Triton-Ascend 3.2.1. The setup script
records every Python package mutation needed by this Ascend path, including the
`apache-tvm-ffi==0.1.13` build dependency and editable install of this package.

TokenSpeed applications should continue to import operators from
`tokenspeed-kernel`; it owns registration and dispatch to this package.

Run the operator correctness suite on a visible NPU with:

```bash
source /usr/local/Ascend/cann-9.0.0/set_env.sh
PYTHONPATH="${PWD}/python:${PWD}/tokenspeed-kernel/python:${PWD}/tokenspeed-kernel-npu/python:${PYTHONPATH:-}" \
    pytest -q tokenspeed-kernel-npu/test
```

For the complete Qwen3-0.6B launch command, ACL Graph capture sizes, serving
limits, and a request example, see the
[Ascend model recipe](../docs/recipes/models.md#qwen3-06b-on-ascend-npu).

## Qwen3.5 GDN prefill

The prefill kernel scans tokens in order on the NPU. Each Triton program
owns independent value rows of one sequence and value head. It keeps its
recurrent state in FP32 across tokens and writes a separate final state
only when requested. For the 4B TP2 head geometry, a tile covers 64 value
rows, sharing the same Q/K and gate loads without changing reduction order.
Packed sequence bounds stay on device. This needs no
`aclnnChunkGatedDeltaRule` and does not change decode or checkpoint placement.

Before timing it, use one visible chip and run
`python -m pytest -q tokenspeed-kernel-npu/test/test_hw1_validation.py -k 'gdn and (prefill or packed)'`
with the source paths and CANN environment above. This compares outputs and
final states against CPU FP32, including a resumed turn with the TP2 head
layout.

For end-to-end A/B, run the [4B agentic sweep](../test/agentic_benchmark/Qwen3.5-4B/README.md)
on both revisions with the same two chips, dataset and `ample` profile. Check
request success, actual token counts, generated tokens and cache hits before
comparing first-turn and resumed-turn TTFT in `turns.csv` at each concurrency.
Measure steady-state separately from JIT warmup. Decode TPOT alone is not a
measure of prefill performance.

## Qwen3.5 full attention

For head-dimension-256 MHA prefill, equal-length packed requests
reshape directly to BSH; ragged Q/K/V share the same device padding indices.
Paged extend can also bypass packing for equal-length query chunks, regardless
of the prefix lengths or physical KV page order.

Paged target verification uses a fixed query width. The query window ends
at the current KV length, so each row can see its prefix and only its own
or earlier candidate positions. Graph replay supplies a full window length
for padding rows and the live KV lengths for other rows.

## Qwen3.5 MLP

The dense BF16 MLP uses the native `npu_swiglu` for unclamped activations;
clamped activations keep the FP32 gate and up computation.

Greedy decode writes the row argmax into the sampler's existing token buffer;
this does not change logits gathering, token broadcasts or tie handling.
TP embedding uses the portable masked row gather for plain floating-point
tables; the vocabulary partition, zero contribution for remote IDs and
subsequent collective are unchanged.

## Qwen3.5 GDN decode

Single-token decode fuses Q/K normalization, gate preparation and the recurrent
update on each tile of the indexed state page. The arithmetic uses FP32 with
BF16 normalized Q/K, beta, input state and stored next state, retaining the
previous CANN path's precision boundaries rather than promising bitwise
equivalence. A batch of one writes directly to its destination page. Larger
batches stage updated states before a scatter: even when two requests swap
pages both must read the pre-step contents.

For a verification chain the scheduler gives every prefix a separate
scratch row. A tile loads the initial recurrent state once and advances all
steps locally, rounding to BF16 between steps. The accepted position selects
both the recurrent state and the short convolution window to publish.
Scratch and cache pages share channel order so the seed and commit copies
can move complete rows. This path requires disjoint scratch destinations.

On one visible chip run `python -m pytest -q -x tokenspeed-kernel-npu/test/test_hw1_validation.py -k 'gdn_decode or gdn_verify or paged_verify'`
in the environment above. In addition to the multi-step CPU reference, this
compares a packed TP2-shaped batch against CANN with shared reads, swapped
pages, padding and suppressed writes. For serving A/B, keep the prefill kernel,
weights, chips and `ample` workload fixed; compare TPOT and output tokens/s at
each concurrency and check generated replies, failures, cache hits and TTFT.
Exclude compilation/warmup from steady-state timing.

## Serving dependencies in a source checkout

When running TokenSpeed directly from a checkout through `PYTHONPATH`, install
the SMG serving packages explicitly. Run these commands from the repository
root with the same Python interpreter used to launch TokenSpeed:

```bash
source /usr/local/Ascend/cann-9.0.0/set_env.sh

python -m pip install \
    "tokenspeed-smg==1.11.0.post20261007" \
    "tokenspeed-smg-grpc-proto==0.4.22.post20261007" \
    "tokenspeed-smg-grpc-servicer==0.13.0.post20261007" \
    "grpcio==1.81.1" \
    "grpcio-health-checking==1.81.1" \
    "grpcio-reflection==1.81.1" \
    "protobuf>=5.26.0,<7" \
    "viztracer"
```

If the host requires an outbound HTTP proxy, configure it for the installation
without committing credentials:

```bash
export PROXY_URL="http://<username>:<password>@<proxy-host>:<port>"
export HTTP_PROXY="${PROXY_URL}"
export HTTPS_PROXY="${PROXY_URL}"
export http_proxy="${PROXY_URL}"
export https_proxy="${PROXY_URL}"
```

Verify the gRPC servicer and the source paths together:

```bash
PYTHONPATH="${PWD}/python:${PWD}/tokenspeed-kernel/python:${PWD}/tokenspeed-kernel-npu/python:${PYTHONPATH:-}" \
    python -m smg_grpc_servicer.tokenspeed --help
```
