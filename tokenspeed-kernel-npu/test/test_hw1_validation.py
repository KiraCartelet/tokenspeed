# Copyright (c) 2026 LightSeek Foundation
#
# Permission is hereby granted, free of charge, to any person obtaining a copy
# of this software and associated documentation files (the "Software"), to deal
# in the Software without restriction, including without limitation the rights
# to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
# copies of the Software, and to permit persons to whom the Software is
# furnished to do so, subject to the following conditions:
#
# The above copyright notice and this permission notice shall be included in
# all copies or substantial portions of the Software.
#
# THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
# IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
# FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
# AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
# LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
# OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
# SOFTWARE.

"""Homework NPU validation against CPU FP32 mathematical references."""

import json
import math
import unittest

import torch
import torch_npu
from tokenspeed_kernel.ops.attention._triton.prefill_state_checkpoints import (
    write_prefill_conv_checkpoints,
    write_prefill_recurrent_checkpoints,
)
from tokenspeed_kernel.ops.attention.gdn._triton.prefill_state_inputs import (
    prepare_prefill_state_inputs,
)
from tokenspeed_kernel.ops.embedding import vocab_shard_embedding
from tokenspeed_kernel.ops.sampling import argmax
from tokenspeed_kernel_npu.ops.gdn import gdn_decode, gdn_prefill
from tokenspeed_kernel_npu.ops.mha import mha_decode_with_kvcache, mha_prefill

from tokenspeed.runtime.layers.activation import SiluAndMul
from tokenspeed.runtime.layers.attention.linear.causal_conv1d import (
    causal_conv1d_update,
)


def check(actual, expected, label, *, atol, rtol):
    actual = actual.detach().cpu().float()
    expected = expected.float()
    diff = actual - expected
    print(
        json.dumps(
            {
                "case": label,
                "max_abs": diff.abs().max().item(),
                "rmse": diff.square().mean().sqrt().item(),
                "atol": atol,
                "rtol": rtol,
            }
        ),
        flush=True,
    )
    torch.testing.assert_close(actual, expected, atol=atol, rtol=rtol)


def reference(q, k, v, g, beta, initial):
    # Independent CPU implementation uses [H,K,V] matrix multiplications.
    q, k, v = q.float(), k.float(), v.float()
    q = q / (q.square().sum(-1, keepdim=True) + 1e-6).sqrt()
    k = k / (k.square().sum(-1, keepdim=True) + 1e-6).sqrt()
    state = initial.float().transpose(-1, -2).clone()
    outputs = []
    for t in range(q.shape[0]):
        state = state * g[t].float().exp()[:, None, None]
        prediction = torch.bmm(k[t, :, None, :], state).squeeze(1)
        update = beta[t].float()[:, None] * (v[t] - prediction)
        state = state + torch.bmm(k[t, :, :, None], update[:, None, :])
        outputs.append(
            torch.bmm(q[t, :, None, :], state).squeeze(1) / math.sqrt(q.shape[-1])
        )
    return torch.stack(outputs), state.transpose(-1, -2)


class HomeworkValidation(unittest.TestCase):
    def test_vocab_shard_embedding(self):
        ids = torch.tensor([[-1, 100, 103, 104], [303, 301, 300, 10000]], device="npu")
        for dtype in (torch.float32, torch.float16, torch.bfloat16):
            # Local rows 4:6 are padding, not part of the added vocabulary.
            weight = torch.randn(10, 2568, device="npu", dtype=dtype)[:, :2560]
            val = vocab_shard_embedding(weight, ids, (100, 104), 2, (300, 303))
            expected = torch.zeros_like(val)
            expected[0, 1:3] = weight[[0, 3]]
            expected[1, 1:3] = weight[[7, 6]]
            torch.testing.assert_close(val, expected, atol=0, rtol=0)

    def test_greedy_output_buffer(self):
        # Match the original backend's argmax (including ties and NaNs).
        for dtype in (torch.bfloat16, torch.float32):
            logits = torch.randn(8, 248320, device="npu", dtype=dtype)
            logits[:, 101] = logits[:, 502] = float("inf")
            logits[1, 33] = float("nan")
            expected = logits.argmax(dim=-1)
            for out_dtype in (torch.int32, torch.int64):
                buf = torch.full((10,), -9, dtype=out_dtype, device="npu")
                result = argmax(logits, out=buf[1:-1])
                self.assertEqual(result.data_ptr(), buf[1:].data_ptr())
                torch.testing.assert_close(
                    result, expected.to(out_dtype), atol=0, rtol=0
                )
                self.assertEqual(buf[0].item(), -9)
                self.assertEqual(buf[-1].item(), -9)

    def test_bf16_swiglu(self):
        for rows in (0, 1, 8, 660, 2048):
            x = torch.randn(rows, 9216, device="npu", dtype=torch.bfloat16)
            gate, up = x.float().chunk(2, dim=-1)
            expected = (torch.nn.functional.silu(gate) * up).bfloat16()
            torch.testing.assert_close(SiluAndMul()(x), expected, atol=0, rtol=0)
        x = x[:8]
        gate, up = x.float().chunk(2, dim=-1)
        expected = (
            torch.nn.functional.silu(gate.clamp_max(2)) * up.clamp(-2, 2)
        ).bfloat16()
        torch.testing.assert_close(SiluAndMul(2)(x), expected, atol=0, rtol=0)

    def setUp(self):
        torch.manual_seed(42)
        self.assertEqual(torch.npu.device_count(), 1)

    def test_gdn_prefill_reference_and_chunking(self):
        for length in (1, 4, 63, 64, 65, 129):
            with self.subTest(length=length):
                q, k, v = [torch.randn(1, length, 16, 128).bfloat16() for _ in range(3)]
                g = -torch.rand(1, length, 16) * 0.1
                beta = torch.rand(1, length, 16)
                initial = torch.randn(1, 16, 128, 128) * 0.01
                expected, final = reference(q[0], k[0], v[0], g[0], beta[0], initial[0])

                def run(start, end, state):
                    return gdn_prefill(
                        q[:, start:end].npu(),
                        k[:, start:end].npu(),
                        v[:, start:end].npu(),
                        g[:, start:end].npu(),
                        beta[:, start:end].npu(),
                        scale=None,
                        initial_state=state,
                        cu_seqlens=torch.tensor(
                            [0, end - start], dtype=torch.int32, device="npu"
                        ),
                        qk_l2norm=True,
                        output_final_state=True,
                    )

                pool = initial.npu()
                output, state = run(0, length, pool)
                check(
                    output[0], expected, f"gdn_prefill_{length}", atol=0.002, rtol=0.01
                )
                check(state[0], final, f"gdn_state_{length}", atol=0.0001, rtol=0.001)
                torch.testing.assert_close(pool.cpu(), initial, atol=0, rtol=0)
                split = length // 2
                left, saved = run(0, split, pool)
                right, saved = run(split, length, saved)
                check(
                    torch.cat([left, right], dim=1),
                    output.cpu(),
                    f"chunking_{length}",
                    atol=0.002,
                    rtol=0.01,
                )
                check(
                    saved, state.cpu(), f"chunk_state_{length}", atol=0.0001, rtol=0.001
                )

    def test_gdn_prefill_tp2_resumed_turn(self):
        # TP2 on Qwen3.5-4B: each Q/K head serves two independent value heads.
        # Use strided views to exercise callers that split a packed projection.
        n = 660
        packed = torch.randn(n, 32, 128).bfloat16()
        q, k, v = packed.split([8, 8, 16], dim=1)
        g = -torch.rand(n, 16) * 0.01
        beta = torch.rand(n, 16)
        initial = torch.randn(16, 128, 128) * 0.01
        expected, state = reference(
            q.repeat_interleave(2, dim=1),
            k.repeat_interleave(2, dim=1),
            v,
            g,
            beta,
            initial,
        )
        qq, kk, vv = packed.npu().unsqueeze(0).split([8, 8, 16], dim=2)
        out, final = gdn_prefill(
            qq,
            kk,
            vv,
            g[None].npu(),
            beta[None].npu(),
            initial_state=initial[None].npu(),
            cu_seqlens=torch.tensor([0, n], dtype=torch.int32, device="npu"),
            scale=None,
            qk_l2norm=True,
            output_final_state=True,
        )
        check(out[0], expected, "resumed_turn", atol=0.002, rtol=0.01)
        check(final[0], state, "resumed_turn_state", atol=0.0001, rtol=0.001)
        # A checkpoint boundary need not coincide with a tile or chunk size.
        checkpoint = initial[None].npu()
        parts = []
        for lo, hi in ((0, 129), (129, n)):
            part, checkpoint = gdn_prefill(
                qq[:, lo:hi],
                kk[:, lo:hi],
                vv[:, lo:hi],
                g[None, lo:hi].npu(),
                beta[None, lo:hi].npu(),
                initial_state=checkpoint,
                cu_seqlens=torch.tensor([0, hi - lo], dtype=torch.int32, device="npu"),
                scale=None,
                qk_l2norm=True,
                output_final_state=True,
            )
            parts.append(part)
        torch.testing.assert_close(torch.cat(parts, 1), out, atol=0, rtol=0)
        torch.testing.assert_close(checkpoint, final, atol=0, rtol=0)

    def test_gdn_prefill_checkpoint(self):
        for value_heads in (16, 24):
            with self.subTest(value_heads=value_heads):
                self._check_gdn_checkpoint(value_heads)

    def _check_gdn_checkpoint(self, value_heads):
        def indices(values):
            return torch.tensor(values, device="npu", dtype=torch.int32)

        pool = torch.full((5, 2, value_heads, 128, 128), -7.0, device="npu")
        initial = torch.randn(3, value_heads, 128, 128, device="npu") * 0.01
        q, k, v = (
            torch.randn(1, 348, 16 + value_heads, 128, device="npu")
            .bfloat16()
            .split([8, 8, value_heads], 2)
        )
        g = -torch.rand(1, 348, value_heads, device="npu")
        beta = torch.rand_like(g)

        def scan(start, end, state, bounds, checkpoint):
            return gdn_prefill(
                q[:, start:end],
                k[:, start:end],
                v[:, start:end],
                g[:, start:end],
                beta[:, start:end],
                initial_state=state,
                cu_seqlens=indices(bounds),
                scale=None,
                qk_l2norm=True,
                output_final_state=True,
                checkpoint=checkpoint,
            )

        bounds = [0, 151, 191, 348]
        expected = scan(0, 348, initial, bounds, None)
        actual = scan(
            0,
            348,
            initial,
            bounds,
            (indices([0, 128, 168, 296]), indices([4, -1, 2]), pool[:, 1]),
        )
        torch.testing.assert_close(actual, expected, atol=0, rtol=0)
        reference_pool = torch.full_like(pool, -7.0)
        for row, page in [(0, 4), (2, 2)]:
            start = bounds[row]
            _, state = scan(start, start + 128, initial[row : row + 1], [0, 128], None)
            reference_pool[page, 1] = state[0]
        torch.testing.assert_close(pool, reference_pool, atol=0, rtol=0)

    def test_gdn_block_prefill_repeated_keys_and_unaligned_checkpoint(self):
        from tokenspeed_kernel.ops.attention.gdn import gdn_chunk_prefill
        from tokenspeed_kernel_npu.ops._gdn_block import block_prefill

        # Nearly parallel keys make a power series for the triangular
        # inverse unstable. Include a split inside the first full block.
        tokens = 674
        heads = 24
        q = torch.randn(1, tokens, 8, 128, dtype=torch.bfloat16, device="npu")
        v = torch.randn(1, tokens, heads, 128, dtype=torch.bfloat16, device="npu")
        initial = torch.randn(1, heads, 128, 128, device="npu") * 0.01
        bounds = torch.tensor([0, tokens], dtype=torch.int32, device="npu")
        body = torch.tensor([0, 513], dtype=torch.int32, device="npu")
        page = torch.tensor([2], dtype=torch.int32, device="npu")
        gates = torch.full((1, tokens, heads), -1e-5, device="npu")
        for repeated in (True, False):
            k = torch.randn_like(q)
            if repeated:
                k = k[:, :1].expand_as(k).contiguous()
            g = gates if repeated else -torch.rand_like(gates)
            beta = torch.full_like(g, 0.97) if repeated else torch.rand_like(g)
            pool = torch.full((3, 2, heads, 128, 128), -1.0, device="npu")
            args = dict(
                scale=128**-0.5,
                initial_state=initial,
                cu_seqlens=bounds,
                output_final_state=True,
                checkpoint=(body, page, pool[:, 1]),
            )
            expected, state = gdn_prefill(q, k, v, g, beta, qk_l2norm=True, **args)
            saved = pool.clone()
            pool.fill_(-1.0)
            out, final = block_prefill(q, k, v, g, beta, **args)
            torch.testing.assert_close(out, expected, atol=0.002, rtol=0.01)
            torch.testing.assert_close(final, state, atol=0.0001, rtol=0.001)
            torch.testing.assert_close(pool, saved, atol=0.0001, rtol=0.001)

            pool.fill_(-1.0)
            selected = gdn_chunk_prefill(
                q,
                k,
                v,
                g,
                beta,
                qk_l2norm=True,
                output_h=False,
                override="ascend_gdn_block_prefill",
                **args,
            )
            torch.testing.assert_close(selected.out, out, atol=0, rtol=0)
            torch.testing.assert_close(selected.final_state, final, atol=0, rtol=0)
            torch.testing.assert_close(pool, saved, atol=0.0001, rtol=0.001)

    def test_gdn_verify_every_prefix_matches_single_steps(self):
        from tokenspeed_kernel.ops.attention.gdn import gdn_decode_mtp

        for heads, steps in ((16, 4), (16, 8), (24, 8)):
            # A padded sequence and a different read page per live sequence.
            batch = 3

            def rand(*shape):
                return torch.randn(*shape, dtype=torch.bfloat16, device="npu")

            packed = rand(batch, steps, 16 + heads, 128)
            q, k, v = packed.split([8, 8, heads], dim=2)
            a, b = rand(batch, steps, 2 * heads).chunk(2, dim=-1)
            pool = torch.randn(4 + batch * steps, heads, 128, 128, device="npu")
            reference = pool.clone()
            reads = torch.tensor([2, 0, -1], dtype=torch.int32, device="npu")
            writes = torch.arange(4, len(pool), dtype=torch.int32, device="npu").view(
                batch, steps
            )
            config = dict(
                A_log=rand(heads).float(),
                dt_bias=rand(heads),
                scale=None,
                use_qk_l2norm=True,
            )
            actual = gdn_decode_mtp(
                q,
                k,
                v,
                a=a,
                b=b,
                initial_state=pool,
                initial_state_indices=reads,
                output_state_indices=writes,
                disable_state_update=False,
                tree_ancestors=None,
                **config,
            )
            # A real page stride and FP32 values from prefill exercise the
            # direct read. A future rejected prefix must never reach the pool.
            pages = torch.stack((reference[:4], reference[:4]), dim=1)
            before = pages.clone()
            prefixes = torch.zeros(
                (batch, steps, heads, 128, 128), dtype=torch.bfloat16, device="npu"
            )
            staged = gdn_decode_mtp(
                q,
                k,
                v,
                a=a,
                b=b,
                initial_state=pages[:, 1],
                initial_state_indices=reads,
                output_state_indices=None,
                disable_state_update=True,
                intermediate_states_buffer=prefixes,
                tree_ancestors=None,
                **config,
            )
            torch.testing.assert_close(staged, actual, atol=0, rtol=0)
            torch.testing.assert_close(pages, before, atol=0, rtol=0)
            torch.testing.assert_close(
                prefixes[:-1].float(), pool[4:].view_as(prefixes)[:-1], atol=0, rtol=0
            )
            self.assertEqual(prefixes[-1].count_nonzero().item(), 0)
            expected = []
            for i in range(steps):
                at = slice(i, i + 1)
                expected.append(
                    gdn_decode(
                        q[:, at],
                        k[:, at],
                        v[:, at],
                        a=a[:, at],
                        b=b[:, at],
                        initial_state=reference,
                        initial_state_indices=reads,
                        output_state_indices=writes[:, i],
                        **config,
                    )
                )
                reads = writes[:, i].clone()
                reads[-1] = -1
            torch.testing.assert_close(
                actual, torch.cat(expected, dim=1), atol=0, rtol=0
            )
            torch.testing.assert_close(pool, reference, atol=0, rtol=0)

    def test_gdn_commit_only_accepted_prefix_per_state_group(self):
        from tokenspeed_kernel.ops.kvcache.triton import (
            commit_gdn_prefixes,
            state_verify_commit_rows,
        )

        def ids(values, dtype=torch.int32):
            return torch.tensor(values, dtype=dtype, device="npu")

        width = 8
        states = torch.randn(
            2, 4, width, 2, 128, 128, dtype=torch.bfloat16, device="npu"
        )
        pages = torch.randn(6, 3, 2, 128, 128, device="npu")
        expected = pages.cpu()
        accepted = [1, width, 3, 0]
        destinations = [[5, 3, 2, 0], [1, 2, 4, 0]]
        src, dst = torch.empty((2, 8), dtype=torch.int32, device="npu").unbind()
        state_verify_commit_rows(
            ids(accepted),
            ids(destinations),
            src,
            dst,
            verify_width=width,
            num_layers=2,
            group_indices=ids([1, 0], torch.int64),
        )
        commit_gdn_prefixes(
            ids([layer.data_ptr() for layer in states], torch.uint64),
            ids([pages[:, i].data_ptr() for i in range(2)], torch.uint64),
            src,
            dst,
            dst_row_strides=ids([pages.stride(0)] * 2, torch.int64),
            row_elements=2 * 128 * 128,
        )
        for layer in range(2):
            for request, step in enumerate(accepted[:3]):
                page = destinations[1 - layer][request]
                expected[page, layer] = states[layer, request, step - 1].cpu().float()
        torch.testing.assert_close(pages.cpu(), expected, atol=0, rtol=0)

    def test_paged_verify_is_causal_across_page_boundary(self):
        q = torch.randn(2, 4, 8, 256).bfloat16().npu()
        k, v = [torch.randn(4, 128, 2, 256).bfloat16().npu() for _ in range(2)]
        table = torch.tensor([[2, 0], [1, 3]], dtype=torch.int32, device="npu")
        lengths = torch.tensor([4, 130], dtype=torch.int32, device="npu")
        out = mha_decode_with_kvcache(
            q.flatten(0, 1), k, v, table, lengths, max_seqlen_k=256, max_seqlen_q=4
        )
        expected = torch.stack(
            [
                mha_decode_with_kvcache(
                    q[:, i], k, v, table, lengths - (3 - i), max_seqlen_k=256
                )
                for i in range(4)
            ],
            dim=1,
        )
        check(out.view_as(q), expected.cpu(), "mha_causal_verify", atol=0.02, rtol=0.02)

    def test_verified_state_copy_splits_large_ascend_grid(self):
        from tokenspeed_kernel.ops.kvcache.triton import copy_state_rows

        # Eight chunks per row and 8194 rows cross the Ascend launch limit
        # in the middle of layer two. Only two rows need real destination pages.
        width = 65536
        src = torch.arange(4 * width, dtype=torch.int32, device="npu").view(2, 2, width)
        dst = torch.zeros_like(src)

        def addresses(tensor):
            return torch.tensor(
                [layer.data_ptr() for layer in tensor], dtype=torch.uint64, device="npu"
            )

        strides = torch.full((2,), width, dtype=torch.int64, device="npu")
        reads = torch.full((8194,), -1, dtype=torch.int32, device="npu")
        writes = torch.full_like(reads, -1)
        reads[0], writes[0] = 1, 0
        reads[-1], writes[-1] = 0, 1
        copy_state_rows(
            addresses(src),
            addresses(dst),
            reads,
            writes,
            row_bytes=width * 4,
            src_row_strides=strides,
            dst_row_strides=strides,
        )
        torch.testing.assert_close(dst[0, 0], src[0, 1], atol=0, rtol=0)
        torch.testing.assert_close(dst[1, 1], src[1, 0], atol=0, rtol=0)

    def test_lookup_suffix_across_vector_boundaries(self):
        from tokenspeed_kernel.ops.sampling.prompt_lookup import prompt_lookup

        def ids(values):
            return torch.tensor(values, dtype=torch.int32, device="npu")

        # Include the last lane of the head, two block edges and a second
        # pass over the same partition. Stale tokens beyond end must lose.
        positions = [1, 6, 7, 8, 1031, 1032, 16392]
        size = 16416
        history = torch.full((len(positions), size), 41, dtype=torch.int32)
        expected = []
        for i, pos in enumerate(positions):
            history[i, pos - 1 : pos + 3] = torch.tensor([7, 9, 21, 22])
            history[i, pos + 4 : pos + 8] = torch.tensor([7, 9, 31, 32])
            expected.append([9, 21, 22])
        batch = len(positions)
        actual = prompt_lookup(
            history.npu(),
            ids([p + 3 for p in positions]),
            ids(range(batch)).long(),
            ids([1] * batch).bool(),
            ids(range(batch + 1)),
            ids([7] * batch),
            ids([9] * batch),
            ids([1] * batch),
            num_extends=batch,
            prefill_outputs=batch,
            width=3,
        )
        self.assertEqual(actual.cpu().tolist(), expected)

    def test_prompt_lookup_accepted_prefix_and_padding(self):
        from tokenspeed_kernel.ops.sampling.prompt_lookup import prompt_lookup

        def ids(values):
            return torch.tensor(values, dtype=torch.int32, device="npu")

        history = torch.full((4, 2048), -1, dtype=torch.int32, device="npu")
        # A restored prefix in slot 3. The longer match wins over the
        # later two-token suffix and neither rejected token enters history.
        history[3, :9] = ids([2, 3, 5, 6, 10, 24, 3, 5, 44])
        actual = prompt_lookup(
            history,
            ids([0, 0, 0, 9]),
            ids([1, 2, 3, 0]).long(),
            ids([1, 1, 1, 0]).bool(),
            ids([0, 3, 5, 9, 13]),
            ids([2, 3, 2, 90, 91, 2, 3, 99, 100, 11, 12, 13, 14]),
            ids([3, 3, 5, 6, 7, 9, 9, 9, 9]),
            ids([1, 0, 2, 4]),
            num_extends=2,
            prefill_outputs=1,
            width=4,
        )
        self.assertEqual(
            actual.cpu().tolist(), [[3, 2, 3, 2], [0] * 4, [5, 6, 10, 24], [0] * 4]
        )
        self.assertEqual(history[2, :3].cpu().tolist(), [90, 91, -1])
        self.assertEqual(history[3, 9:13].cpu().tolist(), [2, 3, -1, -1])
        self.assertTrue((history[0] == -1).all().item())
        # Reuse slot zero with a one-token prompt at the beginning of the slab.
        actual = prompt_lookup(
            history,
            ids([0] * 4),
            ids([0]).long(),
            ids([1]).bool(),
            ids([0, 1]),
            ids([17]),
            ids([9]),
            ids([1]),
            num_extends=1,
            prefill_outputs=1,
            width=3,
        )
        self.assertEqual(actual.cpu().tolist(), [[9, 9, 9]])

    def test_gdn_decode_multistep_and_slots(self):
        pool = (torch.randn(4, 16, 128, 128) * 0.01).npu()
        untouched = pool.cpu().clone()
        state = untouched[1].clone()
        A = torch.zeros(16)
        bias = torch.zeros(16)
        for t in range(32):
            q, k, v = [torch.randn(1, 1, 16, 128).bfloat16() for _ in range(3)]
            a = torch.full((1, 1, 16), -3.0)
            b = torch.zeros_like(a)
            g = -torch.nn.functional.softplus(a[0])
            expected, state = reference(q[0], k[0], v[0], g, b[0].sigmoid(), state)
            output = gdn_decode(
                q.npu(),
                k.npu(),
                v.npu(),
                A_log=A.npu(),
                a=a.npu(),
                dt_bias=bias.npu(),
                b=b.npu(),
                initial_state=pool,
                initial_state_indices=torch.tensor(
                    [1], device="npu", dtype=torch.int32
                ),
                output_state_indices=None,
                scale=None,
                use_qk_l2norm=True,
            )
            check(output[0], expected, f"decode_{t}", atol=0.01, rtol=0.03)
        check(pool[1], state, "decode_final_state", atol=0.03, rtol=0.05)
        torch.testing.assert_close(
            pool.cpu()[[0, 2, 3]], untouched[[0, 2, 3]], atol=0, rtol=0
        )
        before = pool.cpu().clone()
        output = gdn_decode(
            q.npu(),
            k.npu(),
            v.npu(),
            A_log=A.npu(),
            a=a.npu(),
            dt_bias=bias.npu(),
            b=b.npu(),
            initial_state=pool,
            initial_state_indices=torch.tensor([-1], device="npu", dtype=torch.int32),
            output_state_indices=None,
            scale=None,
            use_qk_l2norm=True,
        )
        self.assertEqual(output.abs().sum().item(), 0)
        torch.testing.assert_close(pool.cpu(), before, atol=0, rtol=0)

    def test_mha_256_varlen(self):
        for lengths in ([1], [33], [33, 33], [3, 5], [127, 129]):
            with self.subTest(lengths=lengths):
                total = sum(lengths)
                q = torch.randn(total, 8, 256).bfloat16()
                k, v = [torch.randn(total, 2, 256).bfloat16() for _ in range(2)]
                bounds = [0]
                expected = []
                for n in lengths:
                    start = bounds[-1]
                    qq = q[start : start + n].float().transpose(0, 1)
                    kk = (
                        k[start : start + n]
                        .float()
                        .repeat_interleave(4, 1)
                        .transpose(0, 1)
                    )
                    vv = (
                        v[start : start + n]
                        .float()
                        .repeat_interleave(4, 1)
                        .transpose(0, 1)
                    )
                    expected.append(
                        torch.nn.functional.scaled_dot_product_attention(
                            qq, kk, vv, is_causal=True
                        ).transpose(0, 1)
                    )
                    bounds.append(start + n)
                out = mha_prefill(
                    q.npu(),
                    k.npu(),
                    v.npu(),
                    torch.tensor(bounds, dtype=torch.int32, device="npu"),
                    bounds,
                    max(lengths),
                )
                check(
                    out, torch.cat(expected), f"mha256_{lengths}", atol=0.02, rtol=0.02
                )

    def test_mha_256_paged_decode(self):
        q = torch.randn(2, 8, 256).bfloat16()
        k, v = [torch.randn(4, 128, 2, 256).bfloat16() for _ in range(2)]
        table = torch.tensor([[0, 1], [2, 3]], dtype=torch.int32)
        lengths = torch.tensor([127, 129], dtype=torch.int32)
        expected = []
        for row, length in enumerate(lengths.tolist()):
            kk = (
                k[table[row].long()]
                .reshape(-1, 2, 256)[:length]
                .float()
                .repeat_interleave(4, 1)
                .transpose(0, 1)
            )
            vv = (
                v[table[row].long()]
                .reshape(-1, 2, 256)[:length]
                .float()
                .repeat_interleave(4, 1)
                .transpose(0, 1)
            )
            expected.append(
                torch.nn.functional.scaled_dot_product_attention(
                    q[row : row + 1].float().transpose(0, 1), kk, vv
                ).transpose(0, 1)
            )
        out = mha_decode_with_kvcache(
            q.npu(), k.npu(), v.npu(), table.npu(), lengths.npu(), max_seqlen_k=256
        )
        check(out, torch.cat(expected), "mha256_paged_decode", atol=0.02, rtol=0.02)

    def test_gemma_norm_leaf(self):
        from tokenspeed_kernel_npu.ops.layernorm import rmsnorm

        for rows in (1, 17, 128):
            x = torch.randn(rows, 1024).bfloat16()
            weight = (torch.randn(1024) * 0.1).bfloat16()
            effective = (weight + 1).bfloat16()
            expected = (
                x.float()
                * torch.rsqrt(x.float().square().mean(-1, keepdim=True) + 1e-6)
                * effective.float()
            )
            out = rmsnorm(x.npu(), effective.npu(), 1e-6)
            check(out, expected, f"gemma_leaf_{rows}", atol=0.03, rtol=0.02)
            residual = torch.randn_like(x)
            summed = x.float() + residual.float()
            expected = (
                summed
                * torch.rsqrt(summed.square().mean(-1, keepdim=True) + 1e-6)
                * effective.float()
            )
            out, res = rmsnorm(x.npu(), effective.npu(), 1e-6, residual=residual.npu())
            check(out, expected, f"gemma_residual_leaf_{rows}", atol=0.03, rtol=0.02)
            torch.testing.assert_close(res.cpu(), summed.bfloat16(), atol=0, rtol=0)

    def test_gdn_packed_request_isolation(self):
        lengths = [0, 3, 0, 5]
        bounds = torch.tensor([0, 0, 3, 3, 8], dtype=torch.int32, device="npu")
        q, k, v = [torch.randn(1, 8, 16, 128).bfloat16().npu() for _ in range(3)]
        g = (-torch.rand(1, 8, 16) * 0.1).npu()
        beta = torch.rand(1, 8, 16).npu()
        initial = (torch.randn(4, 16, 128, 128) * 0.01).npu()
        out, final = gdn_prefill(
            q,
            k,
            v,
            g,
            beta,
            scale=None,
            initial_state=initial,
            cu_seqlens=bounds,
            qk_l2norm=True,
            output_final_state=True,
        )
        start = 0
        for row, n in enumerate(lengths):
            if not n:
                torch.testing.assert_close(final[row], initial[row], atol=0, rtol=0)
                continue
            expected, state = reference(
                q[0, start : start + n].cpu(),
                k[0, start : start + n].cpu(),
                v[0, start : start + n].cpu(),
                g[0, start : start + n].cpu(),
                beta[0, start : start + n].cpu(),
                initial[row].cpu(),
            )
            check(
                out[0, start : start + n],
                expected,
                f"packed_request_{row}",
                atol=0.002,
                rtol=0.01,
            )
            check(final[row], state, f"packed_state_{row}", atol=0.0001, rtol=0.001)
            start += n

    def test_gdn_decode_distinct_output_slot(self):
        q, k, v = [torch.randn(1, 1, 16, 128).bfloat16().npu() for _ in range(3)]
        pool = (torch.randn(4, 16, 128, 128) * 0.01).npu()
        before = pool.cpu().clone()
        a = torch.full((1, 1, 16), -3.0, device="npu")
        b = torch.zeros_like(a)
        expected, state = reference(
            q[0].cpu(),
            k[0].cpu(),
            v[0].cpu(),
            -torch.nn.functional.softplus(a[0].cpu()),
            b[0].cpu().sigmoid(),
            before[1],
        )
        out = gdn_decode(
            q,
            k,
            v,
            A_log=torch.zeros(16, device="npu"),
            a=a,
            dt_bias=torch.zeros(16, device="npu"),
            b=b,
            initial_state=pool,
            initial_state_indices=torch.tensor([1], dtype=torch.int32, device="npu"),
            output_state_indices=torch.tensor([2], dtype=torch.int32, device="npu"),
            scale=None,
            use_qk_l2norm=True,
        )
        check(out[0], expected, "distinct_slot_output", atol=0.001, rtol=0.01)
        check(pool[2], state, "distinct_slot_state", atol=0.005, rtol=0.02)
        torch.testing.assert_close(
            pool.cpu()[[0, 1, 3]], before[[0, 1, 3]], atol=0, rtol=0
        )

    def test_gdn_decode_tp2_page_swap_and_padding(self):
        for value_heads in (16, 24):
            with self.subTest(value_heads=value_heads):
                self._check_gdn_page_swap(value_heads)

    def _check_gdn_page_swap(self, hv):
        batch, h, d = 4, 8, 128
        packed = torch.randn(batch, 1, 2 * h + hv, d).bfloat16().npu()
        q, k, v = packed.split([h, h, hv], dim=2)
        a, b = torch.randn(batch, 1, 2 * hv).bfloat16().npu().chunk(2, dim=-1)
        log_a, bias = torch.randn(2, hv).npu().unbind()
        initial = (torch.randn(4, hv, d, d) * 0.02).npu()
        reads = torch.tensor([1, 2, -1, 1], dtype=torch.int32, device="npu")
        writes = torch.tensor([2, 1, 3, -1], dtype=torch.int32, device="npu")
        # Independent oracle: run the original CANN recurrence on a dense
        # snapshot so swapping pages cannot change another sequence's input.
        scale = 0.125
        for normalize in (False, True):
            qq, kk = q[:, 0].float(), k[:, 0].float()
            if normalize:
                qq *= torch.rsqrt(qq.square().sum(-1, keepdim=True) + 1e-6)
                kk *= torch.rsqrt(kk.square().sum(-1, keepdim=True) + 1e-6)
            scratch = initial.index_select(0, reads.long().clamp_min(0)).bfloat16()
            expected = torch_npu.npu_recurrent_gated_delta_rule(
                qq.bfloat16().contiguous(),
                kk.bfloat16().contiguous(),
                v[:, 0].contiguous(),
                scratch,
                beta=b[:, 0].float().sigmoid().bfloat16().contiguous(),
                scale=scale,
                actual_seq_lengths=torch.ones_like(reads),
                ssm_state_indices=torch.arange(batch, dtype=torch.int32, device="npu"),
                num_accepted_tokens=None,
                g=(
                    -log_a.exp() * torch.nn.functional.softplus(a[:, 0].float() + bias)
                ).contiguous(),
                gk=None,
            )
            pool = initial.clone()
            actual = gdn_decode(
                q,
                k,
                v,
                A_log=log_a,
                a=a,
                dt_bias=bias,
                b=b,
                initial_state=pool,
                initial_state_indices=reads,
                output_state_indices=writes,
                scale=scale,
                use_qk_l2norm=normalize,
            )
            expected[2].zero_()
            check(
                actual[:, 0], expected.cpu(), "page_swap_output", atol=0.006, rtol=0.02
            )
            check(
                pool[1:3],
                scratch[:2].cpu().flip(0),
                "page_swap_state",
                atol=0.003,
                rtol=0.01,
            )
            torch.testing.assert_close(pool[[0, 3]], initial[[0, 3]], atol=0, rtol=0)
            self.assertEqual(actual[2].count_nonzero().item(), 0)

    def test_strided_attention_gate(self):
        from tokenspeed_kernel.ops.activation.triton import sigmoid_mul

        # Use a packed Q/gate projection with padding between token rows.
        x = torch.randn(17, 12 * 256, device="npu", dtype=torch.bfloat16)
        packed = torch.randn(17, 13, 512, device="npu", dtype=x.dtype)
        gate = packed[:, :12, 256:]
        reference = sigmoid_mul(x.clone(), gate.reshape_as(x).contiguous())
        sigmoid_mul(x, gate)
        torch.testing.assert_close(x, reference, atol=0, rtol=0)

    def test_gdn_local_head_gating(self):
        from tokenspeed.runtime.layers.attention.linear.gdn import fused_gdn_gating

        for heads in (16, 24):
            a_log = torch.randn(heads)
            bias = torch.randn(heads)
            a = torch.randn(37, heads).bfloat16()
            expected = -a_log.exp() * torch.nn.functional.softplus(a.float() + bias)
            actual = fused_gdn_gating(a_log.npu(), a.npu(), bias.npu())
            check(actual, expected, f"gdn_gate_{heads}", atol=3e-6, rtol=3e-6)

    def test_gdn_packed_continuation_scatter(self):
        rows = torch.tensor([3, -1, 1, 0, 2], device="npu", dtype=torch.int32)
        pages = torch.tensor([2, -1, 0, 4], device="npu", dtype=torch.int64)
        # Mix live and padded rows, retain the adjacent layer, and write page 0.
        for width, dtype, transpose in (
            (128, torch.float32, False),
            (64, torch.bfloat16, False),
            (64, torch.float32, True),
        ):
            arena = torch.randn(6, 2, 3, 128, width, dtype=dtype, device="npu")
            if transpose:
                arena = arena.transpose(-1, -2)
            states = torch.randn(5, *arena.shape[2:], dtype=dtype, device="npu")
            expected = arena.clone()
            for slot, page in ((0, 4), (3, 2), (4, 0)):
                expected[page, 1].copy_(states[slot])
            write_prefill_recurrent_checkpoints(states, arena[:, 1], pages, rows)
            torch.testing.assert_close(arena, expected, atol=0, rtol=0)

    def test_gdn_aliased_continuation_swap(self):
        # When a temporary body tensor is also the source, take a snapshot
        # before the first write can clobber a later read.
        states = torch.randn(2, 3, 128, 128, device="npu")
        expected = states.flip(0)
        rows = torch.tensor([0, 1], device="npu")
        pages = torch.tensor([1, 0], device="npu")
        write_prefill_recurrent_checkpoints(states, states, pages, rows)
        torch.testing.assert_close(states, expected, atol=0, rtol=0)

    def test_gated_rmsnorm_runtime(self):
        from tokenspeed.runtime.layers.attention.linear.layernorm_gated import (
            rmsnorm_fn,
        )

        for rows in (1, 5, 65):
            x = torch.randn(rows, 2048).bfloat16()
            z = torch.randn(rows, 4096).bfloat16()[:, :2048]
            w = torch.randn(2048).bfloat16()
            grouped = x.float().reshape(rows, 16, 128)
            expected = (
                grouped * torch.rsqrt(grouped.square().mean(-1, keepdim=True) + 1e-6)
            ).reshape(rows, 2048)
            expected = expected * w.float() * torch.nn.functional.silu(z.float())
            # Keep a row-strided NPU gate view, as produced by projections.
            z_device = torch.cat([z, z], dim=1).npu()[:, :2048]
            out = rmsnorm_fn(
                x.npu(), w.npu(), z_device, group_size=128, weights_independent=True
            )
            check(out, expected, f"gated_norm_{rows}", atol=0.04, rtol=0.02)

    def test_gdn_prepare_shared_and_fresh_windows(self):
        # Source 2 is shared. Source 0 is fresh, and source 4 is in place.
        pages = torch.randn(7, 2, 3, 5120, device="npu", dtype=torch.bfloat16)
        pool = pages[:, 1].transpose(1, 2)
        expected = pages.clone()
        expected[3, 1] = pages[2, 1]
        expected[6, 1] = pages[2, 1]
        states = torch.randn(7, 2, 24, 128, 128, device="npu")[:, 1]
        states[0].fill_(float("nan"))
        src = torch.tensor([2, 0, 2, 4], device="npu", dtype=torch.int32)
        dst = torch.tensor([3, 5, 6, 4], device="npu", dtype=torch.int32)
        recurrent, has_state = prepare_prefill_state_inputs(pool, states, src, dst)
        reference = states.index_select(0, src.long())
        reference[1].zero_()
        torch.testing.assert_close(has_state, src > 0)
        torch.testing.assert_close(recurrent, reference, atol=0, rtol=0)
        torch.testing.assert_close(pages, expected, atol=0, rtol=0)

    def test_conv_checkpoint_long_append_last_page(self):
        channels = 5120
        pages = torch.randn(4, 3, channels, device="npu", dtype=torch.bfloat16)
        expected = pages.clone()
        raw = torch.randn(1793, channels, device="npu", dtype=torch.bfloat16)
        expected[1] = raw[1789:1792]
        args = [
            torch.tensor(values, device="npu", dtype=torch.int32)
            for values in ([0], [3], [1], [0], [0], [1792])
        ]
        write_prefill_conv_checkpoints(raw, pages.transpose(1, 2), *args)
        torch.testing.assert_close(pages, expected, atol=0, rtol=0)

    def test_conv_checkpoint_resume_channels_last(self):
        def indices(values):
            return torch.tensor(values, device="npu", dtype=torch.int32)

        # Two neighbouring windows share each physical page. The first
        # checkpoint needs two tokens of history from the preceding turn.
        channels = 5120
        pages = torch.randn(7, 2, 3, channels, device="npu", dtype=torch.bfloat16)
        before = pages.clone()
        pool = pages[:, 1].transpose(1, 2)
        raw = torch.randn(130, channels, device="npu", dtype=torch.bfloat16)
        write_prefill_conv_checkpoints(
            raw,
            pool,
            indices([1, 2]),
            indices([4, 5]),
            indices([3, 6]),
            indices([0, 1]),
            indices([0, 2]),
            indices([1, 128]),
        )
        expected = before.clone()
        expected[3, 1, :2] = before[1, 1, 1:]
        expected[3, 1, 2] = raw[0]
        expected[6, 1] = raw[-3:]
        torch.testing.assert_close(pages, expected, atol=0, rtol=0)

        weight = torch.randn(4, channels, device="npu", dtype=torch.bfloat16).t()
        dense = pool.contiguous()
        reads, writes = indices([3, 6, -1]), indices([[4], [5], [-1]])
        for _ in range(2):
            x = torch.randn(3, channels, device="npu", dtype=torch.bfloat16)

            def update(state, w):
                return causal_conv1d_update(
                    x.clone(),
                    state,
                    w,
                    activation="silu",
                    conv_state_indices=reads,
                    output_state_indices=writes,
                    parent_indices=None,
                )

            actual = update(pool, weight)
            reference = update(dense, weight.contiguous())
            torch.testing.assert_close(actual, reference, atol=0, rtol=0)
            torch.testing.assert_close(pool, dense, atol=0, rtol=0)
            torch.testing.assert_close(pages[:, 0], before[:, 0], atol=0, rtol=0)
            reads = writes[:, 0]

    def test_conv_decode_history(self):
        channels = 128
        weight = torch.randn(channels, 4).bfloat16()
        history = torch.randn(3, channels, 3).bfloat16()
        pool = history.npu()
        expected_state = history[1].clone()
        for step in range(8):
            x = torch.randn(1, channels).bfloat16()
            window = torch.cat([expected_state, x[0, :, None]], dim=-1)
            expected = torch.nn.functional.silu(
                (window.float() * weight.float()).sum(-1)
            )
            out = causal_conv1d_update(
                x.npu(),
                pool,
                weight.npu(),
                activation="silu",
                conv_state_indices=torch.tensor([1], dtype=torch.int32, device="npu"),
                parent_indices=None,
            )
            check(out[0], expected, f"conv_decode_{step}", atol=0.03, rtol=0.02)
            expected_state = window[:, 1:]
            torch.testing.assert_close(pool[1].cpu(), expected_state, atol=0, rtol=0)
        torch.testing.assert_close(pool.cpu()[[0, 2]], history[[0, 2]], atol=0, rtol=0)


if __name__ == "__main__":
    unittest.main(verbosity=2)
