"""Group routing over real MHA leaves.

The MHA leaf no longer routes cache groups — the ``CacheGroupRouter`` owns
routing by ``layer.group_id`` and hands each ``MHAAttnBackend`` leaf its own
kernel-page table and write locations. These tests build a router over two
real MHA leaves at different kernel page sizes and pin: per-group table
isolation in the leaves' persistent buffers, write locations landing in the
layer's own group pages, and the unknown-group KeyError (the old sole-group
fallback is gone). Layer-side binding and its retention/visibility check
live in ``test_bind_cache_groups.py``.
"""

from __future__ import annotations

import os
import sys
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import torch

# CI Registration (parsed via AST, runtime no-op)
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from ci_system.ci_register import register_cuda_ci

register_cuda_ci(est_time=10, suite="runtime-1gpu")

FULL = "full_attention"
SWA = "sliding_attention"


def _layer(group_id, layer_id=0):
    return SimpleNamespace(group_id=group_id, layer_id=layer_id)


class RouterOverMhaLeavesTest(unittest.TestCase):
    """A router with two real MHAAttnBackend leaves (P=4 and P=2)."""

    def setUp(self):
        try:
            import torch

            from tokenspeed.runtime.layers.attention.backends.paged.mha import (
                MHAAttnBackend,
            )
        except (ImportError, ModuleNotFoundError) as exc:
            self.skipTest(f"needs torch + tokenspeed_kernel: {exc}")
        self.torch = torch
        self.MHAAttnBackend = MHAAttnBackend

    def _leaf(self, kernel_page_size):
        torch = self.torch
        config = SimpleNamespace(
            device="cpu",
            dtype=torch.float16,
            is_draft=False,
            speculative_num_draft_tokens=1,
            context_len=24,
            kv_cache_dtype=torch.bfloat16,
            kv_cache_mxfp8=False,
            draft_block_decode=False,
            max_bs=8,
            kernel_page_size=None,
        )
        spec = SimpleNamespace(
            num_attention_heads=8,
            num_kv_heads=8,
            attn_tp_size=1,
            head_dim=16,
            backend_name="mha",
            skip_softmax_threshold=0.0,
        )
        return self.MHAAttnBackend(config, spec, kernel_page_size=kernel_page_size)

    def _router(self, group_ids=(FULL, SWA)):
        from tokenspeed.runtime.layers.attention.backends.paged.cache_group_geometry import (
            CacheGroupGeometry,
        )
        from tokenspeed.runtime.layers.attention.backends.paged.router import (
            CacheGroupRouter,
        )

        page_sizes = {FULL: 4, SWA: 2}
        leaves = {gid: self._leaf(page_sizes[gid]) for gid in group_ids}
        router = CacheGroupRouter(
            None,
            is_draft=False,
            spec_num_tokens=1,
            device="cpu",
            consumed_group_ids=None,
        )
        router.bind(
            CacheGroupGeometry(
                granularities={gid: 4 for gid in group_ids},
                families={gid: "history" for gid in group_ids},
                full_history_group_id=FULL,
                row_geometry={gid: (4, 1) for gid in group_ids},
                retentions={gid: ("full_history", None) for gid in group_ids},
            ),
            leaves,
        )
        router.init_cuda_graph_state(4)
        return router, leaves

    def _refresh(self, router, raw_by_group, seq_lens):
        from tokenspeed.runtime.execution.forward_batch_info import ForwardMode

        bs = seq_lens.shape[0]
        router.refresh_decode_metadata(
            bs,
            bs,
            torch.arange(bs, dtype=torch.int32),
            seq_lens,
            forward_mode=ForwardMode.DECODE,
            block_tables=raw_by_group,
        )

    def test_each_leaf_gets_its_own_groups_kernel_page_table(self):
        torch = self.torch
        router, leaves = self._router()
        self._refresh(
            router,
            {
                FULL: torch.tensor([[5, 6, 7]], dtype=torch.int32),
                SWA: torch.tensor([[9, 8, 3]], dtype=torch.int32),
            },
            torch.tensor([9], dtype=torch.int32),
        )
        # FULL leaf runs at the raw grain (P=4, ratio 1): pages verbatim.
        self.assertEqual(leaves[FULL].page_table_buf[0].tolist(), [5, 6, 7, 0, 0, 0])
        # SWA leaf runs at P=2 (ratio 2): raw page p -> kernel pages 2p, 2p+1
        # of ITS group's table — never the FULL group's pages.
        self.assertEqual(
            leaves[SWA].page_table_buf[0].tolist(),
            [18, 19, 16, 17, 6, 7, 0, 0, 0, 0, 0, 0],
        )
        # Each leaf's decode metadata views its own buffer, not a shared one.
        self.assertNotEqual(
            leaves[FULL].forward_decode_metadata.page_table.data_ptr(),
            leaves[SWA].forward_decode_metadata.page_table.data_ptr(),
        )

    def test_write_locations_land_in_the_layers_own_group_pages(self):
        torch = self.torch
        from tokenspeed.runtime.execution.forward_batch_info import ForwardMode

        router, _ = self._router()
        self._refresh(
            router,
            {
                FULL: torch.tensor([[5, 6, 7]], dtype=torch.int32),
                SWA: torch.tensor([[9, 8, 3]], dtype=torch.int32),
            },
            torch.tensor([9], dtype=torch.int32),
        )
        # pos 8, FULL (P=4): raw page 7 slot 0 -> 28 — inside FULL's pages.
        full_locs = router.write_locations(_layer(FULL), ForwardMode.DECODE)
        self.assertEqual(full_locs.tolist(), [28])
        # pos 8, SWA (P=2): raw page 3 -> kernel page 6 slot 0 -> 12 — SWA's
        # own table, so the two groups disagree, proving no shared table.
        swa_locs = router.write_locations(_layer(SWA), ForwardMode.DECODE)
        self.assertEqual(swa_locs.tolist(), [12])

    def test_mixed_prefill_and_decode_use_disjoint_cache_rows(self):
        from tokenspeed.runtime.execution.forward_batch_info import ForwardMode
        from tokenspeed.runtime.layers.attention.backends.paged import mha

        router, leaves = self._router(group_ids=(FULL,))
        leaf = leaves[FULL]
        table = torch.tensor([[1, 2, 3], [4, 5, 6], [7, 8, 9]], dtype=torch.int32)
        lengths = torch.tensor([3], dtype=torch.int32)
        prefix = torch.tensor([4], dtype=torch.int32)
        router.init_forward_metadata(
            3,
            1,
            torch.arange(3, dtype=torch.int32),
            torch.tensor([7, 5, 10], dtype=torch.int32),
            ForwardMode.MIXED,
            block_tables={FULL: table},
            block_tables_cpu={},
            extend_seq_lens=lengths,
            extend_seq_lens_cpu=lengths,
            extend_prefix_lens=prefix,
            extend_prefix_lens_cpu=prefix,
            extend_replay_lens_cpu=torch.zeros_like(lengths),
            extend_prompt_lens_cpu=prefix + lengths,
            extend_with_prefix=True,
            query_shard=None,
        )
        layer = _layer(FULL)
        layer.tp_q_head_num = layer.tp_k_head_num = layer.tp_v_head_num = 8
        layer.qk_head_dim = layer.v_head_dim = 16
        layer.sliding_window_size = -1
        layer.logit_cap = 0.0
        slots = router.padded_write_locations(layer, ForwardMode.MIXED, 5)
        self.assertEqual(slots.tolist(), [8, 9, 10, 20, 37])
        q = torch.randn(5, 8, 16)
        with (
            patch.object(leaf, "plan", return_value={}),
            patch.object(leaf, "_get_kv_cache", return_value=(None, None)),
            patch.object(
                mha, "mha_extend_with_kvcache", side_effect=lambda **kw: kw["q"] + 1
            ) as extend,
            patch.object(
                mha, "mha_decode_with_kvcache", side_effect=lambda **kw: kw["q"] - 1
            ) as decode,
        ):
            out = leaf.forward_extend(q, q, q, layer, slots, None, 3)
        torch.testing.assert_close(out.view_as(q), torch.cat((q[:3] + 1, q[3:] - 1)))
        for call, rows, lens in (
            (extend, table[:1], [7]),
            (decode, table[1:], [5, 10]),
        ):
            args = call.call_args.kwargs
            self.assertEqual(args["cache_seqlens"].tolist(), lens)
            torch.testing.assert_close(args["page_table"][:, :3], rows)
        self.assertEqual(decode.call_args.kwargs["max_seqlen_q"], 1)
        self._refresh(router, {FULL: table[:1]}, torch.tensor([8], dtype=torch.int32))
        self.assertEqual(leaf.forward_decode_metadata.seq_lens.tolist(), [8])

    def test_unknown_group_id_raises_even_with_a_sole_leaf(self):
        # The old single-group fallback (empty/unknown group_id -> the only
        # entry) is gone: the router indexes leaves by group_id, full stop.
        torch = self.torch
        from tokenspeed.runtime.execution.forward_batch_info import ForwardMode

        router, _ = self._router(group_ids=(FULL,))
        self._refresh(
            router,
            {FULL: torch.tensor([[5, 6, 7]], dtype=torch.int32)},
            torch.tensor([9], dtype=torch.int32),
        )
        with self.assertRaisesRegex(KeyError, "names cache group 'nope'"):
            router.write_locations(_layer("nope"), ForwardMode.DECODE)
        with self.assertRaisesRegex(KeyError, "names cache group ''"):
            router.write_locations(_layer(""), ForwardMode.DECODE)


if __name__ == "__main__":
    unittest.main()
