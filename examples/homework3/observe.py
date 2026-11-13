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

"""Opt-in per-rank cache evidence. Device events do not synchronize execution."""

import json
import os
import threading
import time
from pathlib import Path


def install():
    import torch
    from tokenspeed_kernel.ops.kvcache import host_transfer

    from tokenspeed.runtime.cache.l2.executor import HostCacheExecutor
    from tokenspeed.runtime.engine.event_loop import EventLoop
    from tokenspeed.runtime.engine.request_handler import RequestHandler
    from tokenspeed.runtime.execution.model_executor import ModelExecutor

    root = Path(os.environ["HW3_OBSERVE"])
    root.mkdir(parents=True, exist_ok=True)
    lock = threading.RLock()
    pending = []
    operation_started = {}
    host_entries = {}
    host_parent_groups = {}
    last_stats = None

    def emit(kind, **record):
        with lock:
            with (root / f"pid{os.getpid()}.jsonl").open("a") as f:
                f.write(
                    json.dumps(dict(kind=kind, monotonic=time.perf_counter(), **record))
                    + "\n"
                )

    def drain():
        with lock:
            remaining = []
            for start, end, row in pending:
                if end.query():
                    emit("transfer", device_ms=start.elapsed_time(end), **row)
                else:
                    remaining.append((start, end, row))
            pending[:] = remaining

    original_transfer = host_transfer._transfer_cache_ranges

    def transfer(direction, buffers, host, ranges, stream):
        module = torch.get_device_module(buffers[0].device)
        start = module.Event(enable_timing=True)
        end = module.Event(enable_timing=True)
        start.record(stream)
        begin = time.perf_counter()
        result = original_transfer(direction, buffers, host, ranges, stream)
        end.record(stream)
        with lock:
            pending.append(
                (
                    start,
                    end,
                    dict(
                        direction=direction,
                        bytes=sum(row[3] for row in ranges),
                        ranges=len(ranges),
                        submit_ms=(time.perf_counter() - begin) * 1000,
                    ),
                )
            )
        return result

    host_transfer._transfer_cache_ranges = transfer
    original_init = HostCacheExecutor.__init__

    def init(self, *args, **kwargs):
        original_init(self, *args, **kwargs)
        emit(
            "allocation",
            rank=self.attn_tp_rank,
            device_cache_bytes=sum(
                b.numel() * b.element_size() for b in self.layout.buffers
            ),
            l2_bytes=(
                0 if self.host_storage is None else self.host_storage.host_buffer_bytes
            ),
            snapshot_bytes=(
                0
                if self.snapshot_storage is None
                else self.snapshot_storage.host_buffer_bytes
            ),
            blob_bytes=0 if self.blob_arena is None else self.blob_arena.numel(),
            groups=[
                dict(
                    id=g.group_id,
                    packing=g.cache_blocks_per_lcm_block,
                    fields=[
                        dict(id=f.field_id, bytes=f.payload_bytes) for f in g.fields
                    ],
                )
                for g in self.layout.groups
            ],
        )

    HostCacheExecutor.__init__ = init
    original_write = HostCacheExecutor._start_writing

    def write(self, op_ids, transfers, backup_pages, **kwargs):
        if op_ids:
            evicted = 0
            for group, block, digest, offset in backup_pages:
                packing = self.layout.groups[group].cache_blocks_per_lcm_block
                parent = (block - 1) // packing
                old_group = host_parent_groups.get(parent)
                if old_group is not None and old_group != group:
                    old_packing = self.layout.groups[
                        old_group
                    ].cache_blocks_per_lcm_block
                    stale = [
                        key
                        for key in host_entries
                        if key[0] == old_group and (key[1] - 1) // old_packing == parent
                    ]
                    evicted += len(stale)
                    for key in stale:
                        del host_entries[key]
                host_parent_groups[parent] = group
                key = (group, block)
                value = (digest, offset)
                evicted += key in host_entries and host_entries[key] != value
                host_entries[key] = value
            emit(
                "writeback",
                rank=self.attn_tp_rank,
                operations=list(op_ids),
                transfers=list(transfers),
                replaced_host_blocks=evicted,
                populated_host_blocks=len(host_entries),
                populated_host_payload_bytes=sum(
                    self.host_storage.host_cache_block_bytes[g] for g, _ in host_entries
                ),
            )
        return original_write(self, op_ids, transfers, backup_pages, **kwargs)

    HostCacheExecutor._start_writing = write
    original_load = HostCacheExecutor._start_loading

    def load(self, op_ids, transfers, **kwargs):
        if op_ids:
            for op_id in op_ids:
                operation_started[("loadback", int(op_id))] = time.perf_counter()
            emit(
                "loadback",
                rank=self.attn_tp_rank,
                operations=list(op_ids),
                transfers=list(transfers),
            )
        return original_load(self, op_ids, transfers, **kwargs)

    HostCacheExecutor._start_loading = load
    original_store = HostCacheExecutor._start_snapshot_store

    def store(self, ops, transfers, **kwargs):
        for op in ops:
            operation_started[("snapshot", int(op.op_id))] = time.perf_counter()
        emit(
            "snapshot",
            rank=self.attn_tp_rank,
            requests=[op.request_id for op in ops],
            transfers=list(transfers),
            blob_image_bytes=len(ops) * self._slot_state.nbytes,
        )
        return original_store(self, ops, transfers, **kwargs)

    HostCacheExecutor._start_snapshot_store = store
    original_restore = HostCacheExecutor._start_restore

    def restore(self, ops, rows_by_tier, **kwargs):
        for op in ops:
            operation_started[("restore", int(op.op_id))] = time.perf_counter()
        emit(
            "restore",
            rank=self.attn_tp_rank,
            requests=[op.request_id for op in ops],
            blob_image_bytes=len(ops) * self._slot_state.nbytes,
            transfers={str(int(k)): list(v) for k, v in rows_by_tier.items()},
        )
        return original_restore(self, ops, rows_by_tier, **kwargs)

    HostCacheExecutor._start_restore = restore
    original_stats = EventLoop._get_scheduler_stats

    def stats(self):
        nonlocal last_stats
        result = original_stats(self)
        values = dict(
            result,
            empty=self.scheduler.empty_lcm_blocks(),
            available=self.scheduler.available_lcm_blocks(),
            snapshot_free=self.scheduler.snapshot_pool_free_blocks(),
            host_pinned=self.scheduler.host_pool_pinned_blocks(),
            suspended=self.scheduler.retracted_size(),
        )
        if values != last_stats:
            emit("capacity", **values)
            last_stats = values
        return result

    EventLoop._get_scheduler_stats = stats
    original_forward = ModelExecutor.execute_forward_op

    def forward(self, op, *args, **kwargs):
        drain()
        emit(
            "forward",
            rank=self.config.global_rank,
            requests=list(op.request_ids),
            prefixes=list(op.extend_prefix_lens),
            extends=op.num_extends(),
            lengths=list(op.input_lengths),
            replay=list(op.extend_replay_lens),
            allocated_bytes=torch.npu.memory_allocated(),
            reserved_bytes=torch.npu.memory_reserved(),
            peak_allocated_bytes=torch.npu.max_memory_allocated(),
        )
        return original_forward(self, op, *args, **kwargs)

    ModelExecutor.execute_forward_op = forward
    original_shutdown = HostCacheExecutor.shutdown

    def shutdown(self):
        result = original_shutdown(self)
        drain()
        return result

    HostCacheExecutor.shutdown = shutdown

    original_clear = RequestHandler._try_clear_replica_cache

    def clear(self):
        result = original_clear(self)
        if result:
            host_entries.clear()
            host_parent_groups.clear()
            emit("flush")
        return result

    RequestHandler._try_clear_replica_cache = clear

    def timed_ack(original, kind):
        def acknowledge(op_id):
            started = operation_started.pop((kind, int(op_id)), None)
            if started is not None:
                emit(
                    "ack_latency",
                    operation=kind,
                    op_id=int(op_id),
                    wall_ms=(time.perf_counter() - started) * 1000,
                )
            return original(op_id)

        return acknowledge

    HostCacheExecutor._snapshot_done = staticmethod(
        timed_ack(HostCacheExecutor._snapshot_done, "snapshot")
    )
    HostCacheExecutor._restore_done = staticmethod(
        timed_ack(HostCacheExecutor._restore_done, "restore")
    )
    HostCacheExecutor._load_done = staticmethod(
        timed_ack(HostCacheExecutor._load_done, "loadback")
    )
