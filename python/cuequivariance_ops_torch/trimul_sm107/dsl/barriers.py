# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: LicenseRef-NvidiaProprietary
#
# NVIDIA CORPORATION, its affiliates and licensors retain all intellectual
# property and proprietary rights in and to this material, related
# documentation and any modifications thereto. Any use, reproduction,
# disclosure or distribution of this material and related documentation
# without an express license agreement from NVIDIA CORPORATION or
# its affiliates is strictly prohibited.
# ruff: noqa


import cutlass.cute as cute
import cutlass.pipeline as pipeline
from cutlass import Int32
from cutlass._mlir.dialects import nvvm as _nvvm
from cutlass.cutlass_dsl import dsl_user_op, if_generate

from . import emission


def edge(name, producer, consumer):
    """Record an mbarrier edge of the kernel being traced: `producer` role(s) -> `consumer` role(s) through barrier `name`
    (placed next to the barrier's construction; the PDL specification)."""
    emission.record(
        "edge",
        producer,
        name,
        (consumer,) if isinstance(consumer, str) else tuple(consumer),
    )


@dsl_user_op
def _barrier_sync_unaligned(barrier_id, num_threads, *, loc=None, ip=None):
    # sm107 partial-CTA named barriers take the non-aligned form; the DSL's NamedBarrier emits bar.sync.aligned
    _nvvm.barrier_cta_sync(
        Int32(barrier_id).ir_value(loc=loc, ip=ip),
        thread_count=Int32(num_threads).ir_value(loc=loc, ip=ip),
        aligned=False,
        loc=loc,
        ip=ip,
    )


class NamedBarrier(pipeline.NamedBarrier):
    # the library's named barrier: arrive_and_wait in the non-aligned form (partial-CTA barriers)
    @dsl_user_op
    def arrive_and_wait(self, *, loc=None, ip=None):
        _barrier_sync_unaligned(self.barrier_id, self.num_threads, loc=loc, ip=ip)


# ----------------------------------------------------------------------------- BarrierInit (one component per kind)
def elected_loop_init(warp_idx, count, arrays):
    """BarrierInit.ELECTED_LOOP: one elected thread of warp 0 walks the `count` barriers of the (pointer, arrive count)
    arrays, arrays interleaved per index."""

    def body():
        with cute.arch.elect_one():
            for i in range(
                count
            ):  # a plain helper: no preprocessor, plain Python unrolling
                for ptr, arrive in arrays:
                    cute.arch.mbarrier_init(ptr + i, arrive)

    if_generate(warp_idx == 0, body)


def lane_per_barrier_init(warp_idx, tidx, groups):
    """BarrierInit.LANE_PER_BARRIER: lane l of warp 0 initialises barrier l of every (pointer, arrive count) array of a
    (count, arrays) group, l < count."""

    def body():
        lane0 = tidx % 32
        for count, arrays in groups:

            def group(arrays=arrays):
                for ptr, arrive in arrays:
                    cute.arch.mbarrier_init(ptr + lane0, arrive)

            if_generate(lane0 < count, group)

    if_generate(warp_idx == 0, body)


def _lane_mbarrier_init(mbar, *, loc=None, ip=None):
    # one lane of warp 0 per barrier of the array instead of one elected thread walking all of them
    warp_idx = cute.arch.make_warp_uniform(
        cute.arch.warp_idx(loc=loc, ip=ip), loc=loc, ip=ip
    )
    lane = cute.arch.lane_idx(loc=loc, ip=ip)
    if_generate(
        (warp_idx == 0) & (lane < mbar.num_stages),
        lambda: cute.arch.mbarrier_init(
            mbar.get_barrier(lane, loc=loc, ip=ip),
            mbar.arrive_count,
            loc=loc,
            ip=ip,
        ),
        loc=loc,
        ip=ip,
    )


class lane_parallel_arrays:
    """BarrierInit.LANE_PARALLEL_ARRAY: within the block, every pipeline barrier array is initialised by one lane of
    warp 0 per barrier (the DSL's own init walks the array from one elected thread); `defer_sync` stays at the call."""

    def __enter__(self):
        self.stock = pipeline.MbarrierArray.mbarrier_init
        pipeline.MbarrierArray.mbarrier_init = _lane_mbarrier_init

    def __exit__(self, *exc):
        pipeline.MbarrierArray.mbarrier_init = self.stock


@dsl_user_op
def release_after_generic_reads(barriers, index, lane, *, loc=None, ip=None):
    """Release TMA-filled stage `index` after this warp's generic reads of it: the reads are ordered before the
    async-proxy refill, the warp converges and lane 0 arrives on the stage's empty barrier (addressed by that lane)."""
    cute.arch.fence_view_async_shared(loc=loc, ip=ip)
    cute.arch.sync_warp(loc=loc, ip=ip)
    if_generate(
        lane == 0,
        lambda: cute.arch.mbarrier_arrive(barriers + index, loc=loc, ip=ip),
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def forward_full_to_peer(barrier, elected, *, loc=None, ip=None):
    """A 2-CTA TMA load completes only the leader's full barrier: the leader's elected lane arrives on the peer CTA's
    copy of it (cta rank 1 of the pair)."""
    if_generate(
        elected,
        lambda: cute.arch.mbarrier_arrive(
            barrier, peer_cta_rank_in_cluster=1, loc=loc, ip=ip
        ),
        loc=loc,
        ip=ip,
    )
