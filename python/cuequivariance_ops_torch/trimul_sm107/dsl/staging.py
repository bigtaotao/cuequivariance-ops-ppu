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


"""TMA-store staging (StoreMode TMA_BOX): the per-warp ring and the group ring with a store warp.  Each component emits
the kernel's bulk-store ops at the kernel's own call site (`dsl_user_op`: every op carries the caller's source location)
and records its global store there, so the PDL census sees the kernel statement as for every recorded access; the
smem buffer, the fragment write, the global tile and the subtile counting stay with the kernel.  DIRECT stores are the
kernel's own index map over recorded element writes (`global_access.write`)."""

from dataclasses import dataclass

import cutlass
import cutlass.cute as cute
from cutlass.cute.nvgpu import cpasync
from cutlass.cutlass_dsl import dsl_user_op, if_generate

from ..schema.enums import DrainOwner, StoreWarpRelease
from . import global_access


def _partition(atom, sEb, gT, *, loc, ip):
    return cpasync.tma_partition(
        atom,
        0,
        cute.make_layout(1, loc=loc, ip=ip),
        cute.group_modes(sEb, 0, 2, loc=loc, ip=ip),
        cute.group_modes(gT, 0, 3, loc=loc, ip=ip),
        loc=loc,
        ip=ip,
    )


def _store(role, operand, atom, sEb, gT, lane, cache_policy, *, loc, ip):
    """Lane 0 issues the recorded bulk store of the staged tile, the warp commits it as one bulk group."""
    tEs, tEg = _partition(atom, sEb, gT, loc=loc, ip=ip)

    def copy():
        recorded = global_access.tma_store(role, operand, atom)
        if cache_policy is None:
            cute.copy(recorded, tEs, tEg, loc=loc, ip=ip)
        else:
            cute.copy(
                recorded,
                tEs,
                tEg,
                cache_policy=cutlass.Int64(cache_policy),
                loc=loc,
                ip=ip,
            )

    if_generate(lane == 0, copy, loc=loc, ip=ip)
    cute.arch.cp_async_bulk_commit_group(loc=loc, ip=ip)


@dsl_user_op
def drain(*, loc=None, ip=None):
    """Every outstanding bulk store has finished reading its staging buffer (before the staging memory is released)."""
    cute.arch.cp_async_bulk_wait_group(0, read=True, loc=loc, ip=ip)


@dsl_user_op
def epilogue_exit(owner, epi_barrier, lease, tmem_ptr, *, tma_store, loc=None, ip=None):
    """DrainOwner: the epilogue warps' exit order around their exit barrier and the TMEM release.
    EPI_BEFORE_EXIT_BARRIER drains the bulk stores before the barrier; EPI_AFTER_TMEM_RELEASE drains after the release
    (the staging buffers' last bulk reads only have to finish before the CTA exits), EPI_AFTER_TMEM_RELEASE_IF_TMA_BOX
    the same under a TMA store only; STORE_WARPS leaves the drain to the store warps (`store_warps_drain`)."""
    if owner is DrainOwner.EPI_BEFORE_EXIT_BARRIER:
        drain(loc=loc, ip=ip)
    epi_barrier.arrive_and_wait(loc=loc, ip=ip)
    lease.relinquish(loc=loc, ip=ip)
    lease.free(tmem_ptr, loc=loc, ip=ip)
    if owner is DrainOwner.EPI_AFTER_TMEM_RELEASE or (
        owner is DrainOwner.EPI_AFTER_TMEM_RELEASE_IF_TMA_BOX and tma_store
    ):
        drain(loc=loc, ip=ip)


@dsl_user_op
def store_warps_drain(owner, *, loc=None, ip=None):
    """DrainOwner.STORE_WARPS: a store warp drains its own ring at its end."""
    assert owner is DrainOwner.STORE_WARPS, owner
    drain(loc=loc, ip=ip)


@dataclass(
    frozen=True
)  # frozen: the DSL reads a frozen dataclass inside its loops instead of carrying it
class WarpStagedTmaStore:
    """A per-warp ring of EB staging buffers: `acquire` waits until the store issued EB subtiles ago has read the buffer
    the warp is about to rewrite, the kernel writes the fragment, `issue` fences the writes, stores the tile (lane 0,
    recorded, optionally under a cache policy) and commits the bulk group."""

    EB: int
    role: str
    operand: str
    cache_policy: object = None  # the L2 cache-policy word of the bulk store, or None

    @dsl_user_op
    def acquire(self, *, loc=None, ip=None):
        cute.arch.cp_async_bulk_wait_group(self.EB - 1, read=True, loc=loc, ip=ip)
        cute.arch.sync_warp(loc=loc, ip=ip)

    @dsl_user_op
    def issue(self, atom, sEb, gT, lane, *, loc=None, ip=None):
        cute.arch.fence_view_async_shared(loc=loc, ip=ip)
        cute.arch.sync_warp(loc=loc, ip=ip)
        _store(
            self.role,
            self.operand,
            atom,
            sEb,
            gT,
            lane,
            self.cache_policy,
            loc=loc,
            ip=ip,
        )


@dataclass(frozen=True)
class GroupStagedTmaStore:
    """A group ring of EB staging buffers per epilogue group, written by the group's warps and drained by its store
    warp through two mbarrier arrays (`st_staged`: a buffer holds a tile; `st_free`: the store warp has read it).
    The store warp releases per `StoreWarpRelease`: AFTER_OWN_READ frees the buffer it just stored once that store's
    read is done; PREVIOUS_AFTER_GROUP_WAIT frees the buffer stored EB - 1 subtiles ago once at most EB - 1 stores are
    in flight.  Slots are `group_base + bi`, added to the barrier pointer in that order."""

    EB: int
    release: StoreWarpRelease
    role: str
    operand: str

    # ---- the epilogue group's side
    @dsl_user_op
    def stage_acquire(self, st_free, group_base, bi, sub_cnt, *, loc=None, ip=None):
        cute.arch.mbarrier_wait(
            st_free + group_base + bi, ((sub_cnt // self.EB) + 1) % 2, loc=loc, ip=ip
        )

    @dsl_user_op
    def stage_publish(self, st_staged, group_base, bi, lane, *, loc=None, ip=None):
        cute.arch.fence_view_async_shared(loc=loc, ip=ip)
        cute.arch.sync_warp(loc=loc, ip=ip)
        if_generate(
            lane == 0,
            lambda: cute.arch.mbarrier_arrive(
                st_staged + group_base + bi, loc=loc, ip=ip
            ),
            loc=loc,
            ip=ip,
        )

    # ---- the store warp's side
    @dsl_user_op
    def store_wait(self, st_staged, group_base, bi, sub_cnt, *, loc=None, ip=None):
        cute.arch.mbarrier_wait(
            st_staged + group_base + bi, (sub_cnt // self.EB) % 2, loc=loc, ip=ip
        )

    @dsl_user_op
    def store(self, atom, sEb, gT, lane, *, loc=None, ip=None):
        _store(self.role, self.operand, atom, sEb, gT, lane, None, loc=loc, ip=ip)

    @dsl_user_op
    def store_release(
        self, st_free, group_base, bi, sub_cnt, lane, *, loc=None, ip=None
    ):
        if self.release is StoreWarpRelease.AFTER_OWN_READ:
            cute.arch.cp_async_bulk_wait_group(0, read=True, loc=loc, ip=ip)
            cute.arch.sync_warp(loc=loc, ip=ip)
            if_generate(
                lane == 0,
                lambda: cute.arch.mbarrier_arrive(
                    st_free + group_base + bi, loc=loc, ip=ip
                ),
                loc=loc,
                ip=ip,
            )
        else:
            cute.arch.cp_async_bulk_wait_group(self.EB - 1, read=True, loc=loc, ip=ip)
            cute.arch.sync_warp(loc=loc, ip=ip)
            if_generate(
                sub_cnt >= self.EB - 1,
                lambda: if_generate(
                    lane == 0,
                    lambda: cute.arch.mbarrier_arrive(
                        st_free + group_base + (sub_cnt + 1) % self.EB, loc=loc, ip=ip
                    ),
                    loc=loc,
                    ip=ip,
                ),
                loc=loc,
                ip=ip,
            )
