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


"""TmemLeaseKind.EPI_WARP0: an instance's tensor-memory lease over the arch-level tcgen05 allocation calls with the
DSL's capability key, so a lease may take the sm_107 columns above 512 (an exclusive allocation) that the DSL's
allocator wrapper refuses.  The allocating warp allocates, relinquishes the permit and deallocates; every role that
reads tensor memory waits at the retrieve barrier (the partial-CTA form) and reads the base address from the holder
slot.  The drain of the bulk stores stays with the instance (DrainOwner), outside the lease."""

from dataclasses import dataclass

import cutlass.cute as cute
from cutlass import Float32
from cutlass.cutlass_dsl import dsl_user_op, if_generate

from .barriers import _barrier_sync_unaligned

WARP_SIZE = 32


def _is_warp(warp, *, loc, ip):
    warp_idx = cute.arch.make_warp_uniform(
        cute.arch.warp_idx(loc=loc, ip=ip), loc=loc, ip=ip
    )
    return warp_idx == warp


@dataclass(
    frozen=True
)  # frozen: the DSL reads a frozen dataclass inside its regions instead of carrying it
class TmemLease:
    columns: int  # the lease's columns (a power of two, or above 512 exclusive)
    holder: object  # smem slot receiving the allocated base address
    retrieve_barrier: (
        object  # NamedBarrier every tensor-memory role meets at after the allocation
    )
    allocator_warp: int
    two_cta: bool
    dealloc_mbar: object  # two-CTA: the pair's deallocation rendezvous (None otherwise)
    capability: str  # the DSL capability key of the allocation calls

    @dsl_user_op
    def init_dealloc_barrier(self, *, loc=None, ip=None):
        """Two-CTA: the allocating warp initialises the pair's deallocation barrier (one warp arrives), all fence."""
        if self.two_cta:

            def init():
                with cute.arch.elect_one(loc=loc, ip=ip):
                    cute.arch.mbarrier_init(
                        self.dealloc_mbar, WARP_SIZE, loc=loc, ip=ip
                    )

            if_generate(
                _is_warp(self.allocator_warp, loc=loc, ip=ip), init, loc=loc, ip=ip
            )
            cute.arch.mbarrier_init_fence(loc=loc, ip=ip)

    @dsl_user_op
    def allocate(self, *, loc=None, ip=None):
        if_generate(
            _is_warp(self.allocator_warp, loc=loc, ip=ip),
            lambda: cute.arch.alloc_tmem(
                self.columns,
                self.holder,
                is_two_cta=self.two_cta,
                arch=self.capability,
                loc=loc,
                ip=ip,
            ),
            loc=loc,
            ip=ip,
        )

    @dsl_user_op
    def wait(self, *, loc=None, ip=None):
        _barrier_sync_unaligned(
            self.retrieve_barrier.barrier_id,
            self.retrieve_barrier.num_threads,
            loc=loc,
            ip=ip,
        )

    @dsl_user_op
    def base(self, dtype=Float32, *, loc=None, ip=None):
        return cute.arch.retrieve_tmem_ptr(
            dtype, alignment=16, ptr_to_buffer_holding_addr=self.holder, loc=loc, ip=ip
        )

    @dsl_user_op
    def relinquish(self, *, loc=None, ip=None):
        if_generate(
            _is_warp(self.allocator_warp, loc=loc, ip=ip),
            lambda: cute.arch.relinquish_tmem_alloc_permit(
                is_two_cta=self.two_cta, loc=loc, ip=ip
            ),
            loc=loc,
            ip=ip,
        )

    @dsl_user_op
    def free(self, tmem_ptr, *, loc=None, ip=None):
        """The allocating warp deallocates; two-CTA: after both CTAs of the pair arrived at the rendezvous."""

        def dealloc():
            if self.two_cta:
                rank = cute.arch.make_warp_uniform(
                    cute.arch.block_idx_in_cluster(loc=loc, ip=ip), loc=loc, ip=ip
                )
                cute.arch.mbarrier_arrive(self.dealloc_mbar, rank ^ 1, loc=loc, ip=ip)
                cute.arch.mbarrier_wait(self.dealloc_mbar, 0, loc=loc, ip=ip)
            cute.arch.dealloc_tmem(
                tmem_ptr,
                self.columns,
                is_two_cta=self.two_cta,
                arch=self.capability,
                loc=loc,
                ip=ip,
            )

        if_generate(
            _is_warp(self.allocator_warp, loc=loc, ip=ip), dealloc, loc=loc, ip=ip
        )
