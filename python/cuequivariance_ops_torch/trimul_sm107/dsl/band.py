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


"""WorkSchedule.BAND_CLAIM (OUT_RESIDENT_A_BAND): every cluster owns whole m-tiles statically (BAND_STATIC_TILES) and
claims further whole m-tile visits at run time, at most DYN_Q per cluster, through the claim counter (`u_go[0:2]`).
The leader CTA's TMA warp claims -- an atomic add once the previous unit's first A k-block is free, so the claim's round
trip overlaps the current unit -- and publishes the claimed unit to every role of both CTAs (the stop protocol that
resets the counters stays in the kernel: its global stores are census'd at the kernel's site): slot dq of `dyn_full`
completes by its local arrive, in the peer by the st.async of the unit against the peer's expect-tx arrive.  Every
other role follows: past its static range it waits for slot dq and takes the published unit; the sentinel `total`
ends its loop.  A claimed unit is a whole m-tile visit (A loaded and released by that unit alone).

The startup advance: a cluster whose static range is empty (`t_beg >= t_end`) claims before its first unit -- every
role runs its advance once at `t_end - 1`.  Kept as the kernels had it; its removal is a prepared, separate change."""

from dataclasses import dataclass

import cutlass
import cutlass.cute as cute
from cutlass import Int32

from . import global_access as ga


@dataclass(
    frozen=True
)  # frozen: the DSL reads a frozen dataclass inside its regions instead of carrying it
class BandScheduler:
    DYN_Q: int  # claim slots per cluster
    dyn_full: object  # mbarrier array: slot q completes once claim q is published
    sDyn: object  # the published units, one per slot
    t_end: object  # end of the cluster's static range
    t_lim: object  # the loop sentinel: `total`
    dyn_base: object  # the first unit the claim counter hands out
    total: object

    @cute.jit
    def claimed(self, t):
        """A unit from `dyn_base` on is a claimed whole m-tile visit."""
        return t >= self.dyn_base

    @cute.jit
    def follow(self, t, dq):
        """A following role's next unit: the static range, then the published claims, then the sentinel."""
        if t + 1 < self.t_end:
            t = t + 1
        else:
            t = self.t_lim
            if dq < self.DYN_Q:
                cute.arch.mbarrier_wait(self.dyn_full + dq, 0)
                t = self.sDyn[dq]
            dq = dq + 1
        return t, dq

    @cute.jit
    def claim(self, t, dq, is_leader, lane, counter, ready):
        """The TMA warp's next unit: the leader claims after `ready()` (its wait on the previous unit's A k-block) and
        publishes to every role of both CTAs; the peer CTA's TMA warp follows the published slot."""
        if t + 1 < self.t_end:
            t = t + 1
        else:
            t = self.t_lim
            if dq < self.DYN_Q:
                if is_leader:
                    ready()
                    tk = Int32(0)
                    if lane == 0:
                        tk = ga.atomic(
                            "TMA",
                            "claim_counter",
                            cute.arch.atomic_add(counter.iterator, Int32(1)),
                        )
                    tk = cute.arch.shuffle_sync(tk, 0)
                    u = self.dyn_base + tk
                    if u > self.total:
                        u = self.total
                    if lane == 0:
                        self.sDyn[dq] = u
                        cute.arch.mbarrier_arrive(self.dyn_full + dq)
                        cute.arch.store_async_dsmem(
                            self.sDyn.iterator + dq, u, self.dyn_full + dq, 1
                        )
                    t = u
                else:
                    cute.arch.mbarrier_wait(self.dyn_full + dq, 0)
                    t = self.sDyn[dq]
            dq = dq + 1
        return t, dq

    @cute.jit
    def startup(self, t, dq, advance):
        """The startup advance: a cluster without static units advances once before its first unit (`advance(t, dq)`
        is the role's claim or follow)."""
        if t >= self.t_end:
            t = self.t_end - 1
            t, dq = advance(t, dq)
        return t, dq

    @cute.jit
    def peer_expect_claims(self, is_leader, lane):
        """The peer CTA's TMA warp arms every slot for the leader's st.async (4 bytes each)."""
        if not is_leader:
            if lane == 0:
                for q in cutlass.range_constexpr(self.DYN_Q):
                    cute.arch.mbarrier_arrive_and_expect_tx(self.dyn_full + q, 4)
