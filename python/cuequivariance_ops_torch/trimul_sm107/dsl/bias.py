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


"""Bias-vector staging: the epilogue warps copy the fp32 bias vectors into shared memory (`sUV`), `threads` elements
per pass, every element guarded against the vector length, then meet at the staging barrier.  `fill(idx, put)` is the
kernel's map from vector element `idx` to its stores, each `put(slot, value)` issued in the kernel's own order (a read
right before its store; the operand layout is the kernel's).  With `permute_8wide`, the elements from `permute_from` on
go to their permuted slot inside each 32-element block, so that a thread's 8 columns of the 16-datapath mapping (pairs
8 apart) become one contiguous 8-float run; `fill` then stores element idx at slot idx and is traced inside the branch
that stores it.  The weight-stationary kernel keeps its bias vectors in registers: not this component."""

from dataclasses import dataclass

from cutlass.cutlass_dsl import if_generate

from .barriers import NamedBarrier

STAGING_BARRIER_ID = 4


def permuted_8wide(idx):
    j = idx % 32
    pj = (j % 8) // 2 * 8 + (j // 8) * 2 + j % 2
    return idx - j + pj


@dataclass(frozen=True)
class BiasVectorStaging:
    permute_8wide: bool
    threads: int  # the staging warps' threads: 32 x EPI_WARPS

    def stage(self, sUV, count, tidx, fill, permute_from=0):
        for i in range((count + self.threads - 1) // self.threads):
            idx = tidx + self.threads * i

            def store(idx=idx):
                def put(slot, value):
                    sUV[slot] = value

                if self.permute_8wide:
                    pslot = permuted_8wide(
                        idx
                    )  # before the branch, as the kernels had it

                    def put_permuted(slot, value):
                        assert slot is idx, (
                            "the permutation is over element indices: fill stores element idx at slot idx"
                        )
                        sUV[pslot] = value

                    if_generate(
                        idx >= permute_from,
                        lambda: fill(idx, put_permuted),
                        lambda: fill(idx, put),
                    )
                else:
                    fill(idx, put)

            if_generate(idx < count, store)
        NamedBarrier(
            barrier_id=STAGING_BARRIER_ID, num_threads=self.threads
        ).arrive_and_wait()
