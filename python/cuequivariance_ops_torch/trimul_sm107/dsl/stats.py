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


from dataclasses import dataclass

import cutlass
import cutlass.cute as cute
from cutlass import Float32
from cutlass._mlir.dialects import arith as _arith

from ..schema.enums import ReductionOrder


def _guard_zero(raw_variance, rstd, *, loc=None, ip=None):
    # Keep the variance/epsilon FMA in the caller intact and use a branch-free
    # select to suppress centered-weight residuals on exactly constant rows.
    return Float32(
        _arith.select(
            (raw_variance == Float32(0.0)).ir_value(),
            Float32(0.0).ir_value(),
            rstd.ir_value(),
            loc=loc,
            ip=ip,
        )
    )


# ----------------------------------------------------------------------------- RowStats (ReductionOrder axis)
# The statistics warps' per-row sums over C: one anchored shifted sum and one shifted square sum per row, the
# anchor being the row's first element (`anchor`); each order keeps its accumulation order and combination tree;
# the finish formula is the rows' (variance = a2 / C - mean^2).
@dataclass(
    frozen=True
)  # frozen: the DSL carries a mutable object through its loops, a frozen one it reads
class _RowVector:
    """ReductionOrder.VECTOR: one vector reduce per k-block into two scalar sums."""

    @staticmethod
    def zero():
        return Float32(0.0), Float32(0.0)

    @staticmethod
    def anchor(xr):
        return xr[0].to(Float32)

    @staticmethod
    @cute.jit
    def accumulate(a1, a2, xr, anc):
        xv = xr.load().to(Float32)
        dv = xv - anc
        a1 = a1 + dv.reduce(cute.ReductionOp.ADD, Float32(0.0), 0)
        a2 = a2 + (dv * dv).reduce(cute.ReductionOp.ADD, Float32(0.0), 0)
        return a1, a2

    @staticmethod
    @cute.jit
    def finish(a1, a2, C, eps):
        return _row_rstd(a1, a2, C, eps)


@dataclass(frozen=True)
class _RowFourChain:
    """ReductionOrder.FOUR_CHAIN: four independent f32x2 accumulator pairs per sum (chains of BK / 8 per k-block),
    summed as a balanced tree at the end."""

    @staticmethod
    def zero():
        return [Float32(0.0) for _ in range(8)], [Float32(0.0) for _ in range(8)]

    @staticmethod
    def anchor(xr):
        return xr[0].to(Float32)

    @staticmethod
    @cute.jit
    def accumulate(s1, s2, xr, anc):
        one = Float32(1.0)
        nanc = -anc
        for j in cutlass.range_constexpr(0, cute.size(xr), 8):
            for q in cutlass.range_constexpr(4):
                d0, d1 = cute.arch.fma_packed_f32x2(
                    (
                        xr[j + 2 * q].to(Float32),
                        xr[j + 2 * q + 1].to(Float32),
                    ),
                    (one, one),
                    (nanc, nanc),
                )
                s1[2 * q], s1[2 * q + 1] = cute.arch.fma_packed_f32x2(
                    (d0, d1), (one, one), (s1[2 * q], s1[2 * q + 1])
                )
                s2[2 * q], s2[2 * q + 1] = cute.arch.fma_packed_f32x2(
                    (d0, d1), (d0, d1), (s2[2 * q], s2[2 * q + 1])
                )
        return s1, s2

    @staticmethod
    @cute.jit
    def finish(s1, s2, C, eps):
        a1 = ((s1[0] + s1[1]) + (s1[2] + s1[3])) + ((s1[4] + s1[5]) + (s1[6] + s1[7]))
        a2 = ((s2[0] + s2[1]) + (s2[2] + s2[3])) + ((s2[4] + s2[5]) + (s2[6] + s2[7]))
        return _row_rstd(a1, a2, C, eps)


HI_HALF = (
    -65536
)  # 0xffff0000: the odd bf16 of a 32-bit word, already in its f32 bit position


@dataclass(frozen=True)
class _RowFourChainWords:
    """ReductionOrder.FOUR_CHAIN_WORDS: FOUR_CHAIN's accumulator pairs, order and anchor over the row read as 32-bit words
    (two bf16 each), the widening spelled as one shift (even element) and one mask (odd element) per word instead of the
    per-element conversion."""

    @staticmethod
    def zero():
        return [Float32(0.0) for _ in range(8)], [Float32(0.0) for _ in range(8)]

    @staticmethod
    @cute.jit
    def anchor(xr):
        xw = cute.recast_tensor(xr, cutlass.Int32)
        return (xw[0] << 16).bitcast(Float32)

    @staticmethod
    @cute.jit
    def accumulate(s1, s2, xr, anc):
        xw = cute.recast_tensor(xr, cutlass.Int32)
        one = Float32(1.0)
        nanc = -anc
        for j in cutlass.range_constexpr(0, cute.size(xw), 4):
            for q in cutlass.range_constexpr(4):
                w = xw[j + q]
                d0, d1 = cute.arch.fma_packed_f32x2(
                    ((w << 16).bitcast(Float32), (w & HI_HALF).bitcast(Float32)),
                    (one, one),
                    (nanc, nanc),
                )
                s1[2 * q], s1[2 * q + 1] = cute.arch.fma_packed_f32x2(
                    (d0, d1), (one, one), (s1[2 * q], s1[2 * q + 1])
                )
                s2[2 * q], s2[2 * q + 1] = cute.arch.fma_packed_f32x2(
                    (d0, d1), (d0, d1), (s2[2 * q], s2[2 * q + 1])
                )
        return s1, s2

    @staticmethod
    @cute.jit
    def finish(s1, s2, C, eps):
        return _RowFourChain.finish(s1, s2, C, eps)


@cute.jit
def _row_rstd(a1, a2, C, eps):
    m1 = a1 * (1.0 / C)
    return _guard_zero(a2, cute.math.rsqrt(a2 * (1.0 / C) - m1 * m1 + eps))


class RowStats:
    """The per-row statistics reduction of a `ReductionOrder`: `zero() -> state`, `anchor(xr) -> anc` (the row's first
    element in the order's own reading of the fragment), `accumulate(*state, xr, anc) -> state` per k-block row fragment
    `xr`, `finish(*state, C, eps) -> rstd`."""

    ORDERS = {
        ReductionOrder.VECTOR: _RowVector(),
        ReductionOrder.FOUR_CHAIN: _RowFourChain(),
        ReductionOrder.FOUR_CHAIN_WORDS: _RowFourChainWords(),
    }  # instances: a kernel-local class object cannot be carried through the DSL's loops

    @classmethod
    def of(cls, order):
        return cls.ORDERS[order]


# ----------------------------------------------------------------------------- ColumnStats (slices per group)
@dataclass(frozen=True)
class ColumnStats:
    """The statistics warps' per-position sums over D, `slices` d-slices of 8 elements per lane group: a common
    per-position anchor (the group's d = 0 lane, `anchor`), packed shifted sums per 8-wide fragment (`accumulate`),
    the group's recursive halving -- the 16-slice group first folds its two 8-slice halves -- after which lane l of
    the group keeps position l % 8 (`combine`), and the planes' finish formula in two halves (`shifted`, `rstd`: variance = (a2 - a1 *
    mean_delta) / D)."""

    slices: int  # d-slices of 8 elements per lane group: 8 or 16

    def __post_init__(self):
        assert self.slices in (8, 16), self.slices

    @staticmethod
    @cute.jit
    def anchor(anc, vb, lane, d):
        for e in cutlass.range_constexpr(8):
            anc[e] = cute.arch.shuffle_sync(vb[e].to(Float32), lane - d)

    @staticmethod
    @cute.jit
    def accumulate(a1, a2, vb, anc):
        for e in cutlass.range_constexpr(0, 8, 2):
            d0 = vb[e].to(Float32) - anc[e]
            d1 = vb[e + 1].to(Float32) - anc[e + 1]
            a1[e], a1[e + 1] = cute.arch.add_packed_f32x2((a1[e], a1[e + 1]), (d0, d1))
            a2[e], a2[e + 1] = cute.arch.fma_packed_f32x2(
                (d0, d1), (d0, d1), (a2[e], a2[e + 1])
            )

    @cute.jit
    def combine(self, a1, a2, d):
        if cutlass.const_expr(self.slices == 16):
            for e in cutlass.range_constexpr(8):
                a1[e] = a1[e] + cute.arch.shuffle_sync_bfly(a1[e], offset=8)
                a2[e] = a2[e] + cute.arch.shuffle_sync_bfly(a2[e], offset=8)
        for lvl in cutlass.range_constexpr(3):
            step = 4 >> lvl
            for e in cutlass.range_constexpr(step):
                keep1 = a1[e]
                send1 = a1[e + step]
                keep2 = a2[e]
                send2 = a2[e + step]
                if (d & step) != 0:
                    keep1 = a1[e + step]
                    send1 = a1[e]
                    keep2 = a2[e + step]
                    send2 = a2[e]
                recv1 = cute.arch.shuffle_sync_bfly(send1, offset=step)
                recv2 = cute.arch.shuffle_sync_bfly(send2, offset=step)
                a1[e] = keep1 + recv1
                a2[e] = keep2 + recv2

    @staticmethod
    @cute.jit
    def shifted(a1, a2, D):
        """The group's shifted variance numerator a2 - a1 * mean_delta (the planes' finish, first half)."""
        mean_delta = a1[0] * (1.0 / D)
        return a2[0] - a1[0] * mean_delta

    @staticmethod
    @cute.jit
    def rstd(q, D, eps):
        """rsqrt(q / D + eps) with the zero guard (the planes' finish, second half; the kernels place it after their
        statistics-slot wait)."""
        return _guard_zero(q, cute.math.rsqrt(q * (1.0 / D) + eps))
