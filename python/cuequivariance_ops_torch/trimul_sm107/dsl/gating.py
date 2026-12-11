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


"""The gated-epilogue math (one component, `GateForm` x bias presence): the gate pre-activation `g * half_rstd (+ v_g)`,
the tanh, the gate `fma(t, h, h)` (h = 0.5 * mask or 0.5) and the value `p * rstd (+ v_p)` combined with the gate --
HALF_TANH_GATE: `value * gate`; HALF_SCALED_VALUE: `fma(value, t, value)` with half-scaled rstd and value bias (the
half-scaled affine convention).  Every op is the packed f32x2 form of the kernels, in their order; the per-pair operands
come from the kernel through `pair(i) -> (lo, hi)` callables, so the component owns the arithmetic and the kernels the
register layout."""

from dataclasses import dataclass

import cutlass
import cutlass.cute as cute

from ..schema.enums import GateForm


# ----------------------------------------------------------------------------- pair sources: `pair(i) -> (lo, hi)` for elements i, i + 1
@dataclass(frozen=True)
class Same:
    """(x, x): one scalar for both elements (a row's rstd, half rstd or half mask)."""

    x: object

    def __call__(self, i):
        return (self.x, self.x)


@dataclass(frozen=True)
class Pairs:
    """(t[i], t[i + 1]): the fragment's own elements."""

    t: object

    def __call__(self, i):
        return (self.t[i], self.t[i + 1])


@dataclass(frozen=True)
class HalfPairs:
    """(t[i] * 0.5, t[i + 1] * 0.5): the fragment's elements halved (half rstd for the gate)."""

    t: object

    def __call__(self, i):
        return (self.t[i] * 0.5, self.t[i + 1] * 0.5)


@dataclass(frozen=True)
class Groups8:
    """(t[k], t[k + 1]) with k = 2 * ((i // 4) % 4): an 8-wide bias / statistics fragment, one pair per four
    consecutive accumulator pairs (the 16-wide datapath's element order)."""

    t: object

    def __call__(self, i):
        k = 2 * ((i // 4) % 4)
        return (self.t[k], self.t[k + 1])


@dataclass(frozen=True)
class SmemPairs:
    """(s[base + i], s[base + i + 1]): a bias slice read from shared memory per pair (no register copy of the slice)."""

    s: object
    base: object

    def __call__(self, i):
        return (self.s[self.base + i], self.s[self.base + i + 1])


@dataclass(frozen=True)
class Gate:
    """fma(t, h, h) formed inside the value loop: the HALF_TANH_GATE gate of a kernel that keeps tanh in the fragment."""

    t: object
    h: object

    def __call__(self, i):
        return cute.arch.fma_packed_f32x2(
            (self.t[i], self.t[i + 1]), self.h(i), self.h(i)
        )


@dataclass(
    frozen=True
)  # frozen: the DSL reads a frozen dataclass inside its loops instead of carrying it
class GatedEpilogueMath:
    form: GateForm
    bias: bool  # the bias vectors are applied (fma) or absent (mul)

    @cute.jit
    def pre_gate(self, rG, n, scale, v_g):
        """g <- g * half_rstd (+ v_g) over the fragment's `n` elements, pairwise."""
        for i in cutlass.range_constexpr(0, n, 2):
            if cutlass.const_expr(self.bias):
                rG[i], rG[i + 1] = cute.arch.fma_packed_f32x2(
                    (rG[i], rG[i + 1]), scale(i), v_g(i)
                )
            else:
                rG[i], rG[i + 1] = cute.arch.mul_packed_f32x2(
                    (rG[i], rG[i + 1]), scale(i)
                )

    @staticmethod
    @cute.jit
    def tanh(rG):
        rG.store(cute.tanh(rG.load(), fastmath=True))

    @staticmethod
    @cute.jit
    def gate(rG, n, h):
        """t <- fma(t, h, h) in place: the HALF_TANH_GATE gate kept in the fragment for the value half."""
        for i in cutlass.range_constexpr(0, n, 2):
            rG[i], rG[i + 1] = cute.arch.fma_packed_f32x2(
                (rG[i], rG[i + 1]), h(i), h(i)
            )

    @cute.jit
    def value(self, rP, n, scale, v_p, gate):
        """p <- combine(p * rstd (+ v_p), gate(i)) over the fragment's `n` elements, pairwise."""
        for i in cutlass.range_constexpr(0, n, 2):
            if cutlass.const_expr(self.bias):
                p0, p1 = cute.arch.fma_packed_f32x2(
                    (rP[i], rP[i + 1]), scale(i), v_p(i)
                )
            else:
                p0, p1 = cute.arch.mul_packed_f32x2((rP[i], rP[i + 1]), scale(i))
            if cutlass.const_expr(
                self.form is not GateForm.HALF_SCALED_VALUE
            ):  # the tanh gate forms multiply (the gate fp32, or rounded to bf16 between kernels)
                rP[i], rP[i + 1] = cute.arch.mul_packed_f32x2((p0, p1), gate(i))
            else:
                rP[i], rP[i + 1] = cute.arch.fma_packed_f32x2(
                    (p0, p1), gate(i), (p0, p1)
                )
