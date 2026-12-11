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


"""`WorkspaceModel`: the one owner of the two flat scratch buffers' views and sizes (the resource model) -- one formula, in
Python ints for a workload and as expression trees over the runtime inputs for the manifest (`expressions`); the library
never allocates -- the adapter does, and `Workspace.initialise` zeroes the claim counter before standalone output
replays."""

import operator
from dataclasses import dataclass

from .geometry import PlaneGeometry, ProblemGeometry
from .schema import exprs
from .schema.widths import GLocation

BF16_BYTES = 2
FP32_BYTES = 4
CLAIM_COUNTER_WORDS = 2  # u_go[0:2] as Int32: the band scheduler's claim and stop counters (reset by WFold's u = 0 write)
PLANE_ALIGN = 8  # plane strides are multiples of 8 elements (Np by the key's pitch rule, NNp rounded up to 8): the T / prod bases stay TMA-aligned


@dataclass(frozen=True)
class View:
    name: str
    buffer: str  # "wsb" (bf16) or "wsf" (fp32)
    offset: int  # elements
    extent: int  # elements

    @property
    def byte_offset(self):
        return byte_offset(Ints, self.buffer, self.offset)


class Ints:
    """A workload's arithmetic: Python ints."""

    add, mul, floordiv, const = operator.add, operator.mul, operator.floordiv, int


class Trees:
    """The manifest's arithmetic: expression trees over the runtime inputs (`schema.exprs`)."""

    add = staticmethod(exprs.add)
    mul = staticmethod(exprs.mul)
    floordiv = staticmethod(exprs.floordiv)
    const = staticmethod(exprs.const)


def byte_offset(a, buffer, offset):
    """A view's byte offset in the arithmetic `a`; an offset free of runtime inputs stays one constant."""
    size = BF16_BYTES if buffer == "wsb" else FP32_BYTES
    return a.const(size * offset) if isinstance(offset, int) else a.mul(size, offset)


def layout(a, geometry, g_location, B, NN, NNp, L, plane):
    """The workspace's one formula in the arithmetic `a` over the plane quantities -- PlaneGeometry's for a workload,
    their expression twins for the manifest: the views as (name, buffer, element offset, element extent) in buffer
    order, then the bf16 and fp32 element counts.  `g_location` is the plan's gate-plane location (None without one):
    WORKSPACE_VIEW adds the g view behind rstd, the in-place form and a plan without one add nothing."""
    g = geometry
    # one T plane set: the a -> b and b -> prod offsets, divisible by 8
    t = a.mul(L, plane)
    positions = a.mul(B, NN)
    views = [
        # bf16 buffer wsb = [ W'cat (R x C) | W'go (C x C) | W'po (C x D) | a planes T | b planes T | prod ]
        ("wcat", "wsb", 0, g.R * g.C),
        ("wgo", "wsb", g.R * g.C, g.C * g.C),
        ("wpo", "wsb", g.R * g.C + g.C * g.C, g.C * g.D),
        ("t_a", "wsb", g.W, t),
        ("t_b", "wsb", a.add(g.W, t), t),
        ("prod", "wsb", a.add(g.W, a.mul(2, t)), a.mul(L, NNp)),
        # fp32 buffer wsf = [ uv | rstd(x) per position | g (WORKSPACE_VIEW only: the gate plane bf16 [NN, C, B] as fp32 words) ]
        ("uv", "wsf", 0, g.uvl),
        ("rstd", "wsf", g.uvl, positions),
    ]
    bf16 = a.add(g.W, a.add(a.mul(2, t), a.mul(L, NNp)))
    fp32 = a.add(g.uvl, positions)
    if g_location is GLocation.WORKSPACE_VIEW:
        extent = a.floordiv(a.mul(positions, g.C), 2)
        views.append(("g", "wsf", fp32, extent))
        fp32 = a.add(fp32, extent)
    return views, bf16, fp32


@dataclass(frozen=True)
class WorkspaceModel:
    geometry: ProblemGeometry
    planes: PlaneGeometry
    g_location: object  # GLocation of the plan's gate plane, None for a plan without one (`layout`): never defaulted

    @staticmethod
    def expressions(geometry, g_location, B, NN, NNp, L, plane):
        """The manifest's form, from the plane quantities' expression trees: {view: (buffer, byte offset)} and the bf16
        and fp32 element counts as trees over the runtime inputs."""
        views, bf16, fp32 = layout(Trees, geometry, g_location, B, NN, NNp, L, plane)
        return (
            {
                name: (buffer, byte_offset(Trees, buffer, off))
                for name, buffer, off, _ in views
            },
            bf16,
            fp32,
        )

    def _layout(self):
        p = self.planes
        return layout(
            Ints, self.geometry, self.g_location, p.B, p.NN, p.NNp, p.L, p.plane
        )

    def _view(self, name):
        return next((View(*v) for v in self._layout()[0] if v[0] == name), None)

    @property
    def wcat(self):
        return self._view("wcat")

    @property
    def wgo(self):
        return self._view("wgo")

    @property
    def wpo(self):
        return self._view("wpo")

    @property
    def t_off(self):
        return self.t_b.offset - self.t_a.offset  # a -> b plane offset, divisible by 8

    @property
    def p_off(self):
        return self.prod.offset - self.t_a.offset  # a -> prod offset, divisible by 8

    @property
    def t_a(self):
        return self._view("t_a")

    @property
    def t_b(self):
        return self._view("t_b")

    @property
    def prod(self):
        return self._view("prod")

    @property
    def bf16_elements(self):
        return self._layout()[1]

    @property
    def uv(self):
        return self._view("uv")

    @property
    def rstd(self):
        return self._view("rstd")

    @property
    def g(self):
        """The gate plane's view behind rstd (WORKSPACE_VIEW); None where the plane lives in `out` or does not exist."""
        return self._view("g")

    @property
    def fp32_elements(self):
        return self._layout()[2]

    @property
    def claim_counter(self):
        return View("claim_counter", "wsf", self.geometry.uv_u_go, CLAIM_COUNTER_WORDS)

    @property
    def views(self):
        return tuple(View(*v) for v in self._layout()[0])

    def byte_offsets(self):
        return {v.name: v.byte_offset for v in self.views}

    def check(self):
        assert self.t_off % PLANE_ALIGN == 0 and self.p_off % PLANE_ALIGN == 0
        for v in self.views:
            assert v.offset + v.extent <= (
                self.bf16_elements if v.buffer == "wsb" else self.fp32_elements
            ), v
        return True


class Workspace:
    """The adapter's two buffers behind one model; `initialise(zero)` zeroes the claim counter through the caller's
    `zero(buffer, element_offset, count)` (needed only before a standalone output-stage replay)."""

    def __init__(self, model, wsb, wsf):
        self.model, self.wsb, self.wsf = model, wsb, wsf

    def initialise(self, zero):
        c = self.model.claim_counter
        zero(self.wsf, c.offset, c.extent)
