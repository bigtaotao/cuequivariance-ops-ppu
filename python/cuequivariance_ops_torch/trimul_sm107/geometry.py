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


"""Geometry: the problem's tile vocabulary (the geometry module) and per-instance reduction geometry (no DSL import)."""

from dataclasses import dataclass

from .problem import store_mode_of
from .schema.enums import StoreMode


def align_up(x, a):
    return (x + a - 1) // a * a


DIRECT_PITCH_ALIGN = 64  # elements: 128 B T-plane rows for the DIRECT-store keys (a TMA operand row never straddles an L2 line)


def ceil_div(x, y):
    return (x + y - 1) // y


@dataclass(frozen=True)
class ProblemGeometry:
    """TN / NT / NBp / R of the packed projection weight and NTo / NBo of the output."""

    C: int
    D: int
    tn: int
    nto: int

    @property
    def TN(self):
        return self.tn

    @property
    def NT(self):
        return 2 * self.tn

    @property
    def NBp(self):
        return (2 * self.D) // self.tn

    @property
    def R(self):
        return self.NBp * self.NT

    @property
    def NTo(self):
        return self.nto

    @property
    def NBo(self):
        return self.C // self.nto

    # uv (fp32): [u_cat R | v_cat R | u_go C | v_go C | u_po C | v_po C]
    @property
    def uv_u_cat(self):
        return 0

    @property
    def uv_v_cat(self):
        return self.R

    @property
    def uv_u_go(self):
        return 2 * self.R

    @property
    def uv_v_go(self):
        return 2 * self.R + self.C

    @property
    def uv_u_po(self):
        return 2 * self.R + 2 * self.C

    @property
    def uv_v_po(self):
        return 2 * self.R + 3 * self.C

    @property
    def uvl(self):
        return 2 * self.R + 4 * self.C

    @property
    def W(self):
        return (
            self.R * self.C + self.C * self.C + self.C * self.D
        )  # bf16 elements of [W'cat | W'go | W'po]

    @property
    def wrows(self):
        return self.R + 2 * self.C

    @staticmethod
    def default_tn(D):
        return min(128, 2 * D)  # today's projection n-chunk

    @staticmethod
    def default_nto(C):
        return C if C <= 128 else 128  # today's output n-block

    @classmethod
    def of(cls, C, D):
        return cls(C, D, cls.default_tn(D), cls.default_nto(C))


@dataclass(frozen=True)
class Reduction:
    """One instance's own reduction: K, its k-block BK and the k-block count."""

    K: int
    BK: int

    @property
    def num_k(self):
        return self.K // self.BK

    @property
    def divisible(self):
        return self.K % self.BK == 0


@dataclass(frozen=True)
class PlaneGeometry:
    """Runtime plane geometry."""

    B: int
    N: int
    D: int

    @classmethod
    def pitch_align(cls, tma_store):
        """The T-plane row pitch alignment in elements: 8 for the TMA_BOX keys (the projection's flat NN store view
        needs Np = N), DIRECT_PITCH_ALIGN for the DIRECT keys (the entry's twin: `Pipeline.__call__`)."""
        return 8 if tma_store else DIRECT_PITCH_ALIGN

    @property
    def NN(self):
        return self.N * self.N

    @property
    def Np(self):
        return align_up(
            self.N, self.pitch_align(store_mode_of(self.N) is StoreMode.TMA_BOX)
        )

    @property
    def NNp(self):
        return align_up(self.NN, 8)

    @property
    def L(self):
        return self.B * self.D

    @property
    def plane(self):
        return self.N * self.Np
