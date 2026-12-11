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


"""`ForwardKey`: the compile key and the one owner of `_con_cfg`, `N % 8` and the bias implication (no DSL import)."""

from dataclasses import dataclass

from .schema.enums import ContractTile, Direction, StoreMode, VIn, VOut

PAIR_192_MIN_N = (
    128  # exclusive: 128 < N <= 192 with N % 8 == 0 takes the 256 x 192 pair tile
)
PAIR_192_MAX_N = 192
ONE_CTA_MAX_N = (
    384  # N <= 384 takes the 128 x 128 one-CTA tile, larger N the 256 x 256 pair tile
)


def contract_tile_of(N):
    """`_con_cfg(N)`."""
    if PAIR_192_MIN_N < N <= PAIR_192_MAX_N and N % 8 == 0:
        return ContractTile.PAIR_192
    return ContractTile.ONE_CTA_128 if N <= ONE_CTA_MAX_N else ContractTile.PAIR_256


def store_mode_of(N):
    """`N % 8 == 0`: unpadded rows take TMA-stored boxes."""
    return StoreMode.TMA_BOX if N % 8 == 0 else StoreMode.DIRECT


_TILE_LEGACY = {
    ContractTile.ONE_CTA_128: (False, 128),
    ContractTile.PAIR_192: (True, 192),
    ContractTile.PAIR_256: (True, 256),
}


def legacy_con_cfg(N):
    """Today's `_con_cfg(N)` spelling (two_cta, NT) of `contract_tile_of(N)`."""
    return _TILE_LEGACY[contract_tile_of(N)]


@dataclass(frozen=True)
class ForwardKey:
    C: int
    D: int
    direction: Direction
    v_in: VIn
    v_out: VOut
    contract_tile: ContractTile
    store_mode: StoreMode

    def __post_init__(self):
        # the key's invariant: projection biases are bias-vector inputs of both sides
        if (
            self.v_in is VIn.PRESENT_WITH_PROJECTION_BIAS
            and self.v_out is not VOut.PRESENT
        ):
            raise ValueError("v_in PRESENT_WITH_PROJECTION_BIAS requires v_out PRESENT")

    @property
    def has_bias(self):
        return self.v_in is VIn.PRESENT_WITH_PROJECTION_BIAS

    @property
    def outgoing(self):
        return self.direction is Direction.OUTGOING

    @property
    def bias_state(self):
        """(has_bias, has_v_in, has_v_out) as ints: the bias dimension of a workload cell."""
        return (
            int(self.has_bias),
            int(self.v_in is not VIn.ABSENT),
            int(self.v_out is VOut.PRESENT),
        )

    @classmethod
    def from_problem(cls, C, D, outgoing, has_bias, has_v_in, has_v_out, N):
        return cls.from_legacy_tuple(
            (
                C,
                D,
                has_bias,
                outgoing,
                *_TILE_LEGACY[contract_tile_of(N)],
                store_mode_of(N) is StoreMode.TMA_BOX,
                has_v_in,
                has_v_out,
            )
        )

    @classmethod
    def from_legacy_tuple(cls, key):
        """Today's 9-tuple (C, D, has_bias, outgoing, con_two_cta, con_nt, tma_store, has_v_in, has_v_out)."""
        C, D, hb, og, c2, nt, tma, hvi, hvo = key
        tile = {v: k for k, v in _TILE_LEGACY.items()}[(bool(c2), int(nt))]
        v_in = (
            VIn.PRESENT_WITH_PROJECTION_BIAS
            if hb
            else (VIn.PRESENT if hvi else VIn.ABSENT)
        )
        if hb and not hvi:
            raise ValueError("has_bias without has_v_in")
        return cls(
            int(C),
            int(D),
            Direction.OUTGOING if og else Direction.INCOMING,
            v_in,
            VOut.PRESENT if hvo else VOut.ABSENT,
            tile,
            StoreMode.TMA_BOX if tma else StoreMode.DIRECT,
        )

    def legacy_tuple(self):
        c2, nt = _TILE_LEGACY[self.contract_tile]
        return (
            self.C,
            self.D,
            self.has_bias,
            self.outgoing,
            c2,
            nt,
            self.store_mode is StoreMode.TMA_BOX,
            self.v_in is not VIn.ABSENT,
            self.v_out is VOut.PRESENT,
        )

    @property
    def tag(self):
        return "_".join(str(int(v)) for v in self.legacy_tuple())
