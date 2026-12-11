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


"""The width table: the production widths [C, D] and, per width, the compositions of its stages as data -- the base row
per key class, the predicated candidates with their route predicates and thresholds, the contraction candidates refining
the inherited ones, the resident-A output's ring, the gate plane's location and the width's gate-cell data.  One owner,
read by the catalog (the candidate lists), the support query (the base row's preference), the gate-cell generator, the
record tool, the generator and the adapter; a width without a row is a generic width: the inherited heuristics select
its rows and nothing admits it.  No DSL import."""

from dataclasses import dataclass
from enum import Enum

from .enums import ContractTile, OutRing, StoreMode


class RoutePredicate(Enum):
    """The route predicates a predicated candidate may carry -- a closed vocabulary: the catalog builds the expression
    tree of each member and refuses anything else."""

    POSITIONS_AT_LEAST = "positions_at_least"  # B * N * N >= threshold
    POSITIONS_AT_MOST = "positions_at_most"  # B * N * N <= threshold
    BAND = "band"  # the band schedule's claim windows over the output grid (catalog._band_predicate)
    N_ODD = "n_odd"  # N % 2 == 1


class GLocation(Enum):
    """Where a composition with a gate-unit projection writes the gate plane g its output stage reads."""

    OUTPUT_IN_PLACE = "output_in_place"  # into `out`, overwritten in place by the output stage (no extra bytes)
    WORKSPACE_VIEW = "workspace_view"  # into its own workspace view


@dataclass(frozen=True)
class Predicated:
    """A predicated candidate: launched when its predicate holds (the first holding one of the stage wins)."""

    row: str
    predicate: RoutePredicate
    threshold: (
        object  # the predicate's position count for POSITIONS_*, None for BAND / N_ODD
    )


@dataclass(frozen=True)
class StageComposition:
    base: str  # index 0: the row launched when no predicate holds
    predicated: tuple  # Predicated records in dispatch order


@dataclass(frozen=True)
class KeyComposition:
    """The stage compositions of the width's keys with the given N-derived axes (None = every value of the axis)."""

    contract_tiles: object  # tuple of ContractTile, or None
    store_modes: object  # tuple of StoreMode, or None
    projection: StageComposition
    output: StageComposition

    def applies_to(self, key):
        return (
            self.contract_tiles is None or key.contract_tile in self.contract_tiles
        ) and (self.store_modes is None or key.store_mode in self.store_modes)


@dataclass(frozen=True)
class Refinement:
    """A contraction candidate the width adds ahead of the inherited candidate it refines (the catalog's contraction rule
    compiles that row): launched where the refined row's own predicate and every term hold, on the keys whose compiled
    set holds the refined row and whose store mode is listed."""

    row: str
    refines: str  # the inherited contraction row it is dispatched ahead of
    store_modes: object  # tuple of StoreMode, or None for every store mode
    terms: tuple  # (RoutePredicate, threshold) conjuncts beside the refined row's own predicate
    reason: str  # the decision and its evidence


@dataclass(frozen=True)
class WidthRow:
    C: int
    D: int
    compositions: tuple  # KeyComposition records: the first applying to a key is the key's; every key has one
    contraction: tuple  # Refinement records: the contraction candidates the width adds ahead of inherited ones
    out_ring: OutRing  # the resident-A output's weight ring at this width
    g_location: object  # GLocation where a composition writes a gate plane, None where none does
    gate_grid_n_max: (
        int  # the gate grid's largest N: the width's largest requirement cell
    )
    route_boundary_cells: (
        tuple  # (B, N) pairs: the route-boundary gate cells of the width's predicates
    )

    def composition(self, key):
        for c in self.compositions:
            if c.applies_to(key):
                return c
        raise ValueError(
            f"width [{self.C}, {self.D}]: no composition applies to key {key.tag}"
        )


# route thresholds in positions B * N * N, measured on the device of record
WT_MIN_POS = (
    1 << 17
)  # [256, 256]: the weight-stationary output wins over OutGemmAR from here (the reference kernel)
POS_RESIDENT_A_MAX_128 = (
    1 << 20
)  # [128, 128]: the resident-A output up to here, the streamed row above (-5..-14 % below, +1.8..+6.4 % above)
O6_MIN_POS = (
    1 << 18
)  # [512, 512]: the gate-unit projection with the resident-prod output from here (ties at the bound)
DEEP_PER_WARP_MIN_POS = (
    1 << 21
)  # [256, 256]: the deep pair contraction with the per-warp staging from here (its TMA_BOX keys)

# [128, 128]: the resident-A output up to B * N^2 = POS_RESIDENT_A_MAX_128 (-5..-14 % on the output stage below the
# bound, a tie at it), the streamed row above (+1.8..+6.4 % for resident-A there: the L2 reuse of prod / x by its tile order)
_OUT_RESIDENT_A_TO_1M = StageComposition(
    "OUT_RESIDENT_A",
    (
        Predicated(
            "OUT_STREAMED",
            RoutePredicate.POSITIONS_AT_LEAST,
            POS_RESIDENT_A_MAX_128 + 1,
        ),
    ),
)

WIDTH_ROWS = {
    (256, 256): WidthRow(
        256,
        256,
        (
            KeyComposition(
                None,
                None,
                StageComposition("PROJ_RESIDENT_X", ()),
                # today's branch order: the WT threshold first, then the band predicate, the plain row otherwise
                StageComposition(
                    "OUT_RESIDENT_A",
                    (
                        Predicated(
                            "OUT_WEIGHT_STATIONARY",
                            RoutePredicate.POSITIONS_AT_LEAST,
                            WT_MIN_POS,
                        ),
                        Predicated("OUT_RESIDENT_A_BAND", RoutePredicate.BAND, None),
                    ),
                ),
            ),
        ),
        (
            Refinement(
                "CON_PAIR_256_DEEP_PER_WARP",
                "CON_PAIR_256_DEEP",
                # the store topology is the TMA_BOX staging: a DIRECT key's deep kernel is the published one already
                (StoreMode.TMA_BOX,),
                ((RoutePredicate.POSITIONS_AT_LEAST, DEEP_PER_WARP_MIN_POS),),
                "the user's decision of 2026-11-01 from the pre-freeze crossover measurement at the 1400 / 4752 MHz "
                "lock: on the deep pair cells PER_WARP leads GROUP_STORE_WARP by 1.4-2.8 % on the complete forward at "
                "N 768-1024 with B >= 2, GROUP leads or ties (<= 0.3 %) elsewhere; B * N^2 >= 2^21 is the smallest "
                "single condition putting every > 1 % loser on PER_WARP",
            ),
        ),
        OutRing.STANDARD,
        None,
        2048,
        (  # packed / PAIR_192 / band / WT / DEEP route pins of the output rows, the deep per-warp refinement's two faces
            # (positions at B = 1, 2; N at B = 8)
            (1, 32),
            (1, 64),
            (1, 176),
            (1, 177),
            (1, 192),
            (1, 240),
            (1, 256),
            (1, 384),
            (1, 512),
            (1, 576),
            (1, 1448),
            (1, 1456),
            (2, 256),
            (2, 1016),
            (2, 1024),
            (4, 256),
            (8, 128),
            (8, 568),
            (8, 576),
        ),
    ),
    (384, 256): WidthRow(
        384,
        256,
        (
            KeyComposition(
                None,
                None,
                # one x buffer: two leave 4 weight stages for 6 k-blocks (P1); the single-buffer row holds 10
                StageComposition("PROJ_RESIDENT_X_SINGLE", ()),
                # the plain resident-A row alone: the weight-stationary row is ineligible (its TMEM A tile covers 256 of
                # the 384 output channels, S6) and the band row's resident weights (30 slots) do not fit beside the A tile
                StageComposition("OUT_RESIDENT_A", ()),
            ),
        ),
        (),
        OutRing.OVERSIZED,
        None,
        2047,
        (  # packed / PAIR_192 / contract-tile / DEEP route pins (no WT or band predicate at this width)
            (1, 32),
            (1, 64),
            (1, 176),
            (1, 177),
            (1, 192),
            (1, 384),
            (1, 512),
            (1, 576),
        ),
    ),
    (512, 512): WidthRow(
        512,
        512,
        (
            # the O6 composition on the PAIR_256 TMA_BOX keys (N > 384, N % 8 == 0): candidate A as the base, the
            # gate-unit projection with the resident-prod output from O6_MIN_POS positions under one predicate
            KeyComposition(
                (ContractTile.PAIR_256,),
                (StoreMode.TMA_BOX,),
                StageComposition(
                    "PROJ_RESIDENT_X_HALF_SLOT",
                    (
                        Predicated(
                            "PROJ_RESIDENT_X_HALF_SLOT_G",
                            RoutePredicate.POSITIONS_AT_LEAST,
                            O6_MIN_POS,
                        ),
                    ),
                ),
                StageComposition(
                    "OUT_STREAMED",
                    (
                        Predicated(
                            "OUT_RESIDENT_PROD",
                            RoutePredicate.POSITIONS_AT_LEAST,
                            O6_MIN_POS,
                        ),
                    ),
                ),
            ),
            # every other key: candidate A with the streamed output (the DIRECT keys by the named decline S6 of the
            # O6 rows: the gate plane's position groups of 8 need N % 8 == 0)
            KeyComposition(
                None,
                None,
                StageComposition("PROJ_RESIDENT_X_HALF_SLOT", ()),
                StageComposition("OUT_STREAMED", ()),
            ),
        ),
        (),
        OutRing.STANDARD,
        GLocation.OUTPUT_IN_PLACE,  # the O6 composition writes its gate plane into the output tensor
        1447,
        (  # the O6 crossing at B = 1 (504 below, 512 at 2^18) and B = 2, the tile flip 384 / 392, the deep ring 576
            (1, 384),
            (1, 392),
            (1, 504),
            (1, 512),
            (1, 576),
            (2, 392),
            (2, 512),
        ),
    ),
    (128, 128): WidthRow(
        128,
        128,
        (
            # TMA_BOX keys (N % 8 == 0): the weight-stationary projection alone
            KeyComposition(
                None,
                (StoreMode.TMA_BOX,),
                StageComposition("PROJ_WEIGHT_STATIONARY", ()),
                _OUT_RESIDENT_A_TO_1M,
            ),
            # DIRECT keys: the weight-stationary projection's coalesced row stores at even N; odd N (2 B lanes,
            # measured 3-11 % behind) is a named decline to the generic row until a 2-position-lane variant qualifies
            KeyComposition(
                None,
                (StoreMode.DIRECT,),
                StageComposition(
                    "PROJ_WEIGHT_STATIONARY",
                    (Predicated("PROJ_STREAMED", RoutePredicate.N_ODD, None),),
                ),
                _OUT_RESIDENT_A_TO_1M,
            ),
        ),
        (),
        OutRing.STANDARD,
        None,
        2895,
        (  # packed / PAIR_192 / tile / DEEP route pins, the odd / even store-mode boundary of the DIRECT keys and
            # both sides of the output bound (1024^2 = 2^20 = 4 x 512^2)
            (1, 32),
            (1, 64),
            (1, 129),
            (1, 130),
            (1, 136),
            (1, 192),
            (1, 200),
            (1, 384),
            (1, 385),
            (1, 392),
            (1, 576),
            (1, 1024),
            (1, 1032),
            (4, 512),
            (5, 512),
            (1, 1286),
            (4, 1286),
            (1, 2895),
            (16, 129),
        ),
    ),
}
PRODUCTION_WIDTHS = frozenset(WIDTH_ROWS)


def width_row(C, D):
    """The width's row; None for a generic width."""
    return WIDTH_ROWS.get((int(C), int(D)))


def refined_row(C, D, row):
    """The inherited row a width's contraction refinement is dispatched in place of (an expectation naming the inherited
    row is met by its refinement: the refinement holds only where the inherited row's own predicate does); `row` itself
    when it refines nothing."""
    width = width_row(C, D)
    return next(
        (
            r.refines
            for r in (width.contraction if width is not None else ())
            if r.row == row
        ),
        row,
    )


def out_ring_of(C, D):
    """The resident-A output's weight ring at the width: the row's, STANDARD for a generic width (the inherited ring)."""
    row = width_row(C, D)
    return row.out_ring if row is not None else OutRing.STANDARD


def is_production(C, D):
    return (int(C), int(D)) in PRODUCTION_WIDTHS


def domain_of(C, D):
    """The evidence domain of a width's keys and cells."""
    return "production" if is_production(C, D) else "generic"
