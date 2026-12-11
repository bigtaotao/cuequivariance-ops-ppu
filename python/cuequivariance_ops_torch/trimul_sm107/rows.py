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


"""The catalog rows as data: `Row` (the traits every kernel class receives next to its model) and the row table. The
support evaluator reads the candidates from here and the catalog resolves over them; neither owns them.  No DSL
import."""

from dataclasses import dataclass, replace

from .schema.enums import (
    BarrierInit,
    ContractionKind,
    ContractTile,
    DrainOwner,
    EpilogueTileLoad,
    GateForm,
    OutputKind,
    OutputScratch,
    ProjectionKind,
    ReductionOrder,
    RingDepth,
    Stage,
    StoreTopology,
    StoreWarpRelease,
    TmemLeaseKind,
    WeightRing,
    WorkSchedule,
    XTileBuffers,
    XTileCopy,
)
from .schema.resources import POLICY


@dataclass(frozen=True)
class Row:
    """Row traits every kernel class receives next to its model: KIND, lifecycle choices and declared capabilities."""

    name: str
    kind: object
    specialises_bias: bool
    barrier_init: tuple  # BarrierInit per barrier group, in init order
    tmem_lease: TmemLeaseKind
    drain: DrainOwner
    reduction_order: object = (
        None  # RowStats / ColumnStats order where the row has statistics
    )
    gate_form: object = None
    epilogue_tile_load: object = None
    store_warp_release: object = None
    schedule: object = None
    ring_depth: object = None
    planes: int = 1
    x_buffers: object = None  # XTileBuffers: the resident projection's x tile buffers
    smem_budget: object = None  # the resident projection's smem budget: a policy literal the row is pinned to
    weight_ring: object = (
        None  # WeightRing: the resident projection's weight ring protocol
    )
    x_copy: object = None  # XTileCopy: where the resident projection copies a tile's x to tensor memory
    store_topology: object = (
        None  # StoreTopology: the contraction rows' TMA_BOX staging arrangement
    )
    writes_output: bool = False  # a projection row writing the gate plane into the output tensor (GLocation.OUTPUT_IN_PLACE)
    output_scratch: object = None  # OutputScratch: an output row reading its gate plane from the output tensor in place


PROJ_RESIDENT_X = Row(
    "PROJ_RESIDENT_X",
    ProjectionKind.RESIDENT_X_TMEM,
    True,
    (BarrierInit.LANE_PER_BARRIER, BarrierInit.LANE_PARALLEL_ARRAY),
    TmemLeaseKind.EPI_WARP0,
    DrainOwner.STORE_WARPS,
    ReductionOrder.FOUR_CHAIN,
    GateForm.HALF_TANH_GATE,
    EpilogueTileLoad.DATAPATH16_128x32,
    StoreWarpRelease.AFTER_OWN_READ,
    x_buffers=XTileBuffers.DOUBLE,
    smem_budget=POLICY.resident_x_smem_budget,
    weight_ring=WeightRing.FULL_SLOT,
    x_copy=XTileCopy.BEFORE_GATE_PASS,
)
PROJ_RESIDENT_X_SINGLE = Row(
    "PROJ_RESIDENT_X_SINGLE",
    ProjectionKind.RESIDENT_X_TMEM,
    True,
    (BarrierInit.LANE_PER_BARRIER, BarrierInit.LANE_PARALLEL_ARRAY),
    TmemLeaseKind.EPI_WARP0,
    DrainOwner.STORE_WARPS,
    ReductionOrder.FOUR_CHAIN,
    GateForm.HALF_TANH_GATE,
    EpilogueTileLoad.DATAPATH16_128x32,
    StoreWarpRelease.AFTER_OWN_READ,
    x_buffers=XTileBuffers.SINGLE,
    smem_budget=POLICY.resident_x_smem_budget,
    weight_ring=WeightRing.FULL_SLOT,
    x_copy=XTileCopy.BEFORE_GATE_PASS,
)
# [512, 512]'s candidate A: the single-buffer row with the half-slot ring (16 slots of 8 KiB released right after their
# MMA) and the next tile's x copied at the tile boundary; the width's base row, never a generic-floor candidate
PROJ_RESIDENT_X_HALF_SLOT = replace(
    PROJ_RESIDENT_X_SINGLE,
    name="PROJ_RESIDENT_X_HALF_SLOT",
    smem_budget=POLICY.resident_x_half_slot_smem_budget,
    weight_ring=WeightRing.HALF_SLOT,
    x_copy=XTileCopy.AT_TILE_BOUNDARY,
)
# ... plus the output gate's units after each tile's T-units (ProjGemmARG): the gate plane g written into the output
# tensor (GLocation.OUTPUT_IN_PLACE), read in place by OUT_RESIDENT_PROD, its coupled output row
PROJ_RESIDENT_X_HALF_SLOT_G = replace(
    PROJ_RESIDENT_X_HALF_SLOT,
    name="PROJ_RESIDENT_X_HALF_SLOT_G",
    kind=ProjectionKind.RESIDENT_X_TMEM_G,
    writes_output=True,
)
PROJ_WEIGHT_STATIONARY = Row(
    "PROJ_WEIGHT_STATIONARY",
    ProjectionKind.WEIGHT_STATIONARY,
    True,
    (BarrierInit.LANE_PER_BARRIER, BarrierInit.LANE_PARALLEL_ARRAY),
    TmemLeaseKind.EPI_WARP0,
    DrainOwner.STORE_WARPS,
    ReductionOrder.FOUR_CHAIN_WORDS,
    GateForm.HALF_TANH_GATE,
    EpilogueTileLoad.LANE_ROW_32x32,
    StoreWarpRelease.PREVIOUS_AFTER_GROUP_WAIT,
    smem_budget=POLICY.streamed_ring_budget,
)
PROJ_STREAMED = Row(
    "PROJ_STREAMED",
    ProjectionKind.STREAMED,
    False,
    (BarrierInit.ELECTED_LOOP,),
    TmemLeaseKind.EPI_WARP0,
    DrainOwner.EPI_BEFORE_EXIT_BARRIER,
    ReductionOrder.VECTOR,
    GateForm.HALF_TANH_GATE,
    EpilogueTileLoad.LANE_ROW_32x32,
)
OUT_RESIDENT_A = Row(
    "OUT_RESIDENT_A",
    OutputKind.RESIDENT_A,
    True,
    (BarrierInit.LANE_PER_BARRIER, BarrierInit.LANE_PARALLEL_ARRAY),
    TmemLeaseKind.EPI_WARP0,
    DrainOwner.EPI_AFTER_TMEM_RELEASE,
    ReductionOrder.VECTOR,
    GateForm.HALF_TANH_GATE,
    EpilogueTileLoad.LANE_ROW_32x32,
    schedule=WorkSchedule.STATIC_RANGE,
)
OUT_RESIDENT_A_BAND = Row(
    "OUT_RESIDENT_A_BAND",
    OutputKind.RESIDENT_A,
    True,
    (
        BarrierInit.LANE_PER_BARRIER,
        BarrierInit.ELECTED_LOOP,
        BarrierInit.LANE_PARALLEL_ARRAY,
    ),
    TmemLeaseKind.EPI_WARP0,
    DrainOwner.EPI_AFTER_TMEM_RELEASE,
    ReductionOrder.VECTOR,
    GateForm.HALF_TANH_GATE,
    EpilogueTileLoad.LANE_ROW_32x32,
    schedule=WorkSchedule.BAND_CLAIM,
)
OUT_WEIGHT_STATIONARY = Row(
    "OUT_WEIGHT_STATIONARY",
    OutputKind.WEIGHT_STATIONARY,
    True,
    (BarrierInit.LANE_PER_BARRIER, BarrierInit.LANE_PARALLEL_ARRAY),
    TmemLeaseKind.EPI_WARP0,
    DrainOwner.STORE_WARPS,
    ReductionOrder.VECTOR,
    GateForm.HALF_SCALED_VALUE,
    EpilogueTileLoad.DATAPATH16_128x32,
    StoreWarpRelease.PREVIOUS_AFTER_GROUP_WAIT,
)
OUT_RESIDENT_PROD = Row(
    "OUT_RESIDENT_PROD",
    OutputKind.RESIDENT_PROD,
    True,
    (BarrierInit.LANE_PER_BARRIER, BarrierInit.LANE_PARALLEL_ARRAY),
    TmemLeaseKind.EPI_WARP0,
    DrainOwner.STORE_WARPS,
    ReductionOrder.VECTOR,
    GateForm.HALF_TANH_GATE_BF16,
    EpilogueTileLoad.LANE_ROW_32x32,
    StoreWarpRelease.AFTER_OWN_READ,
    output_scratch=OutputScratch.GATE_PLANE,
)
OUT_STREAMED = Row(
    "OUT_STREAMED",
    OutputKind.STREAMED,
    False,
    (BarrierInit.ELECTED_LOOP,),
    TmemLeaseKind.EPI_WARP0,
    DrainOwner.EPI_BEFORE_EXIT_BARRIER,
    ReductionOrder.VECTOR,
    GateForm.HALF_TANH_GATE,
    EpilogueTileLoad.LANE_ROW_32x32,
)
WEIGHT_FOLD = Row(
    "WEIGHT_FOLD", Stage.FOLD, True, (), TmemLeaseKind.NONE, DrainOwner.NONE
)


def _con_row(name, ring_depth, store_topology, store_warp_release, planes=1):
    group = store_topology is StoreTopology.GROUP_STORE_WARP
    return Row(
        name,
        ContractionKind.PACKED_PLANES if planes > 1 else ContractionKind.PLANE_TILE,
        False,
        # the group staging ring's barriers (lane_per_barrier_init) before the pipelines under lane_parallel_arrays
        (BarrierInit.LANE_PER_BARRIER, BarrierInit.LANE_PARALLEL_ARRAY)
        if group
        else (BarrierInit.LANE_PARALLEL_ARRAY,),
        TmemLeaseKind.EPI_WARP0,
        # the store warps drain their own bulk groups; a per-warp ring's epilogue warps drain after the TMEM release
        DrainOwner.STORE_WARPS
        if group
        else DrainOwner.EPI_AFTER_TMEM_RELEASE_IF_TMA_BOX,
        epilogue_tile_load=EpilogueTileLoad.LANE_ROW_32x32,
        store_warp_release=store_warp_release,
        ring_depth=ring_depth,
        planes=planes,
        store_topology=store_topology,
    )


CON_1CTA_128 = _con_row(
    "CON_1CTA_128",
    RingDepth.STANDARD_220K,
    StoreTopology.GROUP_STORE_WARP,
    StoreWarpRelease.PREVIOUS_AFTER_GROUP_WAIT,
)
CON_PAIR_192 = _con_row(
    "CON_PAIR_192",
    RingDepth.STANDARD_220K,
    StoreTopology.GROUP_STORE_WARP,
    StoreWarpRelease.PREVIOUS_AFTER_GROUP_WAIT,
)
CON_PAIR_256 = _con_row(
    "CON_PAIR_256",
    RingDepth.STANDARD_220K,
    StoreTopology.GROUP_STORE_WARP,
    StoreWarpRelease.PREVIOUS_AFTER_GROUP_WAIT,
)
CON_PAIR_256_DEEP = _con_row(
    "CON_PAIR_256_DEEP",
    RingDepth.DEEP_320K,
    StoreTopology.GROUP_STORE_WARP,
    StoreWarpRelease.PREVIOUS_AFTER_GROUP_WAIT,
)
# the deep pair row with the per-warp staging (the published arrangement): a width-table refinement of CON_PAIR_256_DEEP
CON_PAIR_256_DEEP_PER_WARP = _con_row(
    "CON_PAIR_256_DEEP_PER_WARP", RingDepth.DEEP_320K, StoreTopology.PER_WARP, None
)
CON_1CTA_PACKED2 = _con_row(
    "CON_1CTA_PACKED2", RingDepth.STANDARD_220K, StoreTopology.PER_WARP, None, planes=2
)
CON_1CTA_PACKED4 = _con_row(
    "CON_1CTA_PACKED4", RingDepth.STANDARD_220K, StoreTopology.PER_WARP, None, planes=4
)
BASE_CONTRACTION_ROW = {
    ContractTile.ONE_CTA_128: CON_1CTA_128,
    ContractTile.PAIR_192: CON_PAIR_192,
    ContractTile.PAIR_256: CON_PAIR_256,
}
ROWS = {
    r.name: r
    for r in (
        PROJ_RESIDENT_X,
        PROJ_RESIDENT_X_SINGLE,
        PROJ_RESIDENT_X_HALF_SLOT,
        PROJ_RESIDENT_X_HALF_SLOT_G,
        PROJ_WEIGHT_STATIONARY,
        PROJ_STREAMED,
        OUT_RESIDENT_A,
        OUT_RESIDENT_A_BAND,
        OUT_WEIGHT_STATIONARY,
        OUT_RESIDENT_PROD,
        OUT_STREAMED,
        WEIGHT_FOLD,
        CON_1CTA_128,
        CON_PAIR_192,
        CON_PAIR_256,
        CON_PAIR_256_DEEP,
        CON_PAIR_256_DEEP_PER_WARP,
        CON_1CTA_PACKED2,
        CON_1CTA_PACKED4,
    )
}
# the candidates the support query evaluates, in preference order: the resident rows (two x buffers before one), the
# streamed floor last; the plain output rows likewise
PROJECTION_ROWS = (PROJ_RESIDENT_X, PROJ_RESIDENT_X_SINGLE, PROJ_STREAMED)
PLAIN_OUTPUT_ROWS = (OUT_RESIDENT_A, OUT_STREAMED)
