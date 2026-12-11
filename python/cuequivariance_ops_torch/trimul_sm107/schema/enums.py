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


"""Enumerations of the sm107 triMul library: problem axes, KIND tags, row axes and lifecycle choices (no DSL import)."""

from enum import Enum, IntEnum


class Direction(Enum):
    OUTGOING = "outgoing"
    INCOMING = "incoming"


class StoreMode(Enum):
    TMA_BOX = "tma_box"  # N % 8 == 0: TMA-stored boxes
    DIRECT = "direct"  # element stores into padded-row planes


class ContractTile(Enum):
    ONE_CTA_128 = "one_cta_128"
    PAIR_192 = "pair_192"
    PAIR_256 = "pair_256"


class VIn(Enum):
    ABSENT = "absent"
    PRESENT = "present"
    PRESENT_WITH_PROJECTION_BIAS = "present_with_projection_bias"


class VOut(Enum):
    ABSENT = "absent"
    PRESENT = "present"


class CtaGroup(IntEnum):
    ONE = 1
    TWO = 2


class ProjectionKind(Enum):
    RESIDENT_X_TMEM = "resident_x_tmem"
    RESIDENT_X_TMEM_G = "resident_x_tmem_g"  # ... plus the output gate's units: the gate plane g of the O6 composition
    WEIGHT_STATIONARY = "weight_stationary"
    STREAMED = "streamed"


class ContractionKind(Enum):
    PLANE_TILE = "plane_tile"
    PACKED_PLANES = "packed_planes"


class RingDepth(Enum):
    STANDARD_220K = 220
    DEEP_320K = 320


class XTileBuffers(Enum):
    DOUBLE = 2  # the next row tile's x loads into the other buffer
    SINGLE = 1  # ... into the same one, after this tile's TMEM copy and statistics


class WeightRing(Enum):
    FULL_SLOT = "full_slot"  # a ring slot holds both chunks of a k-block, released after the value pass (P1: stages >= num_k)
    HALF_SLOT = "half_slot"  # one chunk per slot in consumption order, released right after its MMA


class XTileCopy(Enum):
    BEFORE_GATE_PASS = "before_gate_pass"  # the tile's x is copied to tensor memory before its gate pass
    AT_TILE_BOUNDARY = "at_tile_boundary"  # ... behind the previous tile's last value MMA (x_free commits per k-block)


class OutRing(Enum):
    STANDARD = "standard"  # resident-A output weight ring: the standard smem budget
    OVERSIZED = "oversized"  # ... the oversized opt-in


class OutputKind(Enum):
    RESIDENT_A = "resident_a"
    WEIGHT_STATIONARY = "weight_stationary"
    RESIDENT_PROD = "resident_prod"  # one GEMM per position tile, prod resident in TMEM, the gate plane g from the projection (OutGemmRP)
    STREAMED = "streamed"


class WorkSchedule(Enum):
    STATIC_RANGE = "static_range"
    BAND_CLAIM = "band_claim"


class WeightResidency(Enum):
    RING = "ring"
    RESIDENT = "resident"


class ReductionOrder(Enum):
    VECTOR = "vector"
    FOUR_CHAIN = "four_chain"
    FOUR_CHAIN_WORDS = "four_chain_words"  # FOUR_CHAIN with the bf16 pairs widened per 32-bit word (shift / mask)


class GateForm(Enum):
    HALF_TANH_GATE = "half_tanh_gate"
    HALF_TANH_GATE_BF16 = "half_tanh_gate_bf16"  # HALF_TANH_GATE's arithmetic with the gate plane rounded to bf16 between the projection and the output kernel
    HALF_SCALED_VALUE = "half_scaled_value"


class OutputScratch(Enum):
    GATE_PLANE = "gate_plane"  # the output tensor holds the gate plane g between the projection and the output launch (GLocation.OUTPUT_IN_PLACE), read in place one unit ahead of the store


class EpilogueTileLoad(Enum):
    LANE_ROW_32x32 = "lane_row_32x32"
    DATAPATH16_128x32 = "datapath16_128x32"


class PartitionKind(Enum):
    CONTIGUOUS_FLOOR = "contiguous_floor"
    CONTIGUOUS_LPT = "contiguous_lpt"
    CONTIGUOUS_LPT_NB4_P1 = "contiguous_lpt_nb4_p1"
    TWO_UNIT_PAIRING = "two_unit_pairing"
    STRIDED = "strided"
    BAND_STATIC_TILES = "band_static_tiles"


class StoreWarpRelease(Enum):
    AFTER_OWN_READ = "after_own_read"
    PREVIOUS_AFTER_GROUP_WAIT = "previous_after_group_wait"


class StoreTopology(Enum):
    PER_WARP = "per_warp"  # each epilogue warp stages its 32 x 32 subtiles in its own ring and issues their boxes
    GROUP_STORE_WARP = "group_store_warp"  # a group's four warps stage one 128 x 32 buffer; the group's store warp issues and releases it


class BarrierInit(Enum):
    ELECTED_LOOP = "elected_loop"
    LANE_PER_BARRIER = "lane_per_barrier"
    LANE_PARALLEL_ARRAY = "lane_parallel_array"


class TmemLeaseKind(Enum):
    NONE = "none"
    EPI_WARP0 = "epi_warp0"


class DrainOwner(Enum):
    NONE = "none"
    EPI_BEFORE_EXIT_BARRIER = "epi_before_exit_barrier"
    EPI_AFTER_TMEM_RELEASE = "epi_after_tmem_release"
    EPI_AFTER_TMEM_RELEASE_IF_TMA_BOX = "epi_after_tmem_release_if_tma_box"
    STORE_WARPS = "store_warps"


class Stage(Enum):
    FOLD = "fold"
    PROJECTION = "projection"
    CONTRACTION = "contraction"
    OUTPUT = "output"
