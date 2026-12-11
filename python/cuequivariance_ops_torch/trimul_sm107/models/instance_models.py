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


"""Stage models: the one resolved, immutable record per instance (stages, TMEM, roles, footprint, cluster, residency).

Each `build` transliterates the kernel constructor it replaces; the pins of the resource model are tests.  No DSL import.
"""

from dataclasses import dataclass, field

from ..geometry import Reduction
from ..schema.enums import (
    CtaGroup,
    Direction,
    EpilogueTileLoad,
    OutputKind,
    PartitionKind,
    ProjectionKind,
    StoreMode,
    StoreTopology,
    StoreWarpRelease,
    WeightResidency,
    WorkSchedule,
    ContractionKind,
    OutRing,
    WeightRing,
    XTileBuffers,
    XTileCopy,
)
from ..schema.resources import SM107
from ..schema.widths import GLocation
from .footprint import I32, I64, Field, Footprint, Region, tmem_allocation
from .roles import Role, RoleTable

STAT_BYTES = 2 * 128 * 2 * 4  # sStat (2, 128, 2) fp32 of the row-statistics ring
EPI_TILE_BYTES = 32 * 32 * 2  # one bf16 32 x 32 staging tile
GROUP_TILE_BYTES = (
    128 * 32 * 2
)  # one bf16 128 x 32 group staging tile (DATAPATH16 epilogues)
MMA_M_PER_CTA = 128
G_TILE_BYTES = (
    128 * 128 * 2
)  # one bf16 [128 rows x 128 gate channels] staging tile of the projection's gate units
DEALLOC_FIELDS = (
    Field("tmem_dealloc_mbar", I64, 1, array=False),
    Field("tmem_holding_buffer", I32, 1, array=False),
)


@dataclass(frozen=True)
class WeightFoldModel:
    C: int
    D: int
    TN: int
    NT: int
    NBp: int
    has_bias: bool
    v_in_eff: bool
    v_out_eff: bool
    ROWS_PER_CTA: int = 32  # one warp per folded row, 32 warps per CTA

    @property
    def R(self):
        return self.NBp * self.NT

    @property
    def wrows(self):
        return self.R + 2 * self.C

    @property
    def roles(self):
        return RoleTable((Role("ROW", self.ROWS_PER_CTA),), epi_warps=0)

    @property
    def block(self):
        return self.roles.threads

    def grid(self):
        return (self.wrows + self.ROWS_PER_CTA - 1) // self.ROWS_PER_CTA

    @property
    def footprint(self):
        return Footprint((), ())

    @property
    def cluster(self):
        return (1, 1, 1)


@dataclass(frozen=True)
class ProjResidentXModel:
    """PROJ_RESIDENT_X (class ProjGemmAR): x row tile resident in SMEM then TMEM, weights through a ring."""

    kind = ProjectionKind.RESIDENT_X_TMEM
    C: int
    D: int
    TN: int
    NT: int
    NB: int
    store_mode: StoreMode
    v_eff: bool
    partition: PartitionKind
    stages: int
    smem_budget: int
    weight_ring: WeightRing  # the ring's slot granularity and release point
    x_copy: XTileCopy  # where a tile's x is copied to tensor memory
    EPI_WARPS: int = 8
    SW: int = 4
    G: int = 2
    EPI_REGS: int = 192
    STATS_REGS: int = 88
    CTRL_REGS: int = 40
    W_FIRST_MAX_UNITS: int = 32  # unit ranges up to this length issue W before the next row tile's x prefetch
    V: int = 2
    BK: int = 64
    XB: int = 2  # resident x buffers (XTileBuffers): with two the next row tile loads during the current one
    EB: int = 3  # staging buffers per epilogue group
    CHUNKS: int = 2  # gate and value halves of an n-block are separate MMA chunks
    acc_slots: int = (
        3  # gate / value / one spare; the x row tile takes the fourth 128-column block
    )
    SPARE_SLOT_MAX_COLS: int = SM107.tmem_columns_max  # the spare slot is kept only where 3 slots + the x tile fit the exclusive allocation's capacity (one owner)
    MAX_STAGES: int = 8
    MAX_STAGES_SINGLE_X: int = 12  # one x buffer: the freed slots deepen the ring
    MIN_STAGES: int = 2
    # the admitted pairing no catalog row selects: one x buffer, the half-slot ring, each tile's x copied before its gate
    # pass -- the named alternative of the tile-boundary copies, flip-compiled by the [512, 512] DSL rows test
    HALF_SLOT_COPY_BEFORE_GATE = (
        XTileBuffers.SINGLE,
        WeightRing.HALF_SLOT,
        XTileCopy.BEFORE_GATE_PASS,
    )

    @classmethod
    def check_axes(cls, x_buffers, weight_ring, x_copy, smem_budget):
        """The row axes the model derives from, validated before any resource: members of their enums (a missing or
        foreign value never defaults), the pairings the protocol supports (the half-slot ring copies no x in its k-loop,
        so it needs one x buffer; the tile-boundary copies ride the half-slot ring's x_free commits)."""
        for name, value, enum in (
            ("x_buffers", x_buffers, XTileBuffers),
            ("weight_ring", weight_ring, WeightRing),
            ("x_copy", x_copy, XTileCopy),
        ):
            if not isinstance(value, enum):
                raise ValueError(f"{name} {value!r} is not a {enum.__name__} member")
        if (
            not isinstance(smem_budget, int)
            or isinstance(smem_budget, bool)
            or smem_budget <= 0
        ):
            raise ValueError(
                f"smem_budget {smem_budget!r} is not a positive byte count"
            )
        if weight_ring is WeightRing.HALF_SLOT and x_buffers is not XTileBuffers.SINGLE:
            raise ValueError(
                "the half-slot ring needs one x buffer (its k-loop copies no x)"
            )
        if (
            x_copy is XTileCopy.AT_TILE_BOUNDARY
            and weight_ring is not WeightRing.HALF_SLOT
        ):
            raise ValueError(
                "tile-boundary x copies need the half-slot ring (the x_free commits sit in its k-loop)"
            )

    @classmethod
    def derive(cls, geometry, x_buffers, smem_budget, staging_bytes):
        """The resident projection's resource derivation, shared by its forms: (C, D, TN, NT, NB, XB, stages,
        partition, acc_slots) under the budget less `staging_bytes` -- a form's own staging beyond the T-units' (0 for
        the base row)."""
        C, D, TN, NT, NB = (
            geometry.C,
            geometry.D,
            geometry.TN,
            geometry.NT,
            geometry.NBp,
        )
        num_k = C // cls.BK
        XB = x_buffers.value
        a_bytes = XB * num_k * MMA_M_PER_CTA * cls.BK * 2
        b_stage = (NT // cls.V) * cls.BK * 2
        epi_bytes = (
            cls.EB * cls.G * GROUP_TILE_BYTES
        )  # charged in both store modes (DIRECT allocates less)
        uv_len = 2 * NB * NT
        budget = (
            smem_budget - a_bytes - epi_bytes - uv_len * 4 - STAT_BYTES - staging_bytes
        )
        max_stages = (
            cls.MAX_STAGES
            if x_buffers is XTileBuffers.DOUBLE
            else cls.MAX_STAGES_SINGLE_X
        )
        stages = max(cls.MIN_STAGES, min(max_stages, budget // b_stage))
        partition = (
            PartitionKind.CONTIGUOUS_LPT_NB4_P1
            if NB == 4
            else PartitionKind.CONTIGUOUS_LPT
        )
        # two slots where the spare one does not fit beside the x tile (the epilogue releases the gate slot after its
        # loads, so two slots never stall an MMA unit longer than the epilogue)
        x_cols = (cls.BK // 2) * num_k
        acc_slots = 3 if 3 * TN + x_cols <= cls.SPARE_SLOT_MAX_COLS else 2
        return C, D, TN, NT, NB, XB, stages, partition, acc_slots

    @classmethod
    def build(
        cls, geometry, store_mode, v_eff, x_buffers, weight_ring, x_copy, smem_budget
    ):
        cls.check_axes(x_buffers, weight_ring, x_copy, smem_budget)
        C, D, TN, NT, NB, XB, stages, partition, acc_slots = cls.derive(
            geometry, x_buffers, smem_budget, 0
        )
        return cls(
            C,
            D,
            TN,
            NT,
            NB,
            store_mode,
            v_eff,
            partition,
            stages,
            smem_budget,
            weight_ring,
            x_copy,
            XB=XB,
            acc_slots=acc_slots,
        )

    @property
    def tma_store(self):
        return self.store_mode is StoreMode.TMA_BOX

    @property
    def reduction(self):
        return Reduction(self.C, self.BK)

    @property
    def num_k(self):
        return self.reduction.num_k

    @property
    def uv_len(self):
        return 2 * self.NB * self.NT

    @property
    def slot_chunks(self):
        return (
            self.CHUNKS if self.weight_ring is WeightRing.FULL_SLOT else 1
        )  # chunks per ring slot: both of a k-block, or one

    @property
    def ring_slots(self):
        return self.stages * self.CHUNKS // self.slot_chunks

    @property
    def X_TMEM_COL(self):
        return self.acc_slots * self.TN

    @property
    def x_tmem_cols(self):
        return (
            (self.BK // 2) * self.num_k
        )  # x row tile: 128 lanes x BK/2 columns per k-block x num_k k-blocks

    @property
    def tmem_extent(self):
        return (
            self.acc_slots * self.TN + self.x_tmem_cols
        )  # 512 at C = 256; 576 (exclusive) at C = 384

    def tmem(self, arch):
        return tmem_allocation(self.tmem_extent, arch)

    @property
    def tmem_cols(self):
        return self.tmem(SM107)[0]

    @property
    def tmem_exclusive(self):
        return self.tmem(SM107)[1]

    @property
    def mma_tiler(self):
        return (MMA_M_PER_CTA * self.V, self.TN, self.BK)

    @property
    def footprint(self):
        fields = (
            Field("x_mbar", I64, self.XB * self.num_k * 2),
            Field("w_mbar", I64, self.ring_slots * 2),
            Field("acc_mbar_ptr", I64, self.acc_slots * 2),
            Field("stat_full", I64, 2),
            Field("stat_empty", I64, 2),
            Field("st_staged", I64, self.EB * self.G),
            Field("st_free", I64, self.EB * self.G),
        )
        if (
            self.x_copy is XTileCopy.AT_TILE_BOUNDARY
        ):  # x k-block k is dead once the tile's last value MMA k completes
            fields = fields + (Field("x_free_mbar", I64, self.num_k),)
        fields = fields + DEALLOC_FIELDS
        a_bytes = self.XB * self.num_k * MMA_M_PER_CTA * self.BK * 2
        b_bytes = (
            self.stages * self.CHUNKS * (self.TN // self.V) * self.BK * 2
        )  # the MMA N is TN: one chunk per stage slot
        if self.tma_store:
            sE = Region("sE_all", self.EB * self.G * GROUP_TILE_BYTES, 1024)
        else:
            sE = Region("sE_all", self.EPI_WARPS * 2 * EPI_TILE_BYTES, 128)
        regions = (
            Region("sA", a_bytes, 1024),
            Region("sB", b_bytes, 1024),
            Region("sUV", self.uv_len * 4, 16),
            Region("sStat", STAT_BYTES, 16),
            sE,
        )
        return Footprint(fields, regions)

    @property
    def roles(self):
        return RoleTable(
            (
                Role("EPI", self.EPI_WARPS, self.EPI_REGS),
                Role("STATS", self.SW, self.STATS_REGS),
                Role("MMA", 1, self.CTRL_REGS),
                Role("TMA", 1, self.CTRL_REGS),
                Role("STORE", 2, self.CTRL_REGS),
            ),
            epi_warps=self.EPI_WARPS,
            pins_launch_budget=True,
        )

    @property
    def tmem_barrier_threads(self):
        return self.roles.tmem_barrier_threads

    @property
    def MMA_WARP(self):
        return self.roles.offset("MMA")

    @property
    def TMA_WARP(self):
        return self.roles.offset("TMA")

    @property
    def STATS_WARP0(self):
        return self.roles.offset("STATS")

    @property
    def STORE_WARP0(self):
        return self.roles.offset("STORE")

    @property
    def NUM_WARPS(self):
        return self.roles.warps

    @property
    def block(self):
        return 32 * self.NUM_WARPS

    @property
    def cluster(self):
        return (self.V, 1, 1)

    min_blocks_per_mp = 1

    @property
    def weight_stages_cover_num_k(self):
        """P1, the ring's progress rule: a full-slot ring holds all num_k weight handles of the gate pass before the
        value pass releases any (stages >= num_k); a half-slot ring releases every slot right after its MMA, so one
        slot in flight suffices."""
        if self.weight_ring is WeightRing.HALF_SLOT:
            return self.ring_slots >= 1
        return self.stages >= self.num_k


@dataclass(frozen=True)
class ProjWeightStationaryModel:
    """PROJ_WEIGHT_STATIONARY (class ProjGemmWS): W'cat resident in TMEM as the A tiles (value channels, gate
    channels), positions streamed as B through a ring of unit-stages; accumulator [channel lane][position column]."""

    kind = ProjectionKind.WEIGHT_STATIONARY
    C: int
    D: int
    TN: int
    NT: int
    NB: int
    store_mode: StoreMode
    v_eff: bool
    stages: int
    smem_budget: int
    EPI_WARPS: int = 8
    SW: int = 4
    G: int = 2
    EPI_REGS: int = 192
    STATS_REGS: int = 88
    CTRL_REGS: int = 40
    V: int = 2
    BK: int = 64
    NP: int = 128  # positions per unit (MMA N); both CTAs of the pair hold the unit's 128 accumulator columns
    TILES: int = 2  # resident A tiles: value channels, gate channels
    EB: int = 2  # staging buffers per epilogue group
    acc_slots: int = (
        3  # gate / value / one spare, so the MMA runs a half-unit ahead of the epilogue
    )
    MAX_STAGES: int = 8
    MIN_STAGES: int = 2
    DIRECT_BLOCK_ROWS: int = 8  # channel rows per 64-bit block base of the DIRECT store (its Int32 offsets: S9)
    # escape hatch: the DIRECT store path's odd-N body (one bf16 per lane) is compiled though never routed (the
    # width table sends odd N to PROJ_STREAMED); removing it re-allocates the control warpgroup's 40 registers
    # into spills (STACK 8-48 over seven variants, 2026-10-31), the compiled form is at STACK 0.  False compiles
    # the even-N body alone (the flip-compile control in dsl/test_width_128.py).
    ODD_N_STORE_PATH: bool = True
    WIDTH_C: int = 128  # the row's width predicate (S6): K = 128 keeps 2 tiles x 64 columns next to 3 x 128 ...
    WIDTH_D: int = 128  # ... accumulator columns in 512, and each CTA's 128 lanes are one plane's channels
    partition = PartitionKind.CONTIGUOUS_LPT

    @classmethod
    def width_predicate(cls, C, D):
        return C == cls.WIDTH_C and D == cls.WIDTH_D

    @classmethod
    def build(cls, geometry, store_mode, v_eff, smem_budget):
        if not cls.width_predicate(geometry.C, geometry.D):
            raise ValueError(
                f"PROJ_WEIGHT_STATIONARY needs C = {cls.WIDTH_C}, D = {cls.WIDTH_D}"
            )
        C, D, TN, NT, NB = (
            geometry.C,
            geometry.D,
            geometry.TN,
            geometry.NT,
            geometry.NBp,
        )
        num_k = C // cls.BK
        stage_bytes = 2 * num_k * (cls.NP // cls.V) * cls.BK * 2  # own + sibling halves
        epi_bytes = (
            cls.EB * cls.G * MMA_M_PER_CTA * (cls.NP // cls.G) * 2
        )  # both store modes stage through the group tiles
        budget = smem_budget - epi_bytes - cls.NP * 2 * 2 * 4
        stages = max(cls.MIN_STAGES, min(cls.MAX_STAGES, budget // stage_bytes))
        model = cls(C, D, TN, NT, NB, store_mode, v_eff, stages, smem_budget)
        if stages <= model.W_ALIAS_STAGES:
            # startup: the TMA warp preloads x into the stages the W landing does not alias and then waits for
            # the landing's release, which the MMA warp gives only after that stage's x -- no non-aliased stage,
            # no progress
            raise ValueError(
                f"{stages} ring stages at a {smem_budget} B budget: the X ring needs more stages than the "
                f"{model.W_ALIAS_STAGES} the W landing aliases (the TMA warp preloads only the non-aliased stages "
                "before the W tiles land)"
            )
        return model

    @property
    def tma_store(self):
        return self.store_mode is StoreMode.TMA_BOX

    @property
    def reduction(self):
        return Reduction(self.C, self.BK)

    @property
    def num_k(self):
        return self.reduction.num_k

    @property
    def R(self):
        return self.NB * self.NT  # W'cat rows: the v_cat offset of the bias vector

    @property
    def HALF(self):
        return self.NP // self.V  # positions per CTA half of a unit

    @property
    def XNK(self):
        return self.stages * self.num_k  # k-block slots per ring half

    @property
    def slot_bytes(self):
        return self.HALF * self.BK * 2  # one K-major [HALF x BK] box

    @property
    def W_SLABS(self):
        return (
            self.TILES * self.num_k
        )  # W landing: one [128 x BK] slab per (tile, k-block)

    @property
    def w_slab_bytes(self):
        return MMA_M_PER_CTA * self.BK * 2

    def direct_block_elements(self, N, Np):
        """The Int32 offset extent of one DIRECT store block (elements): DIRECT_BLOCK_ROWS channel planes of N rows at
        the plane pitch Np -- the device's in-block indexing and support's S9 product read this one owner."""
        return self.DIRECT_BLOCK_ROWS * N * Np

    @property
    def W_ALIAS_STAGES(self):
        return (
            MMA_M_PER_CTA // self.HALF
        )  # a tile's slabs span this many stages' halves (2)

    @property
    def W_ALIAS_STAGE0(self):
        return (
            self.stages - self.W_ALIAS_STAGES
        )  # tile V in these stages' own halves, tile G in their sibling halves

    @property
    def w_alias_fits(self):
        return (
            self.W_ALIAS_STAGES <= self.stages
            and self.num_k * self.w_slab_bytes
            == self.W_ALIAS_STAGES * self.num_k * self.slot_bytes
        )  # P8: one tile = the aliased stages' halves exactly

    @property
    def W_TILE_COLS(self):
        return (
            self.BK // 2
        ) * self.num_k  # a resident tile: 128 lanes x BK/2 columns per k-block

    @property
    def ACC_COLS(self):
        return self.acc_slots * self.NP

    @property
    def tmem_extent(self):
        return self.ACC_COLS + self.TILES * self.W_TILE_COLS  # 512 at C = D = 128

    def tmem(self, arch):
        return tmem_allocation(self.tmem_extent, arch)

    @property
    def tmem_cols(self):
        return self.tmem(SM107)[0]

    @property
    def tmem_exclusive(self):
        return self.tmem(SM107)[1]

    @property
    def mma_tiler(self):
        return (MMA_M_PER_CTA * self.V, self.NP, self.BK)

    @property
    def footprint(self):
        fields = (
            Field("x_mbar", I64, self.stages * 2),
            Field("w_mbar", I64, self.W_SLABS * 2),
            Field("acc_mbar_ptr", I64, self.acc_slots * 2),
            Field("stat_full", I64, 2),
            Field("stat_empty", I64, 2),
            Field("st_staged", I64, self.EB * self.G),
            Field("st_free", I64, self.EB * self.G),
        ) + DEALLOC_FIELDS
        regions = (
            Region("sX", 2 * self.XNK * self.slot_bytes, 1024),
            Region("sStat", 2 * 2 * self.NP * 4, 16),
            Region(
                "sE_all",
                self.EB * self.G * MMA_M_PER_CTA * (self.NP // self.G) * 2,
                1024,
            ),
        )
        return Footprint(fields, regions)

    @property
    def roles(self):
        return RoleTable(
            (
                Role("EPI", self.EPI_WARPS, self.EPI_REGS),
                Role("STATS", self.SW, self.STATS_REGS),
                Role("MMA", 1, self.CTRL_REGS),
                Role("TMA", 1, self.CTRL_REGS),
                Role("STORE", 2, self.CTRL_REGS),
            ),
            epi_warps=self.EPI_WARPS,
            pins_launch_budget=True,
        )

    @property
    def tmem_barrier_threads(self):
        return self.roles.tmem_barrier_threads

    @property
    def MMA_WARP(self):
        return self.roles.offset("MMA")

    @property
    def TMA_WARP(self):
        return self.roles.offset("TMA")

    @property
    def STATS_WARP0(self):
        return self.roles.offset("STATS")

    @property
    def STORE_WARP0(self):
        return self.roles.offset("STORE")

    @property
    def NUM_WARPS(self):
        return self.roles.warps

    @property
    def block(self):
        return 32 * self.NUM_WARPS

    @property
    def cluster(self):
        return (self.V, 1, 1)

    min_blocks_per_mp = 1


@dataclass(frozen=True)
class StreamedGemmModel:
    """PROJ_STREAMED / OUT_STREAMED (today's FusedGemm "proj" / "out"): persistent ring GEMM, 14 warps."""

    dual: bool  # OUT_STREAMED: the dual GEMM (prod x W'po, x x W'go)
    K: int
    K2: int
    NT: int
    NB: int
    C: int
    D: int
    TN: int
    uv_off: int
    cta_group: CtaGroup
    store_mode: StoreMode
    stages: int
    EPI_WARPS: int = 8
    G: int = 2
    SW: int = 4
    acc_stages: int = 2
    MAX_STAGES: int = 8
    MIN_STAGES: int = 2

    @classmethod
    def build(
        cls, dual, K, NT, NB, K2, C, D, TN, uv_off, cta_group, store_mode, ring_budget
    ):
        V = int(cta_group)
        BK = min(64, K, K2) if dual else min(64, K)
        alias_a = BK == 64
        a_rows = 256 if (dual and not alias_a) else 128
        stage_bytes = (a_rows + NT // V) * BK * 2
        uv_len = 4 * C if dual else 2 * NB * NT
        epi_bytes = cls.EPI_WARPS * 2 * EPI_TILE_BYTES
        budget = ring_budget - epi_bytes - uv_len * 4 - STAT_BYTES
        stages = max(cls.MIN_STAGES, min(cls.MAX_STAGES, budget // stage_bytes))
        return cls(dual, K, K2, NT, NB, C, D, TN, uv_off, cta_group, store_mode, stages)

    @property
    def kind(self):
        return OutputKind.STREAMED if self.dual else ProjectionKind.STREAMED

    @property
    def V(self):
        return int(self.cta_group)

    @property
    def two_cta(self):
        return self.cta_group is CtaGroup.TWO

    @property
    def BK(self):
        return min(64, self.K, self.K2) if self.dual else min(64, self.K)

    @property
    def num_k(self):
        return self.K // self.BK

    @property
    def num_k2(self):
        return self.K2 // self.BK if self.dual else 0

    @property
    def alias_a(self):
        return (
            self.BK == 64
        )  # the K-major A2 stages alias the A1 stages: same swizzle atom, same 16 KB stage stride

    @property
    def uv_len(self):
        return 4 * self.C if self.dual else 2 * self.NB * self.NT

    @property
    def acc_per_stage(self):
        return 2 if self.dual else 1

    @property
    def tmem_extent(self):
        return self.acc_stages * self.acc_per_stage * self.NT

    def tmem(self, arch):
        return tmem_allocation(self.tmem_extent, arch)

    @property
    def tmem_cols(self):
        return self.tmem(SM107)[0]

    @property
    def tmem_exclusive(self):
        return self.tmem(SM107)[1]

    @property
    def mma_tiler(self):
        return (MMA_M_PER_CTA * self.V, self.NT, self.BK)

    @property
    def tma_store(self):
        return self.store_mode is StoreMode.TMA_BOX

    partition = PartitionKind.CONTIGUOUS_FLOOR

    @property
    def footprint(self):
        fields = (
            Field("ab_mbar_ptr", I64, self.stages * 2),
            Field("acc_mbar_ptr", I64, self.acc_stages * 2),
            Field("stat_full", I64, 2),
            Field("stat_empty", I64, 2),
        ) + DEALLOC_FIELDS
        a_bytes = self.stages * MMA_M_PER_CTA * self.BK * 2
        regions = [
            Region("sA", a_bytes, 128),
            Region("sB", self.stages * (self.NT // self.V) * self.BK * 2, 128),
        ]
        if self.dual and not self.alias_a:
            regions.append(Region("sA2", a_bytes, 128))
        regions += [Region("sUV", self.uv_len * 4, 16), Region("sStat", STAT_BYTES, 16)]
        if self.dual:
            regions.append(Region("sE_all", 2 * self.EPI_WARPS * EPI_TILE_BYTES, 1024))
        else:
            regions.append(Region("sE_all", self.EPI_WARPS * 2 * EPI_TILE_BYTES, 128))
        return Footprint(fields, tuple(regions))

    @property
    def roles(self):
        return RoleTable(
            (
                Role("EPI", self.EPI_WARPS),
                Role("MMA", 1),
                Role("TMA", 1),
                Role("STATS", self.SW),
            ),
            epi_warps=self.EPI_WARPS,
        )

    @property
    def tmem_barrier_threads(self):
        return self.roles.tmem_barrier_threads

    @property
    def MMA_WARP(self):
        return self.roles.offset("MMA")

    @property
    def TMA_WARP(self):
        return self.roles.offset("TMA")

    @property
    def STATS_WARP0(self):
        return self.roles.offset("STATS")

    @property
    def block(self):
        return self.roles.threads

    @property
    def cluster(self):
        return (self.V, 1, 1)

    min_blocks_per_mp = 0


@dataclass(frozen=True)
class ContractModel:
    """CON_* (class Contract): one N x N x N GEMM per plane, persistent, STRIDED tiles."""

    kind: ContractionKind
    direction: Direction
    cta_group: CtaGroup
    NT: int
    store_mode: StoreMode
    store_topology: StoreTopology  # the TMA_BOX store's staging arrangement (a DIRECT instance stages nothing)
    planes: int
    ring_kib: int
    stages: int
    EPI_WARPS: int = 8
    G: int = 2
    acc_stages: int = 2
    BK: int = 64
    MAX_STAGES: int = 12
    MIN_STAGES: int = 2
    EB = 2  # staging buffers per group (GROUP_STORE_WARP) or per epilogue warp (PER_WARP): the ring the release policy overlaps

    @staticmethod
    def check_topology(store_topology):
        if not isinstance(store_topology, StoreTopology):
            raise ValueError(
                f"store_topology {store_topology!r} is not a StoreTopology (PER_WARP / GROUP_STORE_WARP)"
            )

    def __post_init__(self):
        self.check_topology(self.store_topology)
        # the epilogue's indexing: four warps of 32 rows per group tile, whole subtile groups, a ring of two or more
        if self.EPI_WARPS != 4 * self.G or (self.NT // 32) % self.G != 0 or self.EB < 2:
            raise ValueError(
                f"EPI_WARPS {self.EPI_WARPS} == 4 G ({self.G}), (NT / 32) {self.NT // 32} % G == 0 and EB {self.EB} >= 2 required"
            )
        if (
            self.SW and self.EB * self.G > 32
        ):  # one lane of warp 0 per ring barrier (lane_per_barrier_init)
            raise ValueError(
                f"{self.EB * self.G} group staging barriers exceed the 32 init lanes"
            )

    @classmethod
    def staging_bytes_of(cls, store_mode, store_topology):
        """The staging region: EB (128 x 32) group buffers per group under GROUP_STORE_WARP, EB (32 x 32) tiles per
        epilogue warp under PER_WARP, nothing for a DIRECT store."""
        cls.check_topology(store_topology)
        if store_mode is not StoreMode.TMA_BOX:
            return 0
        return {
            StoreTopology.PER_WARP: cls.EB * cls.EPI_WARPS * EPI_TILE_BYTES,
            StoreTopology.GROUP_STORE_WARP: cls.EB * cls.G * GROUP_TILE_BYTES,
        }[store_topology]

    @classmethod
    def build(
        cls, direction, cta_group, NT, store_mode, store_topology, planes, ring_kib
    ):
        V = int(cta_group)
        stage_bytes = (MMA_M_PER_CTA + NT // V) * cls.BK * 2
        budget = ring_kib * 1024 - cls.staging_bytes_of(store_mode, store_topology)
        stages = max(cls.MIN_STAGES, min(cls.MAX_STAGES, budget // stage_bytes))
        kind = (
            ContractionKind.PACKED_PLANES if planes > 1 else ContractionKind.PLANE_TILE
        )
        return cls(
            kind,
            direction,
            cta_group,
            NT,
            store_mode,
            store_topology,
            planes,
            ring_kib,
            stages,
        )

    @property
    def outgoing(self):
        return self.direction is Direction.OUTGOING

    @property
    def two_cta(self):
        return self.cta_group is CtaGroup.TWO

    @property
    def V(self):
        return int(self.cta_group)

    @property
    def tma_store(self):
        return self.store_mode is StoreMode.TMA_BOX

    @property
    def SW(self):
        """Store warps: one per epilogue group under GROUP_STORE_WARP (the group staging ring), none under PER_WARP.
        The topology governs TMA_BOX staging only: a DIRECT instance stores elements from the epilogue warps and stages
        nothing, so it derives no store warp (block 320, no staging region) under either topology -- a model rule, not a
        default."""
        if not self.tma_store:
            return 0
        return {StoreTopology.PER_WARP: 0, StoreTopology.GROUP_STORE_WARP: self.G}[
            self.store_topology
        ]

    @property
    def staging_tile(self):
        """The staged bf16 tile per buffer: a group's (128 x 32) with store warps, one warp's (32 x 32) without."""
        return (128, 32) if self.SW else (32, 32)

    @property
    def staging_buffers(self):
        """EB buffers per group with store warps, EB per epilogue warp without."""
        return self.EB * (self.G if self.SW else self.EPI_WARPS)

    @property
    def staging_bytes(self):
        return self.staging_bytes_of(self.store_mode, self.store_topology)

    @property
    def staging_arrivals(self):
        """(st_staged, st_free) arrivals of the group staging ring: one per warp of the group, one store warp."""
        return (self.EPI_WARPS // self.G, 1)

    @property
    def tmem_extent(self):
        return self.acc_stages * self.NT

    def tmem(self, arch):
        return tmem_allocation(self.tmem_extent, arch)

    @property
    def tmem_cols(self):
        return self.tmem(SM107)[0]

    @property
    def tmem_exclusive(self):
        return self.tmem(SM107)[1]

    @property
    def mma_tiler(self):
        return (MMA_M_PER_CTA * self.V, self.NT, self.BK)

    partition = PartitionKind.STRIDED

    @property
    def footprint(self):
        fields = (
            Field("ab_mbar_ptr", I64, self.stages * 2),
            Field("acc_mbar_ptr", I64, self.acc_stages * 2),
        ) + DEALLOC_FIELDS
        if self.SW:  # the group staging ring: a buffer holds a tile / its store warp has read it (staging_arrivals)
            fields = fields + (
                Field("st_staged", I64, self.EB * self.G),
                Field("st_free", I64, self.EB * self.G),
            )
        regions = [
            Region("sA", self.stages * MMA_M_PER_CTA * self.BK * 2, 1024),
            Region("sB", self.stages * (self.NT // self.V) * self.BK * 2, 1024),
        ]
        if self.tma_store:
            regions.append(Region("sE", self.staging_bytes, 1024))
        return Footprint(fields, tuple(regions))

    @property
    def roles(self):
        roles = (Role("EPI", self.EPI_WARPS), Role("MMA", 1), Role("TMA", 1))
        if self.SW:
            roles = roles + (Role("STORE", self.SW),)
        return RoleTable(roles, epi_warps=self.EPI_WARPS)

    @property
    def STORE_WARP0(self):
        return self.roles.offset("STORE") if self.SW else self.roles.warps

    @property
    def tmem_barrier_threads(self):
        return self.roles.tmem_barrier_threads

    @property
    def MMA_WARP(self):
        return self.roles.offset("MMA")

    @property
    def TMA_WARP(self):
        return self.roles.offset("TMA")

    @property
    def block(self):
        return self.roles.threads

    @property
    def cluster(self):
        return (self.V, 1, 1)

    min_blocks_per_mp = 0


@dataclass(frozen=True)
class OutResidentAModel:
    """OUT_RESIDENT_A / OUT_RESIDENT_A_BAND (class OutGemmAR): resident A operands, weights through a ring or resident."""

    kind = OutputKind.RESIDENT_A
    C: int
    D: int
    NT: int
    uv_off: int
    v_eff: bool
    schedule: WorkSchedule
    weight_residency: WeightResidency
    partition: PartitionKind
    EB: int
    stages: int
    ring: OutRing  # the weight ring's budget class (OutRing): the stage cap of the RING residency
    EPI_WARPS: int = 8
    SW: int = 4
    G: int = 2
    DYN_Q: int = 8  # claimed units per cluster at most (one-shot slots); clusters x DYN_Q exceeds every band remainder
    V: int = 2
    BK: int = 64
    acc_stages: int = 2
    MAX_STAGES: int = 8
    MAX_STAGES_OVERSIZED: int = 16
    MIN_STAGES: int = 2

    @classmethod
    def build(
        cls,
        geometry,
        v_eff,
        schedule,
        ring,
        ring_budget,
        residency_bound,
        epi_bufs_threshold,
    ):
        C, D, NT = geometry.C, geometry.D, geometry.NTo
        NB = C // NT
        num_k, num_k2 = D // cls.BK, C // cls.BK
        uv_len = 2 * C
        EB = 1 if (C + D) * 256 > epi_bufs_threshold else 2
        a_bytes = (num_k + num_k2) * MMA_M_PER_CTA * cls.BK * 2
        b_stage = (NT // cls.V) * cls.BK * 2
        epi_bytes = cls.EPI_WARPS * EB * EPI_TILE_BYTES
        budget = ring_budget - a_bytes - epi_bytes - uv_len * 4 - STAT_BYTES
        max_stages = (
            cls.MAX_STAGES if ring is OutRing.STANDARD else cls.MAX_STAGES_OVERSIZED
        )
        stages = max(cls.MIN_STAGES, min(max_stages, budget // b_stage))
        band = schedule is WorkSchedule.BAND_CLAIM
        # resident weights: one slot per (n-block, k-block) of both GEMMs within the oversized opt-in
        w_slots = NB * (num_k + num_k2)
        resident_fits = (
            a_bytes + w_slots * b_stage + epi_bytes + uv_len * 4 + STAT_BYTES
            <= residency_bound
        )
        if band and not resident_fits:
            raise ValueError(
                "BAND_CLAIM requires RESIDENT weights that fit ((BAND_CLAIM, RING) is not a row)"
            )
        residency = WeightResidency.RESIDENT if band else WeightResidency.RING
        if residency is WeightResidency.RESIDENT:
            stages = w_slots
        if band:
            partition = PartitionKind.BAND_STATIC_TILES
        else:
            partition = (
                PartitionKind.TWO_UNIT_PAIRING
                if NB == 2
                else PartitionKind.CONTIGUOUS_FLOOR
            )
        return cls(
            C,
            D,
            NT,
            geometry.uv_u_go,
            v_eff,
            schedule,
            residency,
            partition,
            EB,
            stages,
            ring,
        )

    @property
    def NB(self):
        return self.C // self.NT

    @property
    def band(self):
        return self.schedule is WorkSchedule.BAND_CLAIM

    @property
    def w_res(self):
        return self.weight_residency is WeightResidency.RESIDENT

    @property
    def num_k(self):
        return self.D // self.BK

    @property
    def num_k2(self):
        return self.C // self.BK

    @property
    def uv_len(self):
        return 2 * self.C

    @property
    def tmem_extent(self):
        return self.acc_stages * 2 * self.NT

    def tmem(self, arch):
        return tmem_allocation(self.tmem_extent, arch)

    @property
    def tmem_cols(self):
        return self.tmem(SM107)[0]

    @property
    def tmem_exclusive(self):
        return self.tmem(SM107)[1]

    @property
    def mma_tiler(self):
        return (MMA_M_PER_CTA * self.V, self.NT, self.BK)

    @property
    def footprint(self):
        fields = (
            Field("p_mbar", I64, self.num_k * 2),
            Field("x_mbar", I64, self.num_k2 * 2),
            Field("w_mbar", I64, self.stages * 2),
            Field("acc_mbar_ptr", I64, self.acc_stages * 2),
            Field("stat_full", I64, 2),
            Field("stat_empty", I64, 2),
        ) + DEALLOC_FIELDS
        if self.band:
            fields += (
                Field("dyn_full", I64, self.DYN_Q),
                Field("dyn_val", I32, self.DYN_Q),
            )
        tile = MMA_M_PER_CTA * self.BK * 2
        regions = (
            Region("sA", self.num_k * tile, 1024),
            Region("sA2", self.num_k2 * tile, 1024),
            Region("sB", self.stages * (self.NT // self.V) * self.BK * 2, 1024),
            Region("sUV", self.uv_len * 4, 16),
            Region("sStat", STAT_BYTES, 16),
            Region("sE", self.EB * self.EPI_WARPS * EPI_TILE_BYTES, 1024),
        )
        return Footprint(fields, regions)

    @property
    def roles(self):
        return RoleTable(
            (
                Role("EPI", self.EPI_WARPS),
                Role("MMA", 1),
                Role("TMA", 1),
                Role("STATS", self.SW),
            ),
            epi_warps=self.EPI_WARPS,
        )

    @property
    def tmem_barrier_threads(self):
        return self.roles.tmem_barrier_threads

    @property
    def MMA_WARP(self):
        return self.roles.offset("MMA")

    @property
    def TMA_WARP(self):
        return self.roles.offset("TMA")

    @property
    def STATS_WARP0(self):
        return self.roles.offset("STATS")

    @property
    def block(self):
        return self.roles.threads

    @property
    def cluster(self):
        return (self.V, 1, 1)

    min_blocks_per_mp = 0


@dataclass(frozen=True)
class OutWeightStationaryModel:
    """OUT_WEIGHT_STATIONARY (class OutGemmWT): weights resident in TMEM, positions streamed as B."""

    kind = OutputKind.WEIGHT_STATIONARY
    C: int
    D: int
    uv_off: int
    v_eff: bool
    EPI_WARPS: int = 8
    SW: int = 4
    G: int = 2
    NSG: int = (
        2  # statistics warpgroups: chunk j of a CTA's range goes to warpgroup j % NSG
    )
    EPI_REGS: int = 152
    STATS_REGS: int = 64
    CTRL_REGS: int = 40
    V: int = 2
    BK: int = 64
    NP: int = 128  # positions per chunk (MMA N)
    chunks_per_ring: int = (
        4  # prod chunks resident in the ring; NSTAT and PST derive from it
    )
    XST: int = 8  # x ring depth: the first chunk's whole x ring is issued before any weight (P5: XST >= num_k)
    EB: int = 2  # staging buffers per epilogue group
    acc_stages: int = 2  # gate slot, value slot
    WIDTH_C: int = 256  # the row's width predicate: TS A tile = all C output channels of the pair, K = 256 (S6)
    WIDTH_D: int = 256

    @classmethod
    def width_predicate(cls, C, D):
        return C == cls.WIDTH_C and D == cls.WIDTH_D

    @classmethod
    def build(cls, geometry, v_eff):
        if not cls.width_predicate(geometry.C, geometry.D):
            raise ValueError(
                f"OUT_WEIGHT_STATIONARY needs C = {cls.WIDTH_C}, D = {cls.WIDTH_D}"
            )
        return cls(geometry.C, geometry.D, geometry.uv_u_go, v_eff)

    @property
    def num_k(self):
        return self.D // self.BK

    @property
    def WST(self):
        return self.num_k  # weight staging: one matrix at a time

    @property
    def NSTAT(self):
        return self.chunks_per_ring

    @property
    def PST(self):
        return self.chunks_per_ring * self.num_k

    @property
    def W_COL(self):
        return self.acc_stages * self.NP  # W'go at 256, W'po at 384

    @property
    def tmem_extent(self):
        return (
            self.W_COL + 2 * MMA_M_PER_CTA
        )  # accumulators 0-255, two weight matrices of 128 columns each

    def tmem(self, arch):
        return tmem_allocation(self.tmem_extent, arch)

    @property
    def tmem_cols(self):
        return self.tmem(SM107)[0]

    @property
    def tmem_exclusive(self):
        return self.tmem(SM107)[1]

    @property
    def mma_tiler(self):
        return (MMA_M_PER_CTA * self.V, self.NP, self.BK)

    partition = PartitionKind.CONTIGUOUS_FLOOR

    @property
    def footprint(self):
        fields = (
            Field("w_mbar", I64, self.WST * 2),
            Field("x_mbar", I64, self.XST * 2),
            Field("p_mbar", I64, self.PST * 2),
            Field("acc_mbar_ptr", I64, self.acc_stages * 2),
            Field("stat_full", I64, 2 * self.NSTAT),
            Field("stat_empty", I64, 2 * self.NSTAT),
            Field("st_staged", I64, self.EB * self.G),
            Field("st_free", I64, self.EB * self.G),
        ) + DEALLOC_FIELDS
        regions = (
            Region("sW", self.WST * MMA_M_PER_CTA * self.BK * 2, 1024),
            Region("sX", self.XST * (self.NP // self.V) * self.BK * 2, 1024),
            Region("sP", self.PST * (self.NP // self.V) * self.BK * 2, 1024),
            Region("sStat", self.NSTAT * 2 * self.NP * 4, 16),
            Region("sE_all", self.EB * self.G * GROUP_TILE_BYTES, 1024),
        )
        return Footprint(fields, regions)

    @property
    def roles(self):
        return RoleTable(
            (
                Role("EPI", self.EPI_WARPS, self.EPI_REGS),
                Role("STATS", self.NSG * self.SW, self.STATS_REGS),
                Role("MMA", 1, self.CTRL_REGS),
                Role("TMA", 1, self.CTRL_REGS),
                Role("STORE", 2, self.CTRL_REGS),
            ),
            epi_warps=self.EPI_WARPS,
            pins_launch_budget=True,
        )

    @property
    def tmem_barrier_threads(self):
        return self.roles.tmem_barrier_threads

    @property
    def MMA_WARP(self):
        return self.roles.offset("MMA")

    @property
    def TMA_WARP(self):
        return self.roles.offset("TMA")

    @property
    def STATS_WARP0(self):
        return self.roles.offset("STATS")

    @property
    def STORE_WARP0(self):
        return self.roles.offset("STORE")

    @property
    def NUM_WARPS(self):
        return self.roles.warps

    @property
    def block(self):
        return 32 * self.NUM_WARPS

    @property
    def cluster(self):
        return (self.V, 1, 1)

    min_blocks_per_mp = 1

    @property
    def x_ring_covers_num_k(self):
        return self.XST >= self.num_k  # P5

    @property
    def prod_ring_covers_two_chunks(self):
        return self.PST >= 2 * self.num_k  # P6


@dataclass(frozen=True)
class OutResidentProdModel:
    """OUT_RESIDENT_PROD (class OutGemmRP): one GEMM per 256-position pair tile with the prod tile resident in tensor
    memory as the TS A operand (8 k-blocks x 32 columns behind two 128-column accumulator slots).  The tile lands once in
    a single 128 KiB SMEM buffer and the statistics warps write its K-major TMEM image (prod is MN-major) while reducing
    rstd_o; W'po streams as B through a half-slot ring (one 128-row chunk per slot); one unit = one 128-channel block of
    the tile (8 MMAs); the epilogue multiplies by the gate plane g the projection's gate units wrote (TMA-loaded into the
    drained staging tile) and stores 128 positions x 128 channels per unit through one 4-D TMA box of 256 B rows."""

    kind = OutputKind.RESIDENT_PROD
    C: int
    D: int
    TN: int
    NB: int
    uv_off: int
    v_eff: bool
    partition: PartitionKind
    g_location: GLocation  # where the gate plane is read from: `out` in place, or the fp32 workspace's view behind rstd
    epilogue_tile_load: EpilogueTileLoad = field(
        kw_only=True
    )  # the row's accumulator loader (the kernel consumes it)
    store_warp_release: StoreWarpRelease = field(
        kw_only=True
    )  # the row's staging release (the g refill rides it)
    EPI_WARPS: int = 8
    SW: int = 4
    G: int = 2
    EPI_REGS: int = 192
    STATS_REGS: int = 88
    CTRL_REGS: int = 40
    V: int = 2
    BK: int = 64
    EB: int = 2  # staging tiles (128 positions x 128 channels bf16) per CTA: the out tile, refilled with the next unit's g
    stages: int = 16  # W ring half-slots of one 128-row chunk x BK
    acc_slots: int = 2
    NTO: int = 128  # the unit's channel block = the output n-block (S3)
    WIDTH_C: int = 512  # the row's width predicate (S6): K = 512 = 8 k-blocks x 32 TMEM columns next to 2 x 128 ...
    WIDTH_D: int = 512  # ... accumulator columns in 512; the prod tile (K = D) is the resident operand

    @classmethod
    def width_predicate(cls, C, D):
        return C == cls.WIDTH_C and D == cls.WIDTH_D

    @classmethod
    def check_axes(cls, epilogue_tile_load, store_warp_release, store_mode, g_location):
        """The one form OutGemmRP implements, validated before any resource: the LANE_ROW_32x32 loader (one position per
        thread, the gate row read from the staging tile) with AFTER_OWN_READ (the staging tile is refilled with the next
        unit's g tile right after the store's own bulk read: the gate-load / output-store reuse protocol), TMA_BOX stores
        (the g loads' position groups of 8) and a GLocation member (the kernel takes the in-place form by member identity
        and the workspace model sizes the view by it)."""
        if epilogue_tile_load is not EpilogueTileLoad.LANE_ROW_32x32:
            raise ValueError(
                f"epilogue_tile_load {epilogue_tile_load!r}: the resident-prod epilogue reads its subtiles LANE_ROW_32x32 "
                "only (one position per thread, the gate row from the staging tile)"
            )
        if store_warp_release is not StoreWarpRelease.AFTER_OWN_READ:
            raise ValueError(
                f"store_warp_release {store_warp_release!r}: the staging tile is refilled with the next unit's g tile "
                "right after the store's own bulk read, AFTER_OWN_READ only"
            )
        if store_mode is not StoreMode.TMA_BOX:
            raise ValueError(
                "the resident-prod output stores out and reads the gate plane through (64, 8, 2, 16) TMA boxes over "
                "position groups of 8 (N % 8 == 0): TMA_BOX keys only"
            )
        if not isinstance(g_location, GLocation):
            raise ValueError(f"g_location {g_location!r} is not a GLocation member")

    @classmethod
    def build(
        cls,
        geometry,
        v_eff,
        g_location,
        epilogue_tile_load,
        store_warp_release,
        store_mode,
    ):
        cls.check_axes(epilogue_tile_load, store_warp_release, store_mode, g_location)
        if not cls.width_predicate(geometry.C, geometry.D):
            raise ValueError(f"OUT_RESIDENT_PROD needs C = D = {cls.WIDTH_C}")
        NB = geometry.NBo
        partition = (
            PartitionKind.CONTIGUOUS_LPT_NB4_P1
            if NB == 4
            else PartitionKind.CONTIGUOUS_LPT
        )
        return cls(
            geometry.C,
            geometry.D,
            geometry.NTo,
            NB,
            geometry.uv_u_go,
            v_eff,
            partition,
            g_location,
            epilogue_tile_load=epilogue_tile_load,
            store_warp_release=store_warp_release,
        )

    @property
    def num_k(self):
        return self.D // self.BK

    @property
    def A_TMEM_COL(self):
        return self.acc_slots * self.TN

    @property
    def a_tmem_cols(self):
        return (self.BK // 2) * self.num_k

    @property
    def tmem_extent(self):
        return self.A_TMEM_COL + self.a_tmem_cols  # 512 at C = D = 512

    def tmem(self, arch):
        return tmem_allocation(self.tmem_extent, arch)

    @property
    def tmem_cols(self):
        return self.tmem(SM107)[0]

    @property
    def tmem_exclusive(self):
        return self.tmem(SM107)[1]

    @property
    def mma_tiler(self):
        return (MMA_M_PER_CTA * self.V, self.TN, self.BK)

    @property
    def stage_tile_bytes(self):
        return (
            MMA_M_PER_CTA * self.TN * 2
        )  # one [128 positions x 128 channels] bf16 staging tile

    @property
    def footprint(self):
        fields = (
            (
                Field("a_mbar", I64, self.num_k * 2),
                Field("w_mbar", I64, self.stages * 2),
                Field("acc_mbar_ptr", I64, self.acc_slots * 2),
                Field("stat_full", I64, 2),
                Field("stat_empty", I64, 2),
                Field("st_staged", I64, self.EB),
                Field(
                    "st_free", I64, self.EB
                ),  # retained layout: initialised, never arrived or waited (the cycle orders through g_full and st_staged)
                Field(
                    "g_full_mbar", I64, self.EB
                ),  # the unit's g tile landed (TMA) in staging buffer bi
                Field(
                    "a_free_mbar", I64, self.num_k
                ),  # k-block k of the A image is dead: tcgen05.commit after the tile's last MMA k
                Field(
                    "a_full_mbar", I64, self.num_k
                ),  # k-block k of the next tile is in the image (both CTAs' statistics warps)
            )
            + DEALLOC_FIELDS
        )
        regions = (
            Region("sA", self.num_k * MMA_M_PER_CTA * self.BK * 2, 1024),
            Region("sB", self.stages * (self.TN // self.V) * self.BK * 2, 1024),
            Region("sUV", self.C * 4, 16),
            Region("sStat", 2 * MMA_M_PER_CTA * 4, 16),
            Region("sE_all", self.EB * self.stage_tile_bytes, 1024),
        )
        return Footprint(fields, regions)

    @property
    def roles(self):
        return RoleTable(
            (
                Role("EPI", self.EPI_WARPS, self.EPI_REGS),
                Role("STATS", self.SW, self.STATS_REGS),
                Role("MMA", 1, self.CTRL_REGS),
                Role("TMA", 1, self.CTRL_REGS),
                Role("STORE", 2, self.CTRL_REGS),
            ),
            epi_warps=self.EPI_WARPS,
            pins_launch_budget=True,
        )

    @property
    def tmem_barrier_threads(self):
        # the statistics warps write the TMEM A image: they retrieve the base address with the epilogue and MMA warps
        return 32 * (self.EPI_WARPS + 1 + self.SW)

    @property
    def MMA_WARP(self):
        return self.roles.offset("MMA")

    @property
    def TMA_WARP(self):
        return self.roles.offset("TMA")

    @property
    def STATS_WARP0(self):
        return self.roles.offset("STATS")

    @property
    def STORE_WARP0(self):
        return self.roles.offset("STORE")

    @property
    def NUM_WARPS(self):
        return self.roles.warps

    @property
    def block(self):
        return 32 * self.NUM_WARPS

    @property
    def cluster(self):
        return (self.V, 1, 1)

    min_blocks_per_mp = 1


@dataclass(frozen=True)
class ProjResidentXGModel(ProjResidentXModel):
    """PROJ_RESIDENT_X_HALF_SLOT_G (class ProjGemmARG): the half-slot single-buffer resident projection with NG gate-only
    units per 256-row tile after its NB T-units (one W'go chunk of TN rows each, one accumulator slot, the sigmoid
    epilogue storing the gate plane g bf16 position-major through one 4-D TMA box per unit -- into the output tensor in
    place or the fp32 workspace's view behind rstd, by GLocation); v_go staged next to the W'cat vectors, one g staging
    tile; the W ring shrinks to what the budget leaves."""

    kind = ProjectionKind.RESIDENT_X_TMEM_G
    NG: int = 4  # gate units per tile: W'go rows / TN
    WIDTH_C: int = 512  # the row's width predicate (S6): the gate units are written for C = D = 512
    WIDTH_D: int = 512
    g_location: GLocation = field(kw_only=True)  # where the gate units write g

    @classmethod
    def width_predicate(cls, C, D):
        return C == cls.WIDTH_C and D == cls.WIDTH_D

    @classmethod
    def check_axes(
        cls, x_buffers, weight_ring, x_copy, smem_budget, store_mode, g_location
    ):
        """The one form ProjGemmARG implements, validated before any resource: the parent's legal axes narrowed to
        SINGLE / HALF_SLOT / AT_TILE_BOUNDARY (the gate units ride that ring's slots and x_free commits), TMA_BOX stores
        (the gate plane's position groups of 8) and a GLocation member for the gate plane."""
        super().check_axes(x_buffers, weight_ring, x_copy, smem_budget)
        implemented = (
            XTileBuffers.SINGLE,
            WeightRing.HALF_SLOT,
            XTileCopy.AT_TILE_BOUNDARY,
        )
        if (x_buffers, weight_ring, x_copy) != implemented:
            raise ValueError(
                "the gate-unit projection implements x_buffers SINGLE, weight_ring HALF_SLOT, x_copy AT_TILE_BOUNDARY "
                f"only (declared {x_buffers}, {weight_ring}, {x_copy})"
            )
        if store_mode is not StoreMode.TMA_BOX:
            raise ValueError(
                "the gate units store g through (64, 8, 2, 16) TMA boxes over position groups of 8 (N % 8 == 0): "
                "TMA_BOX keys only"
            )
        if not isinstance(g_location, GLocation):
            raise ValueError(f"g_location {g_location!r} is not a GLocation member")

    @classmethod
    def build(
        cls,
        geometry,
        store_mode,
        v_eff,
        x_buffers,
        weight_ring,
        x_copy,
        smem_budget,
        g_location,
    ):
        cls.check_axes(
            x_buffers, weight_ring, x_copy, smem_budget, store_mode, g_location
        )
        if not cls.width_predicate(geometry.C, geometry.D):
            raise ValueError(f"PROJ_RESIDENT_X_HALF_SLOT_G needs C = D = {cls.WIDTH_C}")
        # the T-units' derivation under the budget less the gate units' own staging: v_go (C floats) and the g tile
        C, D, TN, NT, NB, XB, stages, partition, acc_slots = cls.derive(
            geometry, x_buffers, smem_budget, geometry.C * 4 + G_TILE_BYTES
        )
        return cls(
            C,
            D,
            TN,
            NT,
            NB,
            store_mode,
            v_eff,
            partition,
            stages,
            smem_budget,
            weight_ring,
            x_copy,
            XB=XB,
            acc_slots=acc_slots,
            NG=C // TN,
            g_location=g_location,
        )

    @property
    def NU(self):
        return self.NB + self.NG  # units per row tile: the T-units then the gate units

    @property
    def uvg_len(self):
        return self.C  # v_go (the fold keeps the output gate bias halved)

    @property
    def footprint(self):
        base = ProjResidentXModel.footprint.fget(self)
        regions = base.regions + (
            Region("sUVg", self.uvg_len * 4, 16),
            Region("sG", G_TILE_BYTES, 1024),
        )
        return Footprint(base.fields, regions)
