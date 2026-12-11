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


"""The one support evaluator (resolution sequence rows 4-8, the legality rules): structural, resource and protocol checks per candidate,
legal selection and preference among eligible candidates.  Pure data, no DSL import; `catalog.resolve` consumes it."""

from dataclasses import dataclass, field, replace

from .geometry import ProblemGeometry
from .models.instance_models import (
    ContractModel,
    OutResidentAModel,
    OutResidentProdModel,
    OutWeightStationaryModel,
    ProjResidentXGModel,
    ProjResidentXModel,
    ProjWeightStationaryModel,
    StreamedGemmModel,
    WeightFoldModel,
)
from .schema.enums import (
    ContractTile,
    CtaGroup,
    Direction,
    OutputKind,
    ProjectionKind,
    Stage,
    StoreMode,
    StoreTopology,
    VIn,
    OutRing,
    VOut,
    WeightRing,
    WorkSchedule,
)
from .schema.resources import POLICY, SM107
from .schema import widths
from .rows import PLAIN_OUTPUT_ROWS, PROJECTION_ROWS, ROWS

MMA_N_MAX = 256  # tcgen05 atom N: a multiple of 16 up to 256 (P4)
OUT_RING_BUDGET = {  # the resident-A output's ring budget per OutRing (the policy budgets)
    OutRing.STANDARD: POLICY.streamed_ring_budget,
    OutRing.OVERSIZED: POLICY.out_oversized_ring_budget,
}
SUBTILE = 32  # epilogue subtile width (TMEM 32-column loads)


@dataclass(frozen=True)
class Rejection:
    predicate: str  # S1-S9, R1-R4, P1-P9
    detail: str


@dataclass(frozen=True)
class Candidate:
    stage: Stage
    name: str
    kind: object
    model: object  # None when the model itself cannot be built (the rejection says why)
    rejections: tuple = ()

    @property
    def eligible(self):
        return not self.rejections


def _r(rej, pred, ok, detail):
    if not ok:
        rej.append(Rejection(pred, detail))


def _common_structural(geometry, rej):
    C, D = geometry.C, geometry.D
    _r(
        rej,
        "S1",
        C > 0 and D > 0 and C % 8 == 0 and D % 8 == 0,
        f"C = {C}, D = {D} must be positive multiples of 8 (fold vectors of 8)",
    )
    _r(
        rej,
        "S5",
        D % 32 == 0,
        f"D = {D}: the channel-half boundary needs D % 32 == 0 (d0 = ch - h*D at 32-wide T boxes)",
    )


def _resources(model, rej):
    fp = model.footprint
    _r(
        rej,
        "R1",
        fp.fits(SM107),
        f"smem {fp.smem_bytes} B exceeds the oversized dynamic capacity {SM107.smem_oversized_dynamic_max} (attr 150 - static)",
    )
    _r(
        rej,
        "R1",
        getattr(model, "stages", 2) >= 2,
        f"ring stages {getattr(model, 'stages', None)} < 2",
    )
    try:
        model.tmem(SM107)
    except ValueError as e:
        rej.append(Rejection("R2", str(e)))
    try:
        model.roles.check()
    except ValueError as e:
        rej.append(Rejection("R3", str(e)))


def _mma_n(rej, n, what):
    _r(
        rej,
        "P4",
        n % 16 == 0 and 16 <= n <= MMA_N_MAX,
        f"{what} = {n}: the tcgen05 atom N must be a multiple of 16 in [16, {MMA_N_MAX}]",
    )


# ----------------------------------------------------------------------------- projection candidates
def projection_resident_x(geometry, key, row):
    rej = []
    _common_structural(geometry, rej)
    C, TN, NBp = geometry.C, geometry.TN, geometry.NBp
    _r(
        rej,
        "S2",
        C % ProjResidentXModel.BK == 0,
        f"C = {C} not a multiple of BK 64 (resident projection)",
    )
    _r(
        rej,
        "S3",
        2 * geometry.D == NBp * TN,
        f"2D = {2 * geometry.D} != NBp*TN = {NBp * TN}",
    )
    _r(
        rej,
        "S4",
        (TN // SUBTILE) % ProjResidentXModel.G == 0,
        f"(TN / 32) % G != 0 (TN = {TN}, G = {ProjResidentXModel.G})",
    )
    _r(
        rej,
        "P2",
        NBp > 1,
        f"NBp = {NBp}: the next row tile's x is prefetched only at n_b >= 1, one n-block per m-tile never loads a second x tile",
    )
    _mma_n(rej, TN, "TN")
    try:  # S6, owned by the model: the row's axes are enum members in a supported pairing
        ProjResidentXModel.check_axes(
            row.x_buffers, row.weight_ring, row.x_copy, row.smem_budget
        )
    except ValueError as e:
        _r(rej, "S6", False, f"{row.name}: {e}")
    v_eff = key.v_in is not VIn.ABSENT  # the row specialises bias
    model = None
    if not rej:
        model = ProjResidentXModel.build(
            geometry,
            key.store_mode,
            v_eff,
            row.x_buffers,
            row.weight_ring,
            row.x_copy,
            row.smem_budget,
        )
        _resources(model, rej)
        _r(
            rej,
            "P1",
            model.weight_stages_cover_num_k,
            f"weight ring {model.stages} stages < num_k {model.num_k}: the gate pass acquires all num_k handles before the value pass releases any"
            if row.weight_ring is WeightRing.FULL_SLOT
            else f"half-slot ring of {model.ring_slots} slots: one slot at least, released right after its MMA",
        )
    return Candidate(
        Stage.PROJECTION,
        row.name,
        ProjectionKind.RESIDENT_X_TMEM,
        model,
        tuple(rej),
    )


def projection_resident_x_g(geometry, key, row):
    """The gate-unit form of the resident projection (ProjGemmARG): the resident row's legality plus the gate units'
    own: the width they are written for (S6) and a width row declaring where the gate plane goes (S6)."""
    base = projection_resident_x(geometry, key, row)
    rej = list(base.rejections)
    C, D = geometry.C, geometry.D
    _r(
        rej,
        "S6",
        ProjResidentXGModel.width_predicate(C, D),
        f"{row.name}: the gate units are written for C = D = {ProjResidentXGModel.WIDTH_C} (C = {C}, D = {D})",
    )
    width = widths.width_row(C, D)
    _r(
        rej,
        "S6",
        width is not None,
        f"{row.name}: no width row declares the gate plane's location",
    )
    model = None
    if not rej:
        try:  # S6, owned by the model: the gate-unit form's exact protocol, store mode and gate-plane location
            model = ProjResidentXGModel.build(
                geometry,
                key.store_mode,
                key.v_in is not VIn.ABSENT,
                row.x_buffers,
                row.weight_ring,
                row.x_copy,
                row.smem_budget,
                width.g_location,
            )
        except ValueError as e:
            _r(rej, "S6", False, f"{row.name}: {e}")
    if model is not None:
        _resources(model, rej)
    return Candidate(
        Stage.PROJECTION,
        row.name,
        ProjectionKind.RESIDENT_X_TMEM_G,
        model,
        tuple(rej),
    )


def projection_streamed(geometry, key):
    rej = []
    _common_structural(geometry, rej)
    C, TN, NT, NBp = geometry.C, geometry.TN, geometry.NT, geometry.NBp
    BK = min(64, C)
    _r(rej, "S2", C % BK == 0, f"C = {C} not a multiple of BK {BK}")
    _r(
        rej,
        "S3",
        2 * geometry.D == NBp * TN,
        f"2D = {2 * geometry.D} != NBp*TN = {NBp * TN}",
    )
    _r(
        rej,
        "S4",
        (TN // SUBTILE) % StreamedGemmModel.G == 0,
        f"(TN / 32) % G != 0 (TN = {TN}, G = {StreamedGemmModel.G}): PSH = 0",
    )
    _mma_n(rej, NT, "NT")
    model = None
    if not rej:
        model = StreamedGemmModel.build(
            False,
            C,
            NT,
            NBp,
            0,
            C,
            geometry.D,
            TN,
            0,
            POLICY.cta_group(C),
            key.store_mode,
            POLICY.streamed_ring_budget,
        )
        _resources(model, rej)
    return Candidate(
        Stage.PROJECTION, "PROJ_STREAMED", ProjectionKind.STREAMED, model, tuple(rej)
    )


def projection_weight_stationary(geometry, key, row):
    rej = []
    _common_structural(geometry, rej)
    C, D, TN, NBp = geometry.C, geometry.D, geometry.TN, geometry.NBp
    _r(
        rej,
        "S6",
        ProjWeightStationaryModel.width_predicate(C, D),
        f"C = {C}, D = {D}: the weight-stationary projection needs C = {ProjWeightStationaryModel.WIDTH_C}, "
        f"D = {ProjWeightStationaryModel.WIDTH_D} (two TS A tiles of 64 TMEM columns next to three 128-column "
        "accumulators; one plane's channels per CTA)",
    )
    _r(
        rej,
        "S3",
        2 * D == NBp * TN and TN == D,
        f"2D = {2 * D} != NBp*TN = {NBp * TN} or TN = {TN} != D: the A-tile gather assumes W'cat rows [v D | g D] per plane",
    )
    v_eff = key.v_in is not VIn.ABSENT  # the row specialises bias
    model = None
    if not rej:
        try:  # P9, owned by the model: the X ring holds more stages than the W landing aliases (startup)
            model = ProjWeightStationaryModel.build(
                geometry, key.store_mode, v_eff, row.smem_budget
            )
        except ValueError as e:
            _r(rej, "P9", False, f"{row.name}: {e}")
    if model is not None:
        _resources(model, rej)
        _mma_n(rej, model.NP, "NP")
        _r(
            rej,
            "P8",
            model.w_alias_fits,
            f"W landing ({model.num_k} slabs of {model.w_slab_bytes} B per tile) is not exactly the halves of the last {model.W_ALIAS_STAGES} of {model.stages} ring stages",
        )
    return Candidate(
        Stage.PROJECTION,
        row.name,
        ProjectionKind.WEIGHT_STATIONARY,
        model,
        tuple(rej),
    )


def prefer_resident_projection(geometry):
    """`_use_par` minus its `NBp > 1` term (P2): an inherited sm100 heuristic among eligible candidates (the policy budgets)."""
    return (
        POLICY.cta_group(geometry.C) is CtaGroup.TWO
        and geometry.C * 256 + 2 * geometry.NBp * geometry.NT * 4
        <= POLICY.use_par_budget
    )


# ----------------------------------------------------------------------------- output candidates
def output_resident_a(geometry, key, schedule):
    rej = []
    _common_structural(geometry, rej)
    C, D, NTo, NBo = geometry.C, geometry.D, geometry.NTo, geometry.NBo
    _r(
        rej,
        "S2",
        D % OutResidentAModel.BK == 0 and C % OutResidentAModel.BK == 0,
        f"D = {D}, C = {C} must be multiples of BK 64 (resident output)",
    )
    _r(rej, "S3", C == NBo * NTo, f"C = {C} != NBo*NTo = {NBo * NTo}")
    _r(
        rej,
        "S4",
        (NTo // SUBTILE) % OutResidentAModel.G == 0,
        f"(NT / 32) % G != 0 (NT = {NTo}): no `so < SUB` guard in RESIDENT_A",
    )
    _r(
        rej,
        "P3",
        NTo % SUBTILE == 0 and NTo // SUBTILE >= 1,
        f"NTo = {NTo}: SUB = NT // 32 must be >= 1 and exact",
    )
    _mma_n(rej, NTo, "NTo")
    name = (
        "OUT_RESIDENT_A_BAND"
        if schedule is WorkSchedule.BAND_CLAIM
        else "OUT_RESIDENT_A"
    )
    model = None
    if not rej:
        ring = widths.out_ring_of(geometry.C, geometry.D)
        try:
            model = OutResidentAModel.build(
                geometry,
                key.v_out is VOut.PRESENT,
                schedule,
                ring,
                OUT_RING_BUDGET[ring],
                POLICY.band_residency_bound,
                POLICY.epi_bufs_threshold,
            )
        except ValueError as e:
            rej.append(Rejection("R1", str(e)))
        if model is not None:
            _resources(model, rej)
    return Candidate(Stage.OUTPUT, name, OutputKind.RESIDENT_A, model, tuple(rej))


def output_weight_stationary(geometry, key):
    rej = []
    _common_structural(geometry, rej)
    _r(
        rej,
        "S6",
        OutWeightStationaryModel.width_predicate(geometry.C, geometry.D),
        f"C = {geometry.C}, D = {geometry.D}: the weight-stationary row needs C = {OutWeightStationaryModel.WIDTH_C}, "
        f"D = {OutWeightStationaryModel.WIDTH_D} (TS A tile = all C channels of the pair, K = D)",
    )
    model = None
    if not rej:
        model = OutWeightStationaryModel.build(geometry, key.v_out is VOut.PRESENT)
        _resources(model, rej)
        _mma_n(rej, model.NP, "NPOS")
        _r(
            rej,
            "P5",
            model.x_ring_covers_num_k,
            f"XST {model.XST} < num_k {model.num_k}: the TMA role issues the first chunk's whole x ring before any weight",
        )
        _r(
            rej,
            "P6",
            model.prod_ring_covers_two_chunks,
            f"PST {model.PST} < 2*num_k {2 * model.num_k}: two prod chunks are issued before W'po",
        )
    return Candidate(
        Stage.OUTPUT,
        "OUT_WEIGHT_STATIONARY",
        OutputKind.WEIGHT_STATIONARY,
        model,
        tuple(rej),
    )


def output_streamed(geometry, key):
    rej = []
    _common_structural(geometry, rej)
    C, D, NTo, NBo = geometry.C, geometry.D, geometry.NTo, geometry.NBo
    BK = min(64, D, C)
    _r(
        rej,
        "S2",
        D % BK == 0 and C % BK == 0,
        f"D = {D}, C = {C} must be multiples of BK {BK}",
    )
    _r(rej, "S3", C == NBo * NTo, f"C = {C} != NBo*NTo = {NBo * NTo}")
    _r(
        rej,
        "P3",
        NTo % SUBTILE == 0 and NTo // SUBTILE >= 1,
        f"NTo = {NTo}: SUB = NT // 32 must be >= 1 (SUB = 0 stores nothing)",
    )
    _mma_n(rej, NTo, "NTo")
    model = None
    if not rej:
        model = StreamedGemmModel.build(
            True,
            D,
            NTo,
            NBo,
            C,
            C,
            D,
            geometry.TN,
            geometry.uv_u_go,
            POLICY.cta_group(C),
            key.store_mode,
            POLICY.streamed_ring_budget,
        )
        _resources(model, rej)
    return Candidate(
        Stage.OUTPUT, "OUT_STREAMED", OutputKind.STREAMED, model, tuple(rej)
    )


def prefer_resident_output(geometry):
    """`_use_ar`: an inherited sm100 heuristic among eligible candidates (the policy budgets)."""
    return (
        POLICY.cta_group(geometry.C) is CtaGroup.TWO
        and geometry.NBo > 1
        and (geometry.C + geometry.D) * 256 <= POLICY.use_ar_budget
    )


def output_resident_prod(geometry, key, row):
    """The resident-prod output (one GEMM, the prod tile in TMEM, the gate plane g from the projection's gate units)."""
    rej = []
    _common_structural(geometry, rej)
    C, D, NTo, NBo = geometry.C, geometry.D, geometry.NTo, geometry.NBo
    _r(
        rej,
        "S6",
        OutResidentProdModel.width_predicate(C, D),
        f"C = {C}, D = {D}: the resident-prod output needs C = D = {OutResidentProdModel.WIDTH_C} "
        f"(eight TS A k-blocks of 32 TMEM columns next to two 128-column accumulators)",
    )
    _r(
        rej,
        "S3",
        C == NBo * NTo and NTo == OutResidentProdModel.NTO,
        f"C = {C} != NBo*NTo = {NBo * NTo} or NTo = {NTo} != {OutResidentProdModel.NTO}: units are 128-channel blocks",
    )
    width = widths.width_row(C, D)
    _r(
        rej,
        "S6",
        width is not None,
        f"[{C}, {D}]: no width row declares the gate plane's location",
    )
    _mma_n(rej, NTo, "NTo")
    model = None
    if not rej:
        try:  # S6, owned by the model: the row's loader and release, the store mode, the gate plane's location
            model = OutResidentProdModel.build(
                geometry,
                key.v_out is VOut.PRESENT,
                width.g_location,
                row.epilogue_tile_load,
                row.store_warp_release,
                key.store_mode,
            )
        except ValueError as e:
            _r(rej, "S6", False, f"{row.name}: {e}")
    if model is not None:
        _resources(model, rej)
    return Candidate(
        Stage.OUTPUT, row.name, OutputKind.RESIDENT_PROD, model, tuple(rej)
    )


# ----------------------------------------------------------------------------- contraction candidates
_TILE = {
    ContractTile.ONE_CTA_128: (CtaGroup.ONE, 128),
    ContractTile.PAIR_192: (CtaGroup.TWO, 192),
    ContractTile.PAIR_256: (CtaGroup.TWO, 256),
}


def contraction(geometry, key, row, ring_kib, store_mode=None):
    rej = []
    name, planes = row.name, row.planes
    cta_group, NT = _TILE[key.contract_tile]
    store_mode = key.store_mode if store_mode is None else store_mode
    group = row.store_topology is StoreTopology.GROUP_STORE_WARP
    _r(
        rej,
        "S6",
        not (group and planes > 1),
        f"{name}: packed planes stage per warp (each warp's diagonal plane block is its own box; PK = {planes})",
    )
    _r(
        rej,
        "S6",
        group == (row.store_warp_release is not None),
        f"{name}: the store warps' release policy is declared under GROUP_STORE_WARP and only there",
    )
    if planes > 1:
        _r(
            rej,
            "S6",
            128 % planes == 0
            and geometry.D % 4 == 0
            and key.direction is Direction.OUTGOING
            and store_mode is StoreMode.TMA_BOX
            and cta_group is CtaGroup.ONE
            and NT == 128,
            f"packed rows need PK | 128, D % 4 == 0, OUTGOING, TMA_BOX, ONE_CTA_128 (PK = {planes})",
        )
    _mma_n(rej, NT, "NT")
    model = None
    if not rej:
        try:
            model = ContractModel.build(
                key.direction,
                cta_group,
                NT,
                store_mode,
                row.store_topology,
                planes,
                ring_kib,
            )
        except ValueError as e:  # the model's own validity: an undeclared topology, the epilogue's indexing invariants
            rej.append(Rejection("S6", f"{name}: {e}"))
        if model is not None:
            _resources(model, rej)
    return Candidate(
        Stage.CONTRACTION, name, model.kind if model else None, model, tuple(rej)
    )


def candidate_of(geometry, key, row):
    """The legality candidate of a catalog row for the key: the row's KIND (and schedule) selects the evaluator, the
    candidate carries the row's declared name (a row registered under another name is that row to the query, the
    table and the plan -- never the kind's generic row)."""
    kind = row.kind
    if kind is ProjectionKind.RESIDENT_X_TMEM:
        cand = projection_resident_x(geometry, key, row)
    elif kind is ProjectionKind.RESIDENT_X_TMEM_G:
        cand = projection_resident_x_g(geometry, key, row)
    elif kind is ProjectionKind.WEIGHT_STATIONARY:
        cand = projection_weight_stationary(geometry, key, row)
    elif kind is ProjectionKind.STREAMED:
        cand = projection_streamed(geometry, key)
    elif kind is OutputKind.RESIDENT_A:
        cand = output_resident_a(geometry, key, row.schedule)
    elif kind is OutputKind.WEIGHT_STATIONARY:
        cand = output_weight_stationary(geometry, key)
    elif kind is OutputKind.RESIDENT_PROD:
        cand = output_resident_prod(geometry, key, row)
    elif kind is OutputKind.STREAMED:
        cand = output_streamed(geometry, key)
    else:
        raise ValueError(f"{row.name}: no candidate evaluator for kind {kind}")
    return cand if cand.name == row.name else replace(cand, name=row.name)


def _with_named(stage_rows, named, rows):
    """The stage's candidate rows: the generic preference list plus the width table's named base where it is a catalog
    row outside that list (a name outside the catalog is a table error, never a silent fallback)."""
    if named is None:
        return stage_rows
    row = rows.get(named)
    if row is None:
        raise ValueError(f"width table: {named!r} is not a catalog row")
    return stage_rows if row in stage_rows else stage_rows + (row,)


def _base_row(eligible, named, resident_kind, streamed_kind, prefer_resident):
    """The stage's base row among the eligible candidates: the width table's named row where eligible, else the
    inherited heuristic (the generic floor): the first eligible resident candidate when preferred, else the streamed
    one, else the first eligible."""
    for c in eligible:
        if c.name == named:
            return c
    resident = next((c for c in eligible if c.kind is resident_kind), None)
    if resident is not None and prefer_resident:
        return resident
    return next((c for c in eligible if c.kind is streamed_kind), eligible[0])


# ----------------------------------------------------------------------------- the query
@dataclass(frozen=True)
class SupportQuery:
    key: object
    geometry: ProblemGeometry
    composition: object  # widths.KeyComposition of the key; None for a generic width (and under S1)
    projection: tuple  # candidates in catalog order
    output: tuple
    selected_projection: object  # Candidate or None
    selected_output: object
    reasons: tuple = field(default_factory=tuple)

    @property
    def supported(self):
        return self.selected_projection is not None and self.selected_output is not None

    def candidate(self, name):
        for c in self.projection + self.output:
            if c.name == name:
                return c
        raise KeyError(name)


def _s1(C, D):
    """S1 before any derived geometry: positive multiples of 8 (fold vectors of 8); the sole division-free check."""
    rej = []
    _r(
        rej,
        "S1",
        C > 0 and D > 0 and C % 8 == 0 and D % 8 == 0,
        f"C = {C}, D = {D} must be positive multiples of 8 (fold vectors of 8)",
    )
    return tuple(rej)


def query(key):
    """Rows 3-8 of the resolution sequence for the projection and the plain output: candidates (the generic rows and
    the width table's named base, evaluated from the catalog even outside the generic lists), legality, preference (the
    named base where eligible, else the inherited heuristics with the ineligible base named in the reasons; a name
    outside the catalog is a table error)."""
    s1 = _s1(key.C, key.D)
    if s1:  # no geometry is derived from illegal dimensions: every candidate carries the S1 rejection
        rejected = tuple(
            Candidate(Stage.PROJECTION, r.name, r.kind, None, s1)
            for r in PROJECTION_ROWS
        )
        rejected_out = tuple(
            Candidate(Stage.OUTPUT, r.name, r.kind, None, s1) for r in PLAIN_OUTPUT_ROWS
        )
        return SupportQuery(
            key, None, None, rejected, rejected_out, None, None, ("S1",)
        )
    geometry = ProblemGeometry.of(key.C, key.D)
    width = widths.width_row(key.C, key.D)
    composition = width.composition(key) if width is not None else None
    named_p = composition.projection.base if composition is not None else None
    named_o = composition.output.base if composition is not None else None
    proj = tuple(
        candidate_of(geometry, key, row)
        for row in _with_named(PROJECTION_ROWS, named_p, ROWS)
    )
    out = tuple(
        candidate_of(geometry, key, row)
        for row in _with_named(PLAIN_OUTPUT_ROWS, named_o, ROWS)
    )
    reasons = []
    for named, cands in ((named_p, proj), (named_o, out)):
        if named is not None and not any(c.name == named and c.eligible for c in cands):
            rejected = next(c for c in cands if c.name == named)
            reasons.append(
                f"named base {named} ineligible: "
                + "; ".join(f"{r.predicate} {r.detail}" for r in rejected.rejections)
            )
    eligible_p = [c for c in proj if c.eligible]
    sel_p = None
    if eligible_p:
        sel_p = _base_row(
            eligible_p,
            composition.projection.base if composition is not None else None,
            ProjectionKind.RESIDENT_X_TMEM,
            ProjectionKind.STREAMED,
            prefer_resident_projection(geometry),
        )
    else:
        reasons.append("no eligible projection candidate")
    eligible_o = [c for c in out if c.eligible]
    sel_o = None
    if eligible_o:
        sel_o = _base_row(
            eligible_o,
            composition.output.base if composition is not None else None,
            OutputKind.RESIDENT_A,
            OutputKind.STREAMED,
            prefer_resident_output(geometry),
        )
    else:
        reasons.append("no eligible output candidate")
    return SupportQuery(
        key, geometry, composition, proj, out, sel_p, sel_o, tuple(reasons)
    )


def fold_model(key, geometry, v_in_eff, v_out_eff):
    return WeightFoldModel(
        geometry.C,
        geometry.D,
        geometry.TN,
        geometry.NT,
        geometry.NBp,
        key.has_bias,
        v_in_eff,
        v_out_eff,
    )


def can_implement(key):
    return query(key).supported


def validate(key):
    q = query(key)
    if not q.supported:
        rejected = [
            f"{c.name}: " + "; ".join(f"{r.predicate} {r.detail}" for r in c.rejections)
            for c in q.projection + q.output
            if not c.eligible
        ]
        raise ValueError(f"unsupported key {key.tag}: " + " | ".join(rejected))
    return q
