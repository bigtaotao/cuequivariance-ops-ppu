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


"""Catalog: `resolve(key) -> ForwardPlan` over the rows (rows.py) (the compile set of one key: no workload term and no
device term -- the device's SM count is an input symbol of the grid and predicate trees, evaluated by the admission).

Routes (the projection, contraction and output rows) and grids (the catalog's grid expressions) are expression trees over (B, N, sm_count) carried by the candidates
(`Instance.predicate` / `Instance.grid`, today's branch order); the width table (`schema/widths.py`) names each width's
base row and predicated candidates per stage; `admission.admit_plan` is their only evaluator.  No DSL import."""

import functools
import hashlib
import json
from dataclasses import dataclass

from . import support
from .schema import exprs as X
from .schema import widths
from .problem import ForwardKey
from .schema.enums import (
    ContractionKind,
    ContractTile,
    Direction,
    OutputKind,
    OutputScratch,
    ProjectionKind,
    RingDepth,
    Stage,
    StoreMode,
    TmemLeaseKind,
    VIn,
    VOut,
)
from .schema.resources import SM107
from .schema.resources import POLICY
from .rows import (  # the row table (rows.py): the catalog resolves over it
    BASE_CONTRACTION_ROW,
    CON_1CTA_PACKED2,
    CON_1CTA_PACKED4,
    CON_PAIR_256_DEEP,
    ROWS,
    Row,
    WEIGHT_FOLD,
)

M_TILE_ROWS = 256  # rows per output m-tile of a CTA pair (band predicate)
MAX_CANDIDATES = 3  # the largest compiled candidate set of a stage (the entry's dispatch is written for it)
COUPLED_KINDS = {
    ProjectionKind.RESIDENT_X_TMEM_G: OutputKind.RESIDENT_PROD,
}  # ProjectionKind -> OutputKind dispatched together: the same candidate index under one route predicate
NN = X.mul(X.inp("N"), X.inp("N"))  # the positions of one plane, as the trees spell it

DEEP_MIN_N = 576  # three or more N tiles per plane: the 320 KiB ring is per-SM latency-bound from here (measured on the reference kernel)
PACKED4_N = 32  # PACKED_PLANES PK = 4 at N = 32, PK = 2 at N = 64: 128 / PK positions per plane tile
PACKED2_N = 64


@dataclass(frozen=True)
class Instance:
    """One compiled candidate: row + model + the expression trees `admission.admit_plan` evaluates (predicate None = the stage's default)."""

    row: Row
    model: object
    predicate: object = None  # route predicate Expr over {B, N, sm_count}; candidates are kept in today's branch order
    grid: object = None  # launch grid Expr (x); 1 x 1 in y / z
    v_eff: object = None  # a projection / output candidate's effective vector flag (in_eff_of / out_eff_of); None for the fold and the contraction


@dataclass(frozen=True)
class ForwardPlan:
    key: ForwardKey
    query: support.SupportQuery
    fold: Instance
    projection: tuple  # Instance candidates; index 0 = the width's base row, then its predicated rows
    contraction: tuple  # Instance candidates; index 0 = the key's base row
    output: tuple  # Instance candidates; index 0 = the selected plain row, then the width's predicated rows
    v_in_eff: bool  # the fold's requirement: a compiled projection candidate reads the input-side vectors
    v_out_eff: bool  # the fold's requirement: a compiled output candidate reads the output-side vectors

    @property
    def geometry(self):
        return self.query.geometry

    def candidates(self, stage):
        return {
            Stage.FOLD: (self.fold,),
            Stage.PROJECTION: self.projection,
            Stage.CONTRACTION: self.contraction,
            Stage.OUTPUT: self.output,
        }[stage]

    @property
    def g_location(self):
        """GLocation of the plan's gate plane (one datum of the width: the candidates' models agree), None without one."""
        locations = {
            i.model.g_location
            for i in (*self.projection, *self.output)
            if hasattr(i.model, "g_location")
        }
        if len(locations) > 1:
            raise ValueError(
                f"{self.key.tag}: the gate plane's location differs between candidates: {sorted(l.value for l in locations)}"
            )
        return next(iter(locations), None)

    @property
    def plan_id(self):
        return hashlib.sha256(
            json.dumps(self.describe(), sort_keys=True).encode()
        ).hexdigest()

    def describe(self):
        def inst(i):
            m = i.model
            return {
                "row": i.row.name,
                "stages": getattr(m, "stages", None),
                "smem": m.footprint.smem_bytes,
                "block": m.block,
                "cluster": list(m.cluster),
                "tmem": m.tmem(SM107)[0] if hasattr(m, "tmem") else None,
                # the gate plane's location is part of the compile set of the rows that have one
                **(
                    {"g_location": m.g_location.value}
                    if hasattr(m, "g_location")
                    else {}
                ),
            }

        def exprs(i):
            return {
                "predicate": i.predicate.canonical()
                if i.predicate is not None
                else None,
                "grid": i.grid.canonical(),
            }

        projection = [{**inst(i), **exprs(i)} for i in self.projection]
        return {
            "key": self.key.tag,
            "fold": {
                "row": "WEIGHT_FOLD",
                "wrows": self.fold.model.wrows,
                **exprs(self.fold),
            },
            # one candidate keeps the singleton form: the plan ids of the published keys
            "projection": projection[0] if len(projection) == 1 else projection,
            "contraction": [{**inst(i), **exprs(i)} for i in self.contraction],
            "output": [{**inst(i), **exprs(i)} for i in self.output],
            "v_in_eff": self.v_in_eff,
            "v_out_eff": self.v_out_eff,
        }


def _grid_expr(V, NB):
    """V * min(B * ceil(NN / (128 V)) * NB, sm_count // V) (the catalog's grid expressions; today `_grid`)."""
    return X.mul(
        V,
        X.emin(
            X.mul(X.mul(X.inp("B"), X.ceildiv(NN, 128 * V)), NB),
            X.floordiv(X.inp("sm_count"), V),
        ),
    )


def _unit_grid_expr(V, NP):
    """V * min(B * ceil(NN / NP), sm_count // V): one unit of NP positions per CTA pair (the weight-stationary projection)."""
    return X.mul(
        V,
        X.emin(
            X.mul(X.inp("B"), X.ceildiv(NN, NP)),
            X.floordiv(X.inp("sm_count"), V),
        ),
    )


def _proj_grid(model, geometry):
    """A projection candidate's grid by its KIND: one unit per NP positions for the weight-stationary row, the
    (row tile, n-block) grid otherwise -- the gate-unit row's NG gate units after the NBp T-units of every row tile."""
    if model.kind is ProjectionKind.WEIGHT_STATIONARY:
        return _unit_grid_expr(model.V, model.NP)
    if model.kind is ProjectionKind.RESIDENT_X_TMEM_G:
        return _grid_expr(model.V, geometry.NBp + model.NG)
    return _grid_expr(model.V, geometry.NBp)


def _con_grid_expr(V, NT, D):
    """Vc * min(L * ceil(N / (128 Vc)) * ceil(N / NT), sm_count // Vc) with L = B * D (today run())."""
    tiles = X.mul(
        X.mul(X.mul(X.inp("B"), D), X.ceildiv(X.inp("N"), 128 * V)),
        X.ceildiv(X.inp("N"), NT),
    )
    return X.mul(V, X.emin(tiles, X.floordiv(X.inp("sm_count"), V)))


def _band_predicate(out_grid):
    """M > Q and (M mod Q) * 2 < Q and (M >= 2 Q or (M mod Q) * 4 < Q), M = B * ceil(NN / 256), Q = g_out // 2."""
    M = X.mul(X.inp("B"), X.ceildiv(NN, M_TILE_ROWS))
    Q = X.floordiv(out_grid, 2)
    rem = X.mod(M, Q)
    return X.and_(
        X.and_(X.lt(Q, M), X.lt(X.mul(rem, 2), Q)),
        X.or_(X.ge(M, X.mul(2, Q)), X.lt(X.mul(rem, 4), Q)),
    )


RING_KIB = {  # the contraction ring budget of each declared depth (the policy budgets)
    RingDepth.STANDARD_220K: POLICY.contraction_ring_kib,
    RingDepth.DEEP_320K: POLICY.contraction_deep_ring_kib,
}


def check_declarations(instance):
    """The row's declarations against the resolved model -- a disagreement is a catalog error, never a silent default:
    `schedule` equals the model's (None where neither side schedules work), `tmem_lease` is NONE exactly for a model
    without a tensor-memory allocation.  The kernel classes' own declarations are checked by dsl/test_row_declarations."""
    row, model = instance.row, instance.model
    schedule = getattr(model, "schedule", None)
    if row.schedule is not schedule:
        raise ValueError(
            f"{row.name}: declared schedule {row.schedule} disagrees with the model's {schedule}"
        )
    allocates = hasattr(model, "tmem")
    if (row.tmem_lease is TmemLeaseKind.NONE) == allocates:
        raise ValueError(
            f"{row.name}: declared tmem_lease {row.tmem_lease.name} disagrees with the model "
            f"({'a' if allocates else 'no'} tensor-memory allocation)"
        )
    xb = getattr(model, "XB", None)
    if (row.x_buffers is None) != (xb is None) or (
        xb is not None and row.x_buffers.value != xb
    ):
        raise ValueError(
            f"{row.name}: declared x_buffers {row.x_buffers} disagrees with the model's XB {xb}"
        )
    if (
        row.kind is ProjectionKind.RESIDENT_X_TMEM
    ):  # the resident projection's axes are required, never defaulted
        for axis in ("x_buffers", "weight_ring", "x_copy", "smem_budget"):
            if getattr(row, axis) is None:
                raise ValueError(
                    f"{row.name}: the resident projection row declares no {axis}"
                )
    budget = getattr(model, "smem_budget", None)
    if row.smem_budget != budget:
        raise ValueError(
            f"{row.name}: declared smem_budget {row.smem_budget} disagrees with the model's {budget}"
        )
    for axis in ("weight_ring", "x_copy", "store_topology"):
        if getattr(row, axis) is not getattr(model, axis, None):
            raise ValueError(
                f"{row.name}: declared {axis} {getattr(row, axis)} disagrees with the model's {getattr(model, axis, None)}"
            )
    for axis in (
        "epilogue_tile_load",
        "store_warp_release",
    ):  # a model carrying the row's epilogue axes agrees with its row
        if hasattr(model, axis) and getattr(row, axis) is not getattr(model, axis):
            raise ValueError(
                f"{row.name}: declared {axis} {getattr(row, axis)} disagrees with the model's {getattr(model, axis)}"
            )
    # the gate-plane facts by KIND: a projection row declares the output operand of its ABI (writes_output, kept in
    # both gate-plane forms), an output row the scratch it reads (output_scratch); neither declares the other's
    gate_plane = hasattr(model, "g_location")
    if isinstance(row.kind, ProjectionKind):
        if row.output_scratch is not None:
            raise ValueError(
                f"{row.name}: the gate-plane facts (output_scratch {row.output_scratch}) on a projection row"
            )
        if row.writes_output is not gate_plane:
            raise ValueError(
                f"{row.name}: the gate-plane facts (writes_output {row.writes_output}) disagree with the model "
                f"({'a' if gate_plane else 'no'} gate plane)"
            )
    elif isinstance(row.kind, OutputKind):
        if row.writes_output:
            raise ValueError(
                f"{row.name}: the gate-plane facts (writes_output True) on an output row"
            )
        if row.output_scratch is not None and not isinstance(
            row.output_scratch, OutputScratch
        ):
            raise ValueError(
                f"{row.name}: output_scratch {row.output_scratch!r} is not an OutputScratch member"
            )
        if (row.output_scratch is OutputScratch.GATE_PLANE) is not gate_plane:
            raise ValueError(
                f"{row.name}: the gate-plane facts (output_scratch {row.output_scratch}) disagree with the model "
                f"({'a' if gate_plane else 'no'} gate plane)"
            )
    elif row.writes_output or row.output_scratch is not None:
        raise ValueError(
            f"{row.name}: the gate-plane facts (writes_output {row.writes_output}, output_scratch {row.output_scratch}) "
            f"on a {type(row.kind).__name__} row"
        )


def _contraction_candidate(row, key, geometry):
    """One contraction candidate from its row: the row's planes and ring depth, TMA-box stores for a packed row, the
    deep row's N predicate or the packed row's plane predicate with the grid capped to L / PK."""
    store = StoreMode.TMA_BOX if row.kind is ContractionKind.PACKED_PLANES else None
    cand = support.contraction(geometry, key, row, RING_KIB[row.ring_depth], store)
    if not cand.eligible:
        raise ValueError(f"{row.name} rejected: {cand.rejections}")
    m = cand.model
    grid = _con_grid_expr(m.V, m.NT, geometry.D)
    predicate = None
    if row.ring_depth is RingDepth.DEEP_320K:
        predicate = X.ge(X.inp("N"), DEEP_MIN_N)
    elif row.kind is ContractionKind.PACKED_PLANES:
        # N == 128 / PK, grid capped to L / PK
        predicate = X.eq(X.inp("N"), 128 // row.planes)
        grid = X.emin(grid, X.floordiv(X.mul(X.inp("B"), geometry.D), row.planes))
    return Instance(row, m, predicate, grid)


def contraction_candidates(key, geometry):
    """The compiled set of one key (the contraction rows): the tile's base row + PACKED2 / PACKED4 or + DEEP, and the
    width's refinements of a compiled row ahead of it."""
    rows = [BASE_CONTRACTION_ROW[key.contract_tile]]
    if (
        key.direction is Direction.OUTGOING
        and key.store_mode is StoreMode.TMA_BOX
        and key.contract_tile is ContractTile.ONE_CTA_128
        and geometry.D % 4 == 0
    ):
        rows += [CON_1CTA_PACKED2, CON_1CTA_PACKED4]
    elif key.contract_tile is ContractTile.PAIR_256:
        rows.append(CON_PAIR_256_DEEP)
    out = [_contraction_candidate(row, key, geometry) for row in rows]
    # today's branch order: DEEP first, then PACKED4 (N == 32), PACKED2 (N == 64), the base last
    order = {"CON_PAIR_256_DEEP": 0, "CON_1CTA_PACKED4": 1, "CON_1CTA_PACKED2": 2}
    return _with_refinements(
        key, geometry, [out[0]] + sorted(out[1:], key=lambda i: order[i.row.name])
    )


def _with_refinements(key, geometry, candidates):
    """The width's contraction refinements (widths.Refinement) of the key: each dispatched ahead of the predicated
    candidate it refines, under that candidate's predicate and its own terms -- where the key compiles the refined row
    and its store mode is listed; a refinement of the base row, or one without a term, is a table error."""
    width = widths.width_row(key.C, key.D)
    for r in width.contraction if width is not None else ():
        at = next(
            (i for i, c in enumerate(candidates) if c.row.name == r.refines), None
        )
        if at is None or (
            r.store_modes is not None and key.store_mode not in r.store_modes
        ):
            continue
        if at == 0 or not r.terms:
            raise ValueError(
                f"{r.row}: a refinement of {r.refines} needs a predicated row to refine and a term"
            )
        cand = _contraction_candidate(_table_row(r), key, geometry)
        predicate = candidates[at].predicate
        for p, threshold in r.terms:
            if p is widths.RoutePredicate.BAND:
                raise ValueError(
                    f"{r.row}: a contraction refinement takes no BAND term (no output grid)"
                )
            predicate = X.and_(
                predicate,
                _route_predicate(widths.Predicated(r.row, p, threshold), None),
            )
        candidates.insert(at, Instance(cand.row, cand.model, predicate, cand.grid))
    return tuple(candidates)


def _route_predicate(p, out_grid):
    """The route expression of a predicated candidate of the width table -- a closed vocabulary: a predicate without a
    builder here is a catalog error."""
    positions = X.mul(X.inp("B"), NN)
    builders = {
        widths.RoutePredicate.POSITIONS_AT_LEAST: lambda: X.ge(
            positions, int(p.threshold)
        ),
        # B * NN <= T as the trees spell it
        widths.RoutePredicate.POSITIONS_AT_MOST: lambda: X.lt(
            positions, int(p.threshold) + 1
        ),
        widths.RoutePredicate.BAND: lambda: _band_predicate(out_grid),
        widths.RoutePredicate.N_ODD: lambda: X.eq(X.mod(X.inp("N"), 2), 1),
    }
    build = builders.get(p.predicate)
    if build is None:
        raise ValueError(f"{p.row}: unknown route predicate {p.predicate!r}")
    takes_threshold = p.predicate in (
        widths.RoutePredicate.POSITIONS_AT_LEAST,
        widths.RoutePredicate.POSITIONS_AT_MOST,
    )
    if (p.threshold is None) == takes_threshold:
        raise ValueError(
            f"{p.row}: {p.predicate.name} {'takes a position threshold' if takes_threshold else 'takes no threshold'}"
        )
    return build()


def _table_row(p):
    """The catalog row a width-table candidate names (a name outside the catalog is a table error)."""
    row = ROWS.get(p.row)
    if row is None:
        raise ValueError(f"width table: {p.row!r} is not a catalog row")
    return row


def _predicated(q, p, v_eff, grid_of):
    """A predicated candidate of the width table: its catalog row, the model the support evaluator builds for the key (a
    row the key cannot take is a table error, never a silent omission), its grid from its own model (`grid_of`) and its
    route expression -- a BAND predicate reads the grid governing this candidate, never another row's."""
    row = _table_row(p)
    cand = support.candidate_of(q.geometry, q.key, row)
    if not cand.eligible:
        raise ValueError(f"{row.name} rejected: {cand.rejections}")
    model = _with_flag(cand.model, "v_eff", v_eff)
    grid = grid_of(model)
    return Instance(row, model, _route_predicate(p, grid), grid, v_eff)


def _selection_condition(candidates, i):
    """What selects candidate i at run time (`admission._select`): its predicate holds and every earlier predicated
    candidate's fails; the base (i = 0) when every predicated candidate's fails -- as the canonical predicate list
    the condition reads.  Equal lists make two stages' conditions equal: the check is syntactic and sufficient, not
    necessary (equivalent predicates spelled differently are refused, never accepted)."""
    upto = len(candidates) if i == 0 else i + 1
    return [c.predicate.canonical() for c in candidates[1:upto]]


def _check_coupling(projections, outputs):
    """COUPLED_KINDS: a projection candidate of a coupled kind and an output candidate of its partner kind are selected
    together -- the same candidate index under the same effective selection condition (`_selection_condition`);
    anything else is a catalog error."""
    partner_of = dict(COUPLED_KINDS)
    partner_of.update({o: p for p, o in COUPLED_KINDS.items()})
    for stage, mine, theirs in (
        ("projection", projections, outputs),
        ("output", outputs, projections),
    ):
        for i, c in enumerate(mine):
            partner = partner_of.get(c.row.kind)
            if partner is None:
                continue
            other = theirs[i] if i < len(theirs) else None
            if other is None or other.row.kind is not partner:
                raise ValueError(
                    f"{c.row.name} ({stage} candidate {i}) is coupled with a {partner.name} candidate at the same index; "
                    f"found {other.row.name if other is not None else 'none'}"
                )
            if (i == 0 and len(mine) != len(theirs)) or _selection_condition(
                mine, i
            ) != _selection_condition(theirs, i):
                raise ValueError(
                    f"{c.row.name} ({stage} candidate {i}) is coupled with {other.row.name} but not selected under the same "
                    f"effective condition: the stages' predicates up to the candidate differ ({_selection_condition(mine, i)} vs "
                    f"{_selection_condition(theirs, i)})"
                )


def resolve(key):
    q = support.validate(key)
    geometry = q.geometry
    composition = q.composition
    proj_row = ROWS[q.selected_projection.name]
    out_row = ROWS[q.selected_output.name]
    # the width's predicated rows follow its base row; where legality sent the query to the generic floor the stage
    # compiles that row alone (the rejection is in the query's reasons)
    proj_predicated = (
        composition.projection.predicated
        if composition is not None and composition.projection.base == proj_row.name
        else ()
    )
    out_predicated = (
        composition.output.predicated
        if composition is not None and composition.output.base == out_row.name
        else ()
    )
    # the effective bias flag per candidate: a specialising row compiles with the key's bias presence, a row
    # without the specialisation applies bias always; the fold writes a side's vectors when any compiled candidate
    # of the stage reads them
    has_in, has_out = key.v_in is not VIn.ABSENT, key.v_out is VOut.PRESENT
    in_eff_of = lambda row: has_in or not row.specialises_bias  # noqa: E731
    out_eff_of = lambda row: has_out or not row.specialises_bias  # noqa: E731
    v_in_eff = any(
        in_eff_of(r) for r in [proj_row] + [_table_row(p) for p in proj_predicated]
    )
    v_out_eff = any(
        out_eff_of(r) for r in [out_row] + [_table_row(p) for p in out_predicated]
    )
    fold_model = support.fold_model(key, geometry, v_in_eff, v_out_eff)
    fold = Instance(WEIGHT_FOLD, fold_model, None, X.const(fold_model.grid()))
    pm = _with_flag(q.selected_projection.model, "v_eff", in_eff_of(proj_row))
    projections = [
        Instance(proj_row, pm, None, _proj_grid(pm, geometry), in_eff_of(proj_row))
    ]
    om = _with_flag(q.selected_output.model, "v_eff", out_eff_of(out_row))
    outputs = [
        Instance(out_row, om, None, _grid_expr(om.V, geometry.NBo), out_eff_of(out_row))
    ]
    projections += [
        _predicated(q, p, in_eff_of(_table_row(p)), lambda m: _proj_grid(m, geometry))
        for p in proj_predicated
    ]
    outputs += [
        _predicated(
            q, p, out_eff_of(_table_row(p)), lambda m: _grid_expr(m.V, geometry.NBo)
        )
        for p in out_predicated
    ]
    _check_coupling(projections, outputs)
    contraction = contraction_candidates(key, geometry)
    assert max(len(projections), len(contraction), len(outputs)) <= MAX_CANDIDATES
    for instance in (fold, *projections, *contraction, *outputs):
        check_declarations(instance)
    return ForwardPlan(
        key,
        q,
        fold,
        tuple(projections),
        contraction,
        tuple(outputs),
        v_in_eff,
        v_out_eff,
    )


@functools.lru_cache(maxsize=None)
def plan_of(key):
    """The key's plan, resolved once per process: the plan the adapter checks and admits, the legacy pipeline compiles
    and the ledger's signatures read (`resolve` itself is fresh: a changed table resolves anew)."""
    return resolve(key)


def _with_flag(model, name, value):
    from dataclasses import replace

    return replace(model, **{name: value}) if hasattr(model, name) else model
