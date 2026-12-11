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


"""The workload admission (resolution sequence row 10) and the class qualification (the receipt ledger): `admit_plan`
decides one workload of a resolved plan -- its dimensions, the plan's routes and grids evaluated once, the Int32 legality
and the qualification of its route cell class; `admit` is the key-based convenience (the key's plan resolved, then
admitted).  Above the resolution: the catalog resolves over the support evaluator's eligible rows, this module admits
over the catalog's plans.  DSL-free."""

from dataclasses import astuple, replace

from .catalog import resolve
from .geometry import PlaneGeometry
from .ledger import NO_ARTIFACT, TIMING_MEETS, compiles, instance_signatures
from .problem import ForwardKey
from .schema import exprs as _X
from .schema.admission import (
    Admission,
    Backend,
    Cell,
    Obligation,
    Qualification,
    Requirement,
    Resolution,
    ScopeKind,
    requirement_scope,
    device_of_record_requirement,
)
from .schema.enums import OutputKind, PartitionKind, ProjectionKind, Stage, StoreMode

STAGE_NAMES = {
    Stage.FOLD: "fold",
    Stage.PROJECTION: "proj",
    Stage.CONTRACTION: "con",
    Stage.OUTPUT: "out",
}
MIN_N = 32  # the smallest admitted sequence length: a smaller N is refused, not routed elsewhere
INT32_LIMIT = 2**31  # S9: the products of `int32_products` are formed in Int32


def _select(plan, stage, env):
    """Today's branch order: the first predicated candidate that holds, the base (index 0) otherwise."""
    for i, c in enumerate(plan.candidates(stage)):
        if i and _X.evaluate(c.predicate, env, _X.PY_OPS):
            return i
    return 0


def selected_rows(plan, B, N, sm_count):
    """The route cell class a workload selects, as the row names per stage in stage order -- the plan's route
    predicates alone (no legality: the gate-cell generator enumerates classes over the gate grid with it)."""
    env = {"B": int(B), "N": int(N), "sm_count": int(sm_count)}
    return tuple(
        plan.candidates(stage)[_select(plan, stage, env)].row.name for stage in Stage
    )


def int32_products(plan, B, N, routes, grids):
    """Every product the host entry and the kernels form in Int32 at (B, N) for the admitted rows, by name -- the one
    owner of the Int32 legality (S9): the position space B * N^2 (the rstd extent and index, the mask stride), the
    plane counts L = B * D and 2 L (the T b-plane and prod bases are formed from them), the unit count of every selected
    row (m-tiles x n-blocks, planes x tiles, or position chunks) and, for the rows the floor rule partitions
    (CONTIGUOUS_FLOOR, TWO_UNIT_PAIRING), the partition numerator ncl * units with ncl = grid / V."""
    g = plan.geometry
    NN = N * N
    products = {"B * N^2": B * NN, "2 * L": 2 * B * g.D}
    for stage in Stage:
        if stage is Stage.FOLD:
            continue
        name = STAGE_NAMES[stage]
        c = plan.candidates(stage)[routes[name]]
        m = c.model
        V = int(m.cta_group) if hasattr(m, "cta_group") else int(m.V)
        if stage is Stage.CONTRACTION:
            units = (B * g.D // m.planes) * -(-N // (128 * V)) * -(-N // m.NT)
        elif m.kind is OutputKind.WEIGHT_STATIONARY:
            units = B * -(-NN // m.NP)
        elif m.kind is ProjectionKind.WEIGHT_STATIONARY:
            units = B * -(-NN // m.NP)
            if m.store_mode is StoreMode.DIRECT:
                # the coalesced row stores address a plane's DIRECT_BLOCK_ROWS-row block in Int32 above a 64-bit
                # block base: the model owns the extent
                products[f"{c.row.name} direct store block"] = m.direct_block_elements(
                    N, PlaneGeometry(B, N, g.D).Np
                )
        else:
            units = (
                B
                * -(-NN // (128 * V))
                * (
                    getattr(m, "NU", g.NBp)  # a gate-unit row's tile has NG units more
                    if stage is Stage.PROJECTION
                    else g.NBo
                )
            )
        products[f"{c.row.name} units"] = units
        if m.partition in (
            PartitionKind.CONTIGUOUS_FLOOR,
            PartitionKind.TWO_UNIT_PAIRING,
        ):
            products[f"{c.row.name} partition numerator"] = (
                grids[name][0] // V
            ) * units
    return products


def admit(key, B, N, sm_count, artifact_id, required_scopes, ledger, gate_cells):
    """The key-based admission: `admit_plan` over the key's resolved plan."""
    return admit_plan(
        resolve(key), B, N, sm_count, artifact_id, required_scopes, ledger, gate_cells
    )


def admit_plan(plan, B, N, sm_count, artifact_id, required_scopes, ledger, gate_cells):
    """The only evaluator of the plan's route and grid expressions -- the plan the caller resolved (and checked against
    its manifest): once, from (B, N, sm_count) -- after the workload's dimensions (S7: positive B, N, sm_count), MIN_N,
    S8 and R4 hold; then, over the evaluated routes and grids, the workload's legality (S9: every Int32 product below
    2^31; P7) and the qualification of its route cell class -- a release gate on the class, inherited by every legal
    workload of the class (resolution sequence row 10).  A workload rejected before the evaluation holds no routes,
    grids or qualification."""
    key = plan.key
    B, N, sm_count = int(B), int(N), int(sm_count)
    rejections = []
    if B <= 0 or N <= 0 or sm_count <= 0:
        rejections.append(
            f"S7: B = {B}, N = {N}, sm_count = {sm_count} must be positive"
        )
    elif N < MIN_N:
        rejections.append(f"N = {N} < MIN_N = {MIN_N}")
    else:
        hb, hvi, hvo = key.bias_state
        derived = ForwardKey.from_problem(
            key.C, key.D, key.outgoing, bool(hb), bool(hvi), bool(hvo), N
        )
        if (
            derived != key
        ):  # S8: the key's N-derived axes (contract tile, store mode) are the workload's
            rejections.append(
                f"S8: key {key.tag} is not the key of N = {N} ({derived.tag}): contract tile / store mode"
            )
        v_max = max(
            getattr(c.model, "V", 1) for stage in Stage for c in plan.candidates(stage)
        )
        if (
            sm_count < v_max
        ):  # R4: a cluster of V CTAs needs V multiprocessors (grid and claim quotient stay positive)
            rejections.append(
                f"R4: sm_count = {sm_count} below the CTA-group requirement V = {v_max}"
            )
    if rejections:  # no route or grid expression is evaluated for a rejected workload
        return Admission(
            key,
            B,
            N,
            sm_count,
            plan.plan_id,
            ledger.evidence_id,
            artifact_id,
            frozenset(required_scopes),
            {},
            {},
            {},
            Qualification(artifact_id, ledger.evidence_id, False, (), ()),
            tuple(rejections),
        )
    env = {"B": B, "N": N, "sm_count": sm_count}
    routes, grids, selected = {}, {}, {}
    for stage in Stage:
        i = _select(plan, stage, env)
        c = plan.candidates(stage)[i]
        name = STAGE_NAMES[stage]
        routes[name], selected[name] = i, c.row.name
        grids[name] = (int(_X.evaluate(c.grid, env, _X.PY_OPS)), 1, 1)
    for label, value in int32_products(plan, B, N, routes, grids).items():
        if (
            value >= INT32_LIMIT
        ):  # S9: the host entry and the work partition compute these in Int32
            rejections.append(f"S9: {label} = {value} reaches 2^31")
    out = plan.candidates(Stage.OUTPUT)[routes["out"]]
    if (
        out.row.name == "OUT_RESIDENT_A_BAND"
    ):  # P7: the claim slots cover the remainder units (the legality rules)
        m = out.model
        Q = grids["out"][0] // 2
        M = B * -(-(N * N) // 256)
        if m.DYN_Q * Q < m.NB * (M % Q):
            rejections.append(
                f"P7: DYN_Q*Q = {m.DYN_Q * Q} < NB*(M mod Q) = {m.NB * (M % Q)}"
            )
    cell = Cell(B, N, "outgoing" if key.outgoing else "incoming", key.bias_state)
    q = qualify(
        key, selected, cell, sm_count, artifact_id, required_scopes, ledger, gate_cells
    )
    return Admission(
        key,
        B,
        N,
        sm_count,
        plan.plan_id,
        ledger.evidence_id,
        artifact_id,
        frozenset(required_scopes),
        selected,
        routes,
        grids,
        q,
        tuple(rejections),
    )


def requirements_of(key, selected, required_scopes, gate_cells, policy):
    """The dimensioned evidence demands of a route cell class (the receipt ledger and qualification section), one set per requested scope,
    deduplicated, per the policy's obligation scopes: VERIFY_HASH per form at the class's manifest cells; the sanitizers
    and MEMCHECK per compiled stage-instance signature at the signature's representative cell; RESOURCE once per key; STRESS per
    form at the class's manifest STRESS cells; the timing obligations only at the timing cells the
    manifest assigns to the class (none -> no requirement), one per comparison the accepted timing policy requires
    there under the scope's backend (`TimingAcceptance.required`)."""
    sigs = instance_signatures(key, selected)
    reqs = {}
    for scope in sorted(required_scopes, key=lambda s: (s.backend.value, s.form.value)):
        for ob in sorted(Obligation, key=lambda o: o.value):
            level = policy.scopes[ob].level
            rs = requirement_scope(ob, scope)
            if level is ScopeKind.STAGE_INSTANCE:
                items = [
                    Requirement(
                        ob,
                        level,
                        rs,
                        stage=st,
                        cells=gate_cells.cells_for_signature(sigs[st], ob),
                        signature=sigs[st],
                    )
                    for st in STAGE_NAMES.values()
                ]
            elif level is ScopeKind.KEY:
                items = [Requirement(ob, level, rs)]
            elif level is ScopeKind.TIMING_CELLS:
                cells = gate_cells.cells_for(key.tag, selected, ob)
                if not cells:
                    items = []  # no timing cell assigned: no timing requirement
                else:
                    items = [
                        Requirement(
                            ob,
                            level,
                            rs,
                            cells=cells,
                            comparison=name,
                            verdicts=verdicts,
                        )
                        for name, verdicts in policy.timing_acceptance.required(
                            key, selected[STAGE_NAMES[Stage.CONTRACTION]], rs.backend
                        )
                    ]
            else:  # CLASS
                items = [
                    Requirement(
                        ob, level, rs, cells=gate_cells.cells_for(key.tag, selected, ob)
                    )
                ]
            for r in items:
                reqs.setdefault(r, None)
    return tuple(reqs)


class _ClassFacts:
    """Per receipt class (key, selected): the stage-instance signatures, computed once."""

    def __init__(self):
        self._sigs = {}

    def signatures(self, receipt):
        k = (receipt.key_tag, receipt.selected)
        if k not in self._sigs:
            key = ForwardKey.from_legacy_tuple(_legacy_tuple(receipt.key_tag))
            self._sigs[k] = (
                instance_signatures(key, dict(receipt.selected))
                if compiles(key, dict(receipt.selected))
                else None
            )  # a selection the catalog no longer compiles (a superseded identity's) has no current instance
        return self._sigs[k]


def _legacy_tuple(tag):
    v = [int(x) for x in tag.split("_")]
    return (
        v[0],
        v[1],
        bool(v[2]),
        bool(v[3]),
        bool(v[4]),
        v[5],
        bool(v[6]),
        bool(v[7]),
        bool(v[8]),
    )


def _accepted_verdict(t, policy):
    """A timing verdict decides anything -- meets a timing obligation or blocks one -- only when judged against the
    timing policy the evidence policy accepts, under the regime it names (none while the decision is pending): a
    verdict under a superseded timing policy or another regime neither qualifies nor blocks."""
    a = policy.timing_acceptance
    return (
        t is not None
        and a.timing_policy_sha256 is not None
        and (t.policy_sha256, t.regime) == (a.timing_policy_sha256, a.regime)
    )


def _timing_meets(receipt, policy):
    """A timing receipt meets a timing obligation only with a meeting verdict (passed, waived, a retention's
    not_applicable) of the timing policy the evidence policy accepts, taken under the regime it names -- none while the
    decision is pending (`_accepted_verdict`)."""
    return (
        _accepted_verdict(receipt.timing, policy)
        and receipt.timing.verdict in TIMING_MEETS
    )


def _matches(receipt, req, facts, policy):
    """A passing receipt meets a requirement: the obligation; the scope (no receipt crosses backends); the stage and
    signature of a stage instance (a memcheck receipt through its class's signature at the stage); a timing cell's
    verdict of the requirement's comparison with one of the words meeting it there (`_timing_meets`)."""
    if not receipt.passed or receipt.obligation is not req.obligation:
        return False
    if receipt.scope != req.scope:
        return False
    if req.scope_kind is ScopeKind.STAGE_INSTANCE:
        if req.obligation is Obligation.MEMCHECK_BITWISE:
            if (
                receipt.selected is None
                or facts.signatures(receipt) is None
                or facts.signatures(receipt)[req.stage] != req.signature
            ):
                return False
        elif receipt.stage != req.stage or receipt.signature != req.signature:
            return False
    if req.scope_kind is ScopeKind.TIMING_CELLS:
        if not (
            _timing_meets(receipt, policy)
            and receipt.timing.comparison == req.comparison
            and receipt.timing.verdict in req.verdicts
        ):
            return False
    return True


def _met(req, counted, waived_cells):
    if req.scope_kind is ScopeKind.KEY:
        return any(True for _ in counted)
    covered = {(r.cell, r.mask, r.adversarial) for r in counted}
    waived = waived_cells.get(
        req.obligation, set()
    )  # a waiver covers the cell under every mask / adversarial input
    return bool(req.cells) and all(
        (c.cell, c.mask, c.adversarial) in covered or c.cell in waived
        for c in req.cells
    )  # no assigned cell: the manifest owes one


def _unit_dims(r):
    """A receipt's record-preserved dimensions beside its cell and obligation: (backend, form, stage, signature)."""
    return (
        r.scope.backend.value,
        r.scope.form.value if r.scope.form else None,
        r.stage,
        r.signature,
    )


def _pass_dims(p):
    """A retiring pass as the record keeps it: (artifact, backend, form)."""
    return (
        astuple(p.identity),
        p.scope.backend.value,
        p.scope.form.value if p.scope.form else None,
    )


def qualify(
    key, selected, cell, sm_count, artifact_id, required_scopes, ledger, gate_cells
):
    """Qualified iff every requirement of the route cell class (per the policy's obligation scopes) holds a passing
    receipt on every cell of its set, counted for `artifact_id` -- taken on it, or transferred along the width pool's
    link within the backend (device behaviours; no receipt crosses backends); NATIVE receipts also need the artifact's
    runtime identity -- no unresolved failing receipt exists in the class (or, for a sanitizer, on a compiled stage
    instance the class shares -- the sanitizers and the memcheck probe alike; a stress failure blocks the class it was
    taken on only), and
    the workload is not an excluded one.  A failing receipt is resolved only by a passing receipt of the same tested
    unit -- the same key and kernel chain (selected rows), cell, obligation, execution form, stage and compiled
    instance signature, mask and adversarial input, and for the timing obligations the same comparison with a verdict
    that comparison permits at the class (the words positive coverage accepts) of the accepted timing policy under its
    regime (a waived one reported apart) -- in a backend of the required scopes, by the policy's resolution rule for
    the obligation's scope level (a timing failure blocks only where its comparison is required: under a requested
    backend, at a class it applies to, judged under the accepted timing policy and regime -- a verdict under a
    superseded one neither qualifies nor blocks):
    counted for the artifact as passing evidence is for a failure on a shared compiled instance (taken on the
    artifact or transferred along its width pool's link, so the pass at the failing receipt's own cell retires it for
    every class compiling the instance), taken on the artifact's own identity (direct, never chained) for every other
    failure; a waiver stands in for the receipt it waives and is reported as applied.  The
    device is a qualification dimension: the gate-cell document routes its cells for one SM count (its device of
    record), so a workload on a device of another count holds no assigned cells and no receipts -- unqualified, with
    the document itself the missing requirement."""
    if gate_cells.sm_count is not None and int(sm_count) != gate_cells.sm_count:
        return Qualification(
            artifact_id,
            ledger.evidence_id,
            False,
            (device_of_record_requirement(sm_count, gate_cells.sm_count),),
            (),
        )
    policy = ledger.policy
    facts = _ClassFacts()

    def counts(r):
        if r.identity == NO_ARTIFACT:
            return False  # a row naming no artifact qualifies nothing, the sentinel itself included
        if (
            r.scope.backend is Backend.NATIVE
            and r.identity.runtime_sha != artifact_id.runtime_sha
        ):
            return False
        if r.identity == artifact_id:
            return True
        return r.obligation in policy.within_backend_transfer and ledger.counts_for(
            r, artifact_id
        )

    def waiver_for(r):  # by the originating receipt's identity (its key and cell)
        return next(
            (
                w
                for w in ledger.policy.waivers
                if w.key_tag == r.key_tag
                and w.cell == r.cell
                and r.obligation in w.obligations
            ),
            None,
        )

    def excluded_receipt(r):
        return any(
            x.key_tag == r.key_tag and x.cell == r.cell
            for x in ledger.policy.exclusions
        )

    required_backends = frozenset(s.backend for s in required_scopes)
    con_row = selected[STAGE_NAMES[Stage.CONTRACTION]]

    def timing_words(r):
        """The verdict words the accepted timing policy lets r's comparison meet at this class under r's backend --
        positive coverage's rule (`TimingAcceptance.required`); () where the comparison does not apply there, the
        backend is not requested or r was judged under another timing policy or regime than the accepted one
        (`_accepted_verdict`): a verdict of it, failed or passing, decides nothing here."""
        if r.scope.backend not in required_backends or not _accepted_verdict(
            r.timing, policy
        ):
            return ()
        return next(
            (
                words
                for name, words in policy.timing_acceptance.required(
                    key, con_row, r.scope.backend
                )
                if name == r.timing.comparison
            ),
            (),
        )

    def retires(p, r):
        """The identity a pass retires r's failure from, per the policy's resolution rule for the obligation's scope
        level: COUNTED_PASS (a shared compiled instance: the sanitizers and the memcheck probe) -- a pass counted for
        the artifact, taken on it or transferred along its width pool's link, so a pass at the failing receipt's own
        cell retires it for every class compiling the instance; DIRECT_PASS (the class's own cells, the key, its
        timing cells) -- a pass taken on the artifact itself."""
        if (
            r.identity == NO_ARTIFACT
        ):  # a failure that named no artifact: no pass is ever counted for it; the
            # policy's no_artifact rule retires it by a direct pass at its unit on any named artifact
            return (
                policy.no_artifact_resolution is Resolution.ANY_NAMED_ARTIFACT
                and p.identity != NO_ARTIFACT
            )
        level = policy.scopes[r.obligation].level
        if policy.resolution(level) is Resolution.COUNTED_PASS:
            return counts(p)
        return (
            p.identity == artifact_id and p.identity != NO_ARTIFACT
        )  # a pass naming no artifact retires nothing

    def retiring_passes(r):
        """The passing receipts of the same tested unit, in a required backend, on an identity that retires r
        (`retires`): another stage, instance or input variant at the cell retires nothing, nor does a timing verdict
        of another comparison, one that is not a meeting verdict of the accepted timing policy under its regime, or a
        word its comparison does not permit at the class (`timing_words`: a retention's not_applicable outside an
        exempt row); -> [receipts] (empty: the failure stands)."""
        timing = policy.scopes[r.obligation].level is ScopeKind.TIMING_CELLS
        return [
            p
            for p in ledger.receipts
            if p.passed
            and retires(p, r)
            and p.scope.backend in required_backends
            and (
                not timing
                or (
                    _timing_meets(p, policy)
                    and p.timing.comparison == r.timing.comparison
                    and p.timing.verdict in timing_words(p)
                )
            )
            and p.key_tag == r.key_tag
            and p.selected == r.selected
            and p.cell == r.cell
            and p.obligation is r.obligation
            and p.scope.form == r.scope.form
            and p.stage == r.stage
            and p.signature == r.signature
            and p.mask == r.mask
            and p.adversarial == r.adversarial
        ]

    class_receipts = ledger.for_class(key.tag, selected)
    waivers = [w for w in ledger.policy.waivers if w.key_tag == key.tag]
    waived_cells = {}
    for w in waivers:
        for ob in w.obligations:
            waived_cells.setdefault(ob, set()).add(w.cell)
    excluded = tuple(
        x for x in ledger.policy.exclusions if x.key_tag == key.tag and x.cell == cell
    )
    resolved_cells = {x.cell for x in ledger.policy.exclusions if x.key_tag == key.tag}
    failing, resolved, applied, retired_audit = set(), set(), [], set()

    def scan(
        receipts,
    ):  # failure precedence: an unwaived, unexcluded, unresolved failing receipt blocks; a waiver is reported
        for r in receipts:
            if r.passed or excluded_receipt(r):
                continue
            if r.timing is not None and not timing_words(r):
                continue  # a timing failure decides only where its comparison is required
            passes = retiring_passes(r)
            if passes:
                resolved.add((r.cell, r.obligation))
                if (
                    r.identity == NO_ARTIFACT
                ):  # the audit trail: the named receipts that retired a failure naming none
                    retired_audit.add(
                        (
                            r.key_tag,
                            r.cell,
                            r.obligation,
                            _unit_dims(r),
                            tuple(sorted({_pass_dims(p) for p in passes})),
                        )
                    )
                continue
            waiver = waiver_for(r)
            if waiver is None:
                failing.add((r.cell, r.obligation))
            elif waiver not in applied:
                applied.append(waiver)

    def pool_of(req):
        if req.scope_kind is ScopeKind.STAGE_INSTANCE:
            if req.obligation is Obligation.MEMCHECK_BITWISE:
                return [
                    r
                    for r in ledger.receipts
                    if r.obligation is Obligation.MEMCHECK_BITWISE
                    and r.selected is not None
                    and facts.signatures(r) is not None
                    and facts.signatures(r)[req.stage] == req.signature
                ]
            return ledger.for_signature(req.signature)
        if req.scope_kind is ScopeKind.KEY:
            return [
                r
                for r in ledger.receipts
                if r.key_tag == key.tag and r.obligation is req.obligation
            ]
        return class_receipts

    scan(class_receipts)
    missing, timing_waived = [], set()
    for req in requirements_of(key, selected, required_scopes, gate_cells, policy):
        if (
            req.cells and resolved_cells
        ):  # an excluded workload is refused on its own, never required of its class
            req = replace(
                req, cells=tuple(c for c in req.cells if c.cell not in resolved_cells)
            )
        pool = pool_of(req)
        if req.scope_kind is ScopeKind.STAGE_INSTANCE:
            scan(
                pool
            )  # a sanitizer or memcheck failure on the shared compiled instance blocks every class using it
        counted = [r for r in pool if _matches(r, req, facts, policy) and counts(r)]
        timing_waived.update(
            (r.cell, r.obligation)
            for r in counted
            if r.timing is not None and r.timing.verdict == "waived"
        )  # met under the cell's named waiver: reported apart from the passes
        if not _met(req, counted, waived_cells):
            missing.append(req)
    failing = tuple(sorted(failing, key=lambda f: (repr(f[0]), f[1].value)))
    resolved = tuple(sorted(resolved, key=lambda f: (repr(f[0]), f[1].value)))
    return Qualification(
        artifact_id,
        ledger.evidence_id,
        not missing and not failing and not excluded,
        tuple(missing),
        excluded,
        failing,
        tuple(applied),
        resolved,
        retired_without_artifact=tuple(
            sorted(
                retired_audit, key=lambda a: (a[0], repr(a[1]), a[2].value, repr(a[3]))
            )
        ),
        timing_waived=tuple(
            sorted(timing_waived, key=lambda f: (repr(f[0]), f[1].value))
        ),
    )
