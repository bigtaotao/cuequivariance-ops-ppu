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


"""The receipt ledger (the receipt ledger and qualification section): the recorded rows as dimensioned receipts, the ledger's `evidence_id`, the
inheritance classes and the accepted-baseline chain.  DSL-free; `admission.qualify` consumes it.

Two loaders, one evaluator: `Ledger.load` reads the recorded rows (the development ledger, every identity);
`Ledger.from_record` reads the shipped qualification record -- the ledger's receipts of the shipped library's
identities in their dimensioned form (justifications dropped), grouped per route cell class, with the record's
`evidence_id` = the ledger snapshot it was derived from -- so the product runs `admission.qualify` over the ledger's
shipped slice.  `receipt_record` / `receipt_from_record` own the compact form.

Every recorded row names the backend its run used (`backend`: the DSL JIT launch path or the native launch path) and
its receipts carry that backend; their execution form is the one the row's gate protocol produces -- see GATE_RECEIPTS."""

import hashlib
import json
import math
import re
from dataclasses import astuple, dataclass
from pathlib import Path

from .problem import ForwardKey
from .schema.enums import ContractionKind, Stage, StoreMode
from .toolchain import package_source_sha
from .schema.admission import (
    Backend,
    Cell,
    ExcludedWorkload,
    ExecutionForm,
    FAILURE_RESOLUTION_LEVELS,
    NO_ARTIFACT_RESOLUTION,
    Identity,
    OBLIGATION_SCOPES,
    Obligation,
    ObligationScope,
    Resolution,
    Scope,
    ScopeKind,
    StressSubstitute,
    WITHIN_BACKEND_TRANSFER,
    Waiver,
)

NO_ARTIFACT = Identity(
    "", ""
)  # a recorded row naming no artifact: its passing receipts count for nothing, its failures stay recorded
STAGES = ("fold", "proj", "con", "out")

# harness bias modes -> the bias state (has_bias, has_v_in, has_v_out) (the ledger's bias-mode table)
BIAS_STATE = {
    "on": (1, 1, 1),
    "zero": (1, 1, 1),
    "off": (0, 1, 1),
    "none": (0, 0, 0),
    "in_only": (0, 1, 0),
    "out_only": (0, 0, 1),
}
INSTANCE_NAMES = {
    "WFold": "WEIGHT_FOLD",
    "ProjGemmAR": "PROJ_RESIDENT_X",
    "ProjGemmARG": "PROJ_RESIDENT_X_HALF_SLOT_G",
    "ProjGemmWS": "PROJ_WEIGHT_STATIONARY",
    "ProjGemmStreamed": "PROJ_STREAMED",
}  # the ledger names fold / proj by class

JIT_EAGER = Scope(Backend.JIT, ExecutionForm.EAGER)
JIT_GRAPH = Scope(Backend.JIT, ExecutionForm.GRAPH)
EAGER, GRAPH = ExecutionForm.EAGER, ExecutionForm.GRAPH
# gate (or gate / subtype prefix) -> the (obligation, execution form) receipts one passing row yields; the backend is
# the row's own (`backend`: the launch path the run used), never the gate's
GATE_RECEIPTS = {
    "verify_hash": (
        (Obligation.VERIFY_HASH, EAGER),
    ),  # --mode verify: the eager full forward's output sha; + GRAPH below
    "racecheck": (
        (Obligation.RACECHECK, EAGER),
    ),  # --mode eager --eager-stage <stage> under the sanitizer
    "synccheck": ((Obligation.SYNCCHECK, EAGER),),
    "memcheck_bitwise": (
        (Obligation.MEMCHECK_BITWISE, EAGER),
        (Obligation.MEMCHECK_BITWISE, GRAPH),
    ),  # first forward + 20 full-graph replays, every hash equal
    "stress": (
        (Obligation.STRESS, GRAPH),
        (Obligation.VERIFY_HASH, GRAPH),
    ),  # graph replays; pass = stress_equals_validated and replay_stable
    "ab_locked/stage_full": (
        (Obligation.AB_LOCKED_FORWARD, GRAPH),
    ),  # timed graph replays
    "other/static_cpu_compile": (
        (Obligation.RESOURCE, None),
    ),  # per key: REG / STACK / smem of every kernel
}
ROW_BACKENDS = {
    b.value: b for b in Backend
}  # the row's `backend` vocabulary: the launch path the run used
# a verify row whose record states that the 20 full-graph replays equal the validated eager output is a graph-form verify receipt too
VERIFY_GRAPH_EVIDENCE = re.compile(r"replay_equals_validated=True")
INFORMATIONAL_GATES = (
    "ab_boost",
    "ab_locked/stage_",  # stage timings: measured and reported, not decided (the user's decision of 2026-11-01)
    "ab_locked_reference",
    "other/memcheck_sanitize",
    "other/memcheck_bitwise_control",
    "other/None",
)
# the result vocabulary of the ledger (the ingestion): anything else fails the load, nothing is dropped silently;
# a timing row's verdict is its verdict record's (TIMING_GATES), never its result word
PASS_WORDS = ("pass",)
FAIL_WORDS = ("fail", "STACK")
NO_RECEIPT_WORDS = (
    "pending",
    "reported pass",
    "control",
)  # not yet a receipt / reported without cells / a control kernel

# inheritance class -> the obligations its passing receipts may qualify (the receipt ledger and qualification section): a
# receipt taken on the artifact itself (direct) qualifies every obligation, a SASS-identity claim over a predecessor
# none; failing receipts are kept whatever the class, a failure is retired only by a direct passing receipt for the
# same key, cell, obligation and form
INHERITANCE_OBLIGATIONS = {"direct": frozenset(Obligation)}
NON_QUALIFYING_INHERITANCE = frozenset(
    {
        "sass_identical",
        "sass_identical_stage",  # that stage's instance only
        "sass_identical_route_variant",  # the exercised output instance, not the reference's selection
        "superseded",
        "superseded_supporting",
        "unmappable",
        "control",
        "reference",
    }
)  # passing evidence of these classes never qualifies
UNPLACED_INHERITANCE = frozenset(
    {"unmappable", "control", "reference"}
)  # rows without cells, control kernels, reference kernels: not receipts about the artifact, failures included

# the verification envelope, an explicit contract: a verification receipt passes iff both outputs are finite, the
# validator's positive control was rejected, both relative L2 errors against the FP32 reference are below
# ENVELOPE_ABS_REL_L2, and the kernel's is at most ENVELOPE_RATIO x the bf16 reference's or ENVELOPE_FLOOR_REL_L2.
# A receipt carries the envelope it was judged under; RECORDED_ENVELOPE marks a receipt whose errors were not stored,
# whose recorded status stands.  Qualification reads `passed`: it never re-evaluates the numbers; the loader alone
# re-judges a failure recorded under a superseded envelope, from its stored error pair and only with the preserved
# evidence of every other gate condition (`receipts_of_row`, REJUDGE_EVIDENCE).
ENVELOPE_RATIO = 1.30  # derived: the policy's `verification_envelope` (the pooled maximum 1.2547 + margin, envelope_ratios.py)
ENVELOPE_FLOOR_REL_L2 = 2e-3
ENVELOPE_ABS_REL_L2 = 0.015
VERIFICATION_ENVELOPE = "ratio<=1.30,floor=2e-3,abs<0.015"
RECORDED_ENVELOPE = "recorded"
SUPERSEDED_ENVELOPES = {
    "ratio<=1.25,floor=2e-3,abs<0.015": (1.25, 2e-3, 0.015),
}  # the envelopes receipts were judged under before the current one, with their numeric terms: a pass under a
# stricter bound is a pass under the current (monotone); a failure is re-judged from its stored error pair only with
# preserved evidence that every other gate condition passed (REJUDGE_EVIDENCE)
ADMITTED_ENVELOPES = (VERIFICATION_ENVELOPE, RECORDED_ENVELOPE, *SUPERSEDED_ENVELOPES)
SENSITIVITY_FIELDS = frozenset(
    {
        "measurements",
        "instances",
        "seeds",
        "unseeded",
        "max_ratio",
        "derived_bound",
        "floor_binding",
        "abs_binding",
        "rejected",
        "detection_limit",
        "weakly_sensitive",
    }
)  # one production width's section of the policy's sensitivity_by_width (envelope_ratios.py's per-width report)
STORED_ERRORS = re.compile(
    r"rel_l2=([0-9.eE+-]+) \(bf16 ref ([0-9.eE+-]+)\)"
)  # a row's stored error pair in its notes: the kernel's and the bf16 reference's relative L2 against the reference
REJUDGE_EVIDENCE = {
    "verify_hash": ("replay_stable", "rejected"),
    "stress": ("stress_equals_validated", "replay_stable", "rejected"),
}  # per gate, the other conditions a failed row's notes must show passed (True) before its error pair is re-judged
# under the current envelope: replay stability, the positive control rejected, the bitwise stress equality; a gate not
# listed is never re-judged
STRESS_PROTOCOLS = (
    "two_sets_two_buffers",
    "two_sets_one_buffer",
    "one_set_two_buffers",
)  # a stress row's `stress_protocol` (input sets x output buffers): the full protocol, then the two partial ones
FULL_STRESS_PROTOCOL = STRESS_PROTOCOLS[
    0
]  # alternating input sets, a buffer per set, back-to-back forwards
TIMING_GATES = (
    "ab_locked/stage_full",
)  # their receipts are the timing validator's verdict records (`timing_verdict`), never the timed observations
TIMING_OBLIGATIONS = frozenset(
    ob for g in TIMING_GATES for ob, _form in GATE_RECEIPTS[g]
)
# the timing validator's words, kept verbatim; waived (beyond the comparison's bound, within the cell's named waiver)
# meets and retires as passed does, counted apart; not_applicable: a retention whose candidate already selects the
# baseline's topology
TIMING_VERDICTS = ("passed", "failed", "not_applicable", "waived")
TIMING_MEETS = ("passed", "waived", "not_applicable")
TIMING_DECIDED = (
    "passed",
    "waived",
)  # the words meeting a comparison decided at the class
TIMING_EXEMPT = (
    "not_applicable",
)  # at an exempt row: the retention's candidate is the baseline's topology
EVIDENCE_TOKEN = re.compile(
    r"\b(\w+)=(True|False)\b"
)  # the notes' preserved boolean conditions


def verification_passes(
    kernel_rel_l2, reference_rel_l2, finite, positive_control_rejected
):
    """The envelope over a verification record's stored errors (the kernel's and the bf16 reference's relative L2
    against the FP32 reference; `finite` for both outputs)."""
    return bool(
        finite
        and positive_control_rejected
        and envelope_terms_pass(
            kernel_rel_l2,
            reference_rel_l2,
            ENVELOPE_RATIO,
            ENVELOPE_FLOOR_REL_L2,
            ENVELOPE_ABS_REL_L2,
        )
    )


def envelope_terms_pass(kernel_rel_l2, reference_rel_l2, ratio, floor, abs_rel_l2):
    """The numeric terms of an envelope over a stored error pair: both relative L2 errors below the absolute bound and
    the kernel's at most `ratio` x the reference's or the floor.  Finiteness and the positive control are no part of a
    stored pair."""
    return bool(
        kernel_rel_l2 < abs_rel_l2
        and reference_rel_l2 < abs_rel_l2
        and kernel_rel_l2 <= max(ratio * reference_rel_l2, floor)
    )


@dataclass(frozen=True)
class TimingVerdict:
    """A timing receipt's verdict as the timing validator wrote it: the clock regime it was taken under (stated on both
    sides, never defaulted), the timing policy it was judged against (sha256), the comparison and the verdict."""

    regime: str
    policy_sha256: str
    comparison: str
    verdict: str


@dataclass(frozen=True)
class TimingComparison:
    """A comparison of the accepted timing policy as qualification requires it: at the timing cells of a class of one of
    `widths`, under the required scope of its candidate's backend, of the store mode `store_mode` (None: either) and,
    where `rows` are stated, of a contraction row among them or `exempt_rows` -- met by a passed or waived verdict of
    it, at an exempt row (the candidate already the baseline's topology) by a retention's not_applicable alone."""

    name: str
    widths: tuple  # ((C, D), ...)
    candidate_backend: Backend
    store_mode: object  # StoreMode, or None: either
    rows: tuple  # the contraction rows it is decided at; (): every row
    exempt_rows: tuple  # the contraction rows a retention exempts

    def verdicts_at(self, key, con_row, backend):
        """The verdict words meeting the comparison at a class (its key and contraction row) under `backend`; ()
        where it does not apply."""
        if (
            backend is not self.candidate_backend
            or (key.C, key.D) not in self.widths
            or self.store_mode not in (None, key.store_mode)
        ):
            return ()
        if con_row in self.exempt_rows:
            return TIMING_EXEMPT
        if self.rows and con_row not in self.rows:
            return ()
        return TIMING_DECIDED


@dataclass(frozen=True)
class TimingAcceptance:
    """The evidence policy's timing acceptance: the timing policy whose verdicts count (sha256), the regime they must be
    taken under, the decision the policy's numbers come from and the comparisons a timing cell requires -- None and
    none while the decision is pending, when no timing receipt meets a timing obligation."""

    regime: object
    timing_policy_sha256: object
    decided_by: object
    comparisons: tuple  # TimingComparison records, the file's order; () while pending

    def required(self, key, con_row, backend):
        """(comparison, meeting words) per comparison a timing cell of the class (its key and contraction row)
        requires under `backend`; while the decision is pending one that nothing meets, (None, ())."""
        if self.timing_policy_sha256 is None:
            return ((None, ()),)
        return tuple(
            (c.name, c.verdicts_at(key, con_row, backend))
            for c in self.comparisons
            if c.verdicts_at(key, con_row, backend)
        )


TIMING_COMPARISON_FIELDS = (
    "name",
    "widths",
    "candidate_backend",
    "store_mode",
    "rows",
    "exempt_rows",
)  # a policy comparison's fields; the last three optional (either store mode, every row, no exempt row)


def _timing_comparison(c, production_widths):
    """A policy file's comparison -> TimingComparison: named, of production widths, a candidate backend, a store mode
    or none, contraction rows of the catalog decided / exempt (disjoint); anything else refused by name."""
    from .rows import ROWS  # late: the catalog's rows

    if not isinstance(c, dict) or not set(c) <= set(TIMING_COMPARISON_FIELDS):
        raise ValueError(
            f"evidence policy: a timing comparison states {list(TIMING_COMPARISON_FIELDS)} only: {str(c)[:80]}"
        )
    name, widths = c.get("name"), c.get("widths")
    if not (isinstance(name, str) and name.strip()) or not (
        isinstance(widths, list)
        and widths
        and all(isinstance(w, list) and tuple(w) in production_widths for w in widths)
    ):
        raise ValueError(
            f"evidence policy: timing comparison {name!r} states a name and production widths"
        )

    def rows_of(field):
        names = c.get(field, [])
        if not isinstance(names, list) or any(
            not isinstance(n, str)
            or n not in ROWS
            or not isinstance(ROWS[n].kind, ContractionKind)
            for n in names
        ):
            raise ValueError(
                f"evidence policy: timing comparison {name!r}: {field} names contraction rows of the catalog"
            )
        return tuple(names)

    try:
        backend = Backend(c.get("candidate_backend"))
        store_mode = (
            StoreMode(c["store_mode"]) if c.get("store_mode") is not None else None
        )
    except ValueError as e:
        raise ValueError(f"evidence policy: timing comparison {name!r}: {e}") from e
    rows, exempt = rows_of("rows"), rows_of("exempt_rows")
    if set(rows) & set(exempt):
        raise ValueError(
            f"evidence policy: timing comparison {name!r}: a row both decided and exempt"
        )
    return TimingComparison(
        name, tuple(tuple(w) for w in widths), backend, store_mode, rows, exempt
    )


@dataclass(frozen=True)
class Receipt:
    key_tag: str
    selected: object  # ((stage, instance), ...) in STAGES order -- the route cell class; None = key-level (RESOURCE)
    cell: object  # Cell, or None for key-level receipts
    obligation: Obligation
    scope: Scope
    stage: str  # STAGE_INSTANCE obligations: the stage the sanitizer saw; "" otherwise
    signature: str  # STAGE_INSTANCE obligations: the instance signature that stage exercised; "" otherwise
    passed: bool
    identity: Identity  # the artifact the receipt is tied to (the reference artifact for every ingested row without an artifact of its own: the row's artifact_sha256 / artifact_cubin_sha)
    inheritance: str
    justification: str
    mask: str = "all"
    adversarial: str = "none"
    timing: object = (
        None  # a timing receipt's TimingVerdict; None for every other receipt
    )
    envelope: str = (
        RECORDED_ENVELOPE  # the verification envelope the receipt was judged under
    )


def _result_passed(result):
    if result.startswith(PASS_WORDS):
        return True
    if result.startswith(FAIL_WORDS):
        return False
    if result.startswith(NO_RECEIPT_WORDS):
        return None
    raise ValueError(f"unknown result {result!r}")


def _timing_verdict(row, current):
    """A timing row's verdict record (`timing_verdict`, the timing validator's), its word kept verbatim: the regime, the
    timing policy and the comparison stated; what the word rests on -- both sides under the verdict's regime (passed,
    waived), the applied waiver of its comparison (waived), a retention's candidate alone (not_applicable), its problems
    (failed); the row's cell, backend and artifact the candidate's.  A malformed record is refused by name, as is a row
    on the running package without one; a superseded row without one (a timed observation, `measured`) yields no
    receipt -> TimingVerdict, or None."""
    v = row.get("timing_verdict")
    if v is None:
        if current:
            raise ValueError(
                "a timing row taken on the running package carries its verdict record (timing_verdict)"
            )
        return None
    if not isinstance(v, dict) or v.get("record") != "timing_verdict":
        raise ValueError(
            f"a timing row's timing_verdict is not a verdict record: {str(v)[:80]}"
        )
    word = v.get("verdict")
    if word not in TIMING_VERDICTS:
        raise ValueError(f"unknown timing verdict {word!r}")

    def side(s):
        return (
            isinstance(v.get(s), dict)
            and isinstance(v[s].get("identity"), dict)
            and v[s].get("clock_regime") == v.get("regime")
        )

    waiver = v.get("waiver")
    rests_on = {
        "passed": side("candidate") and side("baseline"),
        "waived": side("candidate")
        and side("baseline")
        and isinstance(waiver, dict)
        and waiver.get("comparison") == v.get("comparison")
        and waiver.get("bound") is not None
        and bool(waiver.get("authority")),
        "not_applicable": v.get("kind") == "retention"
        and side("candidate")
        and v.get("baseline") is None,
        "failed": bool(v.get("problems")),
    }[word]
    missing = [f for f in ("regime", "policy_sha256", "comparison") if not v.get(f)]
    if missing or not rests_on:
        raise ValueError(
            f"the timing verdict {word!r} of {v.get('comparison')!r} lacks {missing or 'what its word rests on'}"
        )
    cand = v.get("candidate")
    if isinstance(
        cand, dict
    ):  # a failure may lack the candidate's record: it blocks whatever artifact it names
        ident = cand.get("identity") or {}
        named = (
            row.get("artifact_sha256"),
            row.get("artifact_cubin_sha"),
            row.get("artifact_runtime_sha") or "",
            row.get("backend"),
        )
        taken = (
            ident.get("source_sha"),
            ident.get("cubin_sha"),
            ident.get("runtime_sha") or "",
            cand.get("backend"),
        )
        if named != taken:
            raise ValueError(
                f"a timing row is its verdict's candidate: the row names {named}, the verdict {taken}"
            )
    cell, verdict_cell = row.get("cell") or {}, v.get("cell") or {}
    if any(
        cell.get(f) != verdict_cell.get(f) for f in ("B", "N", "direction", "bias_mode")
    ):
        raise ValueError("a timing row's cell is its verdict's")
    return TimingVerdict(
        str(v["regime"]), str(v["policy_sha256"]), str(v["comparison"]), word
    )


def _rejudged(gate, envelope, justification):
    """A failure recorded under a superseded envelope, re-judged from its stored error pair only when the recorded
    failure can be the old bound's alone: the gate has a listed evidence set, the notes show every listed condition
    passed (True) and no recorded condition False, the pair is finite, fails the superseded terms and passes the
    current ones.  Anything less -- no stored pair, a nonfinite value, a replay mismatch, a dead positive control, a
    bitwise stress mismatch, evidence not preserved, a pair the old terms pass -- keeps the recorded failure until a
    fresh passing receipt.  -> (passed, the envelope judged under, justification)."""
    stands = (False, envelope, justification)
    required = REJUDGE_EVIDENCE.get(gate)
    m = STORED_ERRORS.search(justification)
    if required is None or m is None:
        return stands
    kernel, reference = float(m.group(1)), float(m.group(2))
    if not (math.isfinite(kernel) and math.isfinite(reference)):
        return stands
    tokens = EVIDENCE_TOKEN.findall(justification)
    if any(v == "False" for _name, v in tokens):
        return stands  # another recorded cause: every recorded token, a repeated name included
    conditions = dict(tokens)
    if any(conditions.get(name) != "True" for name in required):
        return stands  # the evidence of the other conditions is not preserved
    if envelope_terms_pass(kernel, reference, *SUPERSEDED_ENVELOPES[envelope]):
        return stands  # the old terms passed the pair: the failure had another cause
    if not envelope_terms_pass(
        kernel, reference, ENVELOPE_RATIO, ENVELOPE_FLOOR_REL_L2, ENVELOPE_ABS_REL_L2
    ):
        return stands
    return (
        True,
        VERIFICATION_ENVELOPE,
        f"{justification}; re-judged under {VERIFICATION_ENVELOPE} from the stored error pair, every other condition "
        f"of the gate preserved as passed ({', '.join(required)})",
    )


def _plan_of(key):
    """The key's resolved plan (catalog.plan_of, once per process): the owner of the compile-time specialisation a
    signature names."""
    from .catalog import (
        plan_of,
    )  # late: catalog imports support, which imports this module

    return plan_of(key)


def _candidate(instances, row):
    """The plan's candidate of a row: a row the plan does not compile has no signature."""
    for instance in instances:
        if instance.row.name == row:
            return instance
    raise ValueError(
        f"{row!r} is not a compiled candidate of the plan: {[i.row.name for i in instances]}"
    )


def compiles(key, selected):
    """Whether every selected row is a compiled candidate of the key's current plan: a selection the catalog no
    longer compiles is a superseded identity's, with no current stage instance."""
    plan = _plan_of(key)
    return all(
        any(i.row.name == selected[s] for i in plan.candidates(kind))
        for s, kind in zip(STAGES, Stage)
    )


def instance_signature(key, selected, stage, out_instance=None):
    """The compiled stage-instance signature, shared across keys: the selected instance (row) with its compile-time
    specialisation from the RESOLVED plan -- the widths [C, D] for every stage, then the fold by the bias state and the
    plan's effective vector flags (a projection or output candidate that does not specialise bias reads the vectors
    whatever the key declares, and the fold then writes them), the projection by store mode and its candidate's
    effective input-side flag, the contraction by direction and store mode, the output by store mode and its
    candidate's effective output-side flag.  Two keys compiling different programs never share a signature."""
    plan = _plan_of(key)
    store, d = key.store_mode.name, "outgoing" if key.outgoing else "incoming"
    widths = f"C{key.C} D{key.D}"
    if stage == "fold":
        return f"{selected['fold']} {widths} hb={int(key.has_bias)} hv={int(plan.v_in_eff)}{int(plan.v_out_eff)}"
    if stage == "proj":
        v_eff = _candidate(plan.projection, selected["proj"]).v_eff
        return f"{selected['proj']} {widths} {store} hv_in={int(v_eff)}"
    if stage == "con":
        return f"{selected['con']} {widths} {d} {store}"
    if stage == "out":
        row = out_instance or selected["out"]
        v_eff = _candidate(plan.output, row).v_eff
        return f"{row} {widths} {store} hv_out={int(v_eff)}"
    raise ValueError(f"unknown stage {stage!r}")


def instance_signatures(key, selected):
    return {stage: instance_signature(key, selected, stage) for stage in STAGES}


def _gate_key(row):
    gate, sub = row["gate"], row.get("gate_subtype")
    if gate == "ab_locked":
        return (
            "ab_locked/stage_full"
            if (sub or "").startswith("stage_full")
            else "ab_locked/stage_"
        )
    if gate == "other":
        return f"other/{sub}"
    return gate


def receipts_of_row(row, current_source):
    """The receipts one ledger record yields: obligation x form per GATE_RECEIPTS.  Passing evidence is
    inheritance-filtered (a non-qualifying class yields none); a mapped failing row is kept whatever its inheritance
    class -- superseded included -- so that no failure disappears before qualification.  A row naming an artifact
    of the package whose source sha is `current_source` is current: its selected rows are compiled candidates of
    its key's plan, or it is refused by name.  Any other row is historical, under its own identity: never validated
    against the current catalog, signed into a stage instance only where the catalog still compiles its selection
    (its failures keep blocking that instance until a counted pass retires them), else kept unsigned.  A stress row
    names its protocol (`stress_protocol`, required of a current row): a partial protocol's passing row counts for
    nothing (never as the full protocol), its failure is kept."""
    inheritance = row["inheritance"]
    if (
        inheritance not in INHERITANCE_OBLIGATIONS
        and inheritance not in NON_QUALIFYING_INHERITANCE
    ):
        raise ValueError(f"unknown inheritance class {inheritance!r}")
    justification = row.get("notes") or row.get("evidence") or ""
    gate = _gate_key(row)
    if gate in INFORMATIONAL_GATES:
        return ()
    if gate not in GATE_RECEIPTS:
        raise ValueError(f"unknown gate {gate!r}")
    if row.get("backend") not in ROW_BACKENDS:
        raise ValueError(
            f"row without its backend (one of {sorted(ROW_BACKENDS)}): {row.get('backend')!r}"
        )
    backend = ROW_BACKENDS[row["backend"]]
    current = (
        bool(row.get("artifact_cubin_sha"))
        and row.get("artifact_sha256") == current_source
    )
    timing = None
    if gate in TIMING_GATES:
        timing = _timing_verdict(row, current)
        if timing is None:
            return ()
        passed = timing.verdict in TIMING_MEETS
    else:
        passed = _result_passed(row["result"])
    if passed is None:
        return ()
    envelope = row.get("envelope", RECORDED_ENVELOPE)
    if envelope not in ADMITTED_ENVELOPES:
        raise ValueError(
            f"row judged under an unknown verification envelope {envelope!r}"
        )
    if not passed and envelope in SUPERSEDED_ENVELOPES:
        passed, envelope, justification = _rejudged(gate, envelope, justification)
    if gate == "stress":
        protocol = row.get("stress_protocol")
        if protocol is None and current:
            raise ValueError(
                "a stress row taken on the running package names its stress_protocol"
            )
        if protocol is not None and protocol not in STRESS_PROTOCOLS:
            raise ValueError(f"unknown stress protocol {protocol!r}")
        if passed and protocol not in (None, FULL_STRESS_PROTOCOL):
            return ()  # a partial protocol never counts as the full one
    if inheritance in NON_QUALIFYING_INHERITANCE and (
        passed or inheritance in UNPLACED_INHERITANCE
    ):
        return ()
    selected = cell = None
    stage = row.get("stage") or ""
    signature = ""
    if row.get("selected") is not None:
        sel = {s: INSTANCE_NAMES.get(v, v) for s, v in row["selected"].items()}
        if inheritance == "sass_identical_route_variant" and row.get(
            "exercised_out_instance"
        ):
            sel["out"] = row["exercised_out_instance"]
        selected = tuple((s, sel[s]) for s in STAGES)
        c = row["cell"]
        cell = Cell(
            int(c["B"]), int(c["N"]), c["direction"], BIAS_STATE[c["bias_mode"]]
        )
        key = ForwardKey.from_legacy_tuple(tuple(row["compile_key"]))
        if current:
            plan = _plan_of(key)  # current: every row compiled, or refused by name
            for s, kind in zip(STAGES, Stage):
                _candidate(plan.candidates(kind), sel[s])
        if (
            stage in STAGES and compiles(key, sel)
        ):  # the sanitizer saw one stage: the instance it ran is the one the kernel exercised
            signature = instance_signature(
                key,
                sel,
                stage,
                row.get("exercised_out_instance"),
            )
    elif gate != "other/static_cpu_compile":
        return ()  # a receipt without its cells cannot be placed in a class
    allowed = INHERITANCE_OBLIGATIONS.get(
        inheritance, frozenset()
    )  # a failing row keeps every obligation it fails
    identity = (
        Identity(
            row["artifact_sha256"],
            row["artifact_cubin_sha"],
            row.get("artifact_runtime_sha", ""),
        )
        if row.get("artifact_cubin_sha")
        else NO_ARTIFACT
    )  # a row names the artifact its receipts were taken on; a recorded row without the fields is tied to none
    yields = list(GATE_RECEIPTS[gate])
    if gate == "verify_hash" and VERIFY_GRAPH_EVIDENCE.search(row.get("notes", "")):
        yields.append((Obligation.VERIFY_HASH, GRAPH))
    out = []
    for obligation, form in yields:
        if passed and obligation not in allowed:
            continue
        out.append(
            Receipt(
                row["compile_key_tag"],
                selected,
                cell,
                obligation,
                Scope(backend, form),
                stage,
                signature,
                passed,
                identity,
                inheritance,
                justification,
                row["cell"].get("mask_kind", "all"),
                row["cell"].get("adversarial", "none"),
                timing,
                envelope,
            )
        )
    return tuple(out)


@dataclass(frozen=True)
class ChainLink:
    """A transfer link: receipts on `source` count for `target` for the obligations listed -- the width pool's for
    every key of its width, within the backend, under one runtime."""

    source: Identity
    target: Identity
    obligations: frozenset


def pool_link(pool_id, artifact_id):
    """The one link a shipped key holds: its width pool (cubin.Manifest.pool_id) transfers the within-backend
    obligations to the key's artifact identity, both under the plan's runtime."""
    if not pool_id.runtime_sha or pool_id.runtime_sha != artifact_id.runtime_sha:
        raise ValueError("a width pool links the keys of its own runtime only")
    return ChainLink(pool_id, artifact_id, WITHIN_BACKEND_TRANSFER)


RECORD_SCHEMA = "trimul-sm107-qualification/8"  # /8: a missing timing requirement names its comparison and meeting words; /7: a timing receipt's verdict in place of the locked flag; /6: one record per width (`width`); /5 the factored form -- value tables, rows and verdicts by index
RECEIPT_ROW_FIELDS = 12  # receipt_record's row: cell, obligation, scope, stage, signature, passed, identity, inheritance, mask, adversarial, timing, envelope


class RecordRefused(ValueError):
    """A qualification record the loader refuses: malformed (a table, a container type, a reference outside its table)
    or derived for another policy, gate-cell document, device or width."""


def _record_structure(doc):
    """The record's structure, every reference resolved before a receipt is built; -> the first problem, or None."""

    def index(value, n):
        return type(value) is int and 0 <= value < n

    if not isinstance(doc, dict):
        return "the document is not an object"
    for name, kind in (
        ("width", list),
        ("vocabulary", dict),
        ("evidence_id", str),
        ("identities", list),
        ("classes", list),
        ("key_receipts", list),
    ):
        if not isinstance(doc.get(name), kind):
            return f"`{name}` is missing or not a {kind.__name__}"
    book = doc["vocabulary"]
    for t in Codebook.TABLES:
        if not isinstance(book.get(t), list):
            return f"vocabulary table `{t}` is missing or not a list"
    if not all(
        isinstance(e, dict)
        and all(isinstance(e.get(f), str) for f in ("source_sha", "cubin_sha"))
        for e in doc["identities"]
    ):
        return "an identity is not an object of strings"
    sizes = {t: len(book[t]) for t in Codebook.TABLES}
    tables = (
        None,
        "obligations",
        "scopes",
        "stages",
        "signatures",
        None,
        None,
        "inheritance",
        "masks",
        "adversarial",
        None,
        "envelopes",
    )

    def row_problem(row):
        if not isinstance(row, list) or len(row) != RECEIPT_ROW_FIELDS:
            return f"a receipt row is not a list of {RECEIPT_ROW_FIELDS}"
        if row[0] is not None and not index(row[0], sizes["cells"]):
            return f"a receipt's cell index {row[0]!r} is outside the vocabulary"
        for position, table in enumerate(tables):
            if table is not None and not index(row[position], sizes[table]):
                return f"a receipt's {table} index {row[position]!r} is outside the vocabulary"
        if not index(row[6], len(doc["identities"])):
            return f"a receipt's identity index {row[6]!r} is outside the identities"
        if row[5] not in (0, 1):
            return "a receipt's passed flag is not 0 or 1"
        if row[10] is not None and not index(row[10], sizes["timing"]):
            return f"a receipt's timing index {row[10]!r} is outside the vocabulary"
        return None

    for c in doc["classes"]:
        if not (
            isinstance(c, dict)
            and isinstance(c.get("key"), str)
            and isinstance(c.get("selected"), dict)
            and all(isinstance(c["selected"].get(s), str) for s in STAGES)
            and isinstance(c.get("receipts"), list)
        ):
            return "a class is not an object with its key, selected rows and receipts"
        for row in c["receipts"]:
            problem = row_problem(row)
            if problem:
                return problem
    for entry in doc["key_receipts"]:
        if not (
            isinstance(entry, list) and len(entry) == 2 and isinstance(entry[0], str)
        ):
            return "a key-level receipt is not a [key, row] pair"
        problem = row_problem(entry[1])
        if problem:
            return problem
    return None


class Codebook:
    """The record's value tables (`vocabulary`): a receipt row and a verdict name cells, obligations, scopes, stages,
    signatures, inheritance classes, masks, adversarial inputs, envelopes and requirements by index.  The writer interns
    values in first-seen order; the loader reads a document's tables; a value interned twice has one index."""

    TABLES = (
        "cells",
        "obligations",
        "scopes",
        "stages",
        "signatures",
        "inheritance",
        "masks",
        "adversarial",
        "envelopes",
        "requirements",
        "timing",
    )

    def __init__(self, tables=None):
        self.tables = {
            t: list(tables[t]) if tables is not None else [] for t in self.TABLES
        }
        self._index = {
            t: {self._key(v): i for i, v in enumerate(vs)}
            for t, vs in self.tables.items()
        }

    @staticmethod
    def _key(value):
        return json.dumps(value, sort_keys=True, separators=(",", ":"))

    def intern(self, table, value):
        index = self._index[table]
        key = self._key(value)
        if key not in index:
            index[key] = len(self.tables[table])
            self.tables[table].append(value)
        return index[key]

    def value(self, table, index):
        return self.tables[table][index]

    def document(self):
        return {t: list(vs) for t, vs in self.tables.items()}


def _scope_record(scope):
    return [scope.backend.value, scope.form.value if scope.form is not None else None]


def _scope_from_record(backend, form):
    return Scope(Backend(backend), ExecutionForm(form) if form is not None else None)


def cell_record(cell):
    return [cell.B, cell.N, cell.direction, list(cell.bias)]


def cell_from_record(c):
    return Cell(int(c[0]), int(c[1]), c[2], tuple(c[3]))


def receipt_record(receipt, identity_index, book):
    """The compact form of a receipt inside its route cell class (key and selected rows carried by the class), every
    value an index into the codebook's tables: the cell (None for a key-level receipt), the obligation, the scope, the
    stage and signature, the verdict, the identity index, the inheritance class and the receipt's dimensions."""
    cell = receipt.cell
    return [
        book.intern("cells", cell_record(cell)) if cell is not None else None,
        book.intern("obligations", receipt.obligation.value),
        book.intern("scopes", _scope_record(receipt.scope)),
        book.intern("stages", receipt.stage),
        book.intern("signatures", receipt.signature),
        int(receipt.passed),
        identity_index,
        book.intern("inheritance", receipt.inheritance),
        book.intern("masks", receipt.mask),
        book.intern("adversarial", receipt.adversarial),
        book.intern("timing", list(astuple(receipt.timing)))
        if receipt.timing is not None
        else None,
        book.intern("envelopes", receipt.envelope),
    ]


def receipt_from_record(key_tag, selected, row, identities, book):
    cell, ob, scope, stage, sig, passed, ident, inh, mask, adv, timing, env = row
    backend, form = book.value("scopes", scope)
    obligation = Obligation(book.value("obligations", ob))
    verdict = (
        TimingVerdict(*book.value("timing", timing)) if timing is not None else None
    )
    if (obligation in TIMING_OBLIGATIONS) != (verdict is not None):
        raise ValueError("a timing receipt carries its verdict, no other receipt one")
    if verdict is not None and (
        verdict.verdict not in TIMING_VERDICTS
        or bool(passed) != (verdict.verdict in TIMING_MEETS)
    ):
        raise ValueError(
            f"a timing receipt's passed flag {passed!r} is not its verdict's {verdict.verdict!r}"
        )
    return Receipt(
        key_tag,
        selected,
        cell_from_record(book.value("cells", cell)) if cell is not None else None,
        obligation,
        _scope_from_record(backend, form),
        book.value("stages", stage),
        book.value("signatures", sig),
        bool(passed),
        identities[ident],
        book.value("inheritance", inh),
        "",
        book.value("masks", mask),
        book.value("adversarial", adv),
        verdict,
        book.value("envelopes", env),
    )


POLICY_SCHEMA = "trimul-sm107-evidence-policy/11"  # /11: the comparisons a timing cell requires (`timing_acceptance.comparisons`); /10: the verification envelope's sensitivity per production width (/9: no stage timing obligation; /8: the timing acceptance; /7: the stress substitutes; /6: the verification envelope declared with its derivation; /5: the artifact-less failure's resolution; /4: the rule by scope level)
FAILURE_RESOLUTION = {
    "unit": "the same key, kernel chain, cell, obligation, execution form, stage, signature, mask and adversarial "
    "input; for the timing obligations the same comparison and a verdict that comparison permits at the class "
    "(passed or waived; a retention's not applicable at an exempt row) of the accepted timing policy under its "
    "regime, a timing failure deciding only where its comparison is required",
    "by_scope_level": {
        level.value: rule.value for level, rule in FAILURE_RESOLUTION_LEVELS.items()
    },
    "waiver_resolves": False,
    "no_artifact": NO_ARTIFACT_RESOLUTION.value,
}  # the pin of the policy file's `failure_resolution`; the evaluator consumes the loaded `by_scope_level` and `no_artifact`


@dataclass(frozen=True)
class EvidencePolicy:
    """The evidence policy the library ships: the scope of every obligation (level, forms, transfer), the failure
    resolution rule, and the user's decisions over recorded failures -- waivers (tolerance artefacts) and excluded
    workloads (unwaived)."""

    waivers: tuple
    exclusions: tuple
    scopes: dict = None  # Obligation -> ObligationScope (the file's `obligation_scopes`; the code table is its pin)
    failure_resolution: dict = None  # ScopeKind -> Resolution (the file's `by_scope_level`; the code table is its pin)
    timing_cells: str = ""
    policy_id: str = ""  # sha256 of the policy file; a record names the policy it was derived under by this value
    no_artifact_resolution: object = (
        None  # the file's `no_artifact` (the code constant is its pin)
    )
    stress_substitutes: tuple = ()  # StressSubstitute records: the gate-cell generator places each bound obligation
    timing_acceptance: object = (
        None  # TimingAcceptance (the file's `timing_acceptance`); None = pending
    )

    def __post_init__(self):
        if self.scopes is None:
            object.__setattr__(self, "scopes", dict(OBLIGATION_SCOPES))
        if self.failure_resolution is None:
            object.__setattr__(
                self, "failure_resolution", dict(FAILURE_RESOLUTION_LEVELS)
            )
        if self.no_artifact_resolution is None:
            object.__setattr__(self, "no_artifact_resolution", NO_ARTIFACT_RESOLUTION)
        if self.timing_acceptance is None:
            object.__setattr__(
                self, "timing_acceptance", TimingAcceptance(None, None, None, ())
            )

    @property
    def within_backend_transfer(self):
        return frozenset(ob for ob, sc in self.scopes.items() if sc.within_backend)

    def resolution(self, level):
        """How a failure of an obligation at this scope level is retired."""
        return self.failure_resolution[level]

    @classmethod
    def load(cls, path):
        data = Path(path).read_bytes()
        doc = json.loads(data)
        if doc.get("schema") != POLICY_SCHEMA:
            raise ValueError(
                f"evidence policy schema {doc.get('schema')!r}, expected {POLICY_SCHEMA!r}"
            )
        scopes = {}
        for name, sc in doc["obligation_scopes"].items():
            scopes[Obligation(name)] = ObligationScope(
                ScopeKind(sc["level"]),
                tuple(ExecutionForm(f) for f in sc["forms"]),
                bool(sc["transfer"]["within_backend"]),
            )
        if set(scopes) != set(Obligation):
            raise ValueError(
                "evidence policy: obligation_scopes must name every obligation once"
            )
        declared = doc["failure_resolution"]
        if declared.get("waiver_resolves") is not False:
            raise ValueError(
                "evidence policy: failure_resolution.waiver_resolves must be false (a waiver never retires a failure)"
            )
        resolution = {
            ScopeKind(level): Resolution(rule)
            for level, rule in declared["by_scope_level"].items()
        }
        if set(resolution) != set(FAILURE_RESOLUTION_LEVELS):
            raise ValueError(
                "evidence policy: failure_resolution.by_scope_level must name every obligation scope level once"
            )
        if any(rule is Resolution.ANY_NAMED_ARTIFACT for rule in resolution.values()):
            raise ValueError(
                "evidence policy: failure_resolution.by_scope_level: direct_pass_on_any_named_artifact is the artifact-less failure's rule, not a level's"
            )
        if declared.get("no_artifact") != NO_ARTIFACT_RESOLUTION.value:
            raise ValueError(
                f"evidence policy: failure_resolution.no_artifact must declare {NO_ARTIFACT_RESOLUTION.value!r} (how a failure that named no artifact is retired)"
            )
        envelope = doc.get("verification_envelope")
        if (
            not isinstance(envelope, dict)
            or envelope.get("bound") != VERIFICATION_ENVELOPE
        ):
            raise ValueError(
                f"evidence policy: verification_envelope.bound must declare {VERIFICATION_ENVELOPE!r} (the code constants are its pin)"
            )
        if sorted(envelope.get("superseded", ())) != sorted(SUPERSEDED_ENVELOPES):
            raise ValueError(
                f"evidence policy: verification_envelope.superseded must list {sorted(SUPERSEDED_ENVELOPES)}"
            )
        for field in (
            "derivation",
            "re_derivation",
            "sensitivity",
            "alternative_considered",
            "superseded_receipts",
        ):
            if not str(envelope.get(field, "")).strip():
                raise ValueError(
                    f"evidence policy: verification_envelope.{field} is undocumented"
                )
        from .schema.widths import (
            PRODUCTION_WIDTHS,
        )  # late: the policy file names the widths it states

        stated = envelope.get("sensitivity_by_width") or {}
        expected = {f"{C}x{D}" for C, D in PRODUCTION_WIDTHS}
        if set(stated) != expected or any(
            set(sec) != SENSITIVITY_FIELDS for sec in stated.values()
        ):
            raise ValueError(
                f"evidence policy: verification_envelope.sensitivity_by_width must state {sorted(SENSITIVITY_FIELDS)} "
                f"for every production width {sorted(expected)}, no other: {sorted(stated)}"
            )

        def cell(c):
            return Cell(int(c["B"]), int(c["N"]), c["direction"], tuple(c["bias"]))

        waivers = tuple(
            Waiver(
                cell(w["cell"]),
                w["key"],
                tuple(Obligation(o) for o in w["obligations"]),
                dict(w["measured"]),
                w["reason"],
                w["authority"],
            )
            for w in doc["waivers"]
        )
        exclusions = tuple(
            ExcludedWorkload(cell(x["cell"]), x["key"], x["reason"])
            for x in doc["exclusions"]
        )
        bound = doc.get("stress_substitutes")
        if not isinstance(bound, dict):
            raise ValueError("evidence policy: stress_substitutes is missing")
        if bound.get("protocol") != FULL_STRESS_PROTOCOL:
            raise ValueError(
                f"evidence policy: stress_substitutes.protocol must be {FULL_STRESS_PROTOCOL!r} (a substitute runs the full protocol)"
            )
        for field in ("reason", "authority"):
            if not str(bound.get(field, "")).strip():
                raise ValueError(
                    f"evidence policy: stress_substitutes.{field} is undocumented"
                )
        substitutes = []
        for b in bound["bindings"]:
            c, B = cell(b["cell"]), int(b["substitute_B"])
            if not 0 < B < c.B:
                raise ValueError(
                    f"evidence policy: the stress substitute of {b['key']} at {c} is not a smaller batch"
                )
            substitutes.append(
                StressSubstitute(
                    b["key"], c, Cell(B, c.N, c.direction, c.bias), bound["reason"]
                )
            )
        if len({(s.key_tag, s.cell) for s in substitutes}) != len(substitutes):
            raise ValueError("evidence policy: a stress obligation is bound twice")
        t = doc.get("timing_acceptance")
        if not isinstance(t, dict) or not str(t.get("status", "")).strip():
            raise ValueError(
                "evidence policy: timing_acceptance is missing or states no status"
            )
        decided = [t.get(f) for f in ("regime", "timing_policy_sha256", "decided_by")]
        if any(v is not None for v in decided) and not (
            all(isinstance(v, str) and v.strip() for v in decided)
            and re.fullmatch(r"[0-9a-f]{64}", decided[1])
        ):
            raise ValueError(
                "evidence policy: timing_acceptance states the regime, the timing policy's sha256 and decided_by "
                "together (all null while the decision is pending)"
            )
        listed = t.get("comparisons")
        if not isinstance(listed, list) or bool(listed) != (decided[1] is not None):
            raise ValueError(
                "evidence policy: timing_acceptance.comparisons lists the comparisons a timing cell requires once "
                "the acceptance is decided (none while it is pending)"
            )
        comparisons = tuple(_timing_comparison(c, PRODUCTION_WIDTHS) for c in listed)
        if len({c.name for c in comparisons}) != len(comparisons):
            raise ValueError("evidence policy: a timing comparison is listed twice")
        return cls(
            waivers,
            exclusions,
            scopes,
            resolution,
            str(doc.get("timing_cells", "")),
            hashlib.sha256(data).hexdigest(),
            no_artifact_resolution=Resolution(declared["no_artifact"]),
            stress_substitutes=tuple(substitutes),
            timing_acceptance=TimingAcceptance(*decided, comparisons),
        )

    @classmethod
    def empty(cls):
        """No decisions, the pinned scopes."""
        return cls((), ())


@dataclass(frozen=True)
class Ledger:
    receipts: tuple
    evidence_id: str
    chain: tuple = ()  # ChainLink records in order
    policy: EvidencePolicy = EvidencePolicy((), ())

    @classmethod
    def load(cls, path, chain, policy):
        data = Path(path).read_bytes()
        current = package_source_sha()  # the catalog a current row is judged by
        receipts = tuple(
            r for row in json.loads(data) for r in receipts_of_row(row, current)
        )
        return cls(receipts, hashlib.sha256(data).hexdigest(), tuple(chain), policy)

    @classmethod
    def synthetic(cls, receipts, chain, label, policy):
        return cls(
            tuple(receipts),
            hashlib.sha256(label.encode()).hexdigest(),
            tuple(chain),
            policy,
        )

    @classmethod
    def from_record(cls, path, policy, chain=(), *, gate_cells):
        """The shipped qualification record of one width: its receipts per route cell class and per key, under the
        ledger snapshot id it was derived from (`evidence_id`); the artifact's chain links are the caller's.  The record
        is used only with the evidence policy, the gate-cell document (of its width) and the device of record it was
        derived for."""
        try:
            doc = json.loads(Path(path).read_bytes())
        except ValueError as e:
            raise RecordRefused(
                f"qualification record {Path(path).name}: not JSON ({e})"
            ) from e
        if not isinstance(doc, dict) or doc.get("schema") != RECORD_SCHEMA:
            raise RecordRefused(
                f"qualification record schema {doc.get('schema') if isinstance(doc, dict) else None!r}, expected {RECORD_SCHEMA!r}"
            )
        problem = _record_structure(doc)
        if problem:
            raise RecordRefused(
                f"qualification record {Path(path).name} is malformed: {problem}"
            )
        pins = (
            ("policy_id", doc.get("policy_id"), policy.policy_id),
            ("gate_cells_id", doc.get("gate_cells_id"), gate_cells.manifest_id),
            ("sm_count", doc.get("sm_count"), gate_cells.sm_count),
            (
                "width",
                tuple(doc.get("width") or ()),
                tuple(gate_cells.width) if gate_cells.width is not None else (),
            ),
        )
        for name, recorded, given in pins:
            if recorded != given:
                raise RecordRefused(
                    f"qualification record {name} {recorded!r} differs from "
                    f"the given document's {given!r}"
                )
        width = tuple(doc.get("width") or ())
        foreign = sorted(
            {
                tag
                for tag in [c["key"] for c in doc["classes"]]
                + [k for k, _r in doc["key_receipts"]]
                if tuple(int(v) for v in tag.split("_")[:2]) != width
            }
        )
        if foreign:
            raise RecordRefused(
                f"qualification record of width {list(width)} holds receipts of keys of another width: {foreign[:3]}"
            )
        stray = [
            c["key"] for c in doc["classes"] if c.get("sm_count") != doc["sm_count"]
        ]
        if stray:
            raise RecordRefused(
                f"qualification record classes {stray[:3]} name another device of record "
                f"than the record's {doc['sm_count']}"
            )
        identities = [
            Identity(e["source_sha"], e["cubin_sha"], e.get("runtime_sha", ""))
            for e in doc["identities"]
        ]
        book = Codebook(doc["vocabulary"])
        receipts = []
        try:  # the values behind the references: a cell, an obligation, a scope the evaluator's vocabulary refuses
            for c in doc["classes"]:
                selected = tuple((s, c["selected"][s]) for s in STAGES)
                receipts += [
                    receipt_from_record(c["key"], selected, row, identities, book)
                    for row in c["receipts"]
                ]
            receipts += [
                receipt_from_record(key_tag, None, row, identities, book)
                for key_tag, row in doc["key_receipts"]
            ]
        except (IndexError, KeyError, TypeError, ValueError) as e:
            raise RecordRefused(
                f"qualification record {Path(path).name} is malformed: a receipt's value ({e})"
            ) from e
        return cls(tuple(receipts), doc["evidence_id"], tuple(chain), policy)

    @classmethod
    def empty(cls):
        return cls((), hashlib.sha256(b"").hexdigest(), (), EvidencePolicy.empty())

    def for_class(self, key_tag, selected):
        """The class's receipts plus the key-level ones."""
        sel = tuple((s, selected[s]) for s in STAGES)
        return [
            r
            for r in self.receipts
            if r.key_tag == key_tag and (r.selected == sel or r.selected is None)
        ]

    def for_signature(self, signature):
        """Stage-instance receipts of every key compiling that instance (cross-key inheritance)."""
        return [r for r in self.receipts if r.signature == signature]

    def counts_for(self, receipt, artifact_id):
        """A receipt counts for `artifact_id` when taken on it, or when a link transfers its obligation from the
        identity it was taken on to `artifact_id`."""
        return receipt.identity == artifact_id or any(
            link.source == receipt.identity
            and link.target == artifact_id
            and receipt.obligation in link.obligations
            for link in self.chain
        )
