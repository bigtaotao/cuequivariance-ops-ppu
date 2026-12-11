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


"""The workload decision records (the resolution sequence and the receipt ledger): scopes, obligations, requirements, qualification,
admission.  Data only."""

from dataclasses import dataclass
from enum import Enum
from types import MappingProxyType


class Backend(Enum):
    JIT = "jit"
    NATIVE = "native"


class ExecutionForm(Enum):
    EAGER = "eager"
    GRAPH = "graph"


@dataclass(frozen=True)
class Scope:
    backend: Backend
    form: object  # ExecutionForm, or None for a fact without an execution form (RESOURCE: the static compile)


ADAPTER_SCOPES = frozenset(
    {
        Scope(Backend.NATIVE, ExecutionForm.EAGER),
        Scope(Backend.NATIVE, ExecutionForm.GRAPH),
    }
)


class Obligation(Enum):
    VERIFY_HASH = "verify_hash"
    RACECHECK = "racecheck"
    SYNCCHECK = "synccheck"
    MEMCHECK_BITWISE = "memcheck_bitwise"
    STRESS = "stress"
    AB_LOCKED_FORWARD = "ab_locked_forward"
    RESOURCE = "resource"


class ScopeKind(Enum):
    """The unit a requirement is evaluated on (the receipt ledger and qualification section)."""

    CLASS = "class"  # the route cell class, at its manifest cells (VERIFY_HASH, STRESS)
    STAGE_INSTANCE = "stage_instance"  # the compiled stage instance, shared across keys (sanitizers, memcheck)
    KEY = "key"  # the key's static compile (RESOURCE)
    TIMING_CELLS = (
        "timing_cells"  # the timing cells the manifest assigns to the class (AB_*)
    )
    DEVICE_OF_RECORD = "device_of_record"  # the gate-cell document itself: its cells are routed for one SM count


@dataclass(frozen=True)
class ObligationScope:
    """How one obligation is required and transferred: its level, the execution forms its gate protocol produces,
    whether a passing receipt transfers along the width pool's link within a backend (no receipt crosses backends)."""

    level: ScopeKind
    forms: (
        tuple  # ExecutionForm values; () = a fact without an execution form (RESOURCE)
    )
    within_backend: bool


class Resolution(Enum):
    """How a failing receipt is retired, by the scope level of its obligation (the policy file's `failure_resolution`):
    by a passing receipt of the same tested unit taken on the artifact itself, or by one counted for the artifact --
    taken on it or transferred along its width pool's link."""

    DIRECT_PASS = "direct_pass_on_artifact"
    COUNTED_PASS = "pass_counted_for_artifact"
    ANY_NAMED_ARTIFACT = "direct_pass_on_any_named_artifact"  # the artifact-less failure's rule, never a level's


# the pin of `manifests/evidence_policy.json` `failure_resolution.by_scope_level` (one owner: the policy file, which
# the evaluator consumes; `EvidencePolicy.empty` and the tests read this table)
FAILURE_RESOLUTION_LEVELS = {
    ScopeKind.STAGE_INSTANCE: Resolution.COUNTED_PASS,  # a shared compiled instance: a pass at the failing receipt's own cell retires it for every class compiling it
    ScopeKind.CLASS: Resolution.DIRECT_PASS,
    ScopeKind.KEY: Resolution.DIRECT_PASS,
    ScopeKind.TIMING_CELLS: Resolution.DIRECT_PASS,
}
# the pin of `failure_resolution.no_artifact`: a failure recorded without an artifact (a row without artifact fields,
# NO_ARTIFACT) can never meet a pass counted for its artifact; it is retired by a direct passing receipt of the same
# tested unit on any named artifact -- a pass that names none still retires nothing
NO_ARTIFACT_RESOLUTION = Resolution.ANY_NAMED_ARTIFACT

# the pin of `manifests/evidence_policy.json` `obligation_scopes` (one owner: the policy file; `EvidencePolicy.empty`
# and the tests read this table, `EvidencePolicy.load` the file -- a test pins them equal)
OBLIGATION_SCOPES = {
    Obligation.VERIFY_HASH: ObligationScope(
        ScopeKind.CLASS, (ExecutionForm.EAGER, ExecutionForm.GRAPH), False
    ),  # verify mode (eager) / stress replays equal the validated output; host path: never transfers
    Obligation.RACECHECK: ObligationScope(
        ScopeKind.STAGE_INSTANCE, (ExecutionForm.EAGER,), True
    ),  # eager stage launches under the sanitizer
    Obligation.SYNCCHECK: ObligationScope(
        ScopeKind.STAGE_INSTANCE, (ExecutionForm.EAGER,), True
    ),
    Obligation.MEMCHECK_BITWISE: ObligationScope(
        ScopeKind.STAGE_INSTANCE,
        (ExecutionForm.EAGER, ExecutionForm.GRAPH),
        True,
    ),  # first forward + full-graph replays under memcheck: the backend's own packing and launch path
    Obligation.RESOURCE: ObligationScope(
        ScopeKind.KEY, (), True
    ),  # the static compile census
    Obligation.STRESS: ObligationScope(
        ScopeKind.CLASS, (ExecutionForm.GRAPH,), True
    ),  # GPU-filling graph replays at the class's own STRESS cells
    Obligation.AB_LOCKED_FORWARD: ObligationScope(
        ScopeKind.TIMING_CELLS, (ExecutionForm.GRAPH,), False
    ),  # the complete forward's timed graph replays at the timing cells; stage timings are measured and
    # reported, not decided (the user's decision of 2026-11-01)
}
# the execution forms each obligation's gate protocol produces (the gate matrix's C2-C4, the harness modes): a requested form is
# demanded where the protocol has it, the protocol's only form stands in otherwise, RESOURCE has none
PROTOCOL_FORMS = {ob: sc.forms for ob, sc in OBLIGATION_SCOPES.items()}
WITHIN_BACKEND_TRANSFER = frozenset(
    ob for ob, sc in OBLIGATION_SCOPES.items() if sc.within_backend
)  # device behaviours of the kernels: transfer along the width pool's link within a backend, under one runtime
STAGE_INSTANCE_OBLIGATIONS = frozenset(
    ob for ob, sc in OBLIGATION_SCOPES.items() if sc.level is ScopeKind.STAGE_INSTANCE
)
CLASS_LEVEL_OBLIGATIONS = (
    frozenset(Obligation) - STAGE_INSTANCE_OBLIGATIONS
)  # receipted on the class's manifest cells


def requirement_scope(obligation, scope):
    """The scope a receipt must carry to meet `obligation` under the requested `scope`."""
    forms = PROTOCOL_FORMS[obligation]
    if not forms:
        return Scope(scope.backend, None)
    return Scope(scope.backend, scope.form if scope.form in forms else forms[0])


@dataclass(frozen=True)
class Cell:
    """One workload: (B, N, direction, bias state); the key is implied by C, D, N, direction and bias.  Mask and
    adversarial input are dimensions of the receipt taken on a cell, not of the workload."""

    B: int
    N: int
    direction: str  # "outgoing" | "incoming"
    bias: tuple  # (has_bias, has_v_in, has_v_out) as ints -- `ForwardKey.bias_state`


@dataclass(frozen=True)
class CellEvidence:
    """A receipt dimension a requirement names: the workload cell with the mask and adversarial input it was taken on."""

    cell: Cell
    mask: str = "all"
    adversarial: str = "none"


@dataclass(frozen=True)
class Identity:
    """What a receipt was taken on / what a program is: package sources, the key's cubin, the native runtime."""

    source_sha: str
    cubin_sha: str
    runtime_sha: str = ""  # packer / launcher / manifest (NATIVE only); "" for JIT


@dataclass(frozen=True)
class Requirement:
    obligation: Obligation
    scope_kind: ScopeKind
    scope: Scope
    stage: str = ""  # STAGE_INSTANCE / TIMING_CELLS (stage timing): the stage whose instance must be covered
    cells: tuple = ()  # CellEvidence records that need a passing receipt (every one of them); () = the manifest assigns none
    signature: str = (
        ""  # STAGE_INSTANCE: the compiled stage-instance signature (shared across keys)
    )
    device: tuple = ()  # DEVICE_OF_RECORD: (the workload's SM count, the gate-cell document's); no obligation, no scope
    comparison: object = None  # TIMING_CELLS: the timing comparison whose verdict meets it (None: the acceptance pending, nothing meets)
    verdicts: tuple = ()  # TIMING_CELLS: the comparison's verdict words that meet it at the class


def device_of_record_requirement(sm_count, document_sm_count):
    """The requirement a workload on a device of another SM count cannot meet: a gate-cell document routed for its
    count (every cell -> class assignment and every receipt behind it belong to the document's device of record)."""
    return Requirement(
        None,
        ScopeKind.DEVICE_OF_RECORD,
        None,
        device=(int(sm_count), document_sm_count),
    )


@dataclass(frozen=True)
class ExcludedWorkload:
    """An unwaived failing workload: refused on its own, its class stays qualified elsewhere."""

    cell: Cell
    key_tag: str
    reason: str


@dataclass(frozen=True)
class Waiver:
    """A recorded failure the user accepts as a tolerance artefact: the failing receipt neither blocks the class nor refuses
    the workload, and the cell counts as receipted for the waived obligations."""

    cell: Cell
    key_tag: str
    obligations: tuple  # Obligation values
    measured: dict  # the numbers behind the decision
    reason: str
    authority: str  # who decided, when


@dataclass(frozen=True)
class StressSubstitute:
    """A stress obligation the evidence policy binds to a substitute cell where the full stress protocol does not fit
    the device at the bound cell: the receipt is taken at the substitute -- the same key, N, direction and bias state at
    a smaller batch, one route cell class -- and the bound cell keeps its verify obligation."""

    key_tag: str
    cell: Cell  # the bound stress cell
    substitute: Cell  # where the stress receipt is taken
    reason: str


@dataclass(frozen=True)
class Qualification:
    artifact_id: Identity
    evidence_id: str
    qualified: bool
    missing: tuple  # Requirement records without a passing receipt
    excluded: tuple  # ExcludedWorkload records that refuse this workload
    failing: tuple = ()  # unresolved failing receipts of the class, as (cell, obligation) pairs
    waived: tuple = ()  # Waiver records applied to failing receipts of the class
    resolved: tuple = ()  # failing receipts retired by a direct passing receipt for the same (key, cell, obligation, form), as (cell, obligation) pairs
    retired_without_artifact: tuple = ()  # (key tag, cell, obligation, the failure's (backend, form, stage, signature),
    # ((artifact, backend, form), ...) of its retiring passes): the audit trail of every retired failure that named no artifact
    timing_waived: tuple = ()  # (cell, obligation) of the timing cells met by a waived verdict: never counted as passes


@dataclass(frozen=True)
class Admission:
    """The one immutable workload decision: produced by `admission.admit_plan`, verified (never re-evaluated) by `bind`."""

    key: object
    B: int
    N: int
    sm_count: int
    plan_id: str
    evidence_id: str
    artifact_id: Identity
    required_scopes: frozenset
    selected: MappingProxyType  # stage name -> instance (row) name (read-only)
    routes: MappingProxyType  # stage name -> candidate index (read-only)
    grids: MappingProxyType  # stage name -> (gx, gy, gz) (read-only)
    qualification: Qualification
    rejections: tuple = ()  # workload-level legality (S7 dimensions, MIN_N, P7); a rejected workload holds no routes

    def __post_init__(self):
        for name in ("selected", "routes", "grids"):
            value = getattr(self, name)
            if not isinstance(value, MappingProxyType):
                object.__setattr__(self, name, MappingProxyType(dict(value)))

    @property
    def qualified(self):
        return self.qualification.qualified and not self.rejections

    @property
    def cell(self):
        return Cell(
            self.B,
            self.N,
            "outgoing" if self.key.outgoing else "incoming",
            self.key.bias_state,
        )
