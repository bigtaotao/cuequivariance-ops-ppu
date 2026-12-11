# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: LicenseRef-NvidiaProprietary
#
# NVIDIA CORPORATION, its affiliates and licensors retain all intellectual
# property and proprietary rights in and to this material, related
# documentation and any modifications thereto. Any use, reproduction,
# disclosure or distribution of this material and related documentation
# without an express license agreement from NVIDIA CORPORATION or
# its affiliates is strictly prohibited.

"""Exact (10, 7) no-grad TriMul forward over the sm107 component library.

One launch computes the complete triangle multiplicative update of a BF16 pair ``x[B, N, N, C]``
(four PDL-chained kernels: weight fold, projection, contraction, output GEMM) from the stage
units of the kernel store of ``cpp/trimul_cutedsl/trimul_sm107`` through the nanobind entry
``ops.trimul_cutedsl.trimul_sm107`` -- no CuTe DSL at run time. Eligibility is the library's own:
``ForwardKey.from_problem`` names the compile key from the widths, the direction, the presence of
the bias inputs and ``N``; ``catalog.resolve`` the plan; ``admission.admit_plan`` its routes, grids,
the workload legality (``N >= 32`` by the named rule ``MIN_N``; S9: every Int32 product of
``admission.int32_products`` below 2^31) and the release gate of the route
cell class (every requirement receipted in the shipped ledger for the backend's eager and graph
forms). Nothing here re-derives a legality rule. Device compatibility is the exact compute
capability (10, 7) with the family's units in THIS build and the installed launch-plan manifest
(``cubin_manifests/trimul_sm107.json``); the plan is the key's, with no device term: the device's
multiprocessor count enters the admission as the grids' input and the evidence gate's device of
record (a device whose count has no receipts is refused by the gate, by name). The output, the two
workspace buffers and the zero vector serving absent bias inputs are allocated per call on the
launch's stream (inside a capture from the graph's pool); a key's units are loaded once per
process, their load attributes set once per device, before any capture and never inside one. No autograd formula is registered and the route refuses
grad-enabled calls.

The router surface (what the shared TriMul router's candidate adapter reads, and nothing else):
``cell_supported`` / ``cell_admission`` decide a shape key from scalars, ``route_verdict`` a call from
tensor metadata -- admitted, or the first refusing clause (``route_supported`` is its Boolean);
``warm`` moves the shipped records' parse off the first call; ``production_widths`` lists the widths
the route can admit; ``launch_census`` records what each launch ran (backend, key, plan, artifact and
evidence identities, the selected rows). No plan or admission token crosses that surface: the
operator re-admits inside its own body.

Development builds select the CuTe DSL JIT backend with
``CUEQUIVARIANCE_OPS_KNOBS=trimul_sm107_backend=jit`` (read through the extension's ``knobs()``,
which a release build reports empty); the knob changes the backend and its receipts only, never
the envelope policy. ``CUEQ_TRIMUL_SM107_INFERENCE=0`` (the route's one operator-facing switch,
read at import with the grammar of the sibling routes' switches: 0/1, true/false, on/off, yes/no)
declines every cell by the switch's name; the call then takes the path it took before this route
existed, and nothing else changes.
"""

from __future__ import annotations

import contextlib
import logging
import threading
from dataclasses import dataclass, field, replace
from functools import lru_cache
from typing import Iterator, NamedTuple, Optional

import torch

from .cubin_provenance import packaged_manifest
from .trimul_cutedsl_torch import _aligned_operand, _library
from .trimul_cutedsl_torch import (
    extension_available as _common_extension_available,
)
from .trimul_sm107 import ledger as _ledger_module
from .trimul_sm107 import manifests as _manifests
from .trimul_sm107 import toolchain as _toolchain
from .trimul_sm107.admission import admit_plan as _admit
from .trimul_sm107.backends import binding as _binding
from .trimul_sm107.backends import cubin as _cubin
from .trimul_sm107.catalog import plan_of as _plan_of
from .trimul_sm107.gate_cells import GateCells
from .trimul_sm107.geometry import PlaneGeometry, ProblemGeometry
from .trimul_sm107.ledger import EvidencePolicy, Ledger
from .trimul_sm107.problem import ForwardKey
from .trimul_sm107.schema import widths as _widths
from .trimul_sm107.schema.admission import (
    ADAPTER_SCOPES,
    Backend,
    ExecutionForm,
    Identity,
    Scope,
    ScopeKind,
)
from .trimul_sm107.workspace import Workspace, WorkspaceModel
from .utils import env_flag, get_cuda_device_capability

FAMILY = "trimul_sm107"  # the extension submodule and the installed manifest (cubin_manifests/<FAMILY>.json)
TARGET_CAPABILITY = (10, 7)  # exact: every unit is sm_107a
KNOB = (
    "trimul_sm107_backend"  # the CUEQUIVARIANCE_OPS_KNOBS key (development builds only)
)
_KNOB_BACKENDS = {"native": Backend.NATIVE, "jit": Backend.JIT}
_SCOPES = {
    Backend.NATIVE: ADAPTER_SCOPES,
    Backend.JIT: frozenset(
        {
            Scope(Backend.JIT, ExecutionForm.EAGER),
            Scope(Backend.JIT, ExecutionForm.GRAPH),
        }
    ),
}
_EXECUTABLE = "forward"
_STAGES = _cubin.STAGE_NAMES
_DIRECTIONS = ("outgoing", "incoming")
_ADMITTED = "admitted"  # the verdict text of an admitted cell and of an admitted call
# The operator fills absent LayerNorm biases with zeros before dispatch, so these two bias
# states (has_bias, has_v_in, has_v_out) are the ones a public call reaches.
_BIAS_LAYOUTS = {True: (True, True, True), False: (False, True, True)}
_ADMISSION_CACHE_CELLS = (
    1024  # distinct (device, B, N, C, D, direction, bias state) verdicts kept
)
_QUALIFICATION_RECORD = "qualification_<C>_<D>.json"  # the shipped evidence per width (manifests.qualification_path); absent = nothing of the width qualifies
# The one operator-facing switch of the route (1 = on): 0 declines every cell by the switch's
# name, in the public predicates and the dispatcher alike; nothing else moves.
CUEQ_TRIMUL_SM107_INFERENCE: int = env_flag("CUEQ_TRIMUL_SM107_INFERENCE", 1)
_LOGGER = logging.getLogger(__name__)


# --------------------------------------------------------------------------- the backend knob
def knob_value(knobs: str, key: str) -> Optional[str]:
    """``get_knob``'s grammar (``cuequivariance_ops/cuda/equivariance/common/debug_utils.cpp``).

    Comma-separated ``key=value`` pairs; the key is compared case-insensitively, the first match
    wins, a pair without ``=`` is skipped; the value is returned as written.
    """
    wanted = key.lower()
    for pair in knobs.split(","):
        name, separator, value = pair.partition("=")
        if separator and name.lower() == wanted:
            return value
    return None


def backend_from_knob(knobs: str) -> Backend:
    """The backend ``knobs`` selects: native without the knob, else one of ``native`` / ``jit``."""
    value = knob_value(knobs, KNOB)
    if value is None:
        return Backend.NATIVE
    try:
        return _KNOB_BACKENDS[value]
    except KeyError:
        raise ValueError(
            f"CUEQUIVARIANCE_OPS_KNOBS: {KNOB}={value!r} is not one of "
            f"{', '.join(sorted(_KNOB_BACKENDS))}"
        ) from None


def _knobs_string() -> str:
    """``CUEQUIVARIANCE_OPS_KNOBS`` as the compiled extension reads it: "" in a release build."""
    try:
        from cuequivariance_ops_torch._ext import cuequivariance_ops_torch_ext as ops

        return str(ops.knobs())
    except (AttributeError, ImportError, OSError, RuntimeError):
        return ""


@dataclass(frozen=True)
class BackendSelection:
    """The backend the route launches through; ``None`` when the knob names no backend."""

    backend: Optional[Backend]
    knobs: str
    reason: str


@lru_cache(maxsize=1)
def backend_selection() -> BackendSelection:
    knobs = _knobs_string()
    try:
        backend = backend_from_knob(knobs)
    except ValueError as error:
        _LOGGER.warning("cuequivariance: %s; the sm107 TriMul route declines", error)
        return BackendSelection(None, knobs, str(error))
    return BackendSelection(backend, knobs, f"backend {backend.value}")


# --------------------------------------------------------------------------- device and build facts
def _device_index(device: torch.device) -> int:
    return device.index if device.index is not None else torch.cuda.current_device()


@lru_cache(maxsize=8)
@torch.compiler.assume_constant_result
def sm107_device(device: torch.device | int) -> bool:
    """Exact compute capability (10, 7): the units are sm_107a and run nowhere else."""
    return get_cuda_device_capability(device) == TARGET_CAPABILITY


@lru_cache(maxsize=8)
@torch.compiler.assume_constant_result
def _sm_count(device_index: int) -> int:
    return int(torch.cuda.get_device_properties(device_index).multi_processor_count)


def _native():
    return getattr(_library(), FAMILY)


_NATIVE_ENTRY = (
    "AdmissionTransport",
    "BoundValues",
    "SCOPE_NATIVE_EAGER",
    "SCOPE_NATIVE_GRAPH",
    "SCOPE_JIT_EAGER",
    "SCOPE_JIT_GRAPH",
    "key_index",
    "launch",
    "library_source_sha",
    "prepare",
    "record_digest",
    "runtime_sha",
    "units_available",
)  # the entry the admission consults: a stale extension lacking one is no extension


def _entry_complete() -> bool:
    return _common_extension_available(FAMILY) and all(
        hasattr(_native(), name) for name in _NATIVE_ENTRY
    )


@lru_cache(maxsize=1)
@torch.compiler.assume_constant_result
def extension_available() -> bool:
    """Whether the compiled extension carries the family's native entry."""
    try:
        return _entry_complete()
    except (AttributeError, ImportError, OSError, RuntimeError):
        return False


def extension_available_uncached() -> bool:
    """Probe the installed entry without populating selector caches."""
    try:
        return _entry_complete()
    except (AttributeError, ImportError, OSError, RuntimeError):
        return False


@lru_cache(maxsize=1)
def _manifest() -> Optional[_cubin.Manifest]:
    """The installed launch-plan manifest, checked against the library's pins; None when absent."""
    doc = packaged_manifest(FAMILY)
    if doc is None:
        return None
    try:
        return _cubin.Manifest(_cubin.check_manifest(doc), None)
    except (KeyError, TypeError, ValueError) as error:
        _LOGGER.warning(
            "cuequivariance: the installed %s manifest is refused (%s)", FAMILY, error
        )
        return None


@lru_cache(maxsize=None)
def _ledger(width: tuple[int, int]) -> Optional[Ledger]:
    """The width's shipped qualification record as a Ledger without chain links (a key's links are added
    per artifact at admission); None while the library ships no record for the width."""
    path = _manifests.qualification_path(*width)
    if not path.exists():
        return None
    return Ledger.from_record(
        path,
        EvidencePolicy.load(_manifests.evidence_policy_path()),
        gate_cells=_gate_cells(width),
    )


def _shipped_ledger(width: tuple[int, int]) -> Ledger:
    ledger = _ledger(width)
    if ledger is None:
        raise RuntimeError(
            f"no qualification record ships with the library for width {list(width)} ({_QUALIFICATION_RECORD})"
        )
    return ledger


@lru_cache(maxsize=None)
def _gate_cells(width: tuple[int, int]) -> GateCells:
    return GateCells.load(_manifests.gate_cells_path(*width), width)


def _width_of(key_tag: str) -> tuple[int, int]:
    C, D = key_tag.split("_")[:2]
    return int(C), int(D)


def _plan(key_tag: str):
    return _plan_of(
        ForwardKey.from_legacy_tuple(tuple(int(v) for v in key_tag.split("_")))
    )


# --------------------------------------------------------------------------- bias state and admission
def bias_state(
    norm_in_bias: Optional[torch.Tensor],
    p_in_bias: Optional[torch.Tensor],
    g_in_bias: Optional[torch.Tensor],
    norm_out_bias: Optional[torch.Tensor],
    p_out_bias: Optional[torch.Tensor],
    g_out_bias: Optional[torch.Tensor],
) -> Optional[tuple[bool, bool, bool]]:
    """``(has_bias, has_v_in, has_v_out)`` from the absence of inputs; None for a partial projection-bias set.

    The projection bias is the four projection biases together; the input-side bias vectors are
    present when any of ``norm_in_bias``, ``p_in_bias``, ``g_in_bias`` is, the output side when any
    of ``norm_in_bias``, ``norm_out_bias``, ``p_out_bias``, ``g_out_bias`` is. Explicit zeros are present.
    """
    given = sum(
        bias is not None for bias in (p_in_bias, g_in_bias, p_out_bias, g_out_bias)
    )
    if given not in (0, 4):
        return None
    has_v_in = not (norm_in_bias is None and p_in_bias is None and g_in_bias is None)
    has_v_out = not (
        norm_in_bias is None
        and norm_out_bias is None
        and p_out_bias is None
        and g_out_bias is None
    )
    return given == 4, has_v_in, has_v_out


def workspace_elements(
    batch: int, sequence: int, pair_width: int, c_hidden: int
) -> tuple[int, int]:
    """``(bf16 elements, fp32 elements)`` of the two workspace buffers from the library's model, at the width's
    gate-plane location (the width table's datum: a plan's gate plane, where the plan has one, is there; a key of
    the width without gate units needs no more). The launch sizes by the key's plan; the route tests pin the two
    equal at every production key."""
    width = _widths.width_row(pair_width, c_hidden)
    model = WorkspaceModel(
        ProblemGeometry.of(pair_width, c_hidden),
        PlaneGeometry(batch, sequence, c_hidden),
        width.g_location if width is not None else None,
    )
    return model.bf16_elements, model.fp32_elements


@dataclass(frozen=True)
class CellVerdict:
    """One cell's admission: the library's ``Admission`` when admitted, else the refusing reason."""

    admitted: bool
    reason: str
    backend: Optional[Backend] = None
    key_tag: str = ""
    admission: object = None


def _error_decline(key_tag: str, reason: str) -> CellVerdict:
    """An error-class decline (the store's refusal, a manifest or record-digest mismatch, the width's shipped record
    or documents refused or unreadable, an admission error): a condition of the key, its width or the build, never
    of one cell -- one warning with the key and the cause, once per key, the decline kept for the process outside
    the admission cache -- then the verdict of every cell of the key."""
    _LOGGER.warning(
        "cuequivariance: key %s declines the sm107 TriMul route for this process: %s",
        key_tag,
        reason,
    )
    _ERROR_DECLINES[key_tag] = _declined(reason)
    return _ERROR_DECLINES[key_tag]


def _declined(reason: str) -> CellVerdict:
    return CellVerdict(False, reason)


def _qualification_reason(qualification) -> str:
    for requirement in qualification.missing:
        if requirement.scope_kind is ScopeKind.DEVICE_OF_RECORD:
            device_sm_count, record_sm_count = requirement.device
            return (
                f"route cell class not qualified for a device of {device_sm_count} "
                f"multiprocessors: the shipped evidence is for {record_sm_count}"
            )
    return (
        "route cell class not qualified: "
        f"{len(qualification.missing)} requirement(s) without a passing receipt, "
        f"{len(qualification.failing)} failing, {len(qualification.excluded)} excluded workload(s)"
    )


class PreLaunchError(RuntimeError):
    """A recoverable failure before any launch: a capture before the device's eager warm-up, or a
    preparation that cannot load a unit or set a load attribute. The cell is declined by name for
    the process and the dispatcher continues to its previous path; a context fault, an invariant
    error and every failure at or after the launch stay ``RuntimeError`` / ``ValueError``."""


_ADMISSION_LOCK = threading.RLock()  # admission, preparation and decline are serialized
_PRELAUNCH_DECLINES: dict[tuple, str] = {}  # cell_admission's arguments -> failure
# key tag -> its error-class decline, kept for the process outside the admission cache (bounded by the keys)
_ERROR_DECLINES: dict[str, CellVerdict] = {}
# the errors an admission (or a warm) turns into a decline, never raises: the width's documents and record under their
# loaders, the store's queries, the manifest and plan checks
_DECLINING_ERRORS = (
    AttributeError,
    ImportError,
    KeyError,
    OSError,
    RuntimeError,
    TypeError,
    ValueError,
)
# the (operation, CUresult) pairs a failing native `prepare` may decline on: the unit load, and the
# attribute protocol; every other pair (cuCtxGetCurrent included) and every unstructured message propagates
_RECOVERABLE_PREPARATION_FAILURES = {
    "cuLibraryLoadData": frozenset(
        {
            "CUDA_ERROR_OUT_OF_MEMORY",
            "CUDA_ERROR_NO_BINARY_FOR_GPU",
            "CUDA_ERROR_INVALID_IMAGE",
            "CUDA_ERROR_INVALID_SOURCE",
            "CUDA_ERROR_UNSUPPORTED_PTX_VERSION",
            "CUDA_ERROR_JIT_COMPILER_NOT_FOUND",
        }
    ),
    "cuKernelSetAttribute": frozenset({"CUDA_ERROR_INVALID_VALUE"}),
    "cuKernelGetAttribute": frozenset({"CUDA_ERROR_INVALID_VALUE"}),
}


def preparation_failure(error: BaseException) -> Optional[tuple[str, str]]:
    """The (operation, CUresult name) of a native preparation failure, or None: the typed exception's
    ``operation`` (the bare driver API name) and ``result`` (the CUresult name) -- the native layer's
    DriverError carries both; an error without them, whatever its message, has no pair."""
    operation, result = (
        getattr(error, "operation", None),
        getattr(error, "result", None),
    )
    if isinstance(operation, str) and isinstance(result, str):
        return operation, result
    return None


def asset_refusal(error: BaseException) -> Optional[tuple[str, str]]:
    """The (unit, spelling) of the kernel store's deterministic refusal (the native layer's typed AssetRefusal:
    its tables, a unit's chunk, a spelling the loaded unit does not hold -- the same answer on every later use), or
    None: an error without both attributes is no refusal."""
    unit, spelling = getattr(error, "unit", None), getattr(error, "spelling", None)
    if isinstance(unit, str) and isinstance(spelling, str):
        return unit, spelling
    return None


def recoverable_preparation_error(error: BaseException) -> Optional[str]:
    """The CUresult name of a native preparation failure the route may decline on, or None: the
    failure's (operation, CUresult) must be a pair of the recoverable set."""
    failure = preparation_failure(error)
    if failure is None:
        return None
    operation, result = failure
    return (
        result
        if result in _RECOVERABLE_PREPARATION_FAILURES.get(operation, ())
        else None
    )


def _prelaunch_decline(cell: tuple, reason: str) -> None:
    """Record ``reason`` as ``cell``'s verdict for the process -- the admission is a trace-time
    constant, so it flips once, to declined -- log it once, and raise :class:`PreLaunchError`."""
    device_index, batch, sequence, pair_width, c_hidden, direction, _bias = cell
    with _ADMISSION_LOCK:
        if cell not in _PRELAUNCH_DECLINES:
            _PRELAUNCH_DECLINES[cell] = (
                f"declined after a pre-launch failure on cuda:{device_index}: {reason}"
            )
            _cell_admission.cache_clear()
            _admitted_cached.cache_clear()
            _LOGGER.warning(
                "cuequivariance: trimul_sm107_inference declines B%d/N%d/C%d/D%d (%s) on cuda:%d for "
                "this process: %s; eager calls and new traces take the previous path, a compiled graph "
                "traced before this decline raises it",
                batch,
                sequence,
                pair_width,
                c_hidden,
                direction,
                device_index,
                reason,
            )
    raise PreLaunchError(reason)


@lru_cache(maxsize=_ADMISSION_CACHE_CELLS)
def _cell_admission(
    device_index: int,
    batch: int,
    sequence: int,
    pair_width: int,
    c_hidden: int,
    direction: str,
    bias: tuple[bool, bool, bool],
) -> CellVerdict:
    """:func:`cell_admission`, computed and cached under the admission lock."""
    if not CUEQ_TRIMUL_SM107_INFERENCE:
        return _declined("CUEQ_TRIMUL_SM107_INFERENCE=0: the route is switched off")
    cell = (device_index, batch, sequence, pair_width, c_hidden, direction, bias)
    if cell in _PRELAUNCH_DECLINES:
        return _declined(_PRELAUNCH_DECLINES[cell])
    selection = backend_selection()
    if selection.backend is None:
        return _declined(selection.reason)
    if not extension_available():
        return _declined(f"the {FAMILY} launcher is not in this build")
    width = (pair_width, c_hidden)
    has_bias, has_v_in, has_v_out = bias
    key = ForwardKey.from_problem(
        pair_width,
        c_hidden,
        direction == "outgoing",
        has_bias,
        has_v_in,
        has_v_out,
        sequence,
    )
    if key.tag in _ERROR_DECLINES:  # the decline outlives the admission cache
        return _ERROR_DECLINES[key.tag]
    sm_count = _sm_count(device_index)
    try:
        # the width's record under its documents: an identity-pin mismatch, an absent file, a field the
        # loaders index and do not find or a value of another type declines, never raises
        ledger = _ledger(width)
        if ledger is None:
            return _declined(
                f"no qualification record ships with the library for width {list(width)} ({_QUALIFICATION_RECORD}): "
                "no route cell class of the width is qualified"
            )
        if selection.backend is Backend.NATIVE:
            manifest = _manifest()
            if manifest is None:
                return _declined(f"no installed launch-plan manifest for {FAMILY}")
            record = manifest.keys.get(key.tag)
            if record is None:
                return _declined(f"key {key.tag} is not in the installed manifest")
            native = _native()
            key_index = int(native.key_index(key.tag))
            if key_index < 0 or not native.units_available(key_index):
                return _error_decline(
                    key.tag, f"this build carries no loadable units for key {key.tag}"
                )  # the store validated and every chunk verified before any admission
            if (native.library_source_sha(), native.runtime_sha()) != (
                manifest.doc["library"]["source_sha"],
                manifest.doc["runtime_sha"],
            ):
                return _error_decline(
                    key.tag,
                    "the installed manifest and the extension's launch table differ",
                )
            artifact_id = manifest.artifact_id(key.tag)
            if native.record_digest(key_index) != artifact_id.cubin_sha:
                return _error_decline(
                    key.tag,
                    f"key {key.tag}: the extension's record digest is not the installed manifest's",
                )  # the key's own artifact identity, before the plan identity of its records
            # the plan checked here is the plan admitted below: one resolution
            plan = _plan(key.tag)
            _cubin.check_plan_identity(plan, record)
            # the width pool's receipts count for every key of the width under this runtime
            chain = (_ledger_module.pool_link(manifest.pool_id(key.tag), artifact_id),)
        else:
            program = _jit_program(key.tag)
            plan, artifact_id = program.plan, program.artifact_id
            chain = ()  # a JIT program qualifies on receipts taken on itself alone
    except _DECLINING_ERRORS as error:
        return _error_decline(key.tag, str(error))
    admission = _admit(
        plan,
        batch,
        sequence,
        sm_count,
        artifact_id,
        _SCOPES[selection.backend],
        replace(ledger, chain=chain),
        _gate_cells(width),
    )
    if admission.rejections:
        return _declined("; ".join(admission.rejections))
    if not admission.qualified:
        return _declined(_qualification_reason(admission.qualification))
    return CellVerdict(True, _ADMITTED, selection.backend, key.tag, admission)


def cell_admission(
    device_index: int,
    batch: int,
    sequence: int,
    pair_width: int,
    c_hidden: int,
    direction: str,
    bias: tuple[bool, bool, bool],
) -> CellVerdict:
    """The library's verdict on one cell for the selected backend (the only evaluation of its rules).

    Native: the key must be in the installed manifest with its units in this build, the resolved
    plan the manifest's; JIT: the key's program is compiled first (its artifact identity enters
    the admission). Then ``admission.admit_plan`` over that plan -- the one the manifest check or the
    compile used -- with the device's multiprocessor count (legality, routes, grids, qualification --
    the evidence gate refuses a device of another count by name).
    Computed and cached under the lock that also serializes preparation and pre-launch declines,
    so an in-flight admission never overwrites a completed decline.
    """
    with _ADMISSION_LOCK:
        return _cell_admission(
            device_index, batch, sequence, pair_width, c_hidden, direction, bias
        )


@lru_cache(maxsize=_ADMISSION_CACHE_CELLS)
def _admitted_cached(
    device_index: int,
    batch: int,
    sequence: int,
    pair_width: int,
    c_hidden: int,
    direction: str,
    bias: tuple[bool, bool, bool],
) -> bool:
    return _cell_admission(
        device_index, batch, sequence, pair_width, c_hidden, direction, bias
    ).admitted


@torch.compiler.assume_constant_result
def _admitted(
    device_index: int,
    batch: int,
    sequence: int,
    pair_width: int,
    c_hidden: int,
    direction: str,
    bias: tuple[bool, bool, bool],
) -> bool:
    """The Boolean of :func:`cell_admission`, a trace-time constant over scalars (cached under the
    admission lock like the verdict)."""
    with _ADMISSION_LOCK:
        return _admitted_cached(
            device_index, batch, sequence, pair_width, c_hidden, direction, bias
        )


@torch.compiler.assume_constant_result
def _cell_reason(
    device_index: int,
    batch: int,
    sequence: int,
    pair_width: int,
    c_hidden: int,
    direction: str,
    bias: tuple[bool, bool, bool],
) -> str:
    """The reason of :func:`cell_admission`, a trace-time constant over scalars like :func:`_admitted`."""
    with _ADMISSION_LOCK:
        return _cell_admission(
            device_index, batch, sequence, pair_width, c_hidden, direction, bias
        ).reason


def cell_supported(
    batch: int,
    sequence: int,
    pair_width: int,
    c_hidden: int,
    device: torch.device | int | str,
    direction: str,
    has_bias: Optional[bool],
) -> bool:
    """Whether the library admits a no-grad call of this shape on ``device`` (metadata only).

    ``has_bias`` is the module's projection-bias layout (all four biases, or none); None admits
    a cell either layout admits. NECESSARY, NOT SUFFICIENT: dtype, layout, mask and grad are
    checked at the call sites.
    """
    if (
        any(type(value) is not int for value in (batch, sequence, pair_width, c_hidden))
        or direction not in _DIRECTIONS
        or has_bias not in (None, True, False)
    ):
        return False
    resolved = torch.device(device) if not isinstance(device, torch.device) else device
    if resolved.type != "cuda" or not sm107_device(_device_index(resolved)):
        return False
    layouts = (True, False) if has_bias is None else (has_bias,)
    index = _device_index(resolved)
    return any(
        _admitted(
            index,
            batch,
            sequence,
            pair_width,
            c_hidden,
            direction,
            _BIAS_LAYOUTS[layout],
        )
        for layout in layouts
    )


def production_widths() -> tuple[tuple[int, int], ...]:
    """The width table's production ``(pair_width, c_hidden)`` rows in ascending order: the widths the route can admit."""
    return tuple(sorted(_widths.PRODUCTION_WIDTHS))


def warm(device: torch.device | int | str) -> tuple[tuple[int, int], ...]:
    """Read, once per process and outside any compile or capture, what the route's first admission on
    ``device`` reads: the backend selection, the installed manifest, the device's multiprocessor count and
    every production width's shipped record under its gate-cell document and the evidence policy.
    Metadata only: no program is built, no unit loaded, nothing launched (the eager warm-up before a
    capture stays the caller's), and each cell's admission stays on its first call. Returns the
    production widths whose record is loaded, in ascending order: () where the route never admits
    (not an exact (10, 7) CUDA device, the switch off, no backend, the launcher absent, the installed
    manifest absent or refused under the native backend), no qualification record read; a width whose
    record is absent or refused is left out, its cells declining at admission by name as without the
    warm."""
    resolved = torch.device(device) if not isinstance(device, torch.device) else device
    if (
        not CUEQ_TRIMUL_SM107_INFERENCE
        or resolved.type != "cuda"
        or not sm107_device(_device_index(resolved))
    ):
        return ()
    selection = backend_selection()
    if selection.backend is None or not extension_available():
        return ()
    if selection.backend is Backend.NATIVE:
        try:
            manifest = _manifest()
        except _DECLINING_ERRORS:
            manifest = None  # refused: the admission declines every native key by name
        if manifest is None:
            return ()
    _sm_count(_device_index(resolved))
    loaded = []
    for width in production_widths():
        try:
            if _ledger(width) is not None:
                loaded.append(width)
        except _DECLINING_ERRORS:
            pass  # the admission declines the width's cells by name, with its one warning per key
    return tuple(loaded)


# --------------------------------------------------------------------------- the operand contract
def _parameter_dtypes() -> tuple[torch.dtype, ...]:
    """bf16, plus fp32 under bf16 autocast (rounded once at the launch); the pair itself is bf16 only."""
    if (
        torch.is_autocast_enabled()
        and torch.get_autocast_dtype("cuda") == torch.bfloat16
    ):
        return (torch.bfloat16, torch.float32)
    return (torch.bfloat16,)


def mask_violation(x: torch.Tensor, mask: Optional[torch.Tensor]) -> Optional[str]:
    """The mask rule of the operand contract (metadata only), the one owner for the route and the
    public predicate: None means every position valid; a real mask without grad on the device of
    ``x``; a bf16 mask is used as it is and must be contiguous, any other real dtype is rounded once
    to bf16 as a contiguous copy at the launch. The mask's shape is the caller's clause (exact at
    the op boundary, singleton batches inferred at the public entry)."""
    if mask is None:
        return None
    if mask.device != x.device:
        return "mask must be on the device of x"
    if mask.layout is not torch.strided:  # a sparse mask has no contiguous bf16 copy
        return "mask must be a strided tensor"
    if mask.requires_grad or mask.is_complex():
        return "mask must be a real tensor without grad"
    if mask.dtype == torch.bfloat16 and not mask.is_contiguous():
        return "a bfloat16 mask must be contiguous"
    return None


def mask_admitted(x: torch.Tensor, mask: Optional[torch.Tensor]) -> bool:
    """Whether the mask passes :func:`mask_violation` (the public predicate's twin of the launch contract)."""
    return mask_violation(x, mask) is None


def _contract_violation(
    x: torch.Tensor,
    mask: Optional[torch.Tensor],
    norm_in_weight: torch.Tensor,
    norm_in_bias: Optional[torch.Tensor],
    p_in_weight: torch.Tensor,
    p_in_bias: Optional[torch.Tensor],
    g_in_weight: torch.Tensor,
    g_in_bias: Optional[torch.Tensor],
    norm_out_weight: torch.Tensor,
    norm_out_bias: Optional[torch.Tensor],
    p_out_weight: torch.Tensor,
    p_out_bias: Optional[torch.Tensor],
    g_out_weight: torch.Tensor,
    g_out_bias: Optional[torch.Tensor],
    direction: str,
) -> Optional[str]:
    """The first violated clause of the operand contract, or None (metadata only).

    ``x`` a contiguous bf16 ``[B, N, N, C]``; weight matrices row-major with a row stride that is
    a multiple of 8 elements, vectors contiguous, in bf16 or fp32 under bf16 autocast, on the
    device of ``x``; the projection biases given together or not at all; the mask None (every
    position valid) or a real ``[B, N, N]`` mask without grad (a bf16 mask is used as it is and
    must be contiguous, any other real dtype is rounded once to bf16).
    """
    if direction not in _DIRECTIONS:
        return "direction must be 'outgoing' or 'incoming'"
    if x.ndim != 4 or x.shape[1] != x.shape[2]:
        return "x must be a square [B, N, N, C] pair"
    if x.dtype != torch.bfloat16:
        return "x must be bfloat16"
    if not x.is_contiguous():
        return "x must be contiguous"
    if p_in_weight.ndim != 2 or p_in_weight.shape[0] % 2:
        return "p_in_weight must have shape [2D, C]"
    if (
        bias_state(
            norm_in_bias, p_in_bias, g_in_bias, norm_out_bias, p_out_bias, g_out_bias
        )
        is None
    ):
        return "projection biases must be given all four or none"
    channels, hidden = int(x.shape[3]), int(p_in_weight.shape[0]) // 2
    dtypes = _parameter_dtypes()
    matrices = (
        ("p_in_weight", p_in_weight, (2 * hidden, channels)),
        ("g_in_weight", g_in_weight, (2 * hidden, channels)),
        ("p_out_weight", p_out_weight, (channels, hidden)),
        ("g_out_weight", g_out_weight, (channels, channels)),
    )
    vectors = (
        ("norm_in_weight", norm_in_weight, (channels,)),
        ("norm_in_bias", norm_in_bias, (channels,)),
        ("norm_out_weight", norm_out_weight, (hidden,)),
        ("norm_out_bias", norm_out_bias, (hidden,)),
        ("p_in_bias", p_in_bias, (2 * hidden,)),
        ("g_in_bias", g_in_bias, (2 * hidden,)),
        ("p_out_bias", p_out_bias, (channels,)),
        ("g_out_bias", g_out_bias, (channels,)),
    )
    for name, tensor, shape in matrices + vectors:
        if tensor is None:
            continue
        if tensor.device != x.device:
            return f"{name} must be on the device of x"
        if tensor.dtype not in dtypes:
            return f"{name} must be bfloat16"
        if tuple(tensor.shape) != shape:
            return f"{name} must have shape {list(shape)}"
    for name, tensor, shape in matrices:
        if (
            tensor.stride(1) != 1
            or tensor.stride(0) < shape[1]
            or tensor.stride(0) % _binding.ROW_MAJOR_STRIDE_MULTIPLE
        ):
            return f"{name} must be row-major with a row stride that is a multiple of 8 elements"
    for name, tensor, _shape in vectors:
        if tensor is not None and not tensor.is_contiguous():
            return f"{name} must be contiguous"
    if mask is not None and tuple(mask.shape) != tuple(x.shape[:-1]):
        return "mask must have shape [B, N, N] matching x"
    return mask_violation(x, mask)


class RouteVerdict(NamedTuple):
    """The route's verdict on one call: admitted, or the first refusing clause in the route's order."""

    admitted: bool
    reason: str


def route_verdict(
    x: torch.Tensor,
    mask: Optional[torch.Tensor],
    norm_in_weight: torch.Tensor,
    norm_in_bias: Optional[torch.Tensor],
    p_in_weight: torch.Tensor,
    p_in_bias: Optional[torch.Tensor],
    g_in_weight: torch.Tensor,
    g_in_bias: Optional[torch.Tensor],
    norm_out_weight: torch.Tensor,
    norm_out_bias: Optional[torch.Tensor],
    p_out_weight: torch.Tensor,
    p_out_bias: Optional[torch.Tensor],
    g_out_weight: torch.Tensor,
    g_out_bias: Optional[torch.Tensor],
    direction: str,
) -> RouteVerdict:
    """Admit a no-grad call to the library route (metadata only, fail closed), naming the first refusing
    clause in the route's order: grad mode, the device, the build, a symbolic size, the operand contract
    (:func:`_contract_violation`'s clause), then the cell's verdict (:func:`cell_admission`'s reason)."""
    if torch.is_grad_enabled():
        return RouteVerdict(False, "the route is no-grad only: grad is enabled")
    if x.device.type != "cuda":
        return RouteVerdict(False, "x is not on a CUDA device")
    if not sm107_device(x.device):
        return RouteVerdict(False, "x is not on a compute capability 10.7 device")
    if not extension_available():
        return RouteVerdict(False, f"the {FAMILY} launcher is not in this build")
    if not all(type(dimension) is int for dimension in x.shape):
        return RouteVerdict(
            False, "x has a symbolic size: the route admits concrete sizes only"
        )
    violation = _contract_violation(
        x,
        mask,
        norm_in_weight,
        norm_in_bias,
        p_in_weight,
        p_in_bias,
        g_in_weight,
        g_in_bias,
        norm_out_weight,
        norm_out_bias,
        p_out_weight,
        p_out_bias,
        g_out_weight,
        g_out_bias,
        direction,
    )
    if violation is not None:
        return RouteVerdict(False, violation)
    biases = (norm_in_bias, p_in_bias, g_in_bias, norm_out_bias, p_out_bias, g_out_bias)
    cell = (
        _device_index(x.device),
        int(x.shape[0]),
        int(x.shape[1]),
        int(x.shape[3]),
        int(p_in_weight.shape[0]) // 2,
        direction,
        bias_state(*biases),
    )
    if not _admitted(*cell):
        return RouteVerdict(False, _cell_reason(*cell))
    return RouteVerdict(True, _ADMITTED)


def route_supported(
    x: torch.Tensor,
    mask: Optional[torch.Tensor],
    norm_in_weight: torch.Tensor,
    norm_in_bias: Optional[torch.Tensor],
    p_in_weight: torch.Tensor,
    p_in_bias: Optional[torch.Tensor],
    g_in_weight: torch.Tensor,
    g_in_bias: Optional[torch.Tensor],
    norm_out_weight: torch.Tensor,
    norm_out_bias: Optional[torch.Tensor],
    p_out_weight: torch.Tensor,
    p_out_bias: Optional[torch.Tensor],
    g_out_weight: torch.Tensor,
    g_out_bias: Optional[torch.Tensor],
    direction: str,
) -> bool:
    """Admit a no-grad call to the library route (metadata only, fail closed): the Boolean of :func:`route_verdict`."""
    return route_verdict(
        x,
        mask,
        norm_in_weight,
        norm_in_bias,
        p_in_weight,
        p_in_bias,
        g_in_weight,
        g_in_bias,
        norm_out_weight,
        norm_out_bias,
        p_out_weight,
        p_out_bias,
        g_out_weight,
        g_out_bias,
        direction,
    ).admitted


def _validate_inputs(*operands) -> None:
    violation = _contract_violation(*operands)
    if violation is not None:
        raise ValueError(violation)


# --------------------------------------------------------------------------- programs
@dataclass(frozen=True)
class LaunchRecord:
    """What one launch ran: backend, execution form, identities and the admitted candidates."""

    backend: Backend
    form: ExecutionForm
    key_tag: str
    plan_id: str
    artifact_id: Identity
    evidence_id: str
    sm_count: int
    batch: int
    sequence: int
    selected: tuple  # (stage, row) per stage
    routes: tuple  # (stage, candidate index) per stage
    grids: tuple  # (stage, (gx, gy, gz)) per stage
    symbols: tuple  # the launched kernel symbol per stage


_CENSUS = threading.local()  # per thread: the stack of open collectors


def _census() -> list[list[LaunchRecord]]:
    stack = getattr(_CENSUS, "stack", None)
    if stack is None:
        stack = _CENSUS.stack = []
    return stack


@contextlib.contextmanager
def launch_census() -> Iterator[list[LaunchRecord]]:
    """Collect one :class:`LaunchRecord` per launch issued in the block (recorded at issue time:
    a capture records once, its replays record nothing)."""
    records: list[LaunchRecord] = []
    stack = _census()
    stack.append(records)
    try:
        yield records
    finally:
        if (
            not stack or stack[-1] is not records
        ):  # nested censuses exit innermost first
            raise RuntimeError("launch censuses must exit innermost first")
        stack.pop()


def _record_launch(record: LaunchRecord) -> None:
    for records in _census():
        records.append(record)


class _Operands:
    """The entry's 15 tensors in declaration order: the DSL-free twin of ``ForwardArgs.tensors()``."""

    def __init__(self, named: dict):
        self.named = named

    def tensors(self) -> list:
        return [self.named[name] for name in _cubin.TENSOR_NAMES[:15]]


def _scope_bits(native, scopes) -> int:
    bits = {
        Scope(Backend.NATIVE, ExecutionForm.EAGER): native.SCOPE_NATIVE_EAGER,
        Scope(Backend.NATIVE, ExecutionForm.GRAPH): native.SCOPE_NATIVE_GRAPH,
        Scope(Backend.JIT, ExecutionForm.EAGER): native.SCOPE_JIT_EAGER,
        Scope(Backend.JIT, ExecutionForm.GRAPH): native.SCOPE_JIT_GRAPH,
    }
    mask = 0
    for scope in scopes:
        mask |= int(bits[scope])
    return mask


@dataclass(frozen=True)
class _NativeProgram:
    """One key's record of the installed manifest behind the native entry (prepared per device)."""

    key: ForwardKey
    plan: object
    plan_id: str
    key_index: int
    record: dict
    artifact_id: Identity
    evidence_id: str
    prepared: set = field(default_factory=set, compare=False)

    @property
    def backend(self) -> Backend:
        return Backend.NATIVE

    def is_prepared(self, device_index: int) -> bool:
        return device_index in self.prepared

    def prepare(self, device_index: int) -> None:
        # unit loads, the load protocol by name and the per-kernel loaded-state assertion; no launch
        _native().prepare(self.key_index, device_index, self.evidence_id)
        self.prepared.add(device_index)

    def symbols(self, admission) -> tuple:
        return tuple(
            next(s for s in self.record["stages"] if s["stage"] == stage)["candidates"][
                admission.routes[stage]
            ]["kernel"]
            for stage in _STAGES
        )

    def launch(self, named, workspace, admission, eps, stream) -> None:
        native = _native()
        facts = _cubin.tensor_facts(_Operands(named), workspace)
        _binding.check_admission(admission, self, facts)
        _binding.check_workspace_model(workspace.model, self.plan.geometry, facts)
        _binding.check_layout(facts, self.key, self.plan.geometry, self.plan.g_location)
        _binding.check_addresses(facts)
        transport = native.AdmissionTransport()
        transport.plan_id = admission.plan_id
        transport.artifact_source_sha = admission.artifact_id.source_sha
        transport.artifact_cubin_sha = admission.artifact_id.cubin_sha
        transport.artifact_runtime_sha = admission.artifact_id.runtime_sha
        transport.evidence_id = admission.evidence_id
        transport.required_scopes = _scope_bits(native, admission.required_scopes)
        for index, stage in enumerate(_STAGES):
            transport.set_route(
                index, int(admission.routes[stage]), *admission.grids[stage]
            )
        values = native.BoundValues()
        for index, name in enumerate(_cubin.TENSOR_NAMES):
            shape, stride, _dtype = facts[name]
            values.set_pointer(index, facts["address", name][0])
            for mode, (extent, step) in enumerate(zip(shape, stride)):
                values.set_leaf(index, mode, int(extent), int(step))
        values.B, values.N, values.sm_count = (
            admission.B,
            admission.N,
            admission.sm_count,
        )
        values.eps = float(eps)
        native.launch(
            self.key_index, facts["device"], transport, values, int(stream), _EXECUTABLE
        )


class _JitProgram:
    """The CuTe DSL program of one key (development builds under the knob)."""

    def __init__(self, program):
        self.program = program
        self.key, self.plan, self.plan_id = program.key, program.plan, program.plan_id
        self.artifact_id, self.evidence_id = program.artifact_id, program.evidence_id

    @property
    def backend(self) -> Backend:
        return Backend.JIT

    def is_prepared(self, device_index: int) -> bool:
        return self.program.is_prepared(device_index)

    def prepare(self, device_index: int) -> None:
        self.program.prepare(device_index)

    def symbols(self, admission) -> tuple:
        return tuple(self.program.admitted_symbols(_EXECUTABLE, admission))

    def launch(self, named, workspace, admission, eps, stream) -> None:
        from .trimul_sm107.forward import ForwardArgs

        bound = self.program.bind(
            ForwardArgs(**named, eps=float(eps)), workspace, admission
        )
        bound.launch(int(stream))


@lru_cache(maxsize=None)
def _jit_program(key_tag: str) -> _JitProgram:
    from .trimul_sm107.backends import (
        jit,  # the DSL layer, imported under the knob only
    )

    return _JitProgram(
        jit.compile(
            _plan(key_tag),
            _shipped_ledger(_width_of(key_tag)),
            (_EXECUTABLE,),
            _toolchain.OPTIONS_EXPLICIT_STREAM,
        )
    )


@lru_cache(maxsize=None)
def _native_program(key_tag: str) -> _NativeProgram:
    manifest = _manifest()
    record = manifest.key(key_tag)
    plan = _plan(key_tag)
    return _NativeProgram(
        plan.key,
        plan,
        plan.plan_id,
        int(_native().key_index(key_tag)),
        record,
        manifest.artifact_id(key_tag),
        _shipped_ledger(_width_of(key_tag)).evidence_id,
    )


def _program(backend: Backend, key_tag: str):
    if backend is Backend.NATIVE:
        return _native_program(key_tag)
    return _jit_program(key_tag)


def _prepare(program, device_index: int, capturing: bool, cell: tuple) -> None:
    """The program's one preparation per device before its first launch there, under the admission
    lock (every forward passes here, prepared or not: the recorded decline is read first); a capture
    before that eager warm-up, the kernel store's deterministic refusal or a recoverable native preparation failure declines
    ``cell`` for the process (:func:`_prelaunch_decline`), once -- a concurrent call finds the
    recorded decline -- nothing having launched; every other error of ``prepare`` propagates, a JIT
    (development) backend's preparation error among them."""
    with _ADMISSION_LOCK:
        if cell in _PRELAUNCH_DECLINES:
            raise PreLaunchError(_PRELAUNCH_DECLINES[cell])
        if program.is_prepared(device_index):
            return
        if capturing:
            _prelaunch_decline(
                cell,
                f"key {program.key.tag} is not prepared on cuda:{device_index}: run one eager "
                "forward before capturing (a unit is never loaded inside a capture)",
            )
        try:
            program.prepare(device_index)
        except RuntimeError as error:
            if program.backend is Backend.NATIVE and asset_refusal(error) is not None:
                _prelaunch_decline(
                    cell, f"key {program.key.tag}: {error}"
                )  # deterministic: the store answers the same on every later use, the admission flips
            if (
                program.backend is not Backend.NATIVE
                or recoverable_preparation_error(error) is None
            ):
                raise
            _prelaunch_decline(cell, f"key {program.key.tag}: {error}")


def _declined_call(verdict: CellVerdict, cell: tuple, label: str) -> RuntimeError:
    """The exception of a call whose cell is declined: the catchable :class:`PreLaunchError` when the
    decline is a recorded pre-launch failure (an eager call that passed its selection before the
    decline falls back; a graph traced before it raises), the ordinary ``RuntimeError`` otherwise."""
    with _ADMISSION_LOCK:
        recorded = cell in _PRELAUNCH_DECLINES
    message = f"trimul_sm107_inference declines {label}: {verdict.reason}"
    return PreLaunchError(message) if recorded else RuntimeError(message)


def _capturing(device: torch.device) -> bool:
    """Whether the current stream of ``device`` -- the stream the launch goes to -- is capturing,
    whatever device the caller has current."""
    with torch.cuda.device(device):
        return torch.cuda.is_current_stream_capturing()


def _as_bf16(tensor: torch.Tensor) -> torch.Tensor:
    return tensor if tensor.dtype == torch.bfloat16 else tensor.to(dtype=torch.bfloat16)


def _canonical(tensor: torch.Tensor) -> torch.Tensor:
    """A contiguous operand viewed with the row-major strides both bindings check: PyTorch's contiguity
    ignores the stride of a size-1 dimension (a singleton batch), the launch contract does not."""
    if not tensor.is_contiguous():
        return tensor
    strides, step = [], 1
    for size in reversed(tensor.shape):
        strides.append(step)
        step *= size
    strides = tuple(reversed(strides))
    return (
        tensor
        if tensor.stride() == strides
        else tensor.as_strided(tensor.shape, strides)
    )


# --------------------------------------------------------------------------- the operator
@torch.library.custom_op(
    "cuequivariance::trimul_sm107_inference",
    mutates_args=(),
    device_types="cuda",
)
def _forward(
    x: torch.Tensor,
    mask: Optional[torch.Tensor],
    norm_in_weight: torch.Tensor,
    norm_in_bias: Optional[torch.Tensor],
    p_in_weight: torch.Tensor,
    p_in_bias: Optional[torch.Tensor],
    g_in_weight: torch.Tensor,
    g_in_bias: Optional[torch.Tensor],
    norm_out_weight: torch.Tensor,
    norm_out_bias: Optional[torch.Tensor],
    p_out_weight: torch.Tensor,
    p_out_bias: Optional[torch.Tensor],
    g_out_weight: torch.Tensor,
    g_out_bias: Optional[torch.Tensor],
    direction: str,
    eps: float,
) -> torch.Tensor:
    if torch.is_grad_enabled():
        raise RuntimeError("trimul_sm107_inference is no-grad only")
    if x.device.type != "cuda" or not sm107_device(x.device):
        raise RuntimeError("trimul_sm107_inference requires compute capability 10.7")
    _validate_inputs(
        x,
        mask,
        norm_in_weight,
        norm_in_bias,
        p_in_weight,
        p_in_bias,
        g_in_weight,
        g_in_bias,
        norm_out_weight,
        norm_out_bias,
        p_out_weight,
        p_out_bias,
        g_out_weight,
        g_out_bias,
        direction,
    )
    if not extension_available():
        raise RuntimeError(f"the {FAMILY} launcher is not in this build")
    device_index = _device_index(x.device)
    batch, sequence, channels = int(x.shape[0]), int(x.shape[1]), int(x.shape[3])
    hidden = int(p_in_weight.shape[0]) // 2
    state = bias_state(
        norm_in_bias, p_in_bias, g_in_bias, norm_out_bias, p_out_bias, g_out_bias
    )
    verdict = cell_admission(
        device_index, batch, sequence, channels, hidden, direction, state
    )
    cell = (device_index, batch, sequence, channels, hidden, direction, state)
    if not verdict.admitted:
        raise _declined_call(
            verdict, cell, f"B{batch}/N{sequence}/C{channels}/D{hidden} ({direction})"
        )
    admission = verdict.admission
    capturing = _capturing(
        x.device
    )  # decides the preparation permission and the census form
    with torch.cuda.device(x.device):
        program = _program(verdict.backend, verdict.key_tag)
        _prepare(
            program, device_index, capturing, cell
        )  # always through the locked decline guard: a prepared shared key launches no declined cell
        model = WorkspaceModel(
            program.plan.geometry,
            PlaneGeometry(batch, sequence, hidden),
            program.plan.g_location,
        )
        out = torch.empty_like(x)
        workspace = Workspace(
            model,
            torch.empty((model.bf16_elements,), dtype=torch.bfloat16, device=x.device),
            torch.empty((model.fp32_elements,), dtype=torch.float32, device=x.device),
        )
        if mask is None:
            mask = torch.ones(x.shape[:-1], dtype=torch.bfloat16, device=x.device)
        elif mask.dtype != torch.bfloat16:
            mask = mask.to(dtype=torch.bfloat16, memory_format=torch.contiguous_format)
        vectors = {
            "norm_in_bias": (norm_in_bias, channels),
            "norm_out_bias": (norm_out_bias, hidden),
            "p_in_bias": (p_in_bias, 2 * hidden),
            "g_in_bias": (g_in_bias, 2 * hidden),
            "p_out_bias": (p_out_bias, channels),
            "g_out_bias": (g_out_bias, channels),
        }
        zero = None
        if any(tensor is None for tensor, _length in vectors.values()):
            # absent bias inputs read one zero vector allocated with the output: issued on the
            # launch's stream, inside a capture from the graph's pool (no cross-stream cache)
            zero = torch.zeros(
                max(2 * hidden, channels), dtype=torch.bfloat16, device=x.device
            )
        named = {
            "x": x,
            "mask": mask,
            "norm_in_weight": _as_bf16(norm_in_weight),
            "p_in_weight": _as_bf16(p_in_weight),
            "g_in_weight": _as_bf16(g_in_weight),
            "norm_out_weight": _as_bf16(norm_out_weight),
            "p_out_weight": _as_bf16(p_out_weight),
            "g_out_weight": _as_bf16(g_out_weight),
            "out": out,
        }
        for name, (tensor, length) in vectors.items():
            named[name] = zero[:length] if tensor is None else _as_bf16(tensor)
        named = {
            name: _aligned_operand(_canonical(tensor)) for name, tensor in named.items()
        }
        stream = torch.cuda.current_stream(x.device).cuda_stream
        program.launch(named, workspace, admission, eps, stream)
    if _census():
        _record_launch(
            LaunchRecord(
                program.backend,
                ExecutionForm.GRAPH if capturing else ExecutionForm.EAGER,
                verdict.key_tag,
                admission.plan_id,
                admission.artifact_id,
                admission.evidence_id,
                admission.sm_count,
                batch,
                sequence,
                tuple((stage, admission.selected[stage]) for stage in _STAGES),
                tuple((stage, admission.routes[stage]) for stage in _STAGES),
                tuple((stage, tuple(admission.grids[stage])) for stage in _STAGES),
                program.symbols(admission),
            )
        )
    return out


@torch.library.register_fake("cuequivariance::trimul_sm107_inference")
def _forward_fake(
    x: torch.Tensor,
    mask: Optional[torch.Tensor],
    norm_in_weight: torch.Tensor,
    norm_in_bias: Optional[torch.Tensor],
    p_in_weight: torch.Tensor,
    p_in_bias: Optional[torch.Tensor],
    g_in_weight: torch.Tensor,
    g_in_bias: Optional[torch.Tensor],
    norm_out_weight: torch.Tensor,
    norm_out_bias: Optional[torch.Tensor],
    p_out_weight: torch.Tensor,
    p_out_bias: Optional[torch.Tensor],
    g_out_weight: torch.Tensor,
    g_out_bias: Optional[torch.Tensor],
    direction: str,
    eps: float,
) -> torch.Tensor:
    _validate_inputs(
        x,
        mask,
        norm_in_weight,
        norm_in_bias,
        p_in_weight,
        p_in_bias,
        g_in_weight,
        g_in_bias,
        norm_out_weight,
        norm_out_bias,
        p_out_weight,
        p_out_bias,
        g_out_weight,
        g_out_bias,
        direction,
    )
    return torch.empty_like(x)


_OP = torch.ops.cuequivariance.trimul_sm107_inference.default  # bound at import


def trimul_sm107_inference(
    x: torch.Tensor,
    mask: Optional[torch.Tensor],
    norm_in_weight: torch.Tensor,
    norm_in_bias: Optional[torch.Tensor],
    p_in_weight: torch.Tensor,
    p_in_bias: Optional[torch.Tensor],
    g_in_weight: torch.Tensor,
    g_in_bias: Optional[torch.Tensor],
    norm_out_weight: torch.Tensor,
    norm_out_bias: Optional[torch.Tensor],
    p_out_weight: torch.Tensor,
    p_out_bias: Optional[torch.Tensor],
    g_out_weight: torch.Tensor,
    g_out_bias: Optional[torch.Tensor],
    direction: str,
    eps: float,
) -> torch.Tensor:
    """The complete no-grad TriMul forward of ``x`` through the sm107 library, ``[B, N, N, C]`` bf16.

    Direct callers must satisfy :func:`route_supported`; unsupported inputs fail closed instead
    of entering the physical kernels.
    """
    return _OP(
        x,
        mask,
        norm_in_weight,
        norm_in_bias,
        p_in_weight,
        p_in_bias,
        g_in_weight,
        g_in_bias,
        norm_out_weight,
        norm_out_bias,
        p_out_weight,
        p_out_bias,
        g_out_weight,
        g_out_bias,
        direction,
        eps,
    )


__all__ = [
    "BackendSelection",
    "CellVerdict",
    "LaunchRecord",
    "PreLaunchError",
    "RouteVerdict",
    "backend_from_knob",
    "backend_selection",
    "bias_state",
    "cell_admission",
    "cell_supported",
    "extension_available",
    "extension_available_uncached",
    "knob_value",
    "launch_census",
    "mask_admitted",
    "mask_violation",
    "production_widths",
    "recoverable_preparation_error",
    "route_supported",
    "route_verdict",
    "sm107_device",
    "trimul_sm107_inference",
    "warm",
    "workspace_elements",
]
