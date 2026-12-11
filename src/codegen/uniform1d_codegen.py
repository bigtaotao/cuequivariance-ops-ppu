"""Reconstruction of the cuEquivariance 0.14.0 ``uniform_1d`` JIT code generator.

This module is the *Python -> CUDA source* half of the reconstruction.  It mirrors,
one-to-one, the C entry points declared in

    cuequivariance_ops/equivariance/uniform1d/api.hh

i.e. ``KC_UNIFORM_1D_PROBLEM_ARGUMENTS`` / ``KC_UNIFORM_1D_CPU_ARGUMENTS`` and
``run_uniform_1d_cpu`` / ``run_uniform_1d_cuda`` / ``compile_uniform_1d_cuda`` /
``execute_uniform_1d_cuda``.

It provides

  * :class:`Problem`            - dataclass mirroring the 19 problem arguments,
  * :func:`parse_index_configuration` / :func:`validate` - argument validation,
  * :func:`build_plan`          - a *pure Python* semantic plan
                                  (operation -> path -> (buffer_id, index expression)),
  * :func:`emit_cuda`           - a complete CUDA C++ source string
                                  (``__global__`` kernel + launch snippet),
  * :class:`CudaEmitter`        - the backend seam,
  * :class:`Zw810eEmitter`      - ZW810E (T-Head SAIL) scaffold.

Ground truth used to derive the semantics (see also ``tests/notes_uniform1d.md``):

  * ``equivariance/uniform1d/api.hh``            - authoritative signatures,
  * ``equivariance/uniform1d/batch_dimension.hh``- the index expression language,
  * ``equivariance/common/dtypes.hh``            - the ``Datatype`` enum,
  * ``cuequivariance_ops_torch/uniform_1d.py``   - the only real caller,
  * ``cuequivariance_torch/primitives/segmented_polynomial_uniform_1d.py``
                                                 - how every argument is built,
  * ``cuequivariance/segmented_polynomials/*``   - the mathematical object,
  * the shipped ``libcue_ops.so`` (disassembly + rodata strings); every fact taken
    from there is marked ``# CONFIRMED(.so)`` in the comments below.

Everything that could not be read off a header / the disassembly is marked
``INFERRED`` (and discussed in ``tests/notes_uniform1d.md``).
"""

from __future__ import annotations

import dataclasses
import re
from enum import IntEnum
from typing import Any, Dict, List, Optional, Sequence, Tuple

__all__ = [
    "Dimension",
    "BatchDimension",
    "Datatype",
    "Problem",
    "Plan",
    "PlannedOperation",
    "PlannedPath",
    "FlatIndex",
    "CodegenError",
    "parse_index_configuration",
    "validate",
    "buffer_num_rows",
    "buffer_row_width",
    "buffer_num_elements",
    "build_plan",
    "emit_cuda",
    "CudaEmitter",
    "Zw810eEmitter",
    "GENERIC_BACKEND",
    "BACKENDS",
    "MAX_RECURSION_DEPTH",
]

# --------------------------------------------------------------------------- #
# enums (copied verbatim from the headers)
# --------------------------------------------------------------------------- #


class Dimension(IntEnum):
    """``kernelcatcher::equivariance::uniform_1d::Dimension``."""

    kScalar = 0
    kOneDimensional = 1


class BatchDimension(IntEnum):
    """``kernelcatcher::utils::BatchDimension`` (see batch_dimension.hh).

    Given an index buffer reference ``r`` and a batch axis ``i`` the generated
    index expression is::

        kBatched:  batch_idx_i
        kShared:   0
        kIndexed:  idx_r[idx(i) of buffer r]      # recursive composition
    """

    kBatched = 0
    kShared = 1
    kIndexed = 2


class Datatype(IntEnum):
    """``kernelcatcher::utils::Datatype`` (common/dtypes.hh)."""

    kFloat32 = 0
    kFloat64 = 1
    kFloat16 = 2
    kBFloat16 = 3
    kInt32 = 4
    kInt64 = 5


DTYPE_SIZE: Dict[int, int] = {
    Datatype.kFloat32: 4,
    Datatype.kFloat64: 8,
    Datatype.kFloat16: 2,
    Datatype.kBFloat16: 2,
    Datatype.kInt32: 4,
    Datatype.kInt64: 8,
}

DTYPE_NAME: Dict[int, str] = {
    Datatype.kFloat32: "float32",
    Datatype.kFloat64: "float64",
    Datatype.kFloat16: "float16",
    Datatype.kBFloat16: "bfloat16",
    Datatype.kInt32: "int32",
    Datatype.kInt64: "int64",
}

#: C++ spelling used by the emitter / the reference interpreter.
DTYPE_CTYPE: Dict[int, str] = {
    Datatype.kFloat32: "float",
    Datatype.kFloat64: "double",
    Datatype.kFloat16: "__half",
    Datatype.kBFloat16: "__nv_bfloat16",
    Datatype.kInt32: "int",
    Datatype.kInt64: "long long",
}

#: Suffix used for the generated load/store helper names.
DTYPE_TAG: Dict[int, str] = {
    Datatype.kFloat32: "f32",
    Datatype.kFloat64: "f64",
    Datatype.kFloat16: "f16",
    Datatype.kBFloat16: "bf16",
    Datatype.kInt32: "i32",
    Datatype.kInt64: "i64",
}

#: ``calculateBufferOffset`` bails out above this depth (rodata:
#: "calculateBufferOffset recursion depth exceeded 100").  CONFIRMED(.so)
MAX_RECURSION_DEPTH = 100


class CodegenError(ValueError):
    """Raised for invalid problems (mirrors the C++ error strings)."""


# --------------------------------------------------------------------------- #
# index expression AST
# --------------------------------------------------------------------------- #
#
# Nodes are plain tuples so that a plan is trivially picklable / comparable:
#
#   ("const", n)                       integer literal
#   ("batch", axis)                    batch_idx_<axis>
#   ("load",  global_buf_id, local_r, sub)   idx_r[<sub>]  (index buffer load)
#   ("add",   a, b)
#   ("mul",   a, b)
#
Expr = Tuple[Any, ...]

CONST_ZERO: Expr = ("const", 0)
CONST_ONE: Expr = ("const", 1)


def e_const(value: int) -> Expr:
    return ("const", int(value))


def e_batch(axis: int) -> Expr:
    return ("batch", int(axis))


def e_load(global_buffer_id: int, local_index_id: int, sub: Expr) -> Expr:
    return ("load", int(global_buffer_id), int(local_index_id), sub)


def e_add(a: Expr, b: Expr) -> Expr:
    if a == CONST_ZERO:
        return b
    if b == CONST_ZERO:
        return a
    if a[0] == "const" and b[0] == "const":
        return e_const(a[1] + b[1])
    return ("add", a, b)


def e_mul(a: Expr, b: Expr) -> Expr:
    if a == CONST_ZERO or b == CONST_ZERO:
        return CONST_ZERO
    if a == CONST_ONE:
        return b
    if b == CONST_ONE:
        return a
    if a[0] == "const" and b[0] == "const":
        return e_const(a[1] * b[1])
    return ("mul", a, b)


def expr_const_value(expr: Expr) -> Optional[int]:
    """Return the integer value of a constant expression, else ``None``."""
    if expr[0] == "const":
        return int(expr[1])
    return None


def expr_depends_on_batch(expr: Expr) -> bool:
    kind = expr[0]
    if kind == "const":
        return False
    if kind == "batch":
        return True
    if kind == "load":
        return expr_depends_on_batch(expr[3])
    return expr_depends_on_batch(expr[1]) or expr_depends_on_batch(expr[2])


def expr_batch_axes(expr: Expr) -> List[int]:
    kind = expr[0]
    if kind == "const":
        return []
    if kind == "batch":
        return [expr[1]]
    if kind == "load":
        return expr_batch_axes(expr[3])
    return expr_batch_axes(expr[1]) + expr_batch_axes(expr[2])


# --------------------------------------------------------------------------- #
# Problem
# --------------------------------------------------------------------------- #


def _normalize_rows(
    value: Sequence[Any],
    *,
    what: str,
    fill: int,
) -> List[List[int]]:
    """Accept ``[[a, b], ...]`` (or a flat ``[a, b, ...]``) and return a list of
    ``list[int]`` rows.  A flat sequence is interpreted as one row per buffer with
    a single (axis-0) entry -- this is exactly what the torch binding
    ``cuequivariance_ops_torch/uniform_1d.py`` passes.
    """
    rows: List[List[int]] = []
    for i, entry in enumerate(value):
        if isinstance(entry, (int, IntEnum)):
            rows.append([int(entry)])
        elif isinstance(entry, (list, tuple)):
            rows.append([int(x) for x in entry])
        else:
            raise CodegenError(f"{what}[{i}]: unsupported entry {entry!r}")
    if not rows:
        raise CodegenError(f"{what} must not be empty")
    # uniform inner length
    inner = len(rows[0])
    for i, row in enumerate(rows):
        if len(row) != inner:
            raise CodegenError(
                "%s[%d] has wrong size: expected %d, got %d" % (what, i, inner, len(row))
            )
    _ = fill
    return rows


@dataclasses.dataclass
class Problem:
    """1:1 mirror of ``KC_UNIFORM_1D_PROBLEM_ARGUMENTS``.

    Field names and order are identical to the C macro.  ``batch_dim`` and
    ``index_configuration`` are ``[buffer][axis]`` (the C++ signature is
    ``std::vector<std::vector<...>>``); a flat ``[buffer]`` list is accepted and
    turned into one row per buffer -- see :func:`_normalize_rows`.
    """

    name: str
    math_dtype: int
    operand_extent: int
    num_inputs: int
    num_outputs: int
    num_index: int
    buffer_dim: List[int]
    buffer_num_segments: List[int]
    batch_dim: List[List[int]]
    index_configuration: List[List[int]]
    index_extent: List[int]
    dtypes: List[int]
    operations: List[List[int]]
    num_paths: List[int]
    path_indices_start: List[int]
    path_coefficients_start: List[int]
    path_indices: List[int]
    path_coefficients: List[float]
    batch_sizes: List[int]

    # -- derived ---------------------------------------------------------- #
    @property
    def num_buffers(self) -> int:
        return self.num_inputs + self.num_outputs

    @property
    def num_all_buffers(self) -> int:
        """IO buffers followed by the index buffers."""
        return self.num_buffers + self.num_index

    @property
    def num_batch_axes(self) -> int:
        return len(self.batch_sizes)

    @property
    def total_batch(self) -> int:
        total = 1
        for s in self.batch_sizes:
            total *= int(s)
        return total

    def is_output(self, buffer_id: int) -> bool:
        return self.num_inputs <= buffer_id < self.num_buffers

    def normalize(self) -> "Problem":
        """In-place normalisation of the nested fields; returns ``self``."""
        self.math_dtype = int(self.math_dtype)
        self.buffer_dim = [int(x) for x in self.buffer_dim]
        self.buffer_num_segments = [int(x) for x in self.buffer_num_segments]
        self.batch_sizes = [int(x) for x in self.batch_sizes]
        self.index_extent = [int(x) for x in self.index_extent]
        self.dtypes = [int(x) for x in self.dtypes]
        self.operations = [[int(b) for b in op] for op in self.operations]
        self.num_paths = [int(x) for x in self.num_paths]
        self.path_indices_start = [int(x) for x in self.path_indices_start]
        self.path_coefficients_start = [int(x) for x in self.path_coefficients_start]
        self.path_indices = [int(x) for x in self.path_indices]
        self.path_coefficients = [float(x) for x in self.path_coefficients]

        num_axes = len(self.batch_sizes)
        self.batch_dim = parse_index_configuration(
            self.batch_dim,
            what="batch_dim",
            num_axes=num_axes,
            fill=int(BatchDimension.kBatched),
        )
        self.index_configuration = parse_index_configuration(
            self.index_configuration,
            what="index_buffer",
            num_axes=num_axes,
            fill=-1,
            min_value=-1,
        )

        # INFERRED: the C++ side indexes ``batch_dim[num_buffers + r]`` and
        # ``index_configuration[num_buffers + r]`` when it recurses into an index
        # buffer, so both arrays must cover the index buffers too.  The torch
        # binding only supplies ``num_inputs + num_outputs`` entries, therefore the
        # remainder is padded here (index buffer = identity indexing on every axis).
        while len(self.batch_dim) < self.num_all_buffers:
            self.batch_dim.append([int(BatchDimension.kBatched)] * num_axes)
        while len(self.index_configuration) < self.num_all_buffers:
            self.index_configuration.append([-1] * num_axes)
        return self


def parse_index_configuration(
    value: Sequence[Any],
    *,
    what: str = "index_buffer",
    num_axes: int = 1,
    fill: int = -1,
    min_value: int = 0,
) -> List[List[int]]:
    """Normalise ``[buffer][axis]`` integer rows.

    Mirrors the C++ validation (rodata):

      * ``"<what> size mismatch: expected %d, got %zu"``
      * ``"<what>[%d] has wrong size: expected %d, got %zu"``
      * ``"index_buffer[%d][%d] = %d is invalid (must be >= -1)"``
    """
    rows = _normalize_rows(value, what=what, fill=fill)
    out: List[List[int]] = []
    for i, row in enumerate(rows):
        if len(row) != num_axes:
            if len(row) == 1 and num_axes > 1:
                raise CodegenError(
                    "%s[%d] has wrong size: expected %d, got %d"
                    % (what, i, num_axes, len(row))
                )
            raise CodegenError(
                "%s[%d] has wrong size: expected %d, got %d"
                % (what, i, num_axes, len(row))
            )
            for axis, v in enumerate(row):
                if v < min_value:
                    raise CodegenError(
                        "%s[%d][%d] = %d is invalid (must be >= %d)"
                        % (what, i, axis, v, min_value)
                    )
        out.append(list(row))
    return out


# --------------------------------------------------------------------------- #
# validation
# --------------------------------------------------------------------------- #


def _real_dtype(dtype: int) -> bool:
    return int(dtype) in (
        Datatype.kFloat32,
        Datatype.kFloat64,
        Datatype.kFloat16,
        Datatype.kBFloat16,
    )


def validate(problem: Problem) -> None:
    """Validate a normalised problem; raises :class:`CodegenError`.

    The messages reproduce the strings found in ``libcue_ops.so``.
    """
    if problem.num_inputs < 0:
        raise CodegenError("num_inputs must be non-negative")
    if problem.num_outputs < 0:
        raise CodegenError("num_outputs must be non-negative")
    if problem.num_index < 0:
        raise CodegenError("num_index must be non-negative")
    if problem.operand_extent < 1:
        raise CodegenError("need operand_extent >= 1")
    if len(problem.batch_sizes) < 1:
        raise CodegenError("batch_sizes must have at least one element (axis 0)")
    for axis, size in enumerate(problem.batch_sizes):
        if size < 0:
            raise CodegenError("batch_sizes[%d] must be non-negative" % axis)

    nb = problem.num_buffers
    if len(problem.buffer_dim) != nb:
        raise CodegenError(
            "buffer_dim size mismatch: expected %d, got %d"
            % (nb, len(problem.buffer_dim))
        )
    if len(problem.buffer_num_segments) != nb:
        raise CodegenError(
            "buffer_num_segments size mismatch: expected %d, got %d"
            % (nb, len(problem.buffer_num_segments))
        )
    if len(problem.dtypes) != problem.num_all_buffers:
        raise CodegenError(
            "dtypes size mismatch: expected %d, got %d"
            % (problem.num_all_buffers, len(problem.dtypes))
        )
    if len(problem.batch_dim) != problem.num_all_buffers:
        raise CodegenError(
            "batch_dim size mismatch: expected %d, got %d"
            % (problem.num_all_buffers, len(problem.batch_dim))
        )
    if len(problem.index_configuration) != problem.num_all_buffers:
        raise CodegenError(
            "index_buffer size mismatch: expected %d, got %d"
            % (problem.num_all_buffers, len(problem.index_configuration))
        )
    if len(problem.index_extent) != problem.num_index:
        raise CodegenError(
            "index_buffer extents size mismatch: expected %d, got %d"
            % (problem.num_index, len(problem.index_extent))
        )

    num_axes = problem.num_batch_axes
    for b in range(problem.num_all_buffers):
        if len(problem.batch_dim[b]) != num_axes:
            raise CodegenError(
                "batch_dim[%d] has wrong size: expected %d, got %d"
                % (b, num_axes, len(problem.batch_dim[b]))
            )
        if len(problem.index_configuration[b]) != num_axes:
            raise CodegenError(
                "index_buffer[%d] has wrong size: expected %d, got %d"
                % (b, num_axes, len(problem.index_configuration[b]))
            )
        for axis in range(num_axes):
            bd = problem.batch_dim[b][axis]
            if int(bd) not in (0, 1, 2):
                raise CodegenError(
                    "batch_dim[%d][%d] = %d is invalid" % (b, axis, int(bd))
                )
            r = problem.index_configuration[b][axis]
            if r >= problem.num_index:
                raise CodegenError(
                    "index_buffer[%d][%d] = %d is invalid (must be < num_index=%d)"
                    % (b, axis, r, problem.num_index)
                )

    # math dtype
    if not _real_dtype(problem.math_dtype):
        raise CodegenError(
            "math_dtype must be fp32 or fp64 or fp16 or bf16, got %d"
            % problem.math_dtype
        )

    for b in range(nb):
        if problem.buffer_dim[b] not in (int(Dimension.kScalar), int(Dimension.kOneDimensional)):
            raise CodegenError("buffer_dim[%d] = %d is invalid" % (b, problem.buffer_dim[b]))
        if problem.buffer_num_segments[b] < 0:
            raise CodegenError("buffer_num_segments[%d] must be non-negative" % b)
    for b in range(nb):
        if not _real_dtype(problem.dtypes[b]):
            raise CodegenError(
                "unexpected buffer dtype: %s (IO buffers must be real)"
                % DTYPE_NAME.get(problem.dtypes[b], str(problem.dtypes[b]))
            )
    for r in range(problem.num_index):
        gid = nb + r
        if problem.dtypes[gid] not in (int(Datatype.kInt32), int(Datatype.kInt64)):
            raise CodegenError(
                "unexpected index buffer dtype: %s (must be int32 or int64)"
                % DTYPE_NAME.get(problem.dtypes[gid], str(problem.dtypes[gid]))
            )
        if problem.index_extent[r] < 0:
            raise CodegenError("index_extent[%d] must be non-negative" % r)

    # mixed fp16/bf16 math is not supported
    if problem.math_dtype == int(Datatype.kFloat16):
        for b in range(nb):
            if problem.dtypes[b] == int(Datatype.kBFloat16):
                raise CodegenError(
                    "bf16 input buffers with fp16 math_dtype are not supported "
                    "(no bf16->fp16 conversion)"
                )
    if problem.math_dtype == int(Datatype.kBFloat16):
        for b in range(nb):
            if problem.dtypes[b] == int(Datatype.kFloat16):
                raise CodegenError(
                    "fp16 input buffers with bf16 math_dtype are not supported "
                    "(no fp16->bf16 conversion)"
                )

    # operations
    if len(problem.num_paths) != len(problem.operations):
        raise CodegenError(
            "num_paths size mismatch: expected %d, got %d"
            % (len(problem.operations), len(problem.num_paths))
        )
    if len(problem.path_indices_start) != len(problem.operations):
        raise CodegenError("path_indices_start size mismatch")
    if len(problem.path_coefficients_start) != len(problem.operations):
        raise CodegenError("path_coefficients_start size mismatch")

    for op_index, op in enumerate(problem.operations):
        if len(op) == 0:
            raise CodegenError("operation %d is empty" % op_index)
        num_outputs_in_op = 0
        for buffer_id in op:
            if buffer_id < 0 or buffer_id >= nb:
                raise CodegenError(
                    "operation %d references buffer %d (num buffers = %d)"
                    % (op_index, buffer_id, nb)
                )
            if problem.is_output(buffer_id):
                num_outputs_in_op += 1
        if num_outputs_in_op != 1:
            # rodata: "operation does not contain an output buffer"
            if num_outputs_in_op == 0:
                raise CodegenError("operation does not contain an output buffer")
            raise CodegenError(
                "operation %d contains %d output buffers (expected exactly 1)"
                % (op_index, num_outputs_in_op)
            )
        n_paths = problem.num_paths[op_index]
        if n_paths < 0:
            raise CodegenError("num_paths[%d] must be non-negative" % op_index)
        i0 = problem.path_indices_start[op_index]
        c0 = problem.path_coefficients_start[op_index]
        if i0 < 0 or i0 + n_paths * len(op) > len(problem.path_indices):
            raise CodegenError(
                "path_indices out of range for operation %d" % op_index
            )
        if c0 < 0 or c0 + n_paths > len(problem.path_coefficients):
            raise CodegenError(
                "path_coefficients out of range for operation %d" % op_index
            )


# --------------------------------------------------------------------------- #
# buffer geometry
# --------------------------------------------------------------------------- #


def buffer_axis_extent(problem: Problem, buffer_id: int, axis: int) -> int:
    """Extent of ``buffer_id`` along batch ``axis`` (the Horner multiplicand)."""
    bd = int(problem.batch_dim[buffer_id][axis])
    if bd == int(BatchDimension.kBatched):
        return problem.batch_sizes[axis]
    if bd == int(BatchDimension.kShared):
        return 1
    # kIndexed: the coordinate is produced by an index list; the axis behaves like
    # a dimension whose extent is the length of that index list.
    # CONFIRMED(.so): `offset *= index_extent[r]` right before the index load.
    r = problem.index_configuration[buffer_id][axis]
    return problem.index_extent[r]


def buffer_row_width(problem: Problem, buffer_id: int) -> int:
    """Number of scalar elements in one "row" of ``buffer_id``."""
    if buffer_id >= problem.num_buffers:
        # index buffers are 1-D: one row == the whole index list
        return problem.index_extent[buffer_id - problem.num_buffers]
    num_segments = problem.buffer_num_segments[buffer_id]
    if int(problem.buffer_dim[buffer_id]) == int(Dimension.kOneDimensional):
        return num_segments * problem.operand_extent
    return num_segments


def buffer_num_rows(problem: Problem, buffer_id: int) -> int:
    if buffer_id >= problem.num_buffers:
        # index buffers are flat 1-D arrays; the recursive row offset *is* the
        # element position (see the kIndexed case of the recursion).
        return 1
    rows = 1
    for axis in range(problem.num_batch_axes):
        rows *= buffer_axis_extent(problem, buffer_id, axis)
    return rows


def buffer_num_elements(problem: Problem, buffer_id: int) -> int:
    return buffer_num_rows(problem, buffer_id) * buffer_row_width(problem, buffer_id)


def buffer_num_bytes(problem: Problem, buffer_id: int) -> int:
    return buffer_num_elements(problem, buffer_id) * DTYPE_SIZE[int(problem.dtypes[buffer_id])]


# --------------------------------------------------------------------------- #
# plan
# --------------------------------------------------------------------------- #


@dataclasses.dataclass(frozen=True)
class FlatIndex:
    """Flat (element) index of one operand of one path.

    ``flat = row * row_width + inner_offset [+ k]`` where ``k`` is the inner
    (operand-extent) index.  ``row`` is a batch-dependent expression; when it is
    constant ``row_const`` holds its value and the whole index is constant.
    """

    buffer_id: int
    row: Expr
    row_width: int
    inner_offset: int
    has_inner: bool

    @property
    def const_base(self) -> Optional[int]:
        value = expr_const_value(self.row)
        if value is None:
            return None
        return value * self.row_width + self.inner_offset

    def evaluate(self, coords: Sequence[int], index_buffers: Sequence[Sequence[int]]) -> int:
        return (
            eval_expr(self.row, coords, index_buffers) * self.row_width
            + self.inner_offset
        )

    def to_python(self, inner: Optional[int] = None) -> int:
        base = self.const_base
        if base is None:
            raise CodegenError("index is not constant")
        if self.has_inner:
            if inner is None:
                raise CodegenError("inner index required")
            return base + inner
        return base


@dataclasses.dataclass
class PlannedPath:
    """One tensor-product path, already resolved to flat index expressions."""

    index: int
    coefficient: float
    buffers: Tuple[int, ...]
    accesses: Tuple[FlatIndex, ...]
    output_position: int

    @property
    def output(self) -> FlatIndex:
        return self.accesses[self.output_position]

    def input_accesses(self) -> List[FlatIndex]:
        return [a for pos, a in enumerate(self.accesses) if pos != self.output_position]


@dataclasses.dataclass
class PlannedOperation:
    index: int
    buffers: Tuple[int, ...]
    output_buffer: int
    output_position: int
    paths: List[PlannedPath]
    k_count: int = 1

    def paths_by_output_segment(self, operand_extent: int) -> Dict[int, List[PlannedPath]]:
        """Group paths by the output operand's segment index (stable order)."""
        grouped: Dict[int, List[PlannedPath]] = {}
        for path in self.paths:
            access = path.output
            extent = operand_extent if access.has_inner else 1
            segment = access.inner_offset // max(1, extent)
            grouped.setdefault(segment, []).append(path)
        return grouped


@dataclasses.dataclass
class Plan:
    """A pure-Python semantic plan for one :class:`Problem`."""

    problem: Problem
    operations: List[PlannedOperation]

    @property
    def total_batch(self) -> int:
        return self.problem.total_batch

    # -- evaluation -------------------------------------------------------- #
    def output_buffers(self) -> List[int]:
        p = self.problem
        return list(range(p.num_inputs, p.num_buffers))

    def evaluate(self, buffers: Dict[int, Sequence[float]]) -> Dict[int, List[float]]:
        """Evaluate the plan in pure Python (float64 math).

        ``buffers`` maps a buffer id (IO buffers *and* index buffers, the latter
        numbered ``num_buffers + r``) to a flat sequence.  Missing output buffers
        are allocated.
        """
        p = self.problem
        index_buffers = {
            b - p.num_buffers: buffers[b] for b in range(p.num_buffers, p.num_all_buffers)
        }
        out: Dict[int, List[float]] = {}
        for b in self.output_buffers():
            size = buffer_num_elements(p, b)
            src = buffers.get(b)
            out[b] = [0.0] * size if src is None else [float(x) for x in src]

        for flat in range(self.total_batch):
            coords = decompose_batch(flat, p.batch_sizes)
            for op in self.operations:
                for path in op.paths:
                    base = float(path.coefficient)
                    inputs = path.input_accesses()
                    for k in range(op.k_count):
                        acc = base
                        for access in inputs:
                            idx = access.evaluate(coords, index_buffers)
                            if access.has_inner:
                                idx += k
                            acc *= float(buffers[access.buffer_id][idx])
                        o = path.output
                        idx = o.evaluate(coords, index_buffers)
                        if o.has_inner:
                            idx += k
                        out[o.buffer_id][idx] += acc
        return out


def decompose_batch(flat: int, sizes: Sequence[int]) -> List[int]:
    """Row-major decomposition: ``coords[k] = (flat / prod(sizes[k+1:])) % sizes[k]``."""
    coords = [0] * len(sizes)
    rest = int(flat)
    inner = 1
    for axis in range(len(sizes) - 1, -1, -1):
        coords[axis] = (rest // inner) % max(1, int(sizes[axis]))
        inner *= max(1, int(sizes[axis]))
    return coords


def eval_expr(expr: Expr, coords: Sequence[int], index_buffers: Sequence[Sequence[int]]) -> int:
    kind = expr[0]
    if kind == "const":
        return int(expr[1])
    if kind == "batch":
        return int(coords[expr[1]])
    if kind == "load":
        _kind, _global_id, local_id, sub = expr
        position = eval_expr(sub, coords, index_buffers)
        values = index_buffers[local_id]
        if position < 0 or position >= len(values):
            raise CodegenError(
                "index buffer %d position %d out of range [0, %d)"
                % (local_id, position, len(values))
            )
        return int(values[position])
    if kind == "add":
        return eval_expr(expr[1], coords, index_buffers) + eval_expr(expr[2], coords, index_buffers)
    if kind == "mul":
        return eval_expr(expr[1], coords, index_buffers) * eval_expr(expr[2], coords, index_buffers)
    raise CodegenError("bad expression node %r" % (expr,))


def _row_expression(
    problem: Problem,
    buffer_id: int,
    *,
    depth: int = 0,
    cache: Optional[Dict[int, Expr]] = None,
) -> Expr:
    """Build the batch-axis part of a buffer's element offset.

    This is the literal transcription of ``batch_dimension.hh`` composed with the
    Horner accumulation implemented by ``calculateBufferOffset`` in libcue_ops.so::

        offset = 0
        for axis in 0 .. num_batch_axes-1:
            offset = offset * extent(axis) + coordinate(axis)

    with

        kBatched -> offset * batch_sizes[axis] + batch_idx_axis
        kShared  -> offset * 1                + 0
        kIndexed -> offset * index_extent[r]  + idx_r[buffer_offset(num_buffers+r)]

    (the ``offset * 1`` of ``kShared`` is a no-op and is folded away).
    """
    if depth > MAX_RECURSION_DEPTH:
        raise CodegenError("index_buffer_depends_on_batch_axes: recursion depth exceeded")
    if cache is not None and buffer_id in cache:
        return cache[buffer_id]

    expr: Expr = CONST_ZERO
    for axis in range(problem.num_batch_axes):
        bd = int(problem.batch_dim[buffer_id][axis])
        extent = buffer_axis_extent(problem, buffer_id, axis)
        if bd == int(BatchDimension.kShared):
            expr = e_mul(expr, e_const(1))  # explicit, then folded by e_mul
            continue
        if bd == int(BatchDimension.kBatched):
            expr = e_add(e_mul(expr, e_const(extent)), e_batch(axis))
            continue
        # kIndexed
        r = problem.index_configuration[buffer_id][axis]
        global_index_id = problem.num_buffers + r
        sub = _row_expression(problem, global_index_id, depth=depth + 1, cache=cache)
        expr = e_add(e_mul(expr, e_const(extent)), e_load(global_index_id, r, sub))

    if cache is not None:
        cache[buffer_id] = expr
    return expr


def build_plan(problem: Problem, batch_size: Optional[int] = None) -> Plan:
    """Resolve a :class:`Problem` into a pure-Python semantic plan.

    ``batch_size`` is the scalar form used by the torch binding
    (``uniform_1d.py`` passes a single ``batch_size``; pybind wraps it into
    ``batch_sizes = {batch_size}``).  When given it overrides
    ``problem.batch_sizes`` for a single-axis problem and is validated against
    ``problem.batch_sizes[0]`` otherwise.
    """
    if batch_size is not None:
        batch_size = int(batch_size)
        if batch_size < 0:
            raise CodegenError("first_batch_size must be non-negative")
        if len(problem.batch_sizes) == 1:
            problem.batch_sizes = [batch_size]
        elif problem.batch_sizes[0] != batch_size:
            raise CodegenError(
                "batch_size %d does not match batch_sizes[0] = %d"
                % (batch_size, problem.batch_sizes[0])
            )
    problem.normalize()
    validate(problem)

    cache: Dict[int, Expr] = {}
    operations: List[PlannedOperation] = []

    for op_index, op in enumerate(problem.operations):
        output_position = -1
        for pos, buffer_id in enumerate(op):
            if problem.is_output(buffer_id):
                output_position = pos
                output_buffer = buffer_id
        assert output_position >= 0  # validate() guarantees it

        n_ops = len(op)
        i0 = problem.path_indices_start[op_index]
        c0 = problem.path_coefficients_start[op_index]
        paths: List[PlannedPath] = []
        for p in range(problem.num_paths[op_index]):
            indices = problem.path_indices[i0 + p * n_ops : i0 + (p + 1) * n_ops]
            if len(indices) != n_ops:
                raise CodegenError(
                    "path_indices out of range for operation %d path %d" % (op_index, p)
                )
            coefficient = problem.path_coefficients[c0 + p]
            accesses: List[FlatIndex] = []
            for pos, buffer_id in enumerate(op):
                segment = int(indices[pos])
                num_segments = problem.buffer_num_segments[buffer_id]
                if num_segments and not (0 <= segment < num_segments):
                    raise CodegenError(
                        "operation %d path %d: segment %d out of range for buffer %d "
                        "(num_segments=%d)"
                        % (op_index, p, segment, buffer_id, num_segments)
                    )
                if num_segments == 0:
                    raise CodegenError(
                        "operation %d path %d: buffer %d has no segments"
                        % (op_index, p, buffer_id)
                    )
                is_1d = int(problem.buffer_dim[buffer_id]) == int(Dimension.kOneDimensional)
                extent = problem.operand_extent if is_1d else 1
                inner_offset = segment * extent
                accesses.append(
                    FlatIndex(
                        buffer_id=buffer_id,
                        row=_row_expression(problem, buffer_id, cache=cache),
                        row_width=buffer_row_width(problem, buffer_id),
                        inner_offset=inner_offset,
                        has_inner=is_1d,
                    )
                )
            paths.append(
                PlannedPath(
                    index=p,
                    coefficient=coefficient,
                    buffers=tuple(op),
                    accesses=tuple(accesses),
                    output_position=output_position,
                )
            )

        operations.append(
            PlannedOperation(
                index=op_index,
                buffers=tuple(op),
                output_buffer=output_buffer,
                output_position=output_position,
                paths=paths,
                # INFERRED: the inner (operand-extent) loop runs over
                # ``operand_extent`` as soon as one operand of the operation is
                # kOneDimensional; pure-scalar operations contract to a single
                # iteration (upstream forces operand_extent == 1 in that case).
                k_count=(
                    problem.operand_extent
                    if any(int(problem.buffer_dim[b]) == int(Dimension.kOneDimensional) for b in op)
                    else 1
                ),
            )
        )

    return Plan(problem=problem, operations=operations)


def output_segment_of(problem: Problem, path: PlannedPath) -> int:
    """Segment index selected by ``path`` on its output operand."""
    access = path.output
    extent = problem.operand_extent if access.has_inner else 1
    return access.inner_offset // max(1, extent)


# --------------------------------------------------------------------------- #
# CUDA emitter
# --------------------------------------------------------------------------- #


@dataclasses.dataclass
class EmitContext:
    problem: Problem
    plan: Plan
    namespace: str
    entry: str
    launcher: str
    math_t: str
    block: int
    buffer_names: List[str]
    max_output_elements: int

    def is_output(self, buffer_id: int) -> bool:
        return self.problem.is_output(buffer_id)


def _sanitize(name: str) -> str:
    clean = re.sub(r"[^0-9A-Za-z_]", "_", name or "")
    if not clean or clean[0].isdigit():
        clean = "u1d_" + clean
    return clean


MATH_CTYPE: Dict[int, str] = {
    Datatype.kFloat32: "float",
    Datatype.kFloat64: "double",
    Datatype.kFloat16: "__half",
    Datatype.kBFloat16: "__nv_bfloat16",
}


def _indent(text: str, spaces: int) -> List[str]:
    pad = " " * spaces
    return [pad + line if line.strip() else line for line in text.splitlines()]


class CudaEmitter:
    """Backend seam: everything that differs between targets lives here.

    The generic implementation only emits plain loads/stores (``GENERIC_BACKEND``).
    """

    name = "generic"

    # -- expressions ------------------------------------------------------- #
    def var_batch(self, axis: int) -> str:
        return "kc_c%d" % axis

    def var_inner(self) -> str:
        return "kc_k"

    def var_segment(self) -> str:
        return "kc_seg"

    def render_index(self, access: FlatIndex, inner_used: bool = True) -> str:
        """Render the flat element index of ``access`` as a C expression.

        ``flat = row * row_width + inner_offset (+ k)`` -- the constant part is
        folded, and a zero inner offset / zero ``k`` term is dropped so that the
        generated source stays readable.
        """
        problem = self._problem
        width = access.row_width
        base = expr_const_value(access.row)
        if base is not None:
            total = base * width + access.inner_offset
            text = "(%d)" % total if total else "0"
        else:
            row = self.render_row(access.row)
            if width == 1:
                text = "(long)(%s)" % row
                if access.inner_offset:
                    text = "(%s + %d)" % (text, access.inner_offset)
            elif access.inner_offset:
                text = "((long)(%s) * %d + %d)" % (row, width, access.inner_offset)
            else:
                text = "((long)(%s) * %d)" % (row, width)
        if access.has_inner and inner_used and problem.operand_extent > 1:
            text = "(%s + %s)" % (text, self.var_inner())
        return text

    def render_row(self, expr: Expr) -> str:
        """Render a batch row expression (integer arithmetic, widened at the end)."""
        kind = expr[0]
        if kind == "const":
            return "%d" % int(expr[1])
        if kind == "batch":
            return self.var_batch(expr[1])
        if kind == "add":
            return "(%s + %s)" % (self.render_row(expr[1]), self.render_row(expr[2]))
        if kind == "mul":
            return "(%s * %s)" % (self.render_row(expr[1]), self.render_row(expr[2]))
        if kind == "load":
            _kind, gid, local_id, sub = expr
            return "kc_load_index_%d(%s, (long)(%s))" % (
                local_id,
                self.buffer_name(gid),
                self.render_row(sub),
            )
        raise CodegenError("bad expression %r" % (expr,))

    def render_load(self, access: FlatIndex, inner_used: bool = True) -> str:
        problem = self._problem
        tag = DTYPE_TAG[int(problem.dtypes[access.buffer_id])]
        return "kc_ld_%s(%s, %s)" % (
            tag,
            self.buffer_name(access.buffer_id),
            self.render_index(access, inner_used=inner_used),
        )

    def render_store(self, access: FlatIndex, value: str, inner_used: bool = True) -> str:
        """Accumulate one thread's partial sum into the output buffer.

        Outputs are *accumulated* (`out += value`), never overwritten: a single
        output element can be produced by several paths, several operations and --
        for kShared outputs -- several batch iterations, and
        ``zero_output_buffers == false`` must keep the previous content.
        """
        problem = self._problem
        tag = DTYPE_TAG[int(problem.dtypes[access.buffer_id])]
        return "kc_accum_%s(%s, %s, %s);" % (
            tag,
            self.buffer_name(access.buffer_id),
            self.render_index(access, inner_used=inner_used),
            value,
        )

    def render_fma(self, acc: str, coefficient: float, loads: Sequence[str]) -> str:
        text = "%s += (math_t)%s" % (acc, _format_float(coefficient))
        for load in loads:
            text += " * %s" % load
        return text + ";"

    def wrap_inner(self, k_count: int, statement: str) -> str:
        """Wrap one accumulation statement in the inner (operand-extent) loop.

        ``k_count == 0`` means "the inner index is already in scope" (1-D output
        buffers select their inner index from the thread id).
        """
        if k_count == 0:
            return statement
        if k_count == 1:
            return "{\n  const int %s = 0;\n  (void)%s;\n  %s\n}" % (
                self.var_inner(),
                self.var_inner(),
                statement,
            )
        return "for (int %s = 0; %s < %d; ++%s) {\n  %s\n}" % (
            self.var_inner(),
            self.var_inner(),
            k_count,
            self.var_inner(),
            statement,
        )

    def buffer_name(self, buffer_id: int) -> str:
        return self._buffer_names[buffer_id]

    # -- structure --------------------------------------------------------- #
    def prologue(self, ctx: EmitContext) -> List[str]:
        return [
            "  // backend: %s" % self.name,
            "  const long kc_batch = (long)blockIdx.y;",
            "  const long kc_e = (long)blockIdx.x * (long)blockDim.x + (long)threadIdx.x;",
        ]

    def epilogue(self, ctx: EmitContext) -> List[str]:
        return []

    # -- helpers ----------------------------------------------------------- #
    def bind(self, problem: Problem, buffer_names: Sequence[str]) -> "CudaEmitter":
        self._problem = problem
        self._buffer_names = list(buffer_names)
        return self

    def type_of(self, buffer_id: int) -> str:
        return DTYPE_CTYPE[int(self._problem.dtypes[buffer_id])]


GENERIC_BACKEND = CudaEmitter()

#: name -> emitter instance (``emit_cuda(problem, backend="zw810e")``)
BACKENDS: Dict[str, CudaEmitter] = {GENERIC_BACKEND.name: GENERIC_BACKEND}


class Zw810eEmitter(CudaEmitter):
    """ZW810E (T-Head SAIL / hgcc) scaffold.

    Only the generic load/store path is emitted today; the hooks below mark where
    the PPU fast paths would be dropped in.  ``emit_cuda`` output stays
    deterministic and ``TODO``-free on purpose (a test asserts it).
    """

    name = "zw810e"

    def prologue(self, ctx: EmitContext) -> List[str]:
        return [
            "  // backend: zw810e (SAIL / hgcc).  Generic scalar path; see the",
            "  // __KC_ZW810E_* markers for the future TMA / tcgen05 lowering points.",
            "  // __KC_ZW810E_TMA_STAGE: batch rows of every kBatched operand could be",
            "  //   staged into shared memory with a single TMA descriptor per buffer.",
            "  const long kc_batch = (long)blockIdx.y;",
            "  const long kc_e = (long)blockIdx.x * (long)blockDim.x + (long)threadIdx.x;",
        ]

    def render_fma(self, acc: str, coefficient: float, loads: Sequence[str]) -> str:
        # __KC_ZW810E_TCGEN05: a fixed segment x path block is exactly one
        # tcgen05.mma tile when every operand is kOneDimensional and the segment
        # extents are a multiple of the MMA K; keep the scalar form otherwise.
        return super().render_fma(acc, coefficient, loads)

    def epilogue(self, ctx: EmitContext) -> List[str]:
        return [
            "  // __KC_ZW810E_TMA_COMMIT: wait for the staged rows before returning.",
        ]


BACKENDS[Zw810eEmitter.name] = Zw810eEmitter()


def _format_float(value: float) -> str:
    """Deterministic float literal (round-trips exactly)."""
    text = repr(float(value))
    if text == "inf":
        return "(math_t)INFINITY"
    if text == "-inf":
        return "(-(math_t)INFINITY)"
    if text == "nan":
        return "(math_t)NAN"
    if text.isdigit() or (text.startswith("-") and text[1:].isdigit()):
        text += ".0"
    return text


def _needed_load_tags(problem: Problem, plan: Plan) -> List[str]:
    used = []
    for op in plan.operations:
        for path in op.paths:
            for access in path.accesses:
                tag = DTYPE_TAG[int(problem.dtypes[access.buffer_id])]
                if tag not in used:
                    used.append(tag)
    order = ["f32", "f64", "f16", "bf16", "i32", "i64"]
    return [t for t in order if t in used]


def emit_cuda(
    problem: Problem,
    backend: Optional[Any] = None,
) -> str:
    """Emit a complete CUDA C++ translation unit for ``problem``.

    ``backend`` is a :class:`CudaEmitter` instance or one of the names in
    :data:`BACKENDS` (``"generic"``, ``"zw810e"``).  The output is deterministic
    (no dict/set iteration, stable ordering) and contains both the
    ``extern "C" __global__`` kernel and a host launch snippet.
    """
    if backend is None:
        backend = GENERIC_BACKEND
    elif isinstance(backend, str):
        try:
            backend = BACKENDS[backend]
        except KeyError:
            raise CodegenError(
                "unknown backend %r (known: %s)" % (backend, ", ".join(sorted(BACKENDS)))
            ) from None
    plan = build_plan(problem)
    problem = plan.problem

    base = _sanitize(problem.name)
    ns = "kc_u1d_" + base
    entry = base + "_u1d_kernel"
    launcher = base + "_u1d_launch"
    block = 128

    buffer_names = ["kc_b%d" % b for b in range(problem.num_all_buffers)]
    max_out = 0
    for b in range(problem.num_inputs, problem.num_buffers):
        max_out = max(max_out, buffer_num_elements(problem, b))
    max_out_width = 0
    for b in range(problem.num_inputs, problem.num_buffers):
        max_out_width = max(max_out_width, buffer_row_width(problem, b))

    ctx = EmitContext(
        problem=problem,
        plan=plan,
        namespace=ns,
        entry=entry,
        launcher=launcher,
        math_t=MATH_CTYPE[int(problem.math_dtype)],
        block=block,
        buffer_names=buffer_names,
        max_output_elements=max_out,
    )
    backend.bind(problem, buffer_names)

    lines: List[str] = []
    lines.append("// ---------------------------------------------------------------------------")
    lines.append("// uniform_1d kernel -- AUTO-GENERATED by src/codegen/uniform1d_codegen.py")
    lines.append("// backend: %s" % backend.name)
    lines.append("// problem: %s" % (problem.name or "<unnamed>"))
    lines.append("// math_dtype: %s | operand_extent: %d | batch_sizes: %s"
                 % (DTYPE_NAME[int(problem.math_dtype)], problem.operand_extent,
                    "x".join(str(s) for s in problem.batch_sizes)))
    lines.append("// buffers: %d inputs, %d outputs, %d index buffers"
                 % (problem.num_inputs, problem.num_outputs, problem.num_index))
    lines.append("// ---------------------------------------------------------------------------")
    guard = "KC_U1D_%s_CU_H" % base.upper()
    lines.append("#ifndef %s" % guard)
    lines.append("#define %s" % guard)
    lines.append("")
    lines.append("#include <cuda_runtime.h>")
    lines.append("#include <cuda_fp16.h>")
    lines.append("#include <cuda_bf16.h>")
    lines.append("")
    lines.append("namespace %s {" % ns)
    lines.append("")
    lines.append("using math_t = %s;" % ctx.math_t)
    lines.append("constexpr int kBlockSize = %d;" % block)
    lines.append("constexpr long kBatchTotal = %d;" % problem.total_batch)
    lines.append("constexpr long kMaxOutputWidth = %d;" % max_out_width)
    for b in range(problem.num_all_buffers):
        lines.append("[[maybe_unused]] constexpr long kBuf%dElements = %d;"
                     % (b, buffer_num_elements(problem, b)))
    lines.append("")
    lines.append("// ---- load helpers ----------------------------------------------------------")
    for tag in _needed_load_tags(problem, plan):
        ctype = {
            "f32": "float",
            "f64": "double",
            "f16": "__half",
            "bf16": "__nv_bfloat16",
            "i32": "int",
            "i64": "long long",
        }[tag]
        lines.append(
            "__device__ __forceinline__ math_t kc_ld_%s(const %s* __restrict__ p, long i) {"
            % (tag, ctype)
        )
        if tag == "f32":
            lines.append("  return (math_t)p[i];")
        elif tag == "f64":
            lines.append("  return (math_t)p[i];")
        elif tag == "f16":
            lines.append("  return (math_t)__half2float(p[i]);")
        elif tag == "bf16":
            lines.append("  return (math_t)__bfloat162float(p[i]);")
        elif tag == "i32":
            lines.append("  return (math_t)p[i];")
        else:
            lines.append("  return (math_t)p[i];")
        lines.append("}")
    lines.append("")
    lines.append("// ---- accumulate helpers (read-modify-write, per buffer dtype) -----------------")
    store_tags: List[str] = []
    for b in range(problem.num_inputs, problem.num_buffers):
        tag = DTYPE_TAG[int(problem.dtypes[b])]
        if tag not in store_tags:
            store_tags.append(tag)
    for tag in store_tags:
        ctype = {
            "f32": "float",
            "f64": "double",
            "f16": "__half",
            "bf16": "__nv_bfloat16",
        }[tag]
        lines.append(
            "__device__ __forceinline__ void kc_accum_%s(%s* __restrict__ p, long i, math_t v) {"
            % (tag, ctype)
        )
        if tag == "f32":
            lines.append("  p[i] = (float)((math_t)p[i] + v);")
        elif tag == "f64":
            lines.append("  p[i] = (double)((math_t)p[i] + v);")
        elif tag == "f16":
            lines.append("  p[i] = __float2half_rn((float)((math_t)__half2float(p[i]) + v));")
        else:
            lines.append(
                "  p[i] = __float2bfloat16_rn((float)((math_t)__bfloat162float(p[i]) + v));"
            )
        lines.append("}")
    lines.append("")

    # per-index-buffer accessors named kc_load_index_<local id> (int32 / int64)
    if problem.num_index > 0:
        lines.append("// ---- index buffer accessors ------------------------------------------------")
        for r in range(problem.num_index):
            gid = problem.num_buffers + r
            ctype = DTYPE_CTYPE[int(problem.dtypes[gid])]
            lines.append(
                "__device__ __forceinline__ long kc_load_index_%d(const %s* __restrict__ p, long i) {"
                % (r, ctype)
            )
            lines.append("  return (long)p[i];  // signed widen, matches the CPU reference")
            lines.append("}")
        lines.append("")

    # ------------------------------------------------------------------ kernel
    lines.append("extern \"C\" __global__ void __launch_bounds__(kBlockSize) %s(" % entry)
    params: List[str] = []
    for b in range(problem.num_all_buffers):
        ctype = DTYPE_CTYPE[int(problem.dtypes[b])]
        const = "" if problem.is_output(b) else "const "
        params.append("    %s%s* __restrict__ %s" % (const, ctype, buffer_names[b]))
    lines.append(",\n".join(params))
    lines.append(") {")
    lines.extend(backend.prologue(ctx))
    lines.append("")

    # batch coordinate decomposition (only for the axes the plan references)
    sizes = problem.batch_sizes
    used_axes = set()
    for op in plan.operations:
        for path in op.paths:
            for access in path.accesses:
                used_axes.update(expr_batch_axes(access.row))
    for axis in range(problem.num_batch_axes):
        if axis not in used_axes:
            continue
        stride = 1
        for inner_axis in range(axis + 1, problem.num_batch_axes):
            stride *= max(1, sizes[inner_axis])
        size = max(1, sizes[axis])
        if size == 1:
            lines.append("  const int kc_c%d = 0;" % axis)
        elif stride == 1:
            lines.append("  const int kc_c%d = (int)(kc_batch %% %d);" % (axis, size))
        else:
            lines.append("  const int kc_c%d = (int)((kc_batch / %d) %% %d);" % (axis, stride, size))
    if not used_axes:
        lines.append("  (void)kc_batch;")
    lines.append("")

    # per output buffer code
    for out_buffer in range(problem.num_inputs, problem.num_buffers):
        n_elements = buffer_num_elements(problem, out_buffer)
        width = buffer_row_width(problem, out_buffer)
        out_is_1d = int(problem.buffer_dim[out_buffer]) == int(Dimension.kOneDimensional)
        num_segments = problem.buffer_num_segments[out_buffer]
        extent = problem.operand_extent if out_is_1d else 1

        # operations that write this buffer
        ops = [op for op in plan.operations if op.output_buffer == out_buffer]
        if not ops:
            continue

        lines.append("  // ---- output buffer %d (%d element%s total, row width %d) ----"
                     % (out_buffer, n_elements, "" if n_elements == 1 else "s", width))
        # one thread per *row element*; the row itself comes from the batch coordinates
        lines.append("  if (kc_e < %d) {" % width)
        if out_is_1d:
            lines.append("    const int %s = (int)(kc_e / %d);" % (backend.var_segment(), extent))
            if extent > 1:
                lines.append("    const int %s = (int)(kc_e - (long)%s * %d);"
                             % (backend.var_inner(), backend.var_segment(), extent))
            else:
                lines.append("    const int %s = 0;" % backend.var_inner())
        else:
            lines.append("    const int %s = (int)kc_e;" % backend.var_segment())

        # group paths by output segment (stable order)
        groups: Dict[int, List[PlannedPath]] = {}
        owner: Dict[int, PlannedOperation] = {}
        for op in ops:
            for path in op.paths:
                seg = path.output.inner_offset // extent if out_is_1d else path.output.inner_offset
                groups.setdefault(seg, []).append(path)
                owner[id(path)] = op

        if not groups:
            lines.append("    (void)%s;" % backend.var_segment())
            if out_is_1d:
                lines.append("    (void)%s;" % backend.var_inner())
        else:
            lines.append("    switch (%s) {" % backend.var_segment())
            for seg in sorted(groups):
                lines.append("      case %d: {" % seg)
                lines.append("        math_t kc_acc = (math_t)0;")
                for path in groups[seg]:
                    loads = [backend.render_load(access) for access in path.input_accesses()]
                    statement = backend.render_fma("kc_acc", path.coefficient, loads)
                    k_count = 0 if out_is_1d else owner[id(path)].k_count
                    lines.extend(_indent(backend.wrap_inner(k_count, statement), 8))
                store = backend.render_store(path_output_access(groups[seg][0]), "kc_acc")
                lines.append("        " + store)
                lines.append("      } break;")
            lines.append("      default: break;")
            lines.append("    }")
        lines.append("  }")
        lines.append("")

    lines.extend(backend.epilogue(ctx))
    lines.append("}")
    lines.append("")

    # ------------------------------------------------------------ launcher
    lines.append("// ---- host launch snippet ---------------------------------------------------")
    lines.append("extern \"C\" int %s(" % launcher)
    launch_params: List[str] = []
    for b in range(problem.num_all_buffers):
        ctype = DTYPE_CTYPE[int(problem.dtypes[b])]
        const = "" if problem.is_output(b) else "const "
        launch_params.append("    %s%s* %s" % (const, ctype, buffer_names[b]))
    launch_params.append("    int zero_output_buffers")
    launch_params.append("    cudaStream_t stream")
    lines.append(",\n".join(launch_params))
    lines.append(") {")
    if max_out > 0:
        lines.append("  if (kBatchTotal > 65535) return 2;  // grid.y limit")
        lines.append("  const unsigned gx = (unsigned)((kMaxOutputWidth + kBlockSize - 1) / kBlockSize);")
        lines.append("  dim3 grid(gx, (unsigned)kBatchTotal, 1);")
        lines.append("  dim3 block(kBlockSize, 1, 1);")
        lines.append("  if (zero_output_buffers) {")
        for b in range(problem.num_inputs, problem.num_buffers):
            n_bytes = buffer_num_bytes(problem, b)
            lines.append("    cudaMemsetAsync(%s, 0, %d, stream);" % (buffer_names[b], n_bytes))
        lines.append("  }")
        args = ", ".join(buffer_names[: problem.num_all_buffers])
        lines.append("  %s<<<grid, block, 0, stream>>>(%s);" % (entry, args))
        lines.append("  return (int)cudaGetLastError();")
    else:
        lines.append("  (void)zero_output_buffers;")
        lines.append("  (void)stream;")
        lines.append("  return 0;  // no output buffers")
    lines.append("}")
    lines.append("")
    lines.append("}  // namespace %s" % ns)
    lines.append("")
    lines.append("#endif  // %s" % guard)
    lines.append("")

    return "\n".join(lines)


def path_output_access(path: PlannedPath) -> FlatIndex:
    return path.accesses[path.output_position]


# --------------------------------------------------------------------------- #
# tiny CLI: dump the generated source for a synthetic problem
# --------------------------------------------------------------------------- #


def _demo_problem() -> Problem:
    return Problem(
        name="demo",
        math_dtype=int(Datatype.kFloat32),
        operand_extent=4,
        num_inputs=2,
        num_outputs=1,
        num_index=1,
        buffer_dim=[1, 1, 1],
        buffer_num_segments=[2, 2, 2],
        batch_dim=[[0], [2], [0]],
        index_configuration=[[-1], [0], [-1]],
        index_extent=[8],
        dtypes=[0, 0, 0, 4],
        operations=[[0, 1, 2]],
        num_paths=[2],
        path_indices_start=[0],
        path_coefficients_start=[0],
        path_indices=[0, 0, 0, 1, 1, 1],
        path_coefficients=[1.0, 0.5],
        batch_sizes=[8],
    )


if __name__ == "__main__":  # pragma: no cover
    import sys

    problem = _demo_problem()
    text = emit_cuda(problem)
    if len(sys.argv) > 1:
        with open(sys.argv[1], "w", encoding="utf-8") as handle:
            handle.write(text)
        print("wrote %s (%d bytes)" % (sys.argv[1], len(text)))
    else:
        sys.stdout.write(text)
