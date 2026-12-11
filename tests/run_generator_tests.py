#!/usr/bin/env python3
"""GPU-free conformance tests for the reconstructed ``uniform_1d`` JIT generator.

Run with::

    python3 tests/run_generator_tests.py

The script

  1. builds >= 8 synthetic :class:`uniform1d_codegen.Problem` instances that cover
     every ``BatchDimension`` combination, scalar and 1-D buffers, zero paths,
     multiple operations / outputs and two batch axes,
  2. evaluates ``build_plan(...)`` in pure Python and compares it against an
     *independent* brute-force implementation of the same index algebra,
  3. checks that ``emit_cuda`` is deterministic and TODO-free,
  4. (optionally) compiles two of the generated sources with ``nvcc -ptx``.

numpy is used when available; otherwise a tiny pure-Python fallback is used so the
script also runs on a bare interpreter.  Exit code 0 <=> everything passed.
"""

from __future__ import annotations

import os
import random
import shutil
import subprocess
import sys
import tempfile
import traceback

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, os.path.join(ROOT, "src", "codegen"))

import uniform1d_codegen as cg  # noqa: E402

try:  # numpy is optional on purpose
    import numpy as _np
except Exception:  # pragma: no cover - bare interpreter
    _np = None

D = cg.Datatype
BD = cg.BatchDimension
DIM = cg.Dimension


# --------------------------------------------------------------------------- #
# helpers
# --------------------------------------------------------------------------- #


def floats(n, seed, lo=-1.0, hi=1.0):
    rnd = random.Random(seed)
    return [rnd.uniform(lo, hi) for _ in range(n)]


def permutation(n, seed):
    rnd = random.Random(seed)
    values = list(range(n))
    rnd.shuffle(values)
    return values


def allocate(problem, seed=0):
    """Allocate every IO buffer with the size implied by the problem."""
    buffers = {}
    for b in range(problem.num_buffers):
        buffers[b] = floats(cg.buffer_num_elements(problem, b), seed * 131 + b)
    return buffers


def feed(problem, buffers):
    """Inputs + index buffers only: outputs are assumed freshly zeroed
    (``zero_output_buffers == true``), which is what both evaluators start from."""
    keep = {b: buffers[b] for b in range(problem.num_inputs)}
    for b in range(problem.num_buffers, problem.num_all_buffers):
        keep[b] = buffers[b]
    return keep


def to_array(values):
    if _np is not None:
        return _np.asarray(values, dtype=_np.float64)
    return list(values)


def max_abs_diff(a, b):
    if len(a) != len(b):
        raise AssertionError("length mismatch: %d vs %d" % (len(a), len(b)))
    if _np is not None:
        if len(a) == 0:
            return 0.0
        return float(_np.max(_np.abs(_np.asarray(a, dtype=_np.float64)
                                     - _np.asarray(b, dtype=_np.float64))))
    worst = 0.0
    for x, y in zip(a, b):
        worst = max(worst, abs(float(x) - float(y)))
    return worst


# --------------------------------------------------------------------------- #
# independent brute-force reference
# --------------------------------------------------------------------------- #
#
# Deliberately written as a *separate* transcription of the semantics: plain
# loops, no expression AST, no caching, its own axis-extent / coordinate helpers.


def brute_force(problem, buffers):
    p = problem
    nb = p.num_inputs + p.num_outputs
    sizes = [int(s) for s in p.batch_sizes]
    num_axes = len(sizes)
    extent = int(p.operand_extent)

    # -- axis extent of a buffer, recomputed from scratch -- #
    def axis_extent(buffer_id, axis):
        kind = int(p.batch_dim[buffer_id][axis])
        if kind == int(BD.kBatched):
            return sizes[axis]
        if kind == int(BD.kShared):
            return 1
        local_index = int(p.index_configuration[buffer_id][axis])
        return int(p.index_extent[local_index])

    def row_width(buffer_id):
        if int(p.buffer_dim[buffer_id]) == int(DIM.kOneDimensional):
            return int(p.buffer_num_segments[buffer_id]) * extent
        return int(p.buffer_num_segments[buffer_id])

    def num_rows(buffer_id):
        rows = 1
        for axis in range(num_axes):
            rows *= axis_extent(buffer_id, axis)
        return rows

    # -- row-major coordinate extraction -- #
    def coords_of(flat):
        out = [0] * num_axes
        after = 1
        for axis in range(num_axes):
            after *= sizes[axis]
        for axis in range(num_axes):
            after //= sizes[axis]
            out[axis] = (flat // after) % sizes[axis]
        return out

    # -- recursive buffer offset (batch axes only) -- #
    def row_offset(buffer_id, coords, depth=0):
        if depth > 100:
            raise AssertionError("row_offset recursion too deep")
        offset = 0
        for axis in range(num_axes):
            kind = int(p.batch_dim[buffer_id][axis])
            if kind == int(BD.kShared):
                continue
            if kind == int(BD.kBatched):
                offset = offset * sizes[axis] + coords[axis]
                continue
            local_index = int(p.index_configuration[buffer_id][axis])
            global_index = nb + local_index
            position = row_offset(global_index, coords, depth + 1)
            value = int(buffers[global_index][position])
            offset = offset * int(p.index_extent[local_index]) + value
        return offset

    # -- result -- #
    out = {}
    for b in range(p.num_inputs, nb):
        out[b] = [0.0] * (num_rows(b) * row_width(b))

    total = 1
    for s in sizes:
        total *= s

    for flat in range(total):
        coords = coords_of(flat)
        for op_index, operation in enumerate(p.operations):
            output_positions = [i for i, b in enumerate(operation) if b >= p.num_inputs]
            if len(output_positions) != 1:
                raise AssertionError("operation without exactly one output")
            out_pos = output_positions[0]
            any_1d = any(int(p.buffer_dim[b]) == int(DIM.kOneDimensional) for b in operation)
            k_count = extent if any_1d else 1
            n_paths = int(p.num_paths[op_index])
            for path in range(n_paths):
                base = int(p.path_indices_start[op_index]) + path * len(operation)
                segments = [int(x) for x in p.path_indices[base : base + len(operation)]]
                coefficient = float(
                    p.path_coefficients[int(p.path_coefficients_start[op_index]) + path]
                )
                rows = [row_offset(b, coords) for b in operation]
                for k in range(k_count):
                    acc = coefficient
                    for pos, buffer_id in enumerate(operation):
                        if pos == out_pos:
                            continue
                        is_1d = int(p.buffer_dim[buffer_id]) == int(DIM.kOneDimensional)
                        segment = segments[pos]
                        if is_1d:
                            index = rows[pos] * row_width(buffer_id) + segment * extent + k
                        else:
                            index = rows[pos] * row_width(buffer_id) + segment
                        acc *= float(buffers[buffer_id][index])
                    out_buffer = operation[out_pos]
                    is_1d_out = int(p.buffer_dim[out_buffer]) == int(DIM.kOneDimensional)
                    segment = segments[out_pos]
                    if is_1d_out:
                        index = rows[out_pos] * row_width(out_buffer) + segment * extent + k
                    else:
                        index = rows[out_pos] * row_width(out_buffer) + segment
                    out[out_buffer][index] += acc
    return out


# --------------------------------------------------------------------------- #
# synthetic problems
# --------------------------------------------------------------------------- #


def problem_a_shared():
    """(a) one 1-D operand pair, every batch axis kShared."""
    p = cg.Problem(
        name="a_shared_1d",
        math_dtype=D.kFloat32,
        operand_extent=4,
        num_inputs=1,
        num_outputs=1,
        num_index=0,
        buffer_dim=[1, 1],
        buffer_num_segments=[2, 2],
        batch_dim=[[BD.kShared], [BD.kShared]],
        index_configuration=[[-1], [-1]],
        index_extent=[],
        dtypes=[D.kFloat32, D.kFloat32],
        operations=[[0, 1]],
        num_paths=[2],
        path_indices_start=[0],
        path_coefficients_start=[0],
        path_indices=[0, 0, 1, 1],
        path_coefficients=[1.5, -0.25],
        batch_sizes=[3],
    )
    plan = cg.build_plan(p)
    buffers = allocate(p, seed=1)
    return p, plan, buffers


def problem_b_batched():
    """(b) every buffer kBatched, several paths / segments."""
    p = cg.Problem(
        name="b_batched_1d",
        math_dtype=D.kFloat32,
        operand_extent=4,
        num_inputs=2,
        num_outputs=1,
        num_index=0,
        buffer_dim=[1, 1, 1],
        buffer_num_segments=[3, 2, 3],
        batch_dim=[[BD.kBatched], [BD.kBatched], [BD.kBatched]],
        index_configuration=[[-1], [-1], [-1]],
        index_extent=[],
        dtypes=[D.kFloat32, D.kFloat32, D.kFloat32],
        operations=[[0, 1, 2]],
        num_paths=[3],
        path_indices_start=[0],
        path_coefficients_start=[0],
        path_indices=[0, 0, 0, 1, 1, 1, 2, 0, 2],
        path_coefficients=[1.0, 0.5, -2.0],
        batch_sizes=[6],
    )
    plan = cg.build_plan(p)
    buffers = allocate(p, seed=2)
    return p, plan, buffers


def problem_c_indexed():
    """(c) one operand gathered through a 1-D int32 index buffer."""
    p = cg.Problem(
        name="c_indexed_1d",
        math_dtype=D.kFloat32,
        operand_extent=2,
        num_inputs=2,
        num_outputs=1,
        num_index=1,
        buffer_dim=[1, 1, 1],
        buffer_num_segments=[2, 2, 2],
        batch_dim=[[BD.kBatched], [BD.kIndexed], [BD.kBatched]],
        index_configuration=[[-1], [0], [-1]],
        index_extent=[8],
        dtypes=[D.kFloat32, D.kFloat32, D.kFloat32, D.kInt32],
        operations=[[0, 1, 2]],
        num_paths=[2],
        path_indices_start=[0],
        path_coefficients_start=[0],
        path_indices=[0, 0, 0, 1, 1, 1],
        path_coefficients=[0.75, -1.25],
        batch_sizes=[8],
    )
    plan = cg.build_plan(p)
    buffers = allocate(p, seed=3)
    buffers[p.num_buffers + 0] = permutation(8, seed=33)
    return p, plan, buffers


def problem_d_mixed():
    """(d) kShared + kBatched + kIndexed in the same operation."""
    p = cg.Problem(
        name="d_mixed_1d",
        math_dtype=D.kFloat32,
        operand_extent=2,
        num_inputs=3,
        num_outputs=1,
        num_index=1,
        buffer_dim=[1, 1, 1, 1],
        buffer_num_segments=[2, 2, 2, 2],
        batch_dim=[[BD.kShared], [BD.kBatched], [BD.kIndexed], [BD.kBatched]],
        index_configuration=[[-1], [-1], [0], [-1]],
        index_extent=[5],
        dtypes=[D.kFloat32, D.kFloat32, D.kFloat32, D.kFloat32, D.kInt32],
        operations=[[0, 1, 2, 3]],
        num_paths=[2],
        path_indices_start=[0],
        path_coefficients_start=[0],
        path_indices=[0, 0, 0, 0, 1, 1, 1, 1],
        path_coefficients=[1.0, 3.0],
        batch_sizes=[5],
    )
    plan = cg.build_plan(p)
    buffers = allocate(p, seed=4)
    buffers[p.num_buffers + 0] = permutation(5, seed=44)
    return p, plan, buffers


def problem_e_multi_output():
    """(e) three operations, two outputs, shared path tables."""
    p = cg.Problem(
        name="e_multi_op",
        math_dtype=D.kFloat32,
        operand_extent=2,
        num_inputs=3,
        num_outputs=2,
        num_index=0,
        buffer_dim=[1, 1, 1, 1, 1],
        buffer_num_segments=[2, 2, 2, 2, 2],
        batch_dim=[[BD.kBatched]] * 5,
        index_configuration=[[-1]] * 5,
        index_extent=[],
        dtypes=[D.kFloat32] * 5,
        operations=[[0, 1, 3], [1, 2, 4], [0, 1, 2, 3]],
        num_paths=[2, 1, 1],
        path_indices_start=[0, 6, 9],
        path_coefficients_start=[0, 2, 3],
        path_indices=[
            0, 0, 0,
            1, 1, 1,
            0, 0, 0,
            1, 1, 1, 1,
        ],
        path_coefficients=[1.0, -0.5, 2.0, 0.25],
        batch_sizes=[4],
    )
    plan = cg.build_plan(p)
    buffers = allocate(p, seed=5)
    return p, plan, buffers


def problem_f_scalar():
    """(f) kScalar buffers only."""
    p = cg.Problem(
        name="f_scalar",
        math_dtype=D.kFloat32,
        operand_extent=1,
        num_inputs=2,
        num_outputs=1,
        num_index=0,
        buffer_dim=[0, 0, 0],
        buffer_num_segments=[3, 2, 3],
        batch_dim=[[BD.kBatched]] * 3,
        index_configuration=[[-1]] * 3,
        index_extent=[],
        dtypes=[D.kFloat32] * 3,
        operations=[[0, 1, 2]],
        num_paths=[3],
        path_indices_start=[0],
        path_coefficients_start=[0],
        path_indices=[0, 0, 0, 1, 1, 1, 2, 0, 2],
        path_coefficients=[1.0, -1.0, 0.5],
        batch_sizes=[4],
    )
    plan = cg.build_plan(p)
    buffers = allocate(p, seed=6)
    return p, plan, buffers


def problem_g_zero_paths():
    """(g) an operation with zero paths (output must stay untouched)."""
    p = cg.Problem(
        name="g_zero_paths",
        math_dtype=D.kFloat32,
        operand_extent=2,
        num_inputs=1,
        num_outputs=1,
        num_index=0,
        buffer_dim=[1, 1],
        buffer_num_segments=[2, 2],
        batch_dim=[[BD.kBatched], [BD.kBatched]],
        index_configuration=[[-1], [-1]],
        index_extent=[],
        dtypes=[D.kFloat32, D.kFloat32],
        operations=[[0, 1]],
        num_paths=[0],
        path_indices_start=[0],
        path_coefficients_start=[0],
        path_indices=[],
        path_coefficients=[],
        batch_sizes=[3],
    )
    plan = cg.build_plan(p)
    buffers = allocate(p, seed=7)
    return p, plan, buffers


def problem_h_two_axes():
    """(h) two batch axes, including an indexed axis and a shared axis."""
    p = cg.Problem(
        name="h_two_axes",
        math_dtype=D.kFloat32,
        operand_extent=3,
        num_inputs=2,
        num_outputs=1,
        num_index=1,
        buffer_dim=[1, 1, 1],
        buffer_num_segments=[2, 2, 2],
        batch_dim=[
            [BD.kBatched, BD.kBatched],
            [BD.kShared, BD.kIndexed],
            [BD.kBatched, BD.kBatched],
        ],
        index_configuration=[[-1, -1], [-1, 0], [-1, -1]],
        index_extent=[6],
        dtypes=[D.kFloat32, D.kFloat32, D.kFloat32, D.kInt32],
        operations=[[0, 1, 2]],
        num_paths=[2],
        path_indices_start=[0],
        path_coefficients_start=[0],
        path_indices=[0, 0, 0, 1, 1, 1],
        path_coefficients=[2.0, -0.5],
        batch_sizes=[2, 3],
    )
    plan = cg.build_plan(p)
    buffers = allocate(p, seed=8)
    buffers[p.num_buffers + 0] = permutation(6, seed=81)
    return p, plan, buffers


def problem_i_scalar_output():
    """(i) scalar output contracted over the 1-D operands' inner index."""
    p = cg.Problem(
        name="i_scalar_out",
        math_dtype=D.kFloat32,
        operand_extent=4,
        num_inputs=2,
        num_outputs=1,
        num_index=0,
        buffer_dim=[1, 1, 0],
        buffer_num_segments=[2, 2, 1],
        batch_dim=[[BD.kBatched], [BD.kBatched], [BD.kBatched]],
        index_configuration=[[-1], [-1], [-1]],
        index_extent=[],
        dtypes=[D.kFloat32] * 3,
        operations=[[0, 1, 2]],
        num_paths=[2],
        path_indices_start=[0],
        path_coefficients_start=[0],
        path_indices=[0, 0, 0, 1, 1, 0],
        path_coefficients=[1.0, 0.5],
        batch_sizes=[3],
    )
    plan = cg.build_plan(p)
    buffers = allocate(p, seed=9)
    return p, plan, buffers


def problem_j_int64_index():
    """(j) int64 index buffer + fp64 math."""
    p = cg.Problem(
        name="j_int64_index",
        math_dtype=D.kFloat64,
        operand_extent=2,
        num_inputs=2,
        num_outputs=1,
        num_index=1,
        buffer_dim=[1, 1, 1],
        buffer_num_segments=[2, 2, 2],
        batch_dim=[[BD.kBatched], [BD.kIndexed], [BD.kBatched]],
        index_configuration=[[-1], [0], [-1]],
        index_extent=[6],
        dtypes=[D.kFloat64, D.kFloat64, D.kFloat64, D.kInt64],
        operations=[[0, 1, 2]],
        num_paths=[1],
        path_indices_start=[0],
        path_coefficients_start=[0],
        path_indices=[1, 0, 1],
        path_coefficients=[-3.0],
        batch_sizes=[6],
    )
    plan = cg.build_plan(p)
    buffers = allocate(p, seed=10)
    buffers[p.num_buffers + 0] = permutation(6, seed=101)
    return p, plan, buffers



def problem_k_fp16():
    """(k) fp16 math with fp16 buffers (exercises the __half load/store helpers)."""
    p = cg.Problem(
        name="k_fp16_math",
        math_dtype=D.kFloat16,
        operand_extent=2,
        num_inputs=2,
        num_outputs=1,
        num_index=0,
        buffer_dim=[1, 1, 1],
        buffer_num_segments=[2, 2, 2],
        batch_dim=[[BD.kBatched]] * 3,
        index_configuration=[[-1]] * 3,
        index_extent=[],
        dtypes=[D.kFloat16] * 3,
        operations=[[0, 1, 2]],
        num_paths=[2],
        path_indices_start=[0],
        path_coefficients_start=[0],
        path_indices=[0, 0, 0, 1, 1, 1],
        path_coefficients=[1.0, -0.5],
        batch_sizes=[3],
    )
    plan = cg.build_plan(p)
    buffers = allocate(p, seed=11)
    return p, plan, buffers


CASES = [
    ("a shared-only 1-D", problem_a_shared),
    ("b all-batched", problem_b_batched),
    ("c indexed int32", problem_c_indexed),
    ("d mixed shared/batched/indexed", problem_d_mixed),
    ("e multi-op multi-output", problem_e_multi_output),
    ("f scalar buffers", problem_f_scalar),
    ("g zero paths", problem_g_zero_paths),
    ("h two batch axes", problem_h_two_axes),
    ("i scalar output contraction", problem_i_scalar_output),
    ("j int64 index + fp64", problem_j_int64_index),
    ("k fp16 math", problem_k_fp16),
]

#: cases compiled with nvcc (if available)
NVCC_CASES = {"b all-batched", "h two batch axes", "k fp16 math"}


# --------------------------------------------------------------------------- #
# runner
# --------------------------------------------------------------------------- #


def find_nvcc():
    candidate = shutil.which("nvcc")
    if candidate:
        return candidate
    cuda_home = os.environ.get("CUDA_HOME")
    if cuda_home:
        candidate = os.path.join(cuda_home, "bin", "nvcc")
        if os.path.exists(candidate):
            return candidate
    return None


def check_case(label, factory, nvcc):
    row = {"case": label, "plan": "-", "brute": "-", "det": "-", "nvcc": "-", "note": ""}
    problem, plan, buffers = factory()

    # 1. plan evaluation vs independent brute force
    got = plan.evaluate(feed(problem, buffers))
    want = brute_force(problem, feed(problem, buffers))
    worst = 0.0
    for buffer_id in sorted(want):
        worst = max(worst, max_abs_diff(to_array(got[buffer_id]), to_array(want[buffer_id])))
    row["plan"] = "%.3e" % worst
    # guard against "both sides agree on zero"
    peak = 0.0
    for values in want.values():
        for v in values:
            peak = max(peak, abs(v))
    if any(n > 0 for n in problem.num_paths) and peak < 1e-9:
        row["brute"] = "FAIL"
        row["note"] = "degenerate: everything is zero"
        return row, False
    if not (worst < 1e-6):
        row["brute"] = "FAIL"
        row["note"] = "max|plan-brute| = %.6e" % worst
        return row, False
    row["brute"] = "ok"

    # 2. deterministic / TODO-free source
    src1 = cg.emit_cuda(problem)
    src2 = cg.emit_cuda(problem)
    if src1 != src2:
        row["det"] = "FAIL"
        row["note"] = "emit_cuda not deterministic"
        return row, False
    if "TODO" in src1:
        row["det"] = "FAIL"
        row["note"] = "generated source contains TODO"
        return row, False
    entry = cg._sanitize(problem.name) + "_u1d_kernel"
    if entry not in src1 or 'extern "C" __global__' not in src1:
        row["det"] = "FAIL"
        row["note"] = "missing kernel entry %s" % entry
        return row, False
    row["det"] = "ok"

    # 3. optional nvcc -ptx
    if label in NVCC_CASES and nvcc:
        with tempfile.TemporaryDirectory() as tmp:
            cu = os.path.join(tmp, "gen.cu")
            ptx = os.path.join(tmp, "gen.ptx")
            with open(cu, "w", encoding="utf-8") as handle:
                handle.write(src1)
            proc = subprocess.run(
                [nvcc, "-std=c++17", "-ptx", "-arch=sm_90", cu, "-o", ptx],
                capture_output=True,
                text=True,
            )
            if proc.returncode != 0:
                row["nvcc"] = "FAIL"
                row["note"] = (proc.stderr or proc.stdout).strip().splitlines()[-1:] and \
                    (proc.stderr or proc.stdout).strip().splitlines()[-1] or "nvcc failed"
                return row, False
            row["nvcc"] = "ok"
    elif label in NVCC_CASES:
        row["nvcc"] = "skip"
    else:
        row["nvcc"] = "-"
    return row, True


def check_argument_validation():
    """A few negative tests for the argument validation."""
    failures = []
    base = dict(
        name="v",
        math_dtype=D.kFloat32,
        operand_extent=2,
        num_inputs=1,
        num_outputs=1,
        num_index=0,
        buffer_dim=[1, 1],
        buffer_num_segments=[2, 2],
        batch_dim=[[BD.kBatched], [BD.kBatched]],
        index_configuration=[[-1], [-1]],
        index_extent=[],
        dtypes=[D.kFloat32, D.kFloat32],
        operations=[[0, 1]],
        num_paths=[1],
        path_indices_start=[0],
        path_coefficients_start=[0],
        path_indices=[0, 0],
        path_coefficients=[1.0],
        batch_sizes=[4],
    )

    def expect_error(name, **overrides):
        kwargs = dict(base)
        kwargs.update(overrides)
        try:
            cg.build_plan(cg.Problem(**kwargs))
        except cg.CodegenError as exc:
            return None
        except Exception as exc:  # noqa: BLE001
            return "%s: wrong exception %r" % (name, exc)
        return "%s: no error raised" % name

    checks = [
        expect_error("zero extent", operand_extent=0),
        expect_error("no output in op", operations=[[0, 0]]),
        expect_error("dtypes len", dtypes=[D.kFloat32]),
        expect_error("bad math dtype", math_dtype=D.kInt32),
        expect_error("path_indices range", path_indices=[0]),
        expect_error(
            "index out of range",
            batch_dim=[[BD.kBatched], [BD.kIndexed]],
            index_configuration=[[-1], [3]],
        ),
    ]
    # a valid problem must not raise
    try:
        cg.build_plan(cg.Problem(**base))
    except Exception as exc:  # noqa: BLE001
        checks.append("valid problem raised %r" % (exc,))
    failures.extend([c for c in checks if c])
    return failures


# --------------------------------------------------------------------------- #
# optional cross-language check: the C++ reference interpreter
# --------------------------------------------------------------------------- #
#
# `src/native/src/uniform1d_reference.cu` carries a self-test (`-DKC_U1D_REFERENCE_SELFTEST`)
# that runs three deterministic problems.  We rebuild the very same problems here and
# compare the C++ results against the Python plan evaluator.

CPP_SOURCE = os.path.join(ROOT, "src", "native", "src", "uniform1d_reference.cu")
CPP_INCLUDE = os.path.join(ROOT, "src", "native", "include")


def selftest_value(i):
    """Mirror of selftest_value() in uniform1d_reference.cu (exactly representable)."""
    return float(((i * 37) % 11) - 5) / 8.0


def cpp_selftest_problems():
    def build(label, buffer_dim, segments, batch_dim, index_conf, index_extent, dtypes,
              operations, num_paths, pi_start, pc_start, path_indices, path_coefficients,
              extent, num_inputs, num_outputs, num_index, batch_sizes):
        p = cg.Problem(
            name=label,
            math_dtype=D.kFloat64,
            operand_extent=extent,
            num_inputs=num_inputs,
            num_outputs=num_outputs,
            num_index=num_index,
            buffer_dim=buffer_dim,
            buffer_num_segments=segments,
            batch_dim=batch_dim,
            index_configuration=index_conf,
            index_extent=index_extent,
            dtypes=dtypes,
            operations=operations,
            num_paths=num_paths,
            path_indices_start=pi_start,
            path_coefficients_start=pc_start,
            path_indices=path_indices,
            path_coefficients=path_coefficients,
            batch_sizes=batch_sizes,
        )
        plan = cg.build_plan(p)
        buffers = {}
        for b in range(num_inputs):
            buffers[b] = [selftest_value(i + 3 * b)
                          for i in range(cg.buffer_num_elements(p, b))]
        for r in range(num_index):
            gid = p.num_buffers + r
            extent_r = index_extent[r]
            buffers[gid] = [(i * 5 + 3) % extent_r for i in range(extent_r)]
        for b in range(num_inputs, p.num_buffers):
            buffers[b] = [0.0] * cg.buffer_num_elements(p, b)
        return label, p, plan, buffers

    return [
        build(
            "batched",
            buffer_dim=[1, 1, 1],
            segments=[3, 2, 3],
            batch_dim=[[BD.kBatched]] * 3,
            index_conf=[[-1]] * 3,
            index_extent=[],
            dtypes=[D.kFloat64] * 3,
            operations=[[0, 1, 2]],
            num_paths=[2],
            pi_start=[0],
            pc_start=[0],
            path_indices=[0, 0, 0, 2, 1, 2],
            path_coefficients=[1.0, -0.5],
            extent=3,
            num_inputs=2,
            num_outputs=1,
            num_index=0,
            batch_sizes=[4],
        ),
        build(
            "indexed",
            buffer_dim=[1, 1, 1],
            segments=[2, 2, 2],
            batch_dim=[[BD.kBatched], [BD.kIndexed], [BD.kBatched]],
            index_conf=[[-1], [0], [-1]],
            index_extent=[6],
            dtypes=[D.kFloat64, D.kFloat64, D.kFloat64, D.kInt32],
            operations=[[0, 1, 2]],
            num_paths=[2],
            pi_start=[0],
            pc_start=[0],
            path_indices=[0, 0, 0, 1, 1, 1],
            path_coefficients=[0.25, 2.0],
            extent=2,
            num_inputs=2,
            num_outputs=1,
            num_index=1,
            batch_sizes=[6],
        ),
        build(
            "scalar_out_2axes",
            buffer_dim=[1, 1, 0],
            segments=[2, 2, 1],
            batch_dim=[[BD.kBatched, BD.kShared], [BD.kShared, BD.kBatched],
                       [BD.kBatched, BD.kBatched]],
            index_conf=[[-1, -1], [-1, -1], [-1, -1]],
            index_extent=[],
            dtypes=[D.kFloat64] * 3,
            operations=[[0, 1, 2]],
            num_paths=[2],
            pi_start=[0],
            pc_start=[0],
            path_indices=[0, 0, 0, 1, 1, 0],
            path_coefficients=[1.5, -0.25],
            extent=4,
            num_inputs=2,
            num_outputs=1,
            num_index=0,
            batch_sizes=[2, 3],
        ),
    ]


def check_cpp_reference():
    """Compile + run the C++ self test and compare with the Python plan."""
    gxx = shutil.which("g++") or shutil.which("clang++")
    if not gxx:
        return True, "skipped (no g++)"
    if not os.path.exists(CPP_SOURCE):
        return True, "skipped (missing %s)" % CPP_SOURCE

    with tempfile.TemporaryDirectory() as tmp:
        binary = os.path.join(tmp, "u1d_selftest")
        compile_cmd = [
            gxx, "-std=c++17", "-x", "c++", "-DKC_U1D_REFERENCE_SELFTEST",
            "-O1", "-I", CPP_INCLUDE, CPP_SOURCE, "-o", binary,
        ]
        proc = subprocess.run(compile_cmd, capture_output=True, text=True)
        if proc.returncode != 0:
            return False, "g++ failed: %s" % (proc.stderr or proc.stdout).strip()[:300]
        run = subprocess.run([binary], capture_output=True, text=True)
        if run.returncode != 0:
            return False, "self test exited %d" % run.returncode

    # parse "CASE <label> rc=<n>", "BUF <id> v..." (IDX lines are informational)
    results = {}
    failures = []
    current = None
    for line in run.stdout.splitlines():
        parts = line.split()
        if not parts:
            continue
        if parts[0] == "CASE":
            current = parts[1]
            results[current] = {"rc": int(parts[2].split("=")[1]), "buf": {}}
        elif parts[0] == "BUF" and current:
            results[current]["buf"][int(parts[1])] = [float(x) for x in parts[2:]]

    for label, problem, plan, buffers in cpp_selftest_problems():
        entry = results.get(label)
        if entry is None:
            failures.append("%s: missing from the C++ self test output" % label)
            continue
        if entry["rc"] != 0:
            failures.append("%s: C++ returned rc=%d (%s)"
                            % (label, entry["rc"], "see uniform_1d_last_error"))
            continue
        want = plan.evaluate(feed(problem, buffers))
        for buffer_id, values in sorted(entry["buf"].items()):
            diff = max_abs_diff(to_array(values), to_array(want[buffer_id]))
            if not (diff < 1e-12):
                failures.append("%s buffer %d: C++ vs Python max|diff| = %.3e"
                                % (label, buffer_id, diff))
    if failures:
        return False, "; ".join(failures)
    return True, "3 problems agree with the C++ interpreter (max|diff| < 1e-12)"


def check_backends(nvcc):
    """The ZW810E scaffold backend must be deterministic, TODO-free and compilable."""
    problem, _plan, _buffers = problem_b_batched()
    generic = cg.emit_cuda(problem, backend="generic")
    zw1 = cg.emit_cuda(problem, backend=cg.Zw810eEmitter())
    zw2 = cg.emit_cuda(problem, backend=cg.Zw810eEmitter())
    if zw1 != zw2:
        return False, "zw810e emitter is not deterministic"
    if "TODO" in zw1:
        return False, "zw810e source contains TODO"
    if "zw810e" not in zw1:
        return False, "zw810e source is not marked with its backend name"
    if zw1 == generic:
        return False, "zw810e output identical to the generic backend"
    if nvcc:
        with tempfile.TemporaryDirectory() as tmp:
            cu = os.path.join(tmp, "zw.cu")
            ptx = os.path.join(tmp, "zw.ptx")
            with open(cu, "w", encoding="utf-8") as handle:
                handle.write(zw1)
            proc = subprocess.run(
                [nvcc, "-std=c++17", "-ptx", "-arch=sm_90", cu, "-o", ptx],
                capture_output=True,
                text=True,
            )
            if proc.returncode != 0:
                return False, "nvcc rejected the zw810e source"
    return True, "generic + zw810e deterministic, TODO-free%s" % (
        ", zw810e compiles" if nvcc else "")


STUB_RUNTIME = r"""
// minimal host stand-ins so a generated kernel can be executed by g++ (no CUDA)
#pragma once
#include <cstddef>
#include <cstring>
struct uint3 { unsigned int x, y, z; };
struct dim3 { unsigned int x, y, z; };
extern uint3 blockIdx;
extern uint3 threadIdx;
extern uint3 blockDim;
extern uint3 gridDim;
typedef void* cudaStream_t;
inline int cudaMemsetAsync(void* p, int v, std::size_t n, cudaStream_t) {
  std::memset(p, v, n);
  return 0;
}
inline int cudaGetLastError() { return 0; }
#define __global__
#define __device__
#define __host__
#define __forceinline__ inline
#define __restrict__
#define __launch_bounds__(...)
"""

STUB_FP16 = r"""
#pragma once
struct __half { float v; };
struct __nv_bfloat16 { float v; };
inline float __half2float(__half h) { return h.v; }
inline __half __float2half_rn(float f) { return __half{f}; }
inline float __bfloat162float(__nv_bfloat16 h) { return h.v; }
inline __nv_bfloat16 __float2bfloat16_rn(float f) { return __nv_bfloat16{f}; }
"""

HOST_CASES = {
    "a shared-only 1-D",
    "b all-batched",
    "c indexed int32",
    "d mixed shared/batched/indexed",
    "e multi-op multi-output",
    "f scalar buffers",
    "g zero paths",
    "h two batch axes",
    "i scalar output contraction",
    "j int64 index + fp64",
}


def check_host_emulation():
    """Execute the generated kernel on the host (CUDA keywords stubbed out).

    This closes the loop on the *emitted* code, not just on the plan: the source is
    compiled by g++ against tiny stand-ins for ``blockIdx``/``threadIdx`` and the
    kernel is called once per (block, thread) to emulate a launch.
    """
    gxx = shutil.which("g++")
    if not gxx:
        return True, "skipped (no g++)"
    checked = 0
    worst = 0.0
    for label, factory in CASES:
        if label not in HOST_CASES:
            continue
        problem, plan, buffers = factory()
        if any(int(problem.dtypes[b]) not in (int(D.kFloat32), int(D.kFloat64),
                                              int(D.kInt32), int(D.kInt64))
               for b in range(problem.num_buffers + problem.num_index)):
            continue
        source = cg.emit_cuda(problem, backend="generic")
        base = cg._sanitize(problem.name)
        kernel_part = source.split("// ---- host launch snippet")[0]
        # close the namespace / include guard that lived after the launcher
        kernel_part += "\n}  // namespace kc_u1d_%s\n#endif  // KC_U1D_%s_CU_H\n" % (
            base, base.upper())
        entry = base + "_u1d_kernel"
        ns = "kc_u1d_" + base
        params = ", ".join("p%d" % b for b in range(problem.num_buffers + problem.num_index))
        width = max(cg.buffer_row_width(problem, b)
                    for b in range(problem.num_inputs, problem.num_buffers))
        block = 128
        with tempfile.TemporaryDirectory() as tmp:
            include = os.path.join(tmp, "include")
            os.makedirs(include)
            for name, body in (
                ("cuda_runtime.h", STUB_RUNTIME),
                ("cuda_fp16.h", STUB_FP16),
                ("cuda_bf16.h", STUB_FP16),
            ):
                with open(os.path.join(include, name), "w", encoding="utf-8") as handle:
                    handle.write(body)

            # buffer data: text file, one line per buffer
            data_path = os.path.join(tmp, "buffers.txt")
            with open(data_path, "w", encoding="utf-8") as handle:
                for b in range(problem.num_buffers + problem.num_index):
                    # outputs start zeroed: emulation runs with
                    # zero_output_buffers == true, exactly like the launcher
                    is_output = problem.num_inputs <= b < problem.num_buffers
                    values = ([0.0] * cg.buffer_num_elements(problem, b) if is_output
                              else buffers[b])
                    handle.write(" ".join(repr(float(v)) for v in values))
                    handle.write("\n")

            out_path = os.path.join(tmp, "out.txt")
            driver = os.path.join(tmp, "driver.cpp")
            nb_all = problem.num_buffers + problem.num_index
            ctype_of = {
                int(D.kFloat32): "float",
                int(D.kFloat64): "double",
                int(D.kInt32): "int",
                int(D.kInt64): "long long",
            }
            types = [ctype_of[int(problem.dtypes[b])] for b in range(nb_all)]
            with open(driver, "w", encoding="utf-8") as handle:
                handle.write('#include <cstdio>\n#include <cstdlib>\n#include <vector>\n')
                handle.write('#include "kernel.inc"\n\n')
                handle.write("uint3 blockIdx{0,0,0}, threadIdx{0,0,0}, blockDim{1,1,1}, gridDim{1,1,1};\n")
                handle.write("int main(int argc, char** argv) {\n")
                handle.write("  FILE* in = std::fopen(argv[1], \"r\");\n")
                handle.write("  std::vector<double> raw[%d];\n" % nb_all)
                handle.write("  for (int b = 0; b < %d; ++b) {\n" % nb_all)
                handle.write("    int ch; while ((ch = std::fgetc(in)) == '\\n') {}\n")
                handle.write("    std::ungetc(ch, in);\n")
                handle.write("    for (;;) {\n")
                handle.write("      double v; if (std::fscanf(in, \"%lf\", &v) != 1) break;\n")
                handle.write("      raw[b].push_back(v); ch = std::fgetc(in);\n")
                handle.write("      if (ch == '\\n' || ch == EOF) break;\n")
                handle.write("    }\n")
                handle.write("  }\n")
                handle.write("  std::fclose(in);\n")
                for b in range(nb_all):
                    handle.write("  std::vector<%s> d%d(raw[%d].begin(), raw[%d].end());\n"
                                 % (types[b], b, b, b))
                    handle.write("  %s* p%d = d%d.data();\n" % (types[b], b, b))
                handle.write("  const int batch_total = %d;\n" % problem.total_batch)
                handle.write("  const int width = %d;\n" % width)
                handle.write("  const int block = %d;\n" % block)
                handle.write("  for (int b = 0; b < batch_total; ++b) {\n")
                handle.write("    for (int bx = 0; bx * block < width; ++bx) {\n")
                handle.write("      for (int tx = 0; tx < block; ++tx) {\n")
                handle.write("        blockIdx.x = (unsigned)bx; blockIdx.y = (unsigned)b; blockIdx.z = 0;\n")
                handle.write("        threadIdx.x = (unsigned)tx; threadIdx.y = 0; threadIdx.z = 0;\n")
                handle.write("        blockDim.x = (unsigned)block; blockDim.y = 1; blockDim.z = 1;\n")
                handle.write("        %s::%s(%s);\n" % (ns, entry, params))
                handle.write("      }\n    }\n  }\n")
                handle.write("  FILE* out = std::fopen(argv[2], \"w\");\n")
                for b in range(problem.num_inputs, problem.num_buffers):
                    handle.write("  std::fprintf(out, \"BUF %d\");\n" % b)
                    handle.write("  for (std::size_t i = 0; i < d%d.size(); ++i)"
                                 " std::fprintf(out, \" %%.9g\", (double)d%d[i]);\n" % (b, b))
                    handle.write("  std::fprintf(out, \"\\n\");\n")
                handle.write("  std::fclose(out);\n  return 0;\n}\n")

            with open(os.path.join(tmp, "kernel.inc"), "w", encoding="utf-8") as handle:
                handle.write(kernel_part)

            binary = os.path.join(tmp, "emu")
            proc = subprocess.run(
                [gxx, "-std=c++17", "-O1", "-I", include, "-I", tmp, driver, "-o", binary],
                capture_output=True,
                text=True,
            )
            if proc.returncode != 0:
                return False, "%s: g++ host-emulation build failed: %s" % (
                    label, (proc.stderr or proc.stdout).strip()[:240])
            run = subprocess.run([binary, data_path, out_path], capture_output=True, text=True)
            if run.returncode != 0:
                return False, "%s: host emulation exited %d" % (label, run.returncode)
            emulated = {}
            with open(out_path, encoding="utf-8") as handle:
                for line in handle:
                    parts = line.split()
                    if parts and parts[0] == "BUF":
                        emulated[int(parts[1])] = [float(x) for x in parts[2:]]

        want = plan.evaluate(feed(problem, buffers))
        for buffer_id, values in sorted(emulated.items()):
            diff = max_abs_diff(to_array(values), to_array(want[buffer_id]))
            worst = max(worst, diff)
            if not (diff < 1e-4):
                return False, "%s buffer %d: kernel vs plan max|diff| = %.3e" % (
                    label, buffer_id, diff)
        checked += 1
    if checked == 0:
        return True, "skipped (no f32 case)"
    return True, "%d generated kernels executed on the host, max|diff| = %.2e" % (checked, worst)


def check_cpp_emitter(nvcc):
    """The C++ side emitter (what compile_uniform_1d_cuda feeds to NVRTC) must be valid."""
    gxx = shutil.which("g++")
    if not gxx or not os.path.exists(CPP_SOURCE):
        return True, "skipped"
    with tempfile.TemporaryDirectory() as tmp:
        binary = os.path.join(tmp, "emit")
        proc = subprocess.run(
            [gxx, "-std=c++17", "-x", "c++", "-DKC_U1D_EMIT_MAIN", "-I", CPP_INCLUDE,
             CPP_SOURCE, "-o", binary],
            capture_output=True, text=True,
        )
        if proc.returncode != 0:
            return False, "g++ build failed: %s" % (proc.stderr or proc.stdout).strip()[:240]
        run = subprocess.run([binary], capture_output=True, text=True)
        if run.returncode != 0:
            return False, "emit main exited %d" % run.returncode
        source = run.stdout
        if 'extern "C" __global__' not in source or "TODO" in source:
            return False, "emitted source looks wrong"
        if nvcc:
            cu = os.path.join(tmp, "cpp_gen.cu")
            ptx = os.path.join(tmp, "cpp_gen.ptx")
            with open(cu, "w", encoding="utf-8") as handle:
                handle.write(source)
            proc = subprocess.run(
                [nvcc, "-std=c++17", "-ptx", "-arch=sm_90", cu, "-o", ptx],
                capture_output=True, text=True,
            )
            if proc.returncode != 0:
                return False, "nvcc rejected the C++-emitted source: %s" % (
                    (proc.stderr or proc.stdout).strip()[:240])
    return True, "%d bytes of C++-emitted source%s" % (
        len(source), ", nvcc ok" if nvcc else "")


def check_cpp_syntax():
    """`g++ -fsyntax-only` on the reference interpreter (no CUDA required)."""
    gxx = shutil.which("g++")
    if not gxx or not os.path.exists(CPP_SOURCE):
        return True, "skipped"
    proc = subprocess.run(
        [gxx, "-std=c++17", "-x", "c++", "-fsyntax-only", "-I", CPP_INCLUDE, CPP_SOURCE],
        capture_output=True,
        text=True,
    )
    if proc.returncode != 0:
        return False, (proc.stderr or proc.stdout).strip()[:300]
    return True, "g++ -std=c++17 -fsyntax-only ok"


def main():
    nvcc = find_nvcc()
    print("uniform_1d code generator conformance tests")
    print("  python      : %s" % sys.version.split()[0])
    print("  numpy       : %s" % ("yes" if _np is not None else "no (pure-Python fallback)"))
    print("  nvcc        : %s" % (nvcc or "not found (PTX checks skipped)"))
    print("")

    rows = []
    ok = True
    for label, factory in CASES:
        try:
            row, passed = check_case(label, factory, nvcc)
        except Exception:  # noqa: BLE001
            traceback.print_exc()
            row = {
                "case": label,
                "plan": "-",
                "brute": "FAIL",
                "det": "-",
                "nvcc": "-",
                "note": "exception (see traceback)",
            }
            passed = False
        rows.append(row)
        ok = ok and passed

    header = (
        "%-32s %-10s %-6s %-4s %-5s %s" % ("case", "max|err|", "brute", "det", "nvcc", "note")
    )
    print(header)
    print("-" * len(header))
    for row in rows:
        print(
            "%-32s %-10s %-6s %-4s %-5s %s"
            % (row["case"], row["plan"], row["brute"], row["det"], row["nvcc"], row["note"])
        )
    print("")

    failures = check_argument_validation()
    if failures:
        ok = False
        print("argument validation: FAIL")
        for item in failures:
            print("  - %s" % item)
    else:
        print("argument validation: ok (%d negative cases + 1 positive)" % 6)
    print("")

    backend_ok, backend_msg = check_backends(nvcc)
    print("%-28s : %s -- %s" % ("backends", "ok" if backend_ok else "FAIL", backend_msg))
    ok = ok and backend_ok

    for label, checker in (
        ("C++ reference interpreter", check_cpp_reference),
        ("emitted kernel (host exec)", check_host_emulation),
        ("C++ side emitter", lambda: check_cpp_emitter(nvcc)),
        ("C++ syntax check", check_cpp_syntax),
    ):
        try:
            passed, message = checker()
        except Exception:  # noqa: BLE001
            traceback.print_exc()
            passed, message = False, "exception"
        print("%-28s : %s -- %s" % (label, "ok" if passed else "FAIL", message))
        ok = ok and passed
    print("")

    print("RESULT: %s" % ("PASS" if ok else "FAIL"))
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
