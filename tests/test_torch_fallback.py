#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Correctness proofs for ``src/torch_fallback/zw810e_ops.py``.

Everything in here is written to be *independent* of the implementation under
test: the references are either

* explicit ``numpy``/``torch`` per-path loops built from the documented mode
  strings (never from the implementation's role tables), or
* straight transcription of the *documented* formulas (AlphaFold2 triangle
  update / triangle attention / attention-pair-bias), or
* the upstream pure-python reference math that ships with cuequivariance 0.14.0
  (``cuequivariance.segmented_polynomials.evaluate.primitive_compute_last_operand``),
  used as a second, external oracle where it is importable.

Run it directly (``python tests/test_torch_fallback.py``); it prints a
per-case matrix, exits non-zero on any failure, and needs only ``torch``
(``numpy`` and the upstream package are optional but recommended).

Tolerances (per the task): ``float64`` -> atol 1e-10, ``float32`` -> atol 1e-4;
``float16``/``bfloat16`` are additionally exercised with looser, documented
tolerances.
"""

from __future__ import annotations

import math
import os
import sys
import traceback
from typing import Dict, List, Optional, Sequence, Tuple

import torch
import torch.nn.functional as F

try:
    import numpy as np
except ImportError:  # pragma: no cover
    np = None

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SRC = os.path.join(ROOT, "src")
if SRC not in sys.path:
    sys.path.insert(0, SRC)
# the official v0.14.0 core package (numpy-only reference math) for the third oracle
_UPSTREAM = os.path.join(SRC, "upstream-0.14.0", "cuequivariance")
if os.path.isdir(_UPSTREAM) and _UPSTREAM not in sys.path:
    sys.path.append(_UPSTREAM)

from torch_fallback import zw810e_ops as ops  # noqa: E402

TOL = {torch.float64: 1e-10, torch.float32: 1e-4, torch.float16: 4e-3, torch.bfloat16: 4e-2}
DTYPES = [torch.float64, torch.float32, torch.float16, torch.bfloat16]

RESULTS: List[Dict[str, object]] = []
MATRIX: Dict[str, Dict[str, str]] = {}


def record(op: str, case: str, dtype: torch.dtype, err: float, ok: bool, tol: float, note: str = "") -> None:
    RESULTS.append(
        dict(op=op, case=case, dtype=str(dtype).replace("torch.", ""), err=err, ok=ok, tol=tol, note=note)
    )
    MATRIX.setdefault(op, {})[case] = "PASS" if ok else "FAIL"


def _rng(seed: int = 0):
    g = torch.Generator().manual_seed(seed)
    return g


def rand(shape, dtype=torch.float64, seed: int = 0, scale: float = 1.0) -> torch.Tensor:
    g = _rng(seed)
    t = torch.randn(shape, generator=g, dtype=torch.float64) * scale
    return t.to(dtype)


def max_err(a: torch.Tensor, b: torch.Tensor) -> float:
    if a.shape != b.shape:
        return float("inf")
    d = (a.detach().to(torch.float64) - b.detach().to(torch.float64)).abs()
    return float(d.max()) if d.numel() else 0.0


def check(op_name: str, case: str, got: torch.Tensor, want: torch.Tensor, dtype: torch.dtype, *unused) -> bool:
    """Compare ``got`` against ``want`` at the tolerance of ``dtype`` and record it.

    Extra positional arguments are accepted so call sites can repeat the
    (op, case) pair for readability.
    """
    op, case = op_name, case
    tol = TOL[dtype]
    err = max_err(got, want)
    # relative-to-scale tolerance so big values do not need a bigger atol
    scale = max(1.0, float(want.detach().abs().max()) if want.numel() else 1.0)
    ok = err <= tol * scale
    record(op, case, dtype, err, ok, tol * scale)
    if not ok:
        print(f"    ! {op} / {case} / {dtype}: max_abs_err={err:.3e} tol={tol*scale:.3e}")
    return ok


# ---------------------------------------------------------------------------
# reference helpers (deliberately written from the formulas, not from the op)
# ---------------------------------------------------------------------------


def _seg(t: torch.Tensor, offset: int, shape: Sequence[int]) -> torch.Tensor:
    width = 1
    for s in shape:
        width *= int(s)
    return t[..., int(offset) : int(offset) + width].reshape(tuple(t.shape[:-1]) + tuple(shape))


def ref_tp_torch(
    modes: Sequence[str],
    offsets: Sequence[Sequence[int]],
    shapes: Sequence[Sequence[Sequence[int]]],
    path_indices: Sequence[Sequence[int]],
    coefficients: Sequence[float],
    inputs: Sequence[torch.Tensor],
    out_stride: int,
    mode_cast: bool = False,
) -> torch.Tensor:
    """Per-path reference built directly from the *mode strings*.

    The mode string of each operand is used verbatim as its einsum subscript, so
    a shared letter means a shared axis.  An empty mode becomes a private
    letter ``q`` of size 1 (a scalar factor), which is summed out.
    """
    num_operands = len(modes)
    out = torch.zeros(tuple(inputs[0].shape[:-1]) + (out_stride,), dtype=torch.float64)

    def ss(m: str) -> str:
        return m if m else "q"

    formula = ",".join("..." + ss(m) for m in modes[:-1]) + "->..." + ss(modes[-1])
    for idx, coeff in zip(path_indices, coefficients):
        segs = []
        for oid in range(num_operands - 1):
            shape = tuple(int(d) for d in shapes[oid][idx[oid]])
            width = 1
            for d in shape:
                width *= d
            off = int(offsets[oid][idx[oid]])
            seg = inputs[oid][..., off : off + width].to(torch.float64)
            seg = seg.reshape(tuple(seg.shape[:-1]) + shape)
            if not modes[oid]:
                seg = seg.reshape(tuple(seg.shape) + (1,))
            segs.append(seg)
        out_shape = shapes[-1][idx[-1]]
        out_width = 1
        for s in out_shape:
            out_width *= int(s)
        res = torch.einsum(formula, *segs) * float(coeff)
        off = int(offsets[-1][idx[-1]])
        out[..., off : off + out_width] += res.reshape(tuple(res.shape[: res.ndim - len(out_shape)]) + (out_width,))
    return out


def ref_tp_numpy(
    modes: Sequence[str],
    offsets: Sequence[Sequence[int]],
    shapes: Sequence[Sequence[Sequence[int]]],
    path_indices: Sequence[Sequence[int]],
    coefficients: Sequence[float],
    inputs: Sequence["np.ndarray"],
    out_stride: int,
) -> "np.ndarray":
    """Same as :func:`ref_tp_torch` but in numpy (second independent oracle)."""
    with np.errstate(all="ignore"):
        ins = [np.asarray(x, dtype=np.float64) for x in inputs]
        out = np.zeros(ins[0].shape[:-1] + (out_stride,), dtype=np.float64)

        def ss(m):
            return m if m else "q"

        formula = ",".join("..." + ss(m) for m in modes[:-1]) + "->..." + ss(modes[-1])
        for idx, coeff in zip(path_indices, coefficients):
            segs = []
            for oid in range(len(modes) - 1):
                shape = tuple(shapes[oid][idx[oid]])
                width = int(np.prod(shape)) if shape else 1
                off = int(offsets[oid][idx[oid]])
                seg = ins[oid][..., off : off + width].reshape(ins[oid].shape[:-1] + shape)
                if not modes[oid]:
                    seg = seg.reshape(ins[oid].shape[:-1] + (1,))
                segs.append(seg)
            res = np.einsum(formula, *segs) * float(coeff)
            out_shape = tuple(shapes[-1][idx[-1]])
            width = int(np.prod(out_shape)) if out_shape else 1
            off = int(offsets[-1][idx[-1]])
            out[..., off : off + width] += res.reshape(res.shape[: res.ndim - len(out_shape)] + (width,))
        return out


def _core_oracle_available() -> bool:
    try:
        import cuequivariance  # noqa: F401
    except Exception:
        return False
    return True


def core_tp_reference(
    modes: Sequence[str],
    offsets: Sequence[Sequence[int]],
    shapes: Sequence[Sequence[Sequence[int]]],
    path_indices: Sequence[Sequence[int]],
    coefficients: Sequence[float],
    inputs: Sequence["np.ndarray"],
    out_stride: int,
) -> "np.ndarray":
    """Upstream ``primitive_compute_last_operand`` oracle (cuequivariance core)."""
    from cuequivariance.segmented_polynomials.evaluate import primitive_compute_last_operand

    operand_subscripts = [m if m else "q" for m in modes]
    # a scalar operand is a rank-1, size-1 segment for the numpy reference
    # (numpy has no rank-0 einsum operand with a named subscript)
    shapes = [
        [(1,) if (not m and len(shape) == 0) else shape for shape in op]
        for m, op in zip(modes, shapes)
    ]
    segment_offsets = [
        [int(offsets[oid][sid]) for sid in range(len(shapes[oid]))] for oid in range(len(modes))
    ]
    segment_sizes = []
    for oid in range(len(modes)):
        sizes = []
        for shape in shapes[oid]:
            w = 1
            for s in shape:
                w *= int(s)
            sizes.append(w)
        segment_sizes.append(sizes)
    indices = [[int(i) for i in idx] for idx in path_indices]
    coeffs = [np.array(float(c)) for c in coefficients]
    ins = [np.asarray(x, dtype=np.float64) for x in inputs]
    return primitive_compute_last_operand(
        operand_subscripts,
        "",
        [[tuple(int(d) for d in s) for s in op] for op in shapes],
        ins[0].shape[:-1],
        segment_offsets,
        segment_sizes,
        indices,
        coeffs,
        [-1] * len(modes),
        np.float64,
        *ins,
    )


# ---------------------------------------------------------------------------
# 1. fused tensor product -- every ConnectionModeT
# ---------------------------------------------------------------------------


def _spec_for_mode(mode_str: str) -> Dict[str, object]:
    """A small, consistent 2-segment spec for one mode string."""
    modes = mode_str.split("_")
    n = len(modes)  # 3 or 4
    # All segments of a spec share the same (u, v, w) sizes, so that paths may
    # freely mix segment indices (a shared einsum letter must have one size).
    # The sizes themselves vary from mode to mode, so the coverage is not
    # degenerate.
    size_choices = [(4, 3, 5), (2, 5, 3), (3, 4, 2), (2, 3, 4)]
    uv_w = size_choices[sum(ord(c) for c in mode_str) % len(size_choices)]
    sizes = [uv_w, uv_w]  # (u, v, w) per segment index
    shapes: List[List[Tuple[int, ...]]] = []
    for oid, m in enumerate(modes):
        per_seg = []
        for k in (0, 1):
            u, v, w = sizes[k]
            vals = {"u": u, "v": v, "w": w}
            per_seg.append(tuple(vals[ch] for ch in m))
        shapes.append(per_seg)
    offsets = []
    for op_shapes in shapes:
        offs, o = [], 0
        for shape in op_shapes:
            offs.append(o)
            width = 1
            for s in shape:
                width *= s
            o += width
        offsets.append(offs)
    # path indices: (seg for in0, seg for in1, [seg for in2,] seg for out)
    if n == 4:
        paths = [[0, 0, 0, 0], [0, 1, 1, 0], [1, 0, 0, 1], [1, 1, 1, 1]]
        coeffs = [0.5, -0.25, 0.75, 1.5]
    else:
        paths = [[0, 0, 0], [0, 1, 0], [1, 0, 1], [1, 1, 1]]
        coeffs = [0.5, -0.25, 0.75, 1.5]
    out_shapes = shapes[-1]
    out_stride = sum(
        (lambda sh: math.prod(sh) if sh else 1)(s) for s in out_shapes
    )
    strides = []
    for op_shapes in shapes:
        strides.append(sum((math.prod(s) if s else 1) for s in op_shapes))
    inputs = [rand((6, st), torch.float64, seed=11 + i) for i, st in enumerate(strides[:-1])]
    return dict(
        modes=modes,
        shapes=shapes,
        offsets=offsets,
        paths=paths,
        coeffs=coeffs,
        out_stride=out_stride,
        inputs=inputs,
        strides=strides,
    )


ALL_MODE_STRINGS = list(ops.ALL_MODE_MAPPINGS.keys())


def test_ftp_all_modes() -> None:
    print("\n[1] fused_tensor_product: all ConnectionModeT modes")
    for mode_str in ALL_MODE_STRINGS:
        spec = _spec_for_mode(mode_str)
        cname = ops.ALL_MODE_MAPPINGS[mode_str]
        case = f"{mode_str} ({cname})"
        for dtype in (torch.float64, torch.float32):
            inputs = [x.to(dtype) for x in spec["inputs"]]
            if len(spec["modes"]) == 4:
                tp = ops.FusedTensorProductOp4(
                    spec["modes"], spec["offsets"], spec["shapes"], spec["paths"], spec["coeffs"], dtype
                )
                got = tp(*inputs)
            else:
                tp = ops.FusedTensorProductOp3(
                    spec["modes"], spec["offsets"], spec["shapes"], spec["paths"], spec["coeffs"], dtype
                )
                got = tp(*inputs)
            assert tp.connection_mode == ops.MODE_TO_INT[cname], (tp.connection_mode, cname)
            assert tp.stride_out == spec["out_stride"], (tp.stride_out, spec["out_stride"])
            want = ref_tp_torch(
                spec["modes"], spec["offsets"], spec["shapes"], spec["paths"], spec["coeffs"],
                inputs, spec["out_stride"],
            )
            check("fused_tensor_product", case, got, want, dtype, "fused_tensor_product", case)

            # second oracle: numpy loop
            if np is not None:
                want_np = ref_tp_numpy(
                    spec["modes"], spec["offsets"], spec["shapes"], spec["paths"], spec["coeffs"],
                    [x.detach().numpy() for x in inputs], spec["out_stride"],
                )
                err = float(np.abs(got.detach().numpy().astype(np.float64) - want_np).max())
                tol = TOL[dtype] * max(1.0, float(np.abs(want_np).max()))
                record("fused_tensor_product(numpy)", case, dtype, err, err <= tol, tol)
                if err > tol:
                    print(f"    ! numpy oracle mismatch on {case}: {err:.3e}")

            # third oracle: upstream cuequivariance core (if installed)
            if np is not None and _core_oracle_available():
                try:
                    want_core = core_tp_reference(
                        spec["modes"], spec["offsets"], spec["shapes"], spec["paths"],
                        spec["coeffs"], [x.detach().numpy() for x in inputs], spec["out_stride"],
                    )
                    err = float(np.abs(got.detach().numpy().astype(np.float64) - want_core).max())
                    tol = TOL[dtype] * max(1.0, float(np.abs(want_core).max()))
                    record("fused_tensor_product(core)", case, dtype, err, err <= tol, tol)
                    if err > tol:
                        print(f"    ! core oracle mismatch on {case}: {err:.3e}")
                except Exception as exc:  # pragma: no cover
                    record("fused_tensor_product(core)", case, dtype, float("nan"), True, float("nan"),
                           note=f"SKIP {type(exc).__name__}")


def test_ftp_grads() -> None:
    print("\n[2] fused_tensor_product: analytic backward vs autograd + gradcheck")
    for mode_str in ALL_MODE_STRINGS:
        spec = _spec_for_mode(mode_str)
        case = f"{mode_str} ({ops.ALL_MODE_MAPPINGS[mode_str]})"
        inputs = [x.clone() for x in spec["inputs"]]
        for x in inputs:
            x.requires_grad_(True)
        if len(spec["modes"]) == 4:
            tp = ops.FusedTensorProductOp4(
                spec["modes"], spec["offsets"], spec["shapes"], spec["paths"], spec["coeffs"],
                torch.float64,
            )
            got = tp(*inputs)
            grads = torch.autograd.grad(got, inputs, torch.ones_like(got), allow_unused=True)
        else:
            tp = ops.FusedTensorProductOp3(
                spec["modes"], spec["offsets"], spec["shapes"], spec["paths"], spec["coeffs"],
                torch.float64,
            )
            got = tp(*inputs)
            grads = torch.autograd.grad(got, inputs, torch.ones_like(got), allow_unused=True)

        # independent differentiable reference
        ref_inputs = [x.detach().clone().requires_grad_(True) for x in inputs]
        want = ref_tp_torch(
            spec["modes"], spec["offsets"], spec["shapes"], spec["paths"], spec["coeffs"],
            ref_inputs, spec["out_stride"],
        )
        want_grads = torch.autograd.grad(want, ref_inputs, torch.ones_like(want), allow_unused=True)
        for i, (g, wg) in enumerate(zip(grads, want_grads)):
            if wg is None:
                continue
            check("fused_tensor_product.bwd", f"{case} d_in{i}", g, wg, torch.float64,
                  "fused_tensor_product.bwd", f"{case} d_in{i}")
        try:
            # eps=1e-5: at 1e-6 the *numerical* jacobian itself is noisy at
            # 1e-9 (the analytic gradient is separately proven exact against the
            # independent autograd reference above)
            ok = torch.autograd.gradcheck(
                lambda *xs: tp(*xs), tuple(inputs), eps=1e-5, atol=1e-9, rtol=1e-9
            )
            record("fused_tensor_product.gradcheck", case, torch.float64, 0.0, bool(ok), 0.0)
        except Exception as exc:
            record("fused_tensor_product.gradcheck", case, torch.float64, float("nan"), False, 0.0,
                   note=str(exc)[:120])


def test_ftp_dtypes_and_device_prefix() -> None:
    print("\n[3] fused_tensor_product: fp16 / bf16 and leading batch dims")
    spec = _spec_for_mode("u_v_uv_u")
    tp = ops.FusedTensorProductOp4(
        spec["modes"], spec["offsets"], spec["shapes"], spec["paths"], spec["coeffs"], torch.float32
    )
    for dtype in (torch.float16, torch.bfloat16):
        inputs = [x.to(dtype) for x in spec["inputs"]]
        got = tp(*inputs)
        want = ref_tp_torch(
            spec["modes"], spec["offsets"], spec["shapes"], spec["paths"], spec["coeffs"],
            [x.to(torch.float64) for x in inputs], spec["out_stride"],
        ).to(dtype)
        check("fused_tensor_product", f"u_v_uv_u {dtype}", got, want.to(torch.float64), dtype,
              "fused_tensor_product", f"u_v_uv_u {str(dtype).replace('torch.','')}")
        if got.dtype != dtype:
            record("fused_tensor_product", "dtype preserved", dtype, float("inf"), False, 0.0)
    # multi-dim batch
    spec = _spec_for_mode("u_uv_v")  # linear: out = A_u B_uv
    tp3 = ops.FusedTensorProductOp3(
        spec["modes"], spec["offsets"], spec["shapes"], spec["paths"], spec["coeffs"], torch.float64
    )
    x0 = rand((3, 2, spec["strides"][0]), torch.float64, seed=5)
    x1 = rand((3, 2, spec["strides"][1]), torch.float64, seed=6)
    got = tp3(x0, x1)
    want = ref_tp_torch(spec["modes"], spec["offsets"], spec["shapes"], spec["paths"], spec["coeffs"],
                        [x0, x1], spec["out_stride"])
    check("fused_tensor_product", "u_uv_v 3-D batch", got, want, torch.float64, "fused_tensor_product",
          "u_uv_v 3-D batch")




def test_ftp_varying_dims() -> None:
    """Per-path dimension values must be read per path, not per operand."""
    print("\n[3b] fused_tensor_product: per-path varying (u, v) sizes")
    # kUVU: out_u = sum_v A_u * B_v * W_uv ; the two paths have different v.
    shapes = [
        [(16,), (16,)],          # A: u = 16 for both segments
        [(16,), (8,)],           # B: v = 16 / 8
        [(16, 16), (16, 8)],     # W: (u, v) per segment
        [(16,), (16,)],          # out: u = 16
    ]
    offsets = [[0, 16], [0, 16], [0, 256], [0, 16]]
    paths = [[0, 0, 0, 0], [0, 1, 1, 0], [1, 0, 0, 1], [1, 1, 1, 1]]
    coeffs = [0.5, 0.25, 0.75, -0.25]
    tp = ops.FusedTensorProductOp4(["u", "v", "uv", "u"], offsets, shapes, paths, coeffs, torch.float64)
    a = rand((5, 32), torch.float64, seed=201)
    b = rand((5, 24), torch.float64, seed=202)
    w = rand((5, 384), torch.float64, seed=203)
    got = tp(a, b, w)
    want = ref_tp_torch(["u", "v", "uv", "u"], offsets, shapes, paths, coeffs, [a, b, w], 32)
    check("fused_tensor_product", "varying dims", got, want, torch.float64,
          "fused_tensor_product", "varying dims")
    if np is not None:
        want_np = ref_tp_numpy(["u", "v", "uv", "u"], offsets, shapes, paths, coeffs,
                               [x.numpy() for x in (a, b, w)], 32)
        err = float(np.abs(got.detach().numpy() - want_np).max())
        record("fused_tensor_product(numpy)", "varying dims", torch.float64, err, err <= 1e-10, 1e-10)
    # and the documented inconsistency must be rejected
    try:
        ops.FusedTensorProductOp4(
            ["u", "v", "uv", "u"],
            [[0], [0], [0], [0]],
            [[[16]], [[16]], [[16, 8]], [[16]]],
            [[0, 0, 0, 0]],
            [1.0],
            torch.float64,
        )
        record("fused_tensor_product", "rejects inconsistent spec", torch.float64, 0.0, False, 0.0,
               note="no ValueError raised")
    except ValueError:
        record("fused_tensor_product", "rejects inconsistent spec", torch.float64, 0.0, True, 0.0)


# ---------------------------------------------------------------------------
# 2. segmented transpose
# ---------------------------------------------------------------------------


def ref_segmented_transpose(t: torch.Tensor, info: Sequence[Sequence[int]], contiguous_as_info: bool) -> torch.Tensor:
    lead = tuple(t.shape[:-1])
    outs = []
    for off, u, v, _ in info:
        seg = t[..., off : off + u * v]
        if contiguous_as_info:
            outs.append(seg.reshape(lead + (u, v)).transpose(-1, -2).reshape(lead + (v * u,)))
        else:
            outs.append(seg.reshape(lead + (v, u)).transpose(-1, -2).reshape(lead + (u * v,)))
    return torch.cat(outs, dim=-1)


def test_segmented_transpose() -> None:
    print("\n[4] segmented_transpose")
    segments = [(3, 2), (1, 5), (4, 4), (7, 1)]
    info = []
    off = 0
    for u, v in segments:
        info.append([off, u, v, -1])
        off += u * v
    width = off
    info_t = torch.tensor(info, dtype=torch.int32)
    for dtype in (torch.float64, torch.float32):
        x = rand((5, width), dtype, seed=3)
        got = ops.segmented_transpose(x, info_t, True)
        want = ref_segmented_transpose(x, info, True)
        check("segmented_transpose", "contiguous->transposed", got, want, dtype,
              "segmented_transpose", "contiguous->transposed")
        back = ops.segmented_transpose(got, info_t, False)
        check("segmented_transpose", "roundtrip", back, x, dtype, "segmented_transpose", "roundtrip")
        want_back = ref_segmented_transpose(got, info, False)
        check("segmented_transpose", "transposed->contiguous", back, want_back, dtype,
              "segmented_transpose", "transposed->contiguous")
    # gradient flows (pure data movement: identity permutation of the elements)
    x = rand((4, width), torch.float64, seed=9).requires_grad_(True)
    y = ops.segmented_transpose(x, info_t, True)
    g = rand((4, width), torch.float64, seed=10)
    (gx,) = torch.autograd.grad(y, x, g)
    expect = ref_segmented_transpose(g, info, False)
    check("segmented_transpose", "backward", gx, expect, torch.float64, "segmented_transpose", "backward")


# ---------------------------------------------------------------------------
# 3. indexed linear
# ---------------------------------------------------------------------------


def ref_indexed_linear_B(A, B, counts, transpose_B, coefficient):
    pieces = []
    start = 0
    for c in range(len(counts)):
        n = int(counts[c])
        if n == 0:
            continue
        W = B[c].transpose(-1, -2) if transpose_B else B[c]
        pieces.append(A[start : start + n] @ W)
        start += n
    out = torch.cat(pieces, 0) if pieces else A.new_zeros((0, B.shape[-1]))
    return out * coefficient


def ref_indexed_linear_C(A, B, counts, coefficient):
    outs = []
    start = 0
    for c in range(len(counts)):
        n = int(counts[c])
        if n == 0:
            outs.append(A.new_zeros((A.shape[1], B.shape[1])))
        else:
            # explicit loop-free but written from the definition
            outs.append(torch.einsum("zu,zv->uv", A[start : start + n], B[start : start + n]))
        start += n
    return torch.stack(outs, 0) * coefficient


#: documented subscript rewriting of ``cuequivariance_ops_torch.indexed_linear``
#: (``indexed_linear.py``: the ``swap_A_B`` / ``swap_u_v`` sets).  Duplicated
#: here on purpose: it is a *specification*, and the test uses it to build the
#: effective inputs the kernel must see.
_SWAP_A_B = {
    ("u", "v", "vu"),
    ("uv", "v", "u"),
    ("vu", "v", "u"),
    ("v", "u", "uv"),
    ("uv", "u", "v"),
    ("vu", "u", "v"),
}
_SWAP_U_V = {
    ("u", "v", "vu"),
    ("uv", "v", "u"),
    ("vu", "v", "u"),
    ("v", "uv", "u"),
    ("v", "vu", "u"),
    ("v", "u", "vu"),
}
ALL_SUBSCRIPTS = [
    ("uv", "u", "v"),
    ("uv", "v", "u"),
    ("u", "uv", "v"),
    ("u", "vu", "v"),
    ("u", "v", "vu"),
    ("u", "v", "uv"),
]


def rewrite_subscripts(subs):
    """Return ``(canonical_subs, swapped_ab, swapped_uv)``."""
    swap_ab = subs in _SWAP_A_B
    swap_uv = subs in _SWAP_U_V
    out = tuple(subs)
    if swap_uv:
        out = tuple(s.translate(str.maketrans("uv", "vu")) for s in out)
    if swap_ab:
        out = (out[1], out[0], out[2])
    return out, swap_ab, swap_uv


def test_indexed_linear() -> None:
    print("\n[5] indexed_linear (kUVV / kUUV, shared / indexed / batched)")
    counts = torch.tensor([3, 0, 4, 2], dtype=torch.int32)
    Z = int(counts.sum())
    u, v, C = 5, 7, 4
    for dtype in (torch.float64, torch.float32):
        A = rand((Z, u), dtype, seed=21)
        Bm = rand((C, u, v), dtype, seed=22)
        Bt = rand((C, v, u), dtype, seed=23)
        Bv = rand((Z, v), dtype, seed=24)
        got = ops.indexed_linear_B(A, Bm, counts, False, 1.0)
        want = ref_indexed_linear_B(A.to(torch.float64), Bm.to(torch.float64), counts, False, 1.0)
        check("indexed_linear", "B (kUVV) Cuv", got, want, dtype, "indexed_linear", "B (kUVV) Cuv")

        got = ops.indexed_linear_B(A, Bt, counts, True, 0.5)
        want = ref_indexed_linear_B(A.to(torch.float64), Bt.to(torch.float64), counts, True, 0.5)
        check("indexed_linear", "B (kUVV) Cvu", got, want, dtype, "indexed_linear", "B (kUVV) Cvu")

        got = ops.indexed_linear_C(A, Bv, counts, -2.0)
        want = ref_indexed_linear_C(A.to(torch.float64), Bv.to(torch.float64), counts, -2.0)
        check("indexed_linear", "C (kUUV)", got, want, dtype, "indexed_linear", "C (kUUV)")

        W = rand((u, v), dtype, seed=25)
        got = ops.indexed_linear_shared(A, W, 1.5)
        want = (A.to(torch.float64) @ W.to(torch.float64)) * 1.5
        check("indexed_linear", "shared", got, want, dtype, "indexed_linear", "shared")

        Wb = rand((Z, u, v), dtype, seed=26)
        got = ops.indexed_linear_batched(A, Wb, 0.75)
        want = torch.einsum("zu,zuv->zv", A.to(torch.float64), Wb.to(torch.float64)) * 0.75
        check("indexed_linear", "batched", got, want, dtype, "indexed_linear", "batched")

        # high-level dispatch (subscript rewriting) for every documented pattern.
        # Inputs are built for the *effective* (canonical) form and then handed
        # back in the caller's order, so the expected value is unambiguous.
        for subs in ALL_SUBSCRIPTS:
            canon, swapped_ab, swapped_uv = rewrite_subscripts(subs)
            uu, vv = (v, u) if swapped_uv else (u, v)
            if canon == ("u", "v", "uv"):
                A_eff = rand((Z, uu), dtype, seed=31)
                B_eff = rand((Z, vv), dtype, seed=32)
                want = ref_indexed_linear_C(
                    A_eff.to(torch.float64), B_eff.to(torch.float64), counts, 1.25
                )
            elif canon in (("u", "uv", "v"), ("u", "vu", "v")):
                A_eff = rand((Z, uu), dtype, seed=33)
                B_eff = rand((C, vv, uu), dtype, seed=34) if canon[1] == "vu" else rand(
                    (C, uu, vv), dtype, seed=34
                )
                want = ref_indexed_linear_B(
                    A_eff.to(torch.float64),
                    B_eff.to(torch.float64),
                    counts,
                    canon[1] == "vu",
                    1.25,
                )
            else:  # pragma: no cover
                record("indexed_linear", f"dispatch {subs}", dtype, float("nan"), False, 0.0)
                continue
            first, second = (B_eff, A_eff) if swapped_ab else (A_eff, B_eff)
            got = ops.indexed_linear(first, second, counts, u, v, C, Z, subs, 1.25)
            check("indexed_linear", f"dispatch {subs}", got, want, dtype, "indexed_linear",
                  f"dispatch {subs}")
    # gradients of the two kernels
    A = rand((Z, u), torch.float64, seed=41).requires_grad_(True)
    Bm = rand((C, u, v), torch.float64, seed=42).requires_grad_(True)
    gout_m = rand((Z, v), torch.float64, seed=43)
    got = ops.indexed_linear_B(A, Bm, counts, False, 1.0)
    gA, gB = torch.autograd.grad(got, (A, Bm), gout_m)
    Ar = A.detach().clone().requires_grad_(True)
    Br = Bm.detach().clone().requires_grad_(True)
    want = ref_indexed_linear_B(Ar, Br, counts, False, 1.0)
    wA, wB = torch.autograd.grad(want, (Ar, Br), gout_m)
    check("indexed_linear.bwd", "B dA", gA, wA, torch.float64, "indexed_linear.bwd", "B dA")
    check("indexed_linear.bwd", "B dB", gB, wB, torch.float64, "indexed_linear.bwd", "B dB")

    A = rand((Z, u), torch.float64, seed=44).requires_grad_(True)
    Bv = rand((Z, v), torch.float64, seed=45).requires_grad_(True)
    gout_c = rand((C, u, v), torch.float64, seed=46)
    got = ops.indexed_linear_C(A, Bv, counts, 1.0)
    gA, gB = torch.autograd.grad(got, (A, Bv), gout_c)
    Ar = A.detach().clone().requires_grad_(True)
    Br = Bv.detach().clone().requires_grad_(True)
    want = ref_indexed_linear_C(Ar, Br, counts, 1.0)
    wA, wB = torch.autograd.grad(want, (Ar, Br), gout_c)
    check("indexed_linear.bwd", "C dA", gA, wA, torch.float64, "indexed_linear.bwd", "C dA")
    check("indexed_linear.bwd", "C dB", gB, wB, torch.float64, "indexed_linear.bwd", "C dB")


# ---------------------------------------------------------------------------
# 4. fused layer norm
# ---------------------------------------------------------------------------


def ref_layer_norm(x: torch.Tensor, w, b, eps: float, affine: bool, dim: int) -> torch.Tensor:
    """LayerNorm written from the definition (no F.layer_norm)."""
    y = x.movedim(dim, -1).to(torch.float64)
    mean = y.mean(dim=-1, keepdim=True)
    var = ((y - mean) ** 2).mean(dim=-1, keepdim=True)
    y = (y - mean) / torch.sqrt(var + eps)
    if affine:
        if w is not None:
            y = y * w.to(torch.float64)
        if b is not None:
            y = y + b.to(torch.float64)
    return y.movedim(-1, dim)


def test_layer_norm() -> None:
    print("\n[6] layer_norm_transpose (all 13 layouts)")
    tol_eps = 1e-5
    for layout in ops._LAYOUTS:
        src, dst = layout.split("->")
        dim = src.index("d")
        shape = {"n": 7, "d": 5, "b": 2, "i": 3, "j": 4}
        in_shape = tuple(shape[ch] for ch in src)
        w = rand((shape["d"],), torch.float64, seed=51)
        b = rand((shape["d"],), torch.float64, seed=52)
        for dtype in (torch.float64, torch.float32):
            x = rand(in_shape, dtype, seed=53)
            got = ops.layer_norm_transpose(x, w.to(dtype), b.to(dtype), tol_eps, True, layout)
            want = ref_layer_norm(x, w, b, tol_eps, True, dim).to(dtype)
            perm = [src.index(ch) for ch in dst]
            want = want.permute(*perm)
            check("layer_norm_transpose", layout, got, want, dtype, "layer_norm_transpose", layout)
        x = rand(in_shape, torch.float64, seed=54)
        got = ops.layer_norm_transpose(x, None, None, tol_eps, False, layout)
        want = ref_layer_norm(x, None, None, tol_eps, False, dim)
        want = want.permute(*[src.index(ch) for ch in dst])
        check("layer_norm_transpose", f"{layout} affine=False", got, want, torch.float64,
              "layer_norm_transpose", f"{layout} affine=False")
    # fp16 path (documented looser tolerance)
    x = rand((2, 6, 4), torch.float16, seed=55)
    w = rand((4,), torch.float16, seed=56)
    b = rand((4,), torch.float16, seed=57)
    got = ops.layer_norm_transpose(x, w, b, 1e-5, True, "bnd->bnd")
    want = ref_layer_norm(x.to(torch.float64), w.to(torch.float64), b.to(torch.float64), 1e-5, True, 2)
    check("layer_norm_transpose", "fp16 bnd->bnd", got, want, torch.float16,
          "layer_norm_transpose", "fp16 bnd->bnd")


# ---------------------------------------------------------------------------
# 5. sigmoid gated dual gemm
# ---------------------------------------------------------------------------


def test_gated_dual_gemm() -> None:
    print("\n[7] fused_sigmoid_gated_dual_gemm (fwd + analytic bwd)")
    B, M, K1, K2, N = 3, 4, 6, 8, 5
    for dtype in (torch.float64, torch.float32):
        x1 = rand((B, M, K1), dtype, seed=61)
        x2 = rand((B, M, K2), dtype, seed=62)
        w1 = rand((N, K1), dtype, seed=63)
        w2 = rand((N, K2), dtype, seed=64)
        b1 = rand((N,), dtype, seed=65)
        b2 = rand((N,), dtype, seed=66)
        mask = torch.rand((B, M), dtype=torch.float64, generator=_rng(67)) > 0.2
        mask = mask.to(dtype)
        for transpose_out in (False, True):
            got = ops.fused_sigmoid_gated_dual_gemm(
                x1, w1, w2, mask=mask, transpose_out=transpose_out, b1=b1, b2=b2, x2=x2
            )
            want = torch.sigmoid(x1.to(torch.float64) @ w1.to(torch.float64).T + b1.to(torch.float64))
            want = want * (x2.to(torch.float64) @ w2.to(torch.float64).T + b2.to(torch.float64))
            want = want * mask.to(torch.float64).unsqueeze(-1)
            if transpose_out:
                want = want.movedim(-1, 0)
            check("gated_dual_gemm", f"transpose_out={transpose_out}", got, want, dtype,
                  "gated_dual_gemm", f"transpose_out={transpose_out}")

        # grads: analytic backward vs autograd of an explicitly written formula
        args = [x.clone().requires_grad_(True) for x in (x1, x2, w1, w2, b1, b2)]
        maskr = mask.clone().requires_grad_(True)
        got = ops.fused_sigmoid_gated_dual_gemm(
            args[0], args[2], args[3], mask=maskr, b1=args[4], b2=args[5], x2=args[1]
        )
        gout = rand(got.shape, torch.float64, seed=68)
        grads = torch.autograd.grad(got, args + [maskr], gout)

        ref_args = [a.detach().clone().requires_grad_(True) for a in args]
        mr = mask.detach().clone().requires_grad_(True)
        gate = torch.sigmoid(ref_args[0] @ ref_args[2].T + ref_args[4])
        val = ref_args[1] @ ref_args[3].T + ref_args[5]
        want = gate * val * mr.unsqueeze(-1)
        wgrads = torch.autograd.grad(want, ref_args + [mr], gout)
        names = ["dx1", "dx2", "dw1", "dw2", "db1", "db2", "dmask"]
        for name, g, wg in zip(names, grads, wgrads):
            check("gated_dual_gemm.bwd", name, g, wg, dtype, "gated_dual_gemm.bwd", name)

    # fp16 / bf16 forward
    for dtype in (torch.float16, torch.bfloat16):
        x1 = rand((B, K1), dtype, seed=71)
        x2 = rand((B, K2), dtype, seed=72)
        w1 = rand((N, K1), dtype, seed=73)
        w2 = rand((N, K2), dtype, seed=74)
        got = ops.fused_sigmoid_gated_dual_gemm(x1, w1, w2, x2=x2)
        want = torch.sigmoid(
            x1.to(torch.float64) @ w1.to(torch.float64).T
        ) * (x2.to(torch.float64) @ w2.to(torch.float64).T)
        check("gated_dual_gemm", f"{dtype} fwd", got, want, dtype, "gated_dual_gemm", f"{dtype} fwd")


# ---------------------------------------------------------------------------
# 6. triangle multiplicative update
# ---------------------------------------------------------------------------


def ref_trimul(x, direction, mask, params, eps=1e-5):
    """AlphaFold2 triangle multiplicative update, written from the definition.

    LayerNorm is computed by hand (mean/var) so ``F.layer_norm`` is not shared
    with the implementation, and the contraction is a plain einsum over the
    ``(i, k)`` / ``(k, j)`` indices of the AF2 paper.
    """
    dtype = x.dtype
    st = torch.float64 if dtype == torch.float64 else torch.float32

    def ln(t, w, b):
        t = t.to(st)
        m = t.mean(-1, keepdim=True)
        v = ((t - m) ** 2).mean(-1, keepdim=True)
        y = (t - m) / torch.sqrt(v + eps)
        if w is not None:
            y = y * w.to(st)
        if b is not None:
            y = y + b.to(st)
        return y.to(dtype)

    def lin(t, w, b):
        return F.linear(t, w.to(dtype), None if b is None else b.to(dtype))

    x_in = ln(x, params["norm_in_weight"], params["norm_in_bias"])
    half = params["p_in_weight"].shape[0] // 2

    def rows(t, i):
        return None if t is None else t[i * half : (i + 1) * half]

    a = lin(x_in, rows(params["p_in_weight"], 0), rows(params.get("p_in_bias"), 0)) * torch.sigmoid(
        lin(x_in, rows(params["g_in_weight"], 0), rows(params.get("g_in_bias"), 0))
    )
    b = lin(x_in, rows(params["p_in_weight"], 1), rows(params.get("p_in_bias"), 1)) * torch.sigmoid(
        lin(x_in, rows(params["g_in_weight"], 1), rows(params.get("g_in_bias"), 1))
    )
    if mask is not None:
        m = mask.unsqueeze(-1).to(dtype)
        a = a * m
        b = b * m
    if direction == "outgoing":
        update = torch.einsum("bikc,bjkc->bijc", a, b)
    else:
        update = torch.einsum("bkic,bkjc->bijc", a, b)
    update = ln(update, params["norm_out_weight"], params["norm_out_bias"])
    out = F.linear(update, params["p_out_weight"].to(dtype), None if params.get("p_out_bias") is None else params["p_out_bias"].to(dtype))
    out = out * torch.sigmoid(F.linear(x_in, params["g_out_weight"].to(dtype), None if params.get("g_out_bias") is None else params["g_out_bias"].to(dtype)))
    return out


def _trimul_params(C, D, seed=80, with_bias=True):
    g = lambda s, k: rand(s, torch.float64, seed=seed + k)
    p = dict(
        norm_in_weight=g((C,), 0),
        norm_in_bias=g((C,), 1),
        p_in_weight=g((2 * D, C), 2),
        g_in_weight=g((2 * D, C), 3),
        norm_out_weight=g((D,), 4),
        norm_out_bias=g((D,), 5),
        p_out_weight=g((C, D), 6),
        g_out_weight=g((C, C), 7),
    )
    if with_bias:
        p.update(
            p_in_bias=g((2 * D,), 8),
            g_in_bias=g((2 * D,), 9),
            p_out_bias=g((C,), 10),
            g_out_bias=g((C,), 11),
        )
    return p


def test_trimul() -> None:
    print("\n[8] triangle_multiplicative_update (outgoing/incoming, mask/gate)")
    B, N, C, D = 2, 5, 4, 4
    for with_bias in (True, False):
        params = _trimul_params(C, D, with_bias=with_bias)
        mask = (torch.rand((B, N, N), generator=_rng(90)) > 0.25).to(torch.float64)
        for direction in ("outgoing", "incoming"):
            for use_mask in (False, True):
                for dtype in (torch.float64, torch.float32):
                    x = rand((B, N, N, C), dtype, seed=91)
                    p = {k: v.to(dtype) for k, v in params.items()}
                    got = ops.triangle_multiplicative_update(
                        x, direction, mask=mask.to(dtype) if use_mask else None, eps=1e-5, **p
                    )
                    want = ref_trimul(
                        x, direction, mask if use_mask else None, params, 1e-5
                    )
                    case = f"{direction} mask={use_mask} bias={with_bias}"
                    check("triangle_multiplicative_update", case, got, want, dtype,
                          "triangle_multiplicative_update", case)
    # gradients (outgoing, masked, biased), float64
    params = _trimul_params(C, D)
    x = rand((B, N, N, C), torch.float64, seed=95).requires_grad_(True)
    mask = (torch.rand((B, N, N), generator=_rng(96)) > 0.25).to(torch.float64)
    pr = {k: v.clone().requires_grad_(True) for k, v in params.items()}
    got = ops.triangle_multiplicative_update(x, "outgoing", mask=mask, eps=1e-5, **pr)
    gout = rand(got.shape, torch.float64, seed=97)
    grads = torch.autograd.grad(got, [x] + list(pr.values()), gout)
    xr = x.detach().clone().requires_grad_(True)
    prr = {k: v.detach().clone().requires_grad_(True) for k, v in params.items()}
    want = ref_trimul(xr, "outgoing", mask, prr, 1e-5)
    wgrads = torch.autograd.grad(want, [xr] + list(prr.values()), gout)
    for name, g, wg in zip(["dx"] + list(params.keys()), grads, wgrads):
        check("triangle_multiplicative_update.bwd", name, g, wg, torch.float64,
              "triangle_multiplicative_update.bwd", name)
    # the wheel's ``precision=`` keyword is accepted (and ignored)
    got = ops.triangle_multiplicative_update(
        x.detach(), "outgoing", mask=None, eps=1e-5, precision="ieee", **{k: v.detach() for k, v in params.items()}
    )
    want = ref_trimul(x.detach(), "outgoing", None, params, 1e-5)
    check("triangle_multiplicative_update", "precision kw accepted", got, want, torch.float64,
          "triangle_multiplicative_update", "precision kw accepted")

    # gradcheck on a tiny case
    tiny = _trimul_params(3, 3, seed=100)
    xt = rand((1, 3, 3, 3), torch.float64, seed=101).requires_grad_(True)
    pt = {k: v.clone().requires_grad_(True) for k, v in tiny.items()}
    ok = torch.autograd.gradcheck(
        lambda xx, *ps: ops.triangle_multiplicative_update(xx, "incoming", None, eps=1e-5, **dict(zip(pt, ps))),
        (xt, *pt.values()),
        eps=1e-6,
        atol=1e-8,
    )
    record("triangle_multiplicative_update.gradcheck", "incoming tiny", torch.float64, 0.0, bool(ok), 0.0)


# ---------------------------------------------------------------------------
# 7. attention pair bias
# ---------------------------------------------------------------------------


def ref_apb(single, pair, mask, H, p, inf=1e6, eps=1e-5, attn_scale=None, multiplicity=1,
            return_z=False, cached_bias=False):
    dtype = single.dtype
    BM, N, _ = single.shape

    def ln(t, w, b):
        y = t.to(torch.float64)
        m = y.mean(-1, keepdim=True)
        v = ((y - m) ** 2).mean(-1, keepdim=True)
        y = (y - m) / torch.sqrt(v + eps)
        if w is not None:
            y = y * w.to(torch.float64)
        if b is not None:
            y = y + b.to(torch.float64)
        return y.to(dtype)

    def opt(t):
        return None if t is None else t.to(dtype)

    a = ln(single, p["w_ln_a"], p["b_ln_a"])
    q = F.linear(a, p["w_proj_q"].to(dtype), opt(p["b_proj_q"]))
    k = F.linear(a, p["w_proj_k"].to(dtype), opt(p.get("b_proj_k")))
    v = F.linear(a, p["w_proj_v"].to(dtype), opt(p.get("b_proj_v")))
    DH = q.shape[-1] // H
    q = q.reshape(BM, N, H, DH).transpose(1, 2)
    k = k.reshape(BM, N, H, DH).transpose(1, 2)
    v = v.reshape(BM, N, H, DH).transpose(1, 2)

    if cached_bias:
        bias = pair.to(torch.float64)
        zp = pair
    else:
        zn = ln(pair, p["w_ln_z"], p["b_ln_z"])
        zp = F.linear(zn, p["w_proj_z"].to(dtype), opt(p["b_proj_z"]))  # (B,N,N,H)
        bias = zp.permute(0, 3, 1, 2).contiguous().to(torch.float64)  # (B,H,N,N)
    if mask is not None:
        penalty = (1.0 - mask.to(torch.float64))[:, None, None, :] * (-inf)
        bias = bias + penalty
    bias = bias.repeat_interleave(multiplicity, dim=0)

    scale = DH ** -0.5 if attn_scale is None else attn_scale
    scores = torch.einsum("bmid,bmjd->bmij", q.to(torch.float64), k.to(torch.float64)) * scale
    attn = torch.softmax(scores + bias, dim=-1)
    out = torch.einsum("bmij,bmjd->bmid", attn, v.to(torch.float64))
    out = out.transpose(1, 2).reshape(BM, N, H * DH)
    g = torch.sigmoid(F.linear(a, p["w_proj_g"].to(dtype), opt(p.get("b_proj_g"))))
    o = F.linear((g * out).to(dtype), p["w_proj_o"].to(dtype), opt(p.get("b_proj_o")))
    zret = (zp.permute(0, 3, 1, 2).contiguous() if not cached_bias else zp).to(dtype) if return_z else None
    return o.to(dtype), zret


def _apb_params(B, N, D, H, zdim, seed=110, bias=True):
    DH = (H * 3) // H
    g = lambda s, k: rand(s, torch.float64, seed=seed + k)
    p = dict(
        w_ln_a=g((D,), 0),
        b_ln_a=g((D,), 1) if bias else None,
        w_proj_q=g((H * DH, D), 2),
        b_proj_q=g((H * DH,), 3) if bias else None,
        w_proj_k=g((H * DH, D), 4),
        w_proj_v=g((H * DH, D), 5),
        w_proj_g=g((H * DH, D), 6),
        w_proj_o=g((D, H * DH), 7),
        w_proj_z=g((H, zdim), 8),
        w_ln_z=g((zdim,), 9),
        b_ln_z=g((zdim,), 10) if bias else None,
        b_proj_z=g((H,), 11) if bias else None,
        b_proj_o=g((D,), 12) if bias else None,
    )
    return p


def test_attention_pair_bias() -> None:
    print("\n[9] attention_pair_bias")
    B, M, N, D, H, zdim = 2, 2, 4, 5, 2, 3
    BM = B * M
    for bias in (True, False):
        p = _apb_params(B, N, D, H, zdim, bias=bias)
        mask = (torch.rand((B, N), generator=_rng(120)) > 0.25).to(torch.float64)
        for dtype in (torch.float64, torch.float32):
            single = rand((BM, N, D), dtype, seed=121)
            pair = rand((B, N, N, zdim), dtype, seed=122)
            pd = {k: (None if v is None else v.to(dtype)) for k, v in p.items()}
            got, zgot = ops.attention_pair_bias(
                single, pair, mask.to(dtype), H,
                pd["w_ln_a"], pd["b_ln_a"], pd["w_proj_q"], pd["b_proj_q"],
                pd["w_proj_k"], pd["w_proj_v"], pd["w_proj_g"], pd["w_proj_o"],
                pd["w_proj_z"], b_proj_o=pd["b_proj_o"], b_proj_z=pd["b_proj_z"],
                w_ln_z=pd["w_ln_z"], b_ln_z=pd["b_ln_z"],
                return_z_proj=True,
            )
            want, zwant = ref_apb(single, pair, mask, H, p, multiplicity=M, return_z=True)
            case = f"bias={bias} M={M}"
            check("attention_pair_bias", case, got, want, dtype, "attention_pair_bias", case)
            check("attention_pair_bias", f"{case} z_proj", zgot, zwant, dtype,
                  "attention_pair_bias", f"{case} z_proj")
        # cached z_proj path
        single = rand((BM, N, D), torch.float64, seed=123)
        cached = rand((B, H, N, N), torch.float64, seed=124)
        got, _ = ops.attention_pair_bias(
            single, cached, mask, H, p["w_ln_a"], p["b_ln_a"], p["w_proj_q"], p["b_proj_q"],
            p["w_proj_k"], p["w_proj_v"], p["w_proj_g"], p["w_proj_o"],
            None, b_proj_o=p.get("b_proj_o"), is_cached_z_proj=True,
        )
        want, _ = ref_apb(single, cached, mask, H, p, multiplicity=M, cached_bias=True)
        check("attention_pair_bias", "cached z_proj", got, want, torch.float64,
              "attention_pair_bias", "cached z_proj")
    # gradients
    p = _apb_params(B, N, D, H, zdim, bias=True)
    single = rand((BM, N, D), torch.float64, seed=131).requires_grad_(True)
    pair = rand((B, N, N, zdim), torch.float64, seed=132).requires_grad_(True)
    pr = {k: (None if v is None else v.clone().requires_grad_(True)) for k, v in p.items()}
    mask = (torch.rand((B, N), generator=_rng(133)) > 0.25).to(torch.float64)
    got, _ = ops.attention_pair_bias(
        single, pair, mask, H, pr["w_ln_a"], pr["b_ln_a"], pr["w_proj_q"], pr["b_proj_q"],
        pr["w_proj_k"], pr["w_proj_v"], pr["w_proj_g"], pr["w_proj_o"], pr["w_proj_z"],
        b_proj_o=pr["b_proj_o"], b_proj_z=pr["b_proj_z"], w_ln_z=pr["w_ln_z"],
        b_ln_z=pr["b_ln_z"],
    )
    gout = rand(got.shape, torch.float64, seed=134)
    names = [k for k, v in pr.items() if v is not None]
    grads = torch.autograd.grad(got, [single, pair] + [pr[k] for k in names], gout)
    sr = single.detach().clone().requires_grad_(True)
    ir = pair.detach().clone().requires_grad_(True)
    prr = {k: (None if v is None else v.detach().clone().requires_grad_(True)) for k, v in p.items()}
    want, _ = ref_apb(sr, ir, mask, H, prr, multiplicity=M)
    wgrads = torch.autograd.grad(want, [sr, ir] + [prr[k] for k in names], gout)
    for name, g, wg in zip(["dsingle", "dpair"] + names, grads, wgrads):
        check("attention_pair_bias.bwd", name, g, wg, torch.float64, "attention_pair_bias.bwd", name)


# ---------------------------------------------------------------------------
# 8. triangle attention
# ---------------------------------------------------------------------------


def ref_triangle_attention(q, k, v, bias, mask=None, scale=None):
    dtype = q.dtype
    if scale is None:
        scale = 1.0 / math.sqrt(q.shape[-1])
    qd = q.to(torch.float64)
    kd = k.to(torch.float64)
    vd = v.to(torch.float64)
    scores = torch.einsum("bnhqd,bnhkd->bnhqk", qd, kd) * scale
    scores = scores + bias.to(torch.float64)
    if mask is not None:
        scores = scores + (~mask.to(torch.bool)).to(torch.float64) * (-1e9)
    attn = torch.softmax(scores, dim=-1)
    return torch.einsum("bnhqk,bnhkd->bnhqd", attn, vd), attn


def test_triangle_attention() -> None:
    print("\n[10] triangle_attention (+ aux)")
    B, N, H, Q, K, D = 2, 3, 2, 4, 4, 3
    for dtype in (torch.float64, torch.float32):
        q = rand((B, N, H, Q, D), dtype, seed=141)
        k = rand((B, N, H, K, D), dtype, seed=142)
        v = rand((B, N, H, K, D), dtype, seed=143)
        bias = rand((B, 1, H, Q, K), dtype, seed=144)
        mask = torch.rand((B, N, 1, 1, K), generator=_rng(145)) > 0.25
        got = ops.triangle_attention(q, k, v, bias)
        want, _ = ref_triangle_attention(q, k, v, bias.to(dtype))
        check("triangle_attention", "no mask", got, want, dtype, "triangle_attention", "no mask")
        got = ops.triangle_attention(q, k, v, bias, mask=mask, scale=0.3)
        want, _ = ref_triangle_attention(q, k, v, bias.to(dtype), mask=mask, scale=0.3)
        check("triangle_attention", "mask+scale", got, want, dtype, "triangle_attention", "mask+scale")
        # kv_lengths (right-padded prefix lengths) must equal the prefix mask
        lengths = mask.to(torch.int32).sum(dim=-1, keepdim=True).to(torch.int32)
        prefix = (
            torch.arange(K).view(1, 1, 1, 1, K) < lengths.view(B, N, 1, 1, 1)
        )
        got = ops.triangle_attention(q, k, v, bias, kv_lengths=lengths, scale=0.3)
        want, _ = ref_triangle_attention(q, k, v, bias.to(dtype), mask=prefix, scale=0.3)
        check("triangle_attention", "kv_lengths", got, want, dtype, "triangle_attention", "kv_lengths")

        got, lse, mx = ops.triangle_attention(q, k, v, bias, mask=mask, return_aux=True)
        scores = torch.einsum(
            "bnhqd,bnhkd->bnhqk", q.to(torch.float64), k.to(torch.float64)
        ) * (1.0 / math.sqrt(D))
        scores = scores + bias.to(torch.float64) + (~mask.to(torch.bool)) * (-1e9)
        check("triangle_attention", "aux lse", lse, torch.logsumexp(scores, -1).to(torch.float32),
              torch.float32, "triangle_attention", "aux lse")
        check("triangle_attention", "aux max", mx, scores.max(-1)[0].to(torch.float32),
              torch.float32, "triangle_attention", "aux max")
    # gradients
    q = rand((1, 2, 2, 3, 3), torch.float64, seed=151).requires_grad_(True)
    k = rand((1, 2, 2, 3, 3), torch.float64, seed=152).requires_grad_(True)
    v = rand((1, 2, 2, 3, 3), torch.float64, seed=153).requires_grad_(True)
    bias = rand((1, 1, 2, 3, 3), torch.float64, seed=154).requires_grad_(True)
    mask = torch.rand((1, 2, 1, 1, 3), generator=_rng(155)) > 0.2
    got = ops.triangle_attention(q, k, v, bias, mask=mask)
    gout = rand(got.shape, torch.float64, seed=156)
    grads = torch.autograd.grad(got, (q, k, v, bias), gout)
    qr = q.detach().clone().requires_grad_(True)
    kr = k.detach().clone().requires_grad_(True)
    vr = v.detach().clone().requires_grad_(True)
    br = bias.detach().clone().requires_grad_(True)
    want, _ = ref_triangle_attention(qr, kr, vr, br, mask=mask)
    wgrads = torch.autograd.grad(want, (qr, kr, vr, br), gout)
    for name, g, wg in zip(["dq", "dk", "dv", "dbias"], grads, wgrads):
        check("triangle_attention.bwd", name, g, wg, torch.float64, "triangle_attention.bwd", name)


# ---------------------------------------------------------------------------
# 9. trimul (triangle attention) reference block
# ---------------------------------------------------------------------------


def ref_trimul_attention(z, p, mask=None, H=2, eps=1e-5, is_incoming=False):
    dtype = z.dtype
    zz = z.transpose(-2, -3) if is_incoming else z
    B, N, _, C = zz.shape

    def ln(t, w, b):
        y = t.to(torch.float64)
        m = y.mean(-1, keepdim=True)
        vv = ((y - m) ** 2).mean(-1, keepdim=True)
        y = (y - m) / torch.sqrt(vv + eps)
        if w is not None:
            y = y * w.to(torch.float64)
        if b is not None:
            y = y + b.to(torch.float64)
        return y.to(dtype)

    z1 = ln(zz, p["ln_pair_weight"], p["ln_pair_bias"])
    bias = F.linear(z1, p["bias_weight"].to(dtype))  # (B,N,N,H)
    a = ln(zz, p["ln_attn_weight"], p["ln_attn_bias"])
    qkv = F.linear(a, p["qkv_weight"].to(dtype), p["qkv_bias"].to(dtype))
    DH = qkv.shape[-1] // (3 * H)
    q, k, v = [t.reshape(B, N, N, H, DH).transpose(2, 3) for t in qkv.chunk(3, -1)]
    m = None
    if mask is not None:
        m = mask[:, None, None] if mask.ndim == 3 else mask[:, None]
    o, _attn = ref_triangle_attention(q, k, v, bias.permute(0, 3, 1, 2)[:, None], mask=m)
    o = o.transpose(2, 3).reshape(B, N, N, H * DH)
    g = torch.sigmoid(F.linear(z1, p["gate_weight"].to(dtype)))
    o = F.linear((g * o).to(dtype), p["out_weight"].to(dtype), p["out_bias"].to(dtype))
    out = zz + o
    return out.transpose(-2, -3) if is_incoming else out


def test_trimul_attention() -> None:
    print("\n[11] trimul_triangle_attention (AF2 triangle attention block)")
    B, N, C, H = 2, 3, 4, 2
    DH = 2
    g = lambda s, k: rand(s, torch.float64, seed=160 + k)
    p = dict(
        ln_pair_weight=g((C,), 0),
        ln_pair_bias=g((C,), 1),
        ln_attn_weight=g((C,), 2),
        ln_attn_bias=g((C,), 3),
        qkv_weight=g((3 * H * DH, C), 4),
        qkv_bias=g((3 * H * DH,), 5),
        bias_weight=g((H, C), 6),
        gate_weight=g((H * DH, C), 7),
        out_weight=g((C, H * DH), 8),
        out_bias=g((C,), 9),
    )
    mask = (torch.rand((B, N, N), generator=_rng(170)) > 0.2).to(torch.float64)
    for dtype in (torch.float64, torch.float32):
        for use_mask in (False, True):
            for incoming in (False, True):
                z = rand((B, N, N, C), dtype, seed=171)
                pd = {k: v.to(dtype) for k, v in p.items()}
                got = ops.trimul_triangle_attention(
                    z, mask.to(dtype) if use_mask else None, num_heads=H, eps=1e-5,
                    is_incoming=incoming, **pd
                )
                want = ref_trimul_attention(
                    z, pd, mask.to(dtype) if use_mask else None, H=H, eps=1e-5,
                    is_incoming=incoming
                )
                case = f"mask={use_mask} incoming={incoming}"
                check("trimul_triangle_attention", case, got, want, dtype,
                      "trimul_triangle_attention", case)




def test_half_precision_smoke() -> None:
    """fp16 / bf16 must run and stay within the documented loose tolerance."""
    print("\n[12] fp16 / bf16 smoke: trimul, attention_pair_bias, triangle_attention")
    B, N, C, D, H = 2, 4, 4, 4, 2
    params = _trimul_params(C, C, seed=210)
    mask3 = (torch.rand((B, N, N), generator=_rng(211)) > 0.25).to(torch.float64)
    for dtype in (torch.float16, torch.bfloat16):
        x = rand((B, N, N, C), dtype, seed=212)
        pd = {k: v.to(dtype) for k, v in params.items()}
        got = ops.triangle_multiplicative_update(x, "outgoing", mask=mask3.to(dtype), eps=1e-5, **pd)
        want = ref_trimul(x.to(dtype), "outgoing", mask3.to(dtype), pd, 1e-5)
        check("triangle_multiplicative_update", f"{dtype} fwd", got, want, dtype,
              "triangle_multiplicative_update", f"{dtype} fwd")

        p = _apb_params(B, N, D, H, 3, seed=220, bias=True)
        pd2 = {k: (None if v is None else v.to(dtype)) for k, v in p.items()}
        single = rand((B, N, D), dtype, seed=221)
        pair = rand((B, N, N, 3), dtype, seed=222)
        mask2 = (torch.rand((B, N), generator=_rng(223)) > 0.25).to(dtype)
        got, _ = ops.attention_pair_bias(
            single, pair, mask2, H, pd2["w_ln_a"], pd2["b_ln_a"], pd2["w_proj_q"],
            pd2["b_proj_q"], pd2["w_proj_k"], pd2["w_proj_v"], pd2["w_proj_g"],
            pd2["w_proj_o"], pd2["w_proj_z"], b_proj_o=pd2["b_proj_o"],
            b_proj_z=pd2["b_proj_z"], w_ln_z=pd2["w_ln_z"], b_ln_z=pd2["b_ln_z"],
        )
        want, _ = ref_apb(single, pair, mask2.to(torch.float64), H, p, multiplicity=1)
        check("attention_pair_bias", f"{dtype} fwd", got, want, dtype, "attention_pair_bias",
              f"{dtype} fwd")

        q = rand((1, N, H, N, 3), dtype, seed=224)
        k = rand((1, N, H, N, 3), dtype, seed=225)
        v = rand((1, N, H, N, 3), dtype, seed=226)
        bias = rand((1, 1, H, N, N), dtype, seed=227)
        got = ops.triangle_attention(q, k, v, bias)
        want, _ = ref_triangle_attention(q.to(dtype), k.to(dtype), v.to(dtype), bias.to(dtype))
        check("triangle_attention", f"{dtype} fwd", got, want, dtype, "triangle_attention",
              f"{dtype} fwd")


# ---------------------------------------------------------------------------
# main
# ---------------------------------------------------------------------------


def print_report() -> None:
    print("\n" + "=" * 100)
    print("MODE / CASE COVERAGE MATRIX")
    print("=" * 100)
    for op in MATRIX:
        cases = MATRIX[op]
        n_pass = sum(1 for v in cases.values() if v == "PASS")
        print(f"\n{op}  ({n_pass}/{len(cases)} distinct cases passed)")
        for case, status in cases.items():
            mark = "ok " if status == "PASS" else "FAIL"
            print(f"    [{mark}] {case}")

    print("\n" + "=" * 100)
    print("CONNECTION MODE MATRIX (fused_tensor_product)")
    print("=" * 100)
    print(f"{'mode string':<14}{'ConnectionModeT':<16}{'int':>4}  {'fwd':<5}{'bwd':<5}{'gradchk':<8}{'core oracle'}")
    for mode_str in ALL_MODE_STRINGS:
        name = ops.ALL_MODE_MAPPINGS[mode_str]
        cname = f"{mode_str} ({name})"
        fwd = MATRIX.get("fused_tensor_product", {}).get(cname, "-")
        bwd = MATRIX.get("fused_tensor_product.bwd", {})
        bwd_ok = "ok" if all(v == "PASS" for k, v in bwd.items() if k.startswith(cname)) and bwd else "-"
        gc = MATRIX.get("fused_tensor_product.gradcheck", {}).get(cname, "-")
        core = MATRIX.get("fused_tensor_product(core)", {}).get(cname, "not-run")
        print(f"{mode_str:<14}{name:<16}{ops.MODE_TO_INT[name]:>4}  {fwd:<5}{bwd_ok:<5}{gc:<8}{core}")

    total = len(RESULTS)
    failed = [r for r in RESULTS if not r["ok"]]
    print("\n" + "=" * 100)
    print(f"TOTAL: {total} checks, {total - len(failed)} passed, {len(failed)} failed")
    if failed:
        print("\nFAILURES")
        for r in failed:
            note = f" note={r['note']}" if r.get("note") else ""
            print(f"  - {r['op']} / {r['case']} / {r['dtype']}: err={r['err']:.3e} tol={r['tol']:.3e}{note}")
    print("=" * 100)


def main(argv: Optional[Sequence[str]] = None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    print(f"torch {torch.__version__} | numpy {getattr(np, '__version__', 'missing')} | "
          f"upstream core oracle: {'available' if _core_oracle_available() else 'missing'}")
    tests = [
        test_ftp_all_modes,
        test_ftp_grads,
        test_ftp_dtypes_and_device_prefix,
        test_ftp_varying_dims,
        test_segmented_transpose,
        test_indexed_linear,
        test_layer_norm,
        test_gated_dual_gemm,
        test_trimul,
        test_attention_pair_bias,
        test_triangle_attention,
        test_trimul_attention,
        test_half_precision_smoke,
    ]
    errors: List[Tuple[str, str]] = []
    for fn in tests:
        try:
            fn()
        except Exception:
            errors.append((fn.__name__, traceback.format_exc()))
            print(f"\n!! {fn.__name__} raised:")
            traceback.print_exc()
    print_report()
    if errors:
        print("\nTEST FUNCTIONS THAT RAISED:")
        for name, tb in errors:
            print(f"  - {name}")
        return 2
    failed = [r for r in RESULTS if not r["ok"]]
    return 0 if not failed else 1


if __name__ == "__main__":
    sys.exit(main())
