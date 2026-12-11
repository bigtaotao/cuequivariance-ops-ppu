# SPDX-License-Identifier: Apache-2.0
"""Pure-PyTorch implementations of the ``cuequivariance_ops_torch`` 0.14.0 kernels.

This module is the "escape hatch" for running NVIDIA cuEquivariance 0.14.0
workloads on a device whose PyTorch support lags behind the kernels that ship in
the ``cuequivariance_ops_torch`` wheel (target: Alibaba T-Head ZW810E "PPU",
CUDA-like, PyTorch-for-sail).  It has **no CUDA, Triton or cuEquivariance
dependency**: only ``torch`` is imported, and every routine is written with
``einsum`` / ``matmul`` / ``layer_norm`` so that it runs on *any* device, dtype
and autograd mode that PyTorch itself supports.

Semantics are the documented / reference semantics of the 0.14.0 release:

* ``fused_tensor_product``      -> ``cuequivariance_ops_torch.fused_tensor_product``
  (``FusedTensorProductOp3`` / ``FusedTensorProductOp4``, all ``ConnectionModeT``)
* ``segmented_transpose``       -> ``cuequivariance_ops_torch.segmented_transpose``
* ``indexed_linear_*``          -> ``cuequivariance_ops_torch.indexed_linear``
  (``run_indexed_linear_B`` = ``GemvModeT::kUVV``, ``run_indexed_linear_C`` =
  ``GemvModeT::kUUV``, ``WeightSharedModeT::{kShared,kIndexed,kBatched}``)
* ``layer_norm_transpose``      -> ``cuequivariance_ops_torch.fused_layer_norm_torch.layer_norm_transpose``
* ``fused_sigmoid_gated_dual_gemm`` -> ``cuequivariance_ops_torch.gated_gemm_torch``
* ``triangle_multiplicative_update`` -> ``cuequivariance_ops_torch.triangle_multiplicative_update``
* ``attention_pair_bias``       -> ``cuequivariance_ops_torch.attention_pair_bias``
* ``triangle_attention``        -> ``cuequivariance_ops_torch.triangle_attention``
* ``trimul_triangle_attention`` -> AlphaFold2/OpenFold triangle-attention block

Dtype / device rules
--------------------
Every function works for ``float32``, ``float64``, ``float16`` and ``bfloat16``
(and non-CUDA devices).  Internal accumulation follows the native kernels'
``MathT`` rule: ``float64`` stays ``float64``, everything else accumulates in
``float32`` and is cast back to the input dtype on the way out (the native
kernels use ``float32`` math for fp16/bf16 as well).  ``float64`` is therefore
the "oracle" dtype for tests.

Layout conventions
------------------
``fb`` means "any number of leading batch dimensions"; the kernels themselves
only accept 2-D ``(batch, features)`` tensors, which is what is documented per
function.
"""

from __future__ import annotations

import math
from typing import Dict, List, Optional, Sequence, Tuple

import torch
import torch.nn.functional as F

__all__ = [
    # fused tensor product
    "connection_mode_to_roles",
    "tensor_product_path_table",
    "fused_tensor_product",
    "FusedTensorProductOp3",
    "FusedTensorProductOp4",
    # data movement / linear
    "segmented_transpose",
    "indexed_linear_B",
    "indexed_linear_C",
    "indexed_linear",
    "indexed_linear_shared",
    "indexed_linear_indexed",
    "indexed_linear_batched",
    # norm + gemm bricks
    "layer_norm_transpose",
    "fused_layer_norm",
    "fused_sigmoid_gated_dual_gemm",
    "sigmoid_gated_dual_gemm_forward",
    "sigmoid_gated_dual_gemm_backward",
    # triangle / attention
    "triangle_multiplicative_update",
    "attention_pair_bias",
    "triangle_attention",
    "pair_repr_to_attention_bias",
    "trimul_triangle_attention",
]


# ---------------------------------------------------------------------------
# small helpers
# ---------------------------------------------------------------------------


def _prod(xs: Sequence[int]) -> int:
    out = 1
    for x in xs:
        out *= int(x)
    return out


def math_dtype_for(dtype: torch.dtype) -> torch.dtype:
    """Accumulation dtype used by the native kernels' ``MathT`` template argument.

    ``float64`` is preserved (it is the oracle dtype), every narrower dtype is
    accumulated in ``float32`` -- including ``float16``/``bfloat16``.
    """
    if dtype == torch.float64:
        return torch.float64
    return torch.float32


def _to(ten: Optional[torch.Tensor], dtype: torch.dtype) -> Optional[torch.Tensor]:
    return None if ten is None else ten.to(dtype=dtype)


def ensure_dims(ten: torch.Tensor, n: int) -> torch.Tensor:
    """Same contract as ``cuequivariance_ops_torch.utils.ensure_dims``.

    Pads with leading singleton dimensions when ``ten.ndim < n`` and collapses
    the leading dimensions into the first one when ``ten.ndim > n``.
    """
    if ten.ndim < n:
        return ten.reshape((1,) * (n - ten.ndim) + tuple(ten.shape))
    if ten.ndim > n:
        return ten.reshape((-1,) + tuple(ten.shape[ten.ndim - n + 1 :]))
    return ten


# ---------------------------------------------------------------------------
# 1. fused segmented tensor product  (all ConnectionModeT values)
# ---------------------------------------------------------------------------

#: ``FusedTensorProductOp3`` mode string -> ``ConnectionModeT`` name.
OP3_MODE_MAPPINGS: Dict[str, str] = {
    "u_u_u": "UUU",
    "u_v_uv": "UVUV",
    "u_uv_v": "UUVV",
    "u__u": "U1U1",
    "_v_v": "1V1V",
}

#: ``FusedTensorProductOp4`` mode string -> ``ConnectionModeT`` name.
OP4_MODE_MAPPINGS: Dict[str, str] = {
    "u__u_u": "UVU",
    "u__uw_w": "U1W",
    "u__uv_v": "U1W",
    "_v_vw_w": "1VW",
    "u_v_uv_u": "UVU",
    "u_v_uv_v": "UVV",
    "u_u_uw_w": "UUW",
    "u_v_uvw_w": "UVW",
}

ALL_MODE_MAPPINGS: Dict[str, str] = {**OP3_MODE_MAPPINGS, **OP4_MODE_MAPPINGS}

#: ``ConnectionModeT`` name -> integer id, exactly as
#: ``cuequivariance_ops_torch.fused_tensor_product.mode_mappings_to_int`` builds it
#: (the duplicate ``U1W`` / ``UVU`` entries are visited once per mode string, so
#: ``UVU`` ends up as 8 and ``U1W`` as 6, which is what the wheel uses too).
MODE_TO_INT: Dict[str, int] = {}
INT_TO_MODE: Dict[int, str] = {}
_int = 0
for _mode in ALL_MODE_MAPPINGS.values():
    MODE_TO_INT[_mode] = _int
    INT_TO_MODE[_int] = _mode
    _int += 1
assert MODE_TO_INT["UVU"] == 9 and MODE_TO_INT["U1W"] == 7, (MODE_TO_INT, INT_TO_MODE)
assert sorted(INT_TO_MODE) == list(range(13)), INT_TO_MODE
del _int, _mode

#: Which operand owns the ``u`` / ``v`` / ``w`` dimension of the path table, for
#: every supported mode string.  This is a verbatim copy of the ``dims_dict``
#: tables inside ``FusedTensorProductOp3.__init__`` / ``Op4.__init__`` of the
#: wheel (``-1`` = the connection mode does not use that dimension).
MODE_DIM_OWNERS: Dict[str, Tuple[int, int, int]] = {
    # 3 operands
    "u_u_u": (0, -1, -1),
    "u_v_uv": (0, 1, -1),
    "u_uv_v": (0, 2, -1),
    "u__u": (0, 1, -1),
    "_v_v": (0, 1, -1),
    # 4 operands
    "u__u_u": (0, 1, -1),
    "u__uw_w": (0, 1, 3),
    "u__uv_v": (0, 1, 3),
    "_v_vw_w": (0, 1, 3),
    "u_v_uv_u": (0, 1, -1),
    "u_v_uv_v": (0, 1, -1),
    "u_u_uw_w": (0, -1, 3),
    "u_v_uvw_w": (0, 1, 3),
}

#: Operand index role structure of each ``ConnectionModeT`` value.
#:
#: ``(roles_in0, roles_in1, roles_in2, roles_out)`` where each entry is a string
#: over ``{u,v,w}`` (or ``""`` for a scalar operand).  ``u`` is column 4 of the
#: path table, ``v`` column 5 and ``w`` column 6, i.e. exactly the
#: ``path_offsets_and_dims`` layout produced by
#: ``cuequivariance_ops_torch.fused_tensor_product.make_tensor_product_infos``.
#:
#: The kernels only see the ``ConnectionModeT`` integer; this table is the
#: operand-role meaning of that integer (``A = in0``, ``B = in1``, ``W = in2``,
#: ``out = out``).  For the "scalar" variants of a mode (e.g. ``u__u_u`` whose
#: middle operand has no mode) the corresponding stride is 1, so the role-based
#: shape is ``(u, 1)`` and the einsum is numerically identical to the
#: degenerate ``(u,)`` form.
CONNECTION_MODE_ROLES: Dict[str, Tuple[str, str, str, str]] = {
    # ---- 3 operands (two inputs, no weight) --------------------------------
    "UUU": ("u", "u", "", "u"),
    "UVUV": ("u", "v", "", "uv"),
    "UUVV": ("u", "uv", "", "v"),
    "U1U1": ("u", "", "", "u"),
    "1V1V": ("", "v", "", "v"),
    # ---- 4 operands (two inputs + weight) ---------------------------------
    "UVU": ("u", "v", "uv", "u"),
    "U1W": ("u", "", "uw", "w"),
    "1VW": ("", "v", "vw", "w"),
    "UVV": ("u", "v", "uv", "v"),
    "UUW": ("u", "u", "uw", "w"),
    "UVW": ("u", "v", "uvw", "w"),
}
assert set(CONNECTION_MODE_ROLES) == set(INT_TO_MODE.values())


def connection_mode_to_roles(connection_mode: int) -> Tuple[str, str, str, str]:
    """``ConnectionModeT`` integer id -> ``(roles_in0, roles_in1, roles_in2, roles_out)``."""
    try:
        name = INT_TO_MODE[int(connection_mode)]
    except KeyError as exc:  # pragma: no cover - defensive
        raise ValueError(
            f"unknown connection_mode {connection_mode!r}, expected one of {sorted(INT_TO_MODE)}"
        ) from exc
    return CONNECTION_MODE_ROLES[name]


def _dims_of_roles(roles: str, row: torch.Tensor) -> Tuple[int, ...]:
    """Per-path segment shape for one operand of the given role string."""
    if roles == "":
        return (1,)
    return tuple(int(row[4 + "uvw".index(ch)]) for ch in roles)


def _subscripts_of_roles(roles: str) -> str:
    return "z" if roles == "" else roles


def tensor_product_path_table(
    operand_segment_modes: Sequence[str],
    operand_segment_offsets: Sequence[Sequence[int]],
    operand_segment_shapes: Sequence[Sequence[Sequence[int]]],
    path_indices: Sequence[Sequence[int]],
    path_coefficients: Sequence[float],
    connection_mode: Optional[int] = None,
) -> Tuple[torch.Tensor, torch.Tensor, int, int]:
    """Build the ``(path_table, path_coefficients, output_stride, connection_mode)``.

    This is the pure-Python twin of
    ``cuequivariance_ops_torch.fused_tensor_product.make_tensor_product_infos``:
    it turns the user-facing description (segment modes / offsets / shapes plus
    the list of contraction paths) into the dense path table the fused kernel
    consumes.

    Args:
        operand_segment_modes: length 3 or 4, one string per operand
            (``in0, [in1, [in2,]] out``); characters are ``u``, ``v``, ``w``.
        operand_segment_offsets: ``offsets[operand][segment]`` -> offset of the
            segment inside the flattened feature axis.
        operand_segment_shapes: ``shapes[operand][segment]`` -> tuple of dims of
            that segment (``()`` for a scalar segment).
        path_indices: ``path_indices[path][operand]`` -> segment index used by
            this path.
        path_coefficients: one float (Clebsch-Gordan coefficient) per path.
        connection_mode: optional ``ConnectionModeT`` int; inferred from the
            mode strings when omitted.

    Returns:
        ``(path_table, coefficients, output_stride, connection_mode)`` where
        ``path_table`` is an ``int64`` tensor of shape ``(num_paths, 8)`` with
        columns ``[off_in0, off_in1, off_in2, off_out, u, v, w, -1]`` and
        ``coefficients`` is a ``float64`` tensor of shape ``(num_paths,)``.
    """
    modes = [str(m) for m in operand_segment_modes]
    if len(modes) not in (3, 4):
        raise ValueError(f"expected 3 or 4 operands, got {len(modes)}")
    for name, seq in (
        ("operand_segment_offsets", operand_segment_offsets),
        ("operand_segment_shapes", operand_segment_shapes),
    ):
        if len(seq) != len(modes):
            raise ValueError(f"{name} must have {len(modes)} entries, got {len(seq)}")
    if len(path_indices) != len(path_coefficients):
        raise ValueError(
            "path_coefficients and path_indices must have the same length, got "
            f"{len(path_coefficients)} and {len(path_indices)}"
        )

    mode_str = "_".join(modes)
    mapping = OP4_MODE_MAPPINGS if len(modes) == 4 else OP3_MODE_MAPPINGS
    if mode_str not in mapping:
        raise ValueError(f"mode {mode_str!r} is not supported, expected one of {list(mapping)}")
    inferred_mode = MODE_TO_INT[mapping[mode_str]]
    if connection_mode is None:
        connection_mode = inferred_mode
    elif int(connection_mode) != inferred_mode:
        raise ValueError(
            f"connection_mode {connection_mode} does not match mode {mode_str!r} "
            f"(expected {inferred_mode} = {INT_TO_MODE[inferred_mode]})"
        )

    # which operand owns u / v / w -- exactly the wheel's ``dims_dict``
    u_owner, v_owner, w_owner = MODE_DIM_OWNERS[mode_str]
    owner: Dict[str, int] = {}
    for ch, oid in (("u", u_owner), ("v", v_owner), ("w", w_owner)):
        if oid >= 0:
            owner[ch] = oid

    strides = [[_prod(seg) for seg in op] for op in operand_segment_shapes]
    strides_total = [sum(op) for op in strides]

    # every segment must live inside the operand's feature axis
    for oid, (op_offsets, op_strides) in enumerate(
        zip(operand_segment_offsets, strides)
    ):
        for off, width in zip(op_offsets, op_strides):
            if int(off) + int(width) > int(strides_total[oid]):
                raise ValueError(
                    f"operand {oid}: segment at offset {off} with width {width} exceeds the "
                    f"operand stride {strides_total[oid]} (sum of segment widths)"
                )

    if len(modes) == 4:
        expected_strides = (strides_total[0], strides_total[1], strides_total[2], strides_total[3])
    else:
        expected_strides = (strides_total[0], strides_total[1], strides_total[2])

    rows: List[Tuple[int, ...]] = []
    for indices in path_indices:
        if len(indices) != len(modes):
            raise ValueError(
                f"each path must have {len(modes)} segment indices, got {list(indices)}"
            )
        dims: List[int] = []
        for ch in ("u", "v", "w"):
            if ch in owner:
                dims.append(strides[owner[ch]][indices[owner[ch]]])
            else:
                dims.append(-1)
        offsets = [int(operand_segment_offsets[oid][indices[oid]]) for oid in range(len(modes))]
        if len(modes) == 4:
            rows.append((offsets[0], offsets[1], offsets[2], offsets[3], *dims, -1))
        else:
            rows.append((offsets[0], offsets[1], -1, offsets[2], *dims, -1))

    # sanity check: the role-derived segment width of every operand must equal
    # the width declared by ``operand_segment_shapes``.  (The docstring example
    # of ``FusedTensorProductOp4`` in the wheel uses a (16, 8) weight with
    # u = v = 16, which fails this check -- the kernels can only read u*v
    # elements, so such a spec cannot be what the kernel computes.)
    per_operand_roles = _per_operand_roles(INT_TO_MODE[connection_mode])
    for row, indices in zip(rows, path_indices):
        for oid, roless in enumerate(per_operand_roles):
            expected = _prod(_dims_of_roles(roless, row))
            actual = strides[oid][indices[oid]]
            if expected != actual:
                raise ValueError(
                    f"inconsistent segment shape for operand {oid} on path {list(indices)}: "
                    f"the {INT_TO_MODE[connection_mode]} connection mode implies "
                    f"{expected} elements (roles {roless!r}) but the segment shape "
                    f"{tuple(operand_segment_shapes[oid][indices[oid]])} has {actual}. "
                    f"Check operand_segment_shapes against the segment modes "
                    f"{list(modes)!r}."
                )
    path_table = torch.tensor(rows, dtype=torch.int64) if rows else torch.zeros(
        (0, 8), dtype=torch.int64
    )
    coefficients = torch.tensor([float(c) for c in path_coefficients], dtype=torch.float64)
    return path_table, coefficients, int(expected_strides[-1]), int(connection_mode)


def _tp_inputs(in0: torch.Tensor, in1: Optional[torch.Tensor], in2: Optional[torch.Tensor], num_inputs: int):
    inputs = [in0, in1, in2][:num_inputs]
    for i, ten in enumerate(inputs):
        if ten is None:
            raise ValueError(f"input {i} is None but the connection mode needs {num_inputs} inputs")
    return inputs


def _per_operand_roles(connection_mode_name: str) -> Tuple[str, ...]:
    """Per-operand role strings, with the unused weight slot of the 3-operand
    modes dropped (there the third operand *is* the output)."""
    roles = CONNECTION_MODE_ROLES[connection_mode_name]
    if roles[2] == "":
        return (roles[0], roles[1], roles[3])
    return roles


def _tp_output_stride(path_table: torch.Tensor, roles_out: str, output_stride: Optional[int]) -> int:
    if output_stride is not None:
        return int(output_stride)
    last = path_table[-1]
    return int(last[3]) + _prod(_dims_of_roles(roles_out, last))


def _tp_groups(
    roles: Sequence[str], path_table: torch.Tensor
) -> Dict[Tuple[Tuple[int, ...], ...], List[int]]:
    """Group path indices that share the same per-operand segment shape.

    Paths of a group can be evaluated with a single batched ``einsum`` (a
    leading ``p`` axis) instead of one call per path, which removes most of the
    launch overhead.
    """
    groups: Dict[Tuple[Tuple[int, ...], ...], List[int]] = {}
    for pid, row in enumerate(path_table.tolist()):
        key = tuple(_dims_of_roles(r, row) for r in roles)
        groups.setdefault(key, []).append(pid)
    return groups


#: Paths are evaluated with one batched einsum per shape group, unless the
#: group would need to materialise more than this many elements per call (then
#: the per-path loop, which never copies whole operands, is used instead).
_TP_GROUP_MAX_ELEMS = 2_000_000


def _tp_batches(
    roles: Sequence[str], path_table: torch.Tensor, batch_numel: int
) -> List[List[int]]:
    """Shape groups, split so that no batch exceeds ``_TP_GROUP_MAX_ELEMS``."""
    batches: List[List[int]] = []
    for key, pids in _tp_groups(roles, path_table).items():
        per_path = sum(_prod(d) for d in key)
        if len(pids) > 1 and per_path * max(batch_numel, 1) > _TP_GROUP_MAX_ELEMS:
            batches.extend([[pid] for pid in pids])
        else:
            batches.append(list(pids))
    return batches


def _tp_gather(
    ins: Sequence[torch.Tensor],
    roles: Sequence[str],
    path_table: torch.Tensor,
    pids: Sequence[int],
) -> Tuple[List[torch.Tensor], List[int]]:
    """Stack the per-path segments of one group -> ``(P, *batch, *dims)`` views."""
    table = path_table.tolist()
    num_inputs = len(ins)
    stacked = [[] for _ in range(num_inputs)]
    out_offsets = []
    for pid in pids:
        row = table[pid]
        for oid in range(num_inputs):
            dims = _dims_of_roles(roles[oid], row)
            width = _prod(dims)
            off = int(row[oid])
            seg = ins[oid][..., off : off + width]
            stacked[oid].append(seg.reshape(seg.shape[:-1] + dims))
        out_offsets.append(int(row[3]))
    return [torch.stack(x, dim=0) for x in stacked], out_offsets


def _tp_scatter_add(
    out: torch.Tensor,
    values: torch.Tensor,
    out_offsets: Sequence[int],
) -> None:
    """``out[..., off:off+w] += values[p]`` summed per distinct offset."""
    width = values.shape[-1]
    offsets = torch.tensor(list(out_offsets), dtype=torch.int64, device=values.device)
    uniq = torch.unique(offsets)
    for off in uniq.tolist():
        mask = offsets == off
        if int(mask.sum()) == 1:
            add = values[int(mask.nonzero()[0])]
        else:
            add = values[mask].sum(dim=0)
        out[..., off : off + width] += add


def _tp_forward_math(
    inputs: Sequence[torch.Tensor],
    roles: Sequence[str],
    path_table: torch.Tensor,
    coefficients: torch.Tensor,
    batch_shape: Tuple[int, ...],
    output_stride: int,
    math_dtype: torch.dtype,
) -> torch.Tensor:
    """Path-grouped ``einsum`` accumulation (the actual reference math)."""
    num_inputs = len(inputs)
    out = torch.zeros(
        tuple(batch_shape) + (output_stride,), dtype=math_dtype, device=inputs[0].device
    )
    ins = [ten.to(dtype=math_dtype) for ten in inputs]
    coeffs = coefficients.to(dtype=math_dtype)
    for pids in _tp_batches(roles, path_table, _prod(batch_shape)):
        key = tuple(_dims_of_roles(r, path_table[pids[0]].tolist()) for r in roles)
        out_dims = key[num_inputs]
        out_width = _prod(out_dims)
        if len(pids) == 1:
            pid = pids[0]
            row = path_table[pid].tolist()
            segs = []
            for oid in range(num_inputs):
                dims = _dims_of_roles(roles[oid], row)
                off = int(row[oid])
                seg = ins[oid][..., off : off + _prod(dims)]
                segs.append(seg.reshape(seg.shape[:-1] + dims))
            formula = ",".join("..." + _subscripts_of_roles(r) for r in roles[:num_inputs])
            formula += "->..." + _subscripts_of_roles(roles[num_inputs])
            res = torch.einsum(formula, *segs) * coeffs[pid]
            out[..., int(row[3]) : int(row[3]) + out_width] += res.reshape(
                res.shape[: res.ndim - len(out_dims)] + (out_width,)
            )
            continue
        stacked, out_offsets = _tp_gather(ins, roles, path_table, pids)
        formula = ",".join(
            "p..." + _subscripts_of_roles(r) for r in roles[:num_inputs]
        ) + "->p..." + _subscripts_of_roles(roles[num_inputs])
        res = torch.einsum(formula, *stacked)
        res = res * coeffs[pids].reshape((-1,) + (1,) * (res.ndim - 1))
        values = res.reshape(
            (len(pids),) + tuple(batch_shape) + (out_width,)
        )
        _tp_scatter_add(out, values, out_offsets)
    return out


def _tp_backward_math(
    grad_out: torch.Tensor,
    inputs: Sequence[torch.Tensor],
    needs: Sequence[bool],
    roles: Sequence[str],
    path_table: torch.Tensor,
    coefficients: torch.Tensor,
    math_dtype: torch.dtype,
) -> List[Optional[torch.Tensor]]:
    """Explicit analytic backward of :func:`_tp_forward_math`.

    For every path ``p`` and every input ``k``::

        grad_in_k[seg_k] += c_p * einsum(grad_out[seg_out], *other segments)

    which is exactly what the ``tp_path_offsets_dgrad_in*`` tables of the native
    kernel encode.  Paths sharing a shape are evaluated with one batched einsum.
    """
    num_inputs = len(inputs)
    grads: List[Optional[torch.Tensor]] = []
    for oid, ten in enumerate(inputs):
        if needs[oid]:
            grads.append(torch.zeros(ten.shape, dtype=math_dtype, device=ten.device))
        else:
            grads.append(None)

    g = grad_out.to(dtype=math_dtype)
    ins = [ten.to(dtype=math_dtype) for ten in inputs]
    coeffs = coefficients.to(dtype=math_dtype)
    batch_shape = tuple(g.shape[:-1])
    for pids in _tp_batches(roles, path_table, _prod(batch_shape)):
        key = tuple(_dims_of_roles(r, path_table[pids[0]].tolist()) for r in roles)
        out_dims = key[num_inputs]
        out_width = _prod(out_dims)
        # stacked grad_out segments for the whole group
        g_segs = []
        out_offsets = []
        for pid in pids:
            row = path_table[pid].tolist()
            off = int(row[3])
            seg = g[..., off : off + out_width]
            g_segs.append(seg.reshape(seg.shape[:-1] + out_dims))
            out_offsets.append(off)
        g_stack = torch.stack(g_segs, dim=0) if len(pids) > 1 else g_segs[0]
        cvec = coeffs[pids] if len(pids) > 1 else coeffs[pids[0]]

        for oid in range(num_inputs):
            if grads[oid] is None:
                continue
            dims = key[oid]
            width = _prod(dims)
            in_offsets = [int(path_table[pid, oid]) for pid in pids]
            in_ss = _subscripts_of_roles(roles[oid])
            if len(pids) == 1:
                row = path_table[pids[0]].tolist()
                others = []
                for j in range(num_inputs):
                    if j == oid:
                        continue
                    jdims = _dims_of_roles(roles[j], row)
                    joff = int(row[j])
                    others.append(
                        ins[j][..., joff : joff + _prod(jdims)].reshape(
                            ins[j].shape[:-1] + jdims
                        )
                    )
                if roles[oid] == "":
                    formula = ",".join(
                        ["..." + _subscripts_of_roles(roles[num_inputs])]
                        + ["..." + _subscripts_of_roles(roles[j]) for j in range(num_inputs) if j != oid]
                    ) + "->..."
                    res = torch.einsum(formula, g_segs[0], *others) * cvec
                    grads[oid][..., in_offsets[0] : in_offsets[0] + width] += res.reshape(
                        res.shape + (width,)
                    )
                else:
                    formula = ",".join(
                        ["..." + _subscripts_of_roles(roles[num_inputs])]
                        + ["..." + _subscripts_of_roles(roles[j]) for j in range(num_inputs) if j != oid]
                    ) + "->..." + in_ss
                    res = torch.einsum(formula, g_segs[0], *others) * cvec
                    grads[oid][..., in_offsets[0] : in_offsets[0] + width] += res.reshape(
                        res.shape[: res.ndim - len(dims)] + (width,)
                    )
                continue
            # grouped: gather the "other" operands with the path axis
            others = []
            for j in range(num_inputs):
                if j == oid:
                    continue
                jdims = key[j]
                jwidth = _prod(jdims)
                offs = [int(path_table[pid, j]) for pid in pids]
                others.append(
                    torch.stack(
                        [
                            ins[j][..., off : off + jwidth].reshape(
                                ins[j].shape[:-1] + jdims
                            )
                            for off in offs
                        ],
                        dim=0,
                    )
                )
            in_ss = _subscripts_of_roles(roles[oid])
            out_ss = _subscripts_of_roles(roles[num_inputs])
            other_ss = [
                "p..." + _subscripts_of_roles(roles[j])
                for j in range(num_inputs)
                if j != oid
            ]
            if roles[oid] == "":
                formula = ",".join(["p..." + out_ss] + other_ss) + "->p..."
                res = torch.einsum(formula, g_stack, *others)
                res = res * cvec.reshape((-1,) + (1,) * (res.ndim - 1))
                res = res.reshape((len(pids),) + batch_shape + (width,))
            else:
                formula = ",".join(["p..." + out_ss] + other_ss) + "->p..." + in_ss
                res = torch.einsum(formula, g_stack, *others)
                res = res * cvec.reshape((-1,) + (1,) * (res.ndim - 1))
                res = res.reshape((len(pids),) + batch_shape + (width,))
            _tp_scatter_add(grads[oid], res, in_offsets)
    return grads


class _FusedTensorProductFn(torch.autograd.Function):
    """Autograd wiring for :func:`fused_tensor_product` (explicit backward)."""

    @staticmethod
    def forward(ctx, in0, in1, in2, path_table, coefficients, connection_mode, output_stride):  # type: ignore[override]
        roles = _per_operand_roles(INT_TO_MODE[int(connection_mode)])
        # the 3-operand modes (ConnectionModeT 0..4) have no weight operand
        num_inputs = len(roles) - 1
        inputs = _tp_inputs(in0, in1, in2, num_inputs)
        batch_shape = tuple(inputs[0].shape[:-1])
        out_stride = _tp_output_stride(path_table, roles[-1], output_stride)
        math_dtype = math_dtype_for(inputs[0].dtype)
        out = _tp_forward_math(
            inputs, roles, path_table, coefficients, batch_shape, out_stride, math_dtype
        )
        ctx.save_for_backward(
            in0,
            in1 if in1 is not None else in0.new_zeros(0),
            in2 if in2 is not None else in0.new_zeros(0),
        )
        ctx.num_inputs = num_inputs
        ctx.roles = roles
        ctx.path_table = path_table
        ctx.coefficients = coefficients
        ctx.math_dtype = math_dtype
        ctx.input_dtype = inputs[0].dtype
        return out.to(inputs[0].dtype)

    @staticmethod
    def backward(ctx, grad_out):  # type: ignore[override]
        in0, in1, in2 = ctx.saved_tensors
        inputs = [in0, in1, in2][: ctx.num_inputs]
        needs = [bool(ctx.needs_input_grad[i]) for i in range(ctx.num_inputs)]
        grads = _tp_backward_math(
            grad_out.contiguous(),
            inputs,
            needs,
            ctx.roles,
            ctx.path_table,
            ctx.coefficients,
            ctx.math_dtype,
        )
        grads = [g.to(ctx.input_dtype) if g is not None else None for g in grads]
        grads += [None] * (3 - len(grads))
        return (grads[0], grads[1], grads[2], None, None, None, None)


def fused_tensor_product(
    in0: torch.Tensor,
    in1: Optional[torch.Tensor],
    in2: Optional[torch.Tensor],
    path_table: torch.Tensor,
    path_coefficients: torch.Tensor,
    connection_mode: int,
    output_stride: Optional[int] = None,
) -> torch.Tensor:
    r"""Fused segmented tensor product, torch-only.

    Computes, for every path :math:`p` with Clebsch-Gordan coefficient
    :math:`c_p` and segment indices :math:`(s_0(p), s_1(p), s_2(p), s_o(p))`::

        \mathrm{out}[\ldots, s_o(p)] += c_p \cdot
            \sum_{\text{contracted}} \mathrm{in0}[\ldots, s_0(p)]\,
            \mathrm{in1}[\ldots, s_1(p)]\, \mathrm{in2}[\ldots, s_2(p)]

    where the contraction pattern is given by the ``ConnectionModeT`` role table
    (see :data:`CONNECTION_MODE_ROLES`).

    Args:
        in0: ``(batch, stride_in0)`` input ``A`` (``fb`` batch dims allowed).
        in1: ``(batch, stride_in1)`` input ``B``, or ``None`` when unused.
        in2: ``(batch, stride_in2)`` input ``W`` (the "weight" operand), or a
            dummy ``(0, 0)`` tensor as in the wheel's ``FusedTensorProductOp3``.
            May be ``None`` for the 3-operand modes.
        path_table: ``(num_paths, 8)`` int64 tensor with columns
            ``[off_in0, off_in1, off_in2, off_out, u, v, w, -1]`` -- exactly the
            ``path_offsets_and_dims`` layout of the wheel.  For the 3-operand
            modes the ``off_in2`` column is ``-1``.
        path_coefficients: ``(num_paths,)`` float tensor of per-path
            coefficients (``float32``/``float64``/bitcast ``int`` accepted).
        connection_mode: ``ConnectionModeT`` integer id (0..11).
        output_stride: total width of the output feature axis; inferred from the
            path table when omitted.

    Returns:
        ``(batch, output_stride)`` tensor in ``in0.dtype``.

    Dtypes: fp32 / fp64 / fp16 / bf16; device: anything torch supports.
    """
    if path_coefficients.dtype in (torch.int32, torch.int64):
        # the wheel bitcasts float cg values into int buffers to survive
        # ``module.to(dtype)``; undo that here.
        target = torch.float32 if path_coefficients.dtype == torch.int32 else torch.float64
        path_coefficients = path_coefficients.view(dtype=target)
    coefficients = path_coefficients.detach().to(dtype=torch.float64).cpu().contiguous()
    table = path_table.detach().to(dtype=torch.int64).cpu().contiguous()
    return _FusedTensorProductFn.apply(
        in0, in1, in2, table, coefficients, int(connection_mode), output_stride
    )


class _FusedTensorProductBase(torch.nn.Module):
    """Common plumbing of :class:`FusedTensorProductOp3` / ``Op4``."""

    _num_inputs = 3

    def __init__(
        self,
        operand_segment_modes: Sequence[str],
        operand_segment_offsets: Sequence[Sequence[int]],
        operand_segment_shapes: Sequence[Sequence[Sequence[int]]],
        path_indices: Sequence[Sequence[int]],
        path_coefficients: Sequence[float],
        math_dtype: torch.dtype = torch.float32,
    ) -> None:
        super().__init__()
        table, coefficients, stride_out, connection_mode = tensor_product_path_table(
            operand_segment_modes,
            operand_segment_offsets,
            operand_segment_shapes,
            path_indices,
            path_coefficients,
        )
        self.register_buffer("path_table", table, persistent=False)
        cg = coefficients.to(
            dtype=torch.float32 if math_dtype == torch.float32 else torch.float64
        )
        self.register_buffer("path_coefficients", cg, persistent=False)
        self.connection_mode = int(connection_mode)
        self.stride_out = int(stride_out)
        self.operand_segment_modes = tuple(operand_segment_modes)

    def forward(self, *inputs: torch.Tensor) -> torch.Tensor:  # pragma: no cover
        raise NotImplementedError

    def extra_repr(self) -> str:  # pragma: no cover - cosmetics
        return f"connection_mode={self.connection_mode}, stride_out={self.stride_out}"


class FusedTensorProductOp4(_FusedTensorProductBase):
    r"""Drop-in twin of ``cuequivariance_ops_torch.fused_tensor_product.FusedTensorProductOp4``.

    Three inputs and one output (four operands).  ``operand_segment_modes`` is a
    length-4 list of segment-mode strings, one per operand, e.g.
    ``["u", "v", "uv", "u"]`` (``ConnectionModeT::kUVU``).

    Args:
        operand_segment_modes: ``["u", "v", "uv", "u"]`` style description.
        operand_segment_offsets: ``offsets[operand][segment]``.
        operand_segment_shapes: ``shapes[operand][segment]`` (tuples of dims).
        path_indices: ``path_indices[path][operand]`` segment index.
        path_coefficients: one coefficient per path.
        math_dtype: ``torch.float32`` or ``torch.float64`` (coefficient dtype,
            as in the wheel).

    Shapes:
        ``in0``: ``(batch, S0)``, ``in1``: ``(batch, S1)``, ``in2``:
        ``(batch, S2)`` with ``Sk = sum(prod(shape) for shape in shapes[k])``;
        returns ``(batch, stride_out)``.

    Example::

        >>> tp = FusedTensorProductOp4(
        ...     ["u", "v", "uv", "u"],
        ...     [[0, 16], [0, 16], [0, 128], [0, 16]],
        ...     [[[16], [16]], [[16], [16]], [[16, 8], [16, 8]], [[16], [16]]],
        ...     [[0, 0, 0, 0], [0, 1, 0, 0], [1, 0, 1, 1], [1, 1, 1, 1]],
        ...     [0.5, 0.25, 0.75, -0.25],
        ... )
        >>> out = tp(torch.randn(1024, 32), torch.randn(1024, 32), torch.randn(1024, 256))
        >>> out.shape
        torch.Size([1024, 16])
    """

    _num_inputs = 3

    def forward(  # type: ignore[override]
        self, in0: torch.Tensor, in1: torch.Tensor, in2: torch.Tensor
    ) -> torch.Tensor:
        return fused_tensor_product(
            in0,
            in1,
            in2,
            self.path_table,
            self.path_coefficients,
            self.connection_mode,
            self.stride_out,
        )


class FusedTensorProductOp3(_FusedTensorProductBase):
    r"""Drop-in twin of ``cuequivariance_ops_torch.fused_tensor_product.FusedTensorProductOp3``.

    Two inputs and one output (three operands), e.g. modes ``["u", "v", "uv"]``
    (``ConnectionModeT::kUVUV``) or ``["u", "uv", "v"]`` (``kUUVV``, a linear
    layer with segmented weights).

    Args:
        Same as :class:`FusedTensorProductOp4` with three mode strings.

    Shapes:
        ``in0``: ``(batch, S0)``, ``in1``: ``(batch, S1)``; returns
        ``(batch, stride_out)``.
    """

    _num_inputs = 2

    def forward(  # type: ignore[override]
        self, in0: torch.Tensor, in1: torch.Tensor
    ) -> torch.Tensor:
        dummy = torch.empty((0, 0), dtype=in0.dtype, device=in0.device)
        return fused_tensor_product(
            in0,
            in1,
            dummy,
            self.path_table,
            self.path_coefficients,
            self.connection_mode,
            self.stride_out,
        )


# ---------------------------------------------------------------------------
# 2. segmented transpose
# ---------------------------------------------------------------------------


def segmented_transpose(
    tensor: torch.Tensor,
    segment_info: torch.Tensor,
    input_contiguous_as_info: bool = True,
) -> torch.Tensor:
    r"""Transpose every ``(u, v)`` segment of a segmented feature axis.

    Mirrors ``cuequivariance_ops_torch.segmented_transpose`` (and the pure-torch
    ``_transpose_segments_fx`` reference in
    ``cuequivariance_torch.primitives.transpose``).

    Args:
        tensor: ``(..., sum(u_k * v_k))`` tensor whose last axis is the
            concatenation of all segments.
        segment_info: ``(num_segments, 4)`` integer tensor of
            ``[offset, u, v, -1]`` rows (row layout produced by
            ``_transpose_info`` in ``cuequivariance_torch.primitives.transpose``).
        input_contiguous_as_info: ``True`` when the input segment is stored as
            ``(u, v)`` (i.e. "contiguous as described by info") and the output
            must be ``(v, u)``; ``False`` for the reverse direction.

    Returns:
        ``(..., sum(u_k * v_k))`` tensor: ``(v, u)`` segments when
        ``input_contiguous_as_info`` is ``True``, ``(u, v)`` otherwise.

    Dtypes: any; the op is a pure data movement.
    """
    info = segment_info.detach().to(dtype=torch.int64, device="cpu").tolist()
    lead = tuple(tensor.shape[:-1])
    pieces = []
    for offset, u, v, _ in info:
        u, v = int(u), int(v)
        seg = tensor[..., int(offset) : int(offset) + u * v]
        if input_contiguous_as_info:
            seg = seg.reshape(lead + (u, v)).transpose(-1, -2).reshape(lead + (v * u,))
        else:
            seg = seg.reshape(lead + (v, u)).transpose(-1, -2).reshape(lead + (u * v,))
        pieces.append(seg)
    if not pieces:
        return tensor.clone()
    return torch.cat(pieces, dim=-1)


# ---------------------------------------------------------------------------
# 3. indexed linear  (kUVV / kUUV, shared / indexed / batched weights)
# ---------------------------------------------------------------------------


def _segment_slices(counts: torch.Tensor) -> List[Tuple[int, int]]:
    counts_list = [int(c) for c in counts.detach().to(dtype=torch.int64, device="cpu").tolist()]
    slices, start = [], 0
    for c in counts_list:
        slices.append((start, start + c))
        start += c
    return slices


def indexed_linear_B(
    ptr_A: torch.Tensor,
    ptr_B: torch.Tensor,
    counts: torch.Tensor,
    transpose_B: bool = False,
    coefficient: float = 1.0,
) -> torch.Tensor:
    r"""``GemvModeT::kUVV`` -- per-segment weighted GEMM (indexed weights).

    Computes::

        out[z, :] = coefficient * A[z, :] @ B[c(z), :, :]

    where ``z`` belongs to segment ``c(z)`` as described by ``counts``.

    Args:
        ptr_A: ``(Z, u)`` float tensor.
        ptr_B: ``(C, u, v)`` (or ``(C, v, u)`` when ``transpose_B``) weights.
        counts: ``(C,)`` integer tensor; ``sum(counts) == Z``.
        transpose_B: whether ``B`` is stored as ``(C, v, u)``.
        coefficient: scalar multiplier applied to the whole result.

    Returns:
        ``(Z, v)`` tensor in ``ptr_A.dtype``.

    Dtypes: fp32 / fp64 / fp16 / bf16 (accumulated in ``float32`` unless fp64).
    """
    if counts.ndim != 1:
        raise ValueError(f"counts must be 1-D, got shape {tuple(counts.shape)}")
    if ptr_A.ndim != 2 or ptr_B.ndim != 3:
        raise ValueError(
            f"expected A (Z, u) and B (C, u, v), got {tuple(ptr_A.shape)} and {tuple(ptr_B.shape)}"
        )
    C = int(counts.numel())
    if ptr_B.shape[0] != C:
        raise ValueError(f"B has {ptr_B.shape[0]} segments but counts has {C}")
    math_dtype = math_dtype_for(ptr_A.dtype)
    A = ptr_A.to(math_dtype)
    B = ptr_B.to(math_dtype)
    pieces = []
    for c, (start, stop) in enumerate(_segment_slices(counts)):
        if stop == start:
            continue
        W = B[c].transpose(-1, -2) if transpose_B else B[c]
        pieces.append(A[start:stop] @ W)
    if not pieces:
        out = A.new_zeros((0, ptr_B.shape[2] if transpose_B else ptr_B.shape[2]))
    else:
        out = torch.cat(pieces, dim=0)
    return (out * coefficient).to(ptr_A.dtype)


def indexed_linear_C(
    ptr_A: torch.Tensor,
    ptr_B: torch.Tensor,
    counts: torch.Tensor,
    coefficient: float = 1.0,
) -> torch.Tensor:
    r"""``GemvModeT::kUUV`` -- segmented outer-product accumulation.

    Computes::

        out[c, :, :] = coefficient * sum_{z in segment c} A[z, :]^T B[z, :]

    Args:
        ptr_A: ``(Z, u)`` float tensor.
        ptr_B: ``(Z, v)`` float tensor.
        counts: ``(C,)`` integer tensor; ``sum(counts) == Z``.
        coefficient: scalar multiplier.

    Returns:
        ``(C, u, v)`` tensor in ``ptr_A.dtype``.

    Dtypes: fp32 / fp64 / fp16 / bf16.
    """
    if ptr_A.ndim != 2 or ptr_B.ndim != 2:
        raise ValueError(
            f"expected A (Z, u) and B (Z, v), got {tuple(ptr_A.shape)} and {tuple(ptr_B.shape)}"
        )
    if ptr_A.shape[0] != ptr_B.shape[0]:
        raise ValueError("A and B must have the same number of rows")
    math_dtype = math_dtype_for(ptr_A.dtype)
    A = ptr_A.to(math_dtype)
    B = ptr_B.to(math_dtype)
    outs = []
    for start, stop in _segment_slices(counts):
        if stop == start:
            outs.append(
                A.new_zeros((ptr_A.shape[1], ptr_B.shape[1]))
            )
        else:
            outs.append(A[start:stop].transpose(-1, -2) @ B[start:stop])
    out = torch.stack(outs, dim=0)
    return (out * coefficient).to(ptr_A.dtype)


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


def indexed_linear(
    A: torch.Tensor,
    B: torch.Tensor,
    counts: torch.Tensor,
    u: int,
    v: int,
    C: int,
    Z: int,
    subscripts: Sequence[str],
    coefficient: float = 1.0,
) -> torch.Tensor:
    r"""Generic indexed linear operation with the wheel's subscript dispatch.

    Reproduces ``cuequivariance_ops_torch.indexed_linear``: the same subscript
    rewriting (``swap_A_B`` / ``swap_u_v``) is applied and the call is then
    routed to :func:`indexed_linear_B` or :func:`indexed_linear_C`.

    Args:
        A: first input, ``(Z, u)`` or ``(Z, u*v)`` depending on ``subscripts``.
        B: second input (see ``subscripts``).
        counts: ``(C,)`` integer tensor with the number of rows per segment.
        u: size of the first free index.
        v: size of the second free index.
        C: number of segments.
        Z: number of rows (batch).
        subscripts: one of ``("u","v","uv")``, ``("u","uv","v")``,
            ``("u","vu","v")`` (and the automatically rewritten variants, see
            :data:`cuequivariance_torch.primitives.segmented_polynomial_indexed_linear.SUBDICT`).
        coefficient: scalar multiplier.

    Returns:
        ``(C, u, v)`` for the ``("u","v","uv")`` form, ``(Z, v)`` for the
        ``("u","uv","v")`` / ``("u","vu","v")`` forms.

    Dtypes: fp32 / fp64 / fp16 / bf16.
    """
    original = tuple(subscripts)
    subs = original
    swap_A_B = subs in _SWAP_A_B
    swap_u_v = subs in _SWAP_U_V
    if swap_u_v:
        subs = tuple(s.translate(str.maketrans("uv", "vu")) for s in subs)
        u, v = v, u
    if swap_A_B:
        subs = (subs[1], subs[0], subs[2])
        A, B = B, A

    A, B = A.contiguous(), B.contiguous()

    if subs == ("u", "v", "uv"):
        return indexed_linear_C(A, B, counts, coefficient=coefficient)
    if subs in (("u", "uv", "v"), ("u", "vu", "v")):
        return indexed_linear_B(
            A, B, counts, transpose_B=(subs == ("u", "vu", "v")), coefficient=coefficient
        )
    raise ValueError(f"Invalid subscripts: {original}.")


def indexed_linear_shared(
    A: torch.Tensor, W: torch.Tensor, coefficient: float = 1.0
) -> torch.Tensor:
    r"""``WeightSharedModeT::kShared`` -- one weight matrix for every row.

    ``out[z, :] = coefficient * A[z, :] @ W[:, :]`` with ``A: (Z, u)``,
    ``W: (u, v)``, ``out: (Z, v)``.

    Dtypes: fp32 / fp64 / fp16 / bf16.
    """
    if A.ndim != 2 or W.ndim != 2:
        raise ValueError(f"expected A (Z, u) and W (u, v), got {tuple(A.shape)}, {tuple(W.shape)}")
    math_dtype = math_dtype_for(A.dtype)
    out = A.to(math_dtype) @ W.to(math_dtype)
    return (out * coefficient).to(A.dtype)


def indexed_linear_indexed(
    A: torch.Tensor,
    W: torch.Tensor,
    counts: torch.Tensor,
    transpose_B: bool = False,
    coefficient: float = 1.0,
) -> torch.Tensor:
    r"""``WeightSharedModeT::kIndexed`` -- one weight per segment.

    Alias of :func:`indexed_linear_B` with the weight argument named ``W``
    (``(C, u, v)`` or ``(C, v, u)``).  ``out: (Z, v)``.

    Dtypes: fp32 / fp64 / fp16 / bf16.
    """
    return indexed_linear_B(A, W, counts, transpose_B=transpose_B, coefficient=coefficient)


def indexed_linear_batched(
    A: torch.Tensor, W: torch.Tensor, coefficient: float = 1.0
) -> torch.Tensor:
    r"""``WeightSharedModeT::kBatched`` -- one weight matrix per row.

    ``out[z, :] = coefficient * A[z, :] @ W[z, :, :]`` with ``A: (Z, u)``,
    ``W: (Z, u, v)``, ``out: (Z, v)``.

    Dtypes: fp32 / fp64 / fp16 / bf16.
    """
    if A.ndim != 2 or W.ndim != 3:
        raise ValueError(f"expected A (Z, u) and W (Z, u, v), got {tuple(A.shape)}, {tuple(W.shape)}")
    math_dtype = math_dtype_for(A.dtype)
    out = torch.einsum("zu,zuv->zv", A.to(math_dtype), W.to(math_dtype))
    return (out * coefficient).to(A.dtype)


# ---------------------------------------------------------------------------
# 4. fused layer norm (+ optional transpose)
# ---------------------------------------------------------------------------

_LAYOUTS = (
    "nd->nd",
    "nd->dn",
    "dn->nd",
    "bnd->bnd",
    "bnd->bdn",
    "bdn->bnd",
    "dbn->bnd",
    "bnd->dbn",
    "bijd->bijd",
    "bijd->bdij",
    "bdij->bijd",
    "dbij->bijd",
    "bijd->dbij",
)


def layer_norm_transpose(
    x: torch.Tensor,
    w: Optional[torch.Tensor],
    b: Optional[torch.Tensor],
    eps: float = 1e-5,
    elementwise_affine: bool = True,
    layout: str = "nd->nd",
) -> torch.Tensor:
    r"""LayerNorm over the feature axis, fused with an optional transpose.

    Semantic twin of ``cuequivariance_ops_torch.fused_layer_norm_torch.layer_norm_transpose``:
    the normalization always runs over the axis labelled ``d`` in the *source*
    layout, then the axes are permuted into the destination letter order.

    Args:
        x: input tensor, rank 2/3/4 matching the source layout (``n``/``d``,
            ``b``/``n``/``d`` or ``b``/``i``/``j``/``d``).
        w: ``(D,)`` scale, used when ``elementwise_affine``.
        b: ``(D,)`` shift, used when ``elementwise_affine``.
        eps: LayerNorm epsilon.
        elementwise_affine: when ``False`` ``w``/``b`` are ignored (identity
            affine), matching the kernel's ``ELEMENTWISE_AFFINE=False``.
        layout: one of :data:`_LAYOUTS`, e.g. ``"bnd->bdn"``.

    Returns:
        Tensor with the destination layout; ``dtype == x.dtype``.

    Dtypes: fp32 / fp64 / fp16 / bf16 (statistics in ``float32``, or ``float64``
    when the input is ``float64``).
    """
    if layout not in _LAYOUTS:
        raise ValueError(f"unsupported layout {layout!r}, expected one of {_LAYOUTS}")
    src, dst = layout.split("->")
    if len(src) != x.ndim:
        raise ValueError(f"layout {layout!r} expects a rank-{len(src)} input, got {x.ndim}")
    if sorted(src) != sorted(dst):
        raise ValueError(f"layout {layout!r} is not a permutation of the same axes")
    dim = src.index("d")
    stats = torch.float64 if x.dtype == torch.float64 else torch.float32
    y = x.movedim(dim, -1).to(stats)
    weight = w.to(stats) if (elementwise_affine and w is not None) else None
    bias = b.to(stats) if (elementwise_affine and b is not None) else None
    y = F.layer_norm(y, (y.shape[-1],), weight=weight, bias=bias, eps=eps)
    y = y.to(x.dtype).movedim(-1, dim)
    perm = [src.index(ch) for ch in dst]
    return y.permute(*perm)


#: Alias kept for readability at the call site (same function).
fused_layer_norm = layer_norm_transpose


# ---------------------------------------------------------------------------
# 5. sigmoid-gated dual GEMM
# ---------------------------------------------------------------------------


def sigmoid_gated_dual_gemm_forward(
    x1: torch.Tensor,
    x2: torch.Tensor,
    w1: torch.Tensor,
    w2: torch.Tensor,
    b1: Optional[torch.Tensor] = None,
    b2: Optional[torch.Tensor] = None,
    mask: Optional[torch.Tensor] = None,
    transpose_out: bool = False,
) -> torch.Tensor:
    r"""Reference forward of ``fused_sigmoid_gated_dual_gemm``.

    ::

        out = sigmoid(x1 @ w1^T + b1) * (x2 @ w2^T + b2)
        out = out * mask            # broadcast, mask keeps its own rank
        out = out.movedim(-1, 0)    # when transpose_out

    Args:
        x1: ``(..., K1)`` first input (the gate operand).
        x2: ``(..., K2)`` second input (the value operand); same leading dims.
        w1: ``(N, K1)`` gate weight.
        w2: ``(N, K2)`` value weight (``K2`` may differ from ``K1``; the fused
            kernel requires ``K1 == K2`` and the wheel decomposes otherwise).
        b1: ``(N,)`` optional gate bias.
        b2: ``(N,)`` optional value bias.
        mask: optional broadcastable mask; it is right-padded with singleton
            dims to the output rank (identical to the wheel's decomposition).
        transpose_out: return ``(N, *leading)`` instead of ``(*leading, N)``.

    Returns:
        ``(*x1.shape[:-1], N)`` or ``(N, *x1.shape[:-1])``.

    Dtypes: fp32 / fp64 / fp16 / bf16.
    """
    gate = torch.sigmoid(F.linear(x1, w1, b1))
    value = F.linear(x2, w2, b2)
    out = gate * value
    if mask is not None:
        out = out * mask.reshape(
            *mask.shape, *([1] * (out.ndim - mask.ndim))
        )
    if transpose_out:
        out = out.movedim(-1, 0)
    return out


def sigmoid_gated_dual_gemm_backward(
    grad_out: torch.Tensor,
    x1: torch.Tensor,
    x2: torch.Tensor,
    w1: torch.Tensor,
    w2: torch.Tensor,
    mask: Optional[torch.Tensor] = None,
    transpose_out: bool = False,
    needs_mask_grad: bool = False,
    b1: Optional[torch.Tensor] = None,
    b2: Optional[torch.Tensor] = None,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, Optional[torch.Tensor], Optional[torch.Tensor], Optional[torch.Tensor]]:
    r"""Analytic backward of :func:`sigmoid_gated_dual_gemm_forward`.

    Returns ``(grad_x1, grad_x2, grad_w1, grad_w2, grad_b1, grad_b2, grad_mask)``
    with ``(N,)`` grads always produced (the caller drops them if unused) and
    ``grad_mask`` only when ``needs_mask_grad``.

    Dtypes: same as the forward; the internal math runs in the input dtype.
    """
    if transpose_out:
        grad_out = grad_out.movedim(0, -1)
    gate = torch.sigmoid(F.linear(x1, w1, b1))
    value = F.linear(x2, w2, b2)
    g = grad_out
    if mask is not None:
        g = g * mask.reshape(*mask.shape, *([1] * (g.ndim - mask.ndim)))

    grad_value = g * gate
    grad_gate_pre = g * value * gate * (1.0 - gate)

    x1_2d = x1.reshape(-1, x1.shape[-1])
    x2_2d = x2.reshape(-1, x2.shape[-1])
    gp1 = grad_gate_pre.reshape(-1, grad_gate_pre.shape[-1])
    gv = grad_value.reshape(-1, grad_value.shape[-1])

    grad_w1 = gp1.transpose(-1, -2) @ x1_2d
    grad_w2 = gv.transpose(-1, -2) @ x2_2d
    grad_b1 = gp1.sum(dim=0)
    grad_b2 = gv.sum(dim=0)
    grad_x1 = (gp1 @ w1).reshape(x1.shape)
    grad_x2 = (gv @ w2).reshape(x2.shape)

    grad_mask = None
    if needs_mask_grad:
        # d(out * mask)/d(mask) = grad_out * gate * value, contracted over the
        # trailing feature axis and summed over the batch axes.
        base = grad_out * gate * value
        grad_mask = base.reshape(*mask.shape, -1).sum(dim=-1)
    return grad_x1, grad_x2, grad_w1, grad_w2, grad_b1, grad_b2, grad_mask


class _SigmoidGatedDualGemmFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x1, x2, w1, w2, b1, b2, mask, transpose_out):  # type: ignore[override]
        if mask is not None and mask.numel() == 0:
            mask = None
        out = sigmoid_gated_dual_gemm_forward(
            x1, x2, w1, w2, b1, b2, mask, bool(transpose_out)
        )
        ctx.save_for_backward(
            x1,
            x2,
            w1,
            w2,
            mask if mask is not None else x1.new_zeros(0),
            b1 if b1 is not None else x1.new_zeros(0),
            b2 if b2 is not None else x1.new_zeros(0),
        )
        ctx.has_b1 = b1 is not None
        ctx.has_b2 = b2 is not None
        ctx.transpose_out = bool(transpose_out)
        return out

    @staticmethod
    def backward(ctx, grad_out):  # type: ignore[override]
        x1, x2, w1, w2, mask, b1, b2 = ctx.saved_tensors
        needs = ctx.needs_input_grad
        gx1, gx2, gw1, gw2, gb1, gb2, gmask = sigmoid_gated_dual_gemm_backward(
            grad_out,
            x1,
            x2,
            w1,
            w2,
            mask if mask.numel() else None,
            ctx.transpose_out,
            needs_mask_grad=bool(needs[6]) and mask.numel() > 0,
            b1=b1 if ctx.has_b1 else None,
            b2=b2 if ctx.has_b2 else None,
        )
        return (
            gx1 if needs[0] else None,
            gx2 if needs[1] else None,
            gw1 if needs[2] else None,
            gw2 if needs[3] else None,
            gb1 if needs[4] else None,
            gb2 if needs[5] else None,
            gmask if needs[6] else None,
            None,
        )


def fused_sigmoid_gated_dual_gemm(
    x1: torch.Tensor,
    w1: torch.Tensor,
    w2: torch.Tensor,
    mask: Optional[torch.Tensor] = None,
    transpose_out: bool = False,
    b1: Optional[torch.Tensor] = None,
    b2: Optional[torch.Tensor] = None,
    x2: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    r"""Sigmoid-gated dual GEMM with forward+backward, torch-only.

    This is ``cuequivariance_ops_torch.fused_sigmoid_gated_dual_gemm`` (and its
    ``_dual_x`` form via ``x2=``) computed as
    ``sigmoid(x1 @ w1^T + b1) * (x2 @ w2^T + b2)`` with an explicit analytic
    backward.

    Args:
        x1: ``(..., K1)`` gate operand.
        w1: ``(N, K1)``.
        w2: ``(N, K2)``; ``K2`` may differ from ``K1`` (TriMul's output gate uses
            ``K1 = C_z`` for the gate and ``K2 = C_hidden`` for the value).
        mask: optional mask multiplied into the output (broadcast).
        transpose_out: return ``(N, ...)``.
        b1, b2: optional ``(N,)`` biases.
        x2: second input; defaults to ``x1`` (the "single x" form).

    Returns:
        ``(..., N)`` (or ``(N, ...)`` when ``transpose_out``).

    Dtypes: fp32 / fp64 / fp16 / bf16.
    """
    if x2 is None:
        x2 = x1
    if w1.shape[0] != w2.shape[0]:
        raise ValueError(f"w1 and w2 must share N, got {w1.shape[0]} and {w2.shape[0]}")
    if w1.shape[1] != x1.shape[-1]:
        raise ValueError(f"w1 has K={w1.shape[1]} but x1 has K={x1.shape[-1]}")
    if w2.shape[1] != x2.shape[-1]:
        raise ValueError(f"w2 has K={w2.shape[1]} but x2 has K={x2.shape[-1]}")
    if x1.shape[:-1] != x2.shape[:-1]:
        raise ValueError("x1 and x2 must agree on every dimension but the last")
    mask_t = mask if mask is not None else x1.new_zeros(0)
    return _SigmoidGatedDualGemmFn.apply(x1, x2, w1, w2, b1, b2, mask_t, transpose_out)


# ---------------------------------------------------------------------------
# 6. triangle multiplicative update
# ---------------------------------------------------------------------------


def triangle_multiplicative_update(
    x: torch.Tensor,
    direction: str = "outgoing",
    mask: Optional[torch.Tensor] = None,
    norm_in_weight: Optional[torch.Tensor] = None,
    norm_in_bias: Optional[torch.Tensor] = None,
    p_in_weight: Optional[torch.Tensor] = None,
    p_in_bias: Optional[torch.Tensor] = None,
    g_in_weight: Optional[torch.Tensor] = None,
    g_in_bias: Optional[torch.Tensor] = None,
    norm_out_weight: Optional[torch.Tensor] = None,
    norm_out_bias: Optional[torch.Tensor] = None,
    p_out_weight: Optional[torch.Tensor] = None,
    p_out_bias: Optional[torch.Tensor] = None,
    g_out_weight: Optional[torch.Tensor] = None,
    g_out_bias: Optional[torch.Tensor] = None,
    eps: float = 1e-5,
    precision: Optional[object] = None,
) -> torch.Tensor:
    r"""Triangle multiplicative update (AlphaFold2 "triangular multiplication").

    Torch-only twin of ``cuequivariance_ops_torch.triangle_multiplicative_update``
    -- it reproduces the compiler-visible ``_tri_mul_torch`` formula of the wheel
    (``triangle_multiplicative_update.py:429``)::

        x_in   = LayerNorm(x, norm_in, eps)
        a      = (x_in @ a_p^T + a_p_bias) * sigmoid(x_in @ a_g^T + a_g_bias)
        b      = (x_in @ b_p^T + b_p_bias) * sigmoid(x_in @ b_g^T + g_bias)
        a, b   = a * mask[..., None], b * mask[..., None]        # mask on operands
        update = sum_k a[i, k, c] * b[j, k, c]                   # outgoing
                 sum_k a[k, i, c] * b[k, j, c]                   # incoming
        update = LayerNorm(update, norm_out, eps)
        out    = update @ p_out^T + p_out_bias
        out    = out * sigmoid(x_in @ g_out^T + g_out_bias)

    ``p_in_weight`` / ``g_in_weight`` are the packed ``[2 * D, C]`` weights whose
    row halves are ``[a; b]`` (exactly the public op's packing); the biases are
    the packed ``[2 * D]`` vectors.  All parameters are optional: a missing
    weight means the corresponding Linear is the identity on that axis (the
    reference then degenerates gracefully, but real models always pass all of
    them).

    Args:
        x: ``(B, N, N, C)`` (any number of leading batch dims) pair tensor.
        direction: ``"outgoing"`` or ``"incoming"``.
        mask: optional ``(B, N, N)`` mask (bool or float); applied to the two
            contracted operands *before* the contraction, as the reference does.
        norm_in_weight/norm_in_bias: ``(C,)`` input LayerNorm affine params.
        p_in_weight/p_in_bias: ``(2D, C)`` / ``(2D,)`` input projection.
        g_in_weight/g_in_bias: ``(2D, C)`` / ``(2D,)`` input gate.
        norm_out_weight/norm_out_bias: ``(D,)`` output LayerNorm params.
        p_out_weight/p_out_bias: ``(C, D)`` / ``(C,)`` output projection.
        g_out_weight/g_out_bias: ``(C, C)`` / ``(C,)`` output gate.
        eps: LayerNorm epsilon.
        precision: accepted for call-compatibility with
            ``cuequivariance_ops_torch`` (``TriMulPrecision`` / ``"bfloat16"`` /
            ``"ieee"``) and **ignored**: the fallback always computes in the
            input dtype with float32 LayerNorm statistics.

    Returns:
        ``(B, N, N, C)`` tensor, ``dtype == x.dtype``.

    Dtypes: fp32 / fp64 / fp16 / bf16 -- LayerNorm statistics are computed in
    ``float32`` (``float64`` for fp64 inputs) and the GEMMs run in the pair's
    dtype, exactly like the reference.
    """
    if direction not in ("outgoing", "incoming"):
        raise ValueError(f"direction must be 'outgoing' or 'incoming', got {direction!r}")
    if p_in_weight is None or g_in_weight is None:
        raise ValueError("p_in_weight and g_in_weight are required")
    stats = torch.float64 if x.dtype == torch.float64 else torch.float32

    x_in = F.layer_norm(
        x.to(stats),
        x.shape[-1:],
        weight=_to(norm_in_weight, stats),
        bias=_to(norm_in_bias, stats),
        eps=eps,
    ).to(x.dtype)

    def pair_dtype(t: Optional[torch.Tensor]) -> Optional[torch.Tensor]:
        return None if t is None else t.to(x.dtype)

    half = p_in_weight.shape[0] // 2
    if p_in_weight.shape[0] != 2 * half:
        raise ValueError("p_in_weight must have an even number of rows (packed [a; b])")

    def rows(t: Optional[torch.Tensor], index: int) -> Optional[torch.Tensor]:
        return None if t is None else t[index * half : (index + 1) * half]

    def project(weight: torch.Tensor, bias: Optional[torch.Tensor], index: int) -> torch.Tensor:
        return F.linear(x_in, pair_dtype(rows(weight, index)), pair_dtype(rows(bias, index)))

    a = project(p_in_weight, p_in_bias, 0) * torch.sigmoid(
        project(g_in_weight, g_in_bias, 0)
    )
    b = project(p_in_weight, p_in_bias, 1) * torch.sigmoid(
        project(g_in_weight, g_in_bias, 1)
    )
    if mask is not None:
        m = ensure_dims(mask, x.ndim - 1)
        if m.dtype == torch.bool:
            m = m.to(dtype=x.dtype)
        a = a * m.unsqueeze(-1).to(a.dtype)
        b = b * m.unsqueeze(-1).to(b.dtype)

    # contraction: outgoing x[i, j] = sum_k a[i, k] b[j, k]
    #             incoming x[i, j] = sum_k a[k, i] b[k, j]
    x_ch = x.shape[-1]
    a4 = a.reshape(-1, *a.shape[-3:])  # (B*, i, k, c)
    b4 = b.reshape(-1, *b.shape[-3:])
    if direction == "outgoing":
        left = a4.permute(0, 3, 1, 2).contiguous()   # (B*, c, i, k)
        right = b4.permute(0, 3, 2, 1).contiguous()  # (B*, c, k, j)
    else:
        left = a4.permute(0, 3, 2, 1).contiguous()   # (B*, c, k, i)
        right = b4.permute(0, 3, 1, 2).contiguous()  # (B*, c, k, j)
    update = torch.matmul(left, right).permute(0, 2, 3, 1)
    update = update.reshape(*x.shape[:-1], update.shape[-1])

    update = F.layer_norm(
        update.to(stats),
        update.shape[-1:],
        weight=_to(norm_out_weight, stats),
        bias=_to(norm_out_bias, stats),
        eps=eps,
    ).to(update.dtype)

    out = F.linear(
        update, pair_dtype(p_out_weight), pair_dtype(p_out_bias)
    ) * torch.sigmoid(
        F.linear(x_in, pair_dtype(g_out_weight), pair_dtype(g_out_bias))
    )
    if out.shape[-1] != x_ch:
        raise ValueError(
            f"output pair width {out.shape[-1]} does not match input width {x_ch}"
        )
    return out


# ---------------------------------------------------------------------------
# 7. attention with a pair bias
# ---------------------------------------------------------------------------


def _apply_norm(
    tensor: torch.Tensor,
    weight: Optional[torch.Tensor],
    bias: Optional[torch.Tensor],
    eps: Optional[float],
    norm_kind: str,
) -> torch.Tensor:
    """LayerNorm / weight-only RMSNorm over the trailing axis (wheel's ``_apply_norm``)."""
    shape = (tensor.shape[-1],)
    if norm_kind == "rms_norm":
        if bias is not None:
            raise ValueError("rms_norm is weight-only; the norm bias must be None")
        return F.rms_norm(tensor, shape, weight=_to(weight, tensor.dtype), eps=eps)
    return F.layer_norm(
        tensor, shape, weight=_to(weight, tensor.dtype), bias=_to(bias, tensor.dtype), eps=eps
    )


def pair_repr_to_attention_bias(
    z: torch.Tensor,
    mask: Optional[torch.Tensor],
    w_proj_z: Optional[torch.Tensor],
    b_proj_z: Optional[torch.Tensor] = None,
    w_ln_z: Optional[torch.Tensor] = None,
    b_ln_z: Optional[torch.Tensor] = None,
    num_heads: int = 1,
    multiplicity: int = 1,
    eps: Optional[float] = 1e-5,
    inf: float = 1e6,
    return_z_proj: bool = False,
    is_cached_z_proj: bool = False,
    norm_kind: str = "layer_norm",
) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
    r"""Pair representation -> per-head attention bias (with ``-inf`` padding).

    ``bias[b, h, i, j] = sum_c Norm(z)[b, i, j, c] * w_proj_z[h, c] + b_proj_z[h]``
    plus ``(1 - mask[b, j]) * (-inf)``; the bias is then repeated over the
    multiplicity axis of the single representation when needed.

    Args:
        z: ``(B, N, N, z_dim)`` pair tensor, or ``(B, H, N, N)`` already
            projected when ``is_cached_z_proj``.
        mask: ``(B, N)`` or ``(B * M, N)`` mask (``0`` = masked).
        w_proj_z: ``(H, z_dim)``; ignored when ``is_cached_z_proj``.
        b_proj_z: ``(H,)`` optional.
        w_ln_z / b_ln_z: ``(z_dim,)`` LayerNorm params of the pair tensor.
        num_heads: ``H``.
        multiplicity: ``M``, number of single-repr replicas sharing ``z``.
        eps: norm epsilon.
        inf: penalty added where ``mask == 0``.
        return_z_proj: also return the ``(B, H, N, N)`` projected bias without
            the mask penalty.
        is_cached_z_proj: ``z`` is already the projected bias.
        norm_kind: ``"layer_norm"`` or ``"rms_norm"``.

    Returns:
        ``(bias, z_proj_or_None)`` with ``bias`` of shape
        ``(B * M, H, N, N)`` and dtype ``z.dtype``.
    """
    z_dtype = z.dtype
    B_mask = mask.shape[0] if mask is not None else z.shape[0] // max(multiplicity, 1)
    B_z = z.shape[0]
    mask_with_multiplicity = B_mask == B_z * multiplicity and multiplicity > 1

    if is_cached_z_proj:
        z_proj = z
    else:
        if w_proj_z is None:
            raise ValueError("w_proj_z is required when is_cached_z_proj is False")
        z_norm = _apply_norm(z, w_ln_z, b_ln_z, eps, norm_kind)
        z_proj = F.linear(z_norm, _to(w_proj_z, z_dtype), bias=_to(b_proj_z, z_dtype))
        z_proj = torch.einsum("bijh->bhij", z_proj).contiguous()

    if mask is not None:
        if mask_with_multiplicity:
            z_proj_expanded = z_proj.repeat_interleave(multiplicity, dim=0).contiguous()
        else:
            z_proj_expanded = z_proj
        out = z_proj_expanded + (1.0 - mask[:, None, None].float()) * (-inf)
        out = out.to(z_dtype)
        if not mask_with_multiplicity:
            out = out.repeat_interleave(multiplicity, dim=0).contiguous()
    else:
        out = z_proj.repeat_interleave(multiplicity, dim=0).contiguous()

    z_out = z_proj.to(z_dtype) if return_z_proj else None
    return out, z_out


def attention_pair_bias(
    single_repr: torch.Tensor,
    pair_repr: torch.Tensor,
    mask: Optional[torch.Tensor],
    num_heads: int,
    w_ln_a: Optional[torch.Tensor],
    b_ln_a: Optional[torch.Tensor],
    w_proj_q: torch.Tensor,
    b_proj_q: Optional[torch.Tensor],
    w_proj_k: torch.Tensor,
    w_proj_v: torch.Tensor,
    w_proj_g: torch.Tensor,
    w_proj_o: torch.Tensor,
    w_proj_z: Optional[torch.Tensor] = None,
    b_proj_o: Optional[torch.Tensor] = None,
    b_proj_z: Optional[torch.Tensor] = None,
    w_ln_z: Optional[torch.Tensor] = None,
    b_ln_z: Optional[torch.Tensor] = None,
    inf: float = 1e6,
    eps: float = 1e-5,
    attn_scale: Optional[float] = None,
    return_z_proj: bool = False,
    is_cached_z_proj: bool = False,
    b_proj_k: Optional[torch.Tensor] = None,
    b_proj_v: Optional[torch.Tensor] = None,
    w_ln_q: Optional[torch.Tensor] = None,
    b_ln_q: Optional[torch.Tensor] = None,
    w_ln_k: Optional[torch.Tensor] = None,
    b_ln_k: Optional[torch.Tensor] = None,
    b_proj_g: Optional[torch.Tensor] = None,
    norm_kind: str = "layer_norm",
) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
    r"""Attention with a pairwise bias (AlphaFold2 "attention pair bias").

    Torch-only twin of ``cuequivariance_ops_torch.attention_pair_bias``; it
    reproduces the eager reference ``attention_pair_bias_torch._attention_pair_bias_torch``::

        a  = LayerNorm(single_repr, w_ln_a, b_ln_a, eps)
        q, k, v = Linear(a, w_proj_{q,k,v}, b_proj_{q,k,v})     # (B*M, N, H*DH)
        q, k, v = reshape -> (B*M, H, N, DH)
        bias    = pair_repr_to_attention_bias(pair_repr, mask, w_proj_z, ...)
        out     = softmax(q k^T / sqrt(DH) + bias) v
        out     = out.transpose(1, 2).reshape(B*M, N, H*DH)
        out     = sigmoid(Linear(a, w_proj_g, b_proj_g)) * out
        out     = Linear(out, w_proj_o, b_proj_o)

    Shapes:
        ``single_repr``: ``(B * M, N, D)``; ``pair_repr``: ``(B, N, N, z_dim)``
        (or ``(B, H, N, N)`` when ``is_cached_z_proj``); ``mask``: ``(B, N)`` or
        ``(B * M, N)``; ``w_proj_*`` as documented in the wheel docstring.

    Returns:
        ``(output, z_proj_or_None)`` with ``output`` of shape ``(B * M, N, D)``.

    Dtypes: fp32 / fp64 / fp16 / bf16.  The softmax runs in the input dtype
    (``float32`` promotion is applied internally by ``torch.softmax`` for half
    dtypes); pass fp32/fp64 for exact comparisons.
    """
    input_dtype = single_repr.dtype
    BM, N, single_dim = single_repr.shape
    head_dim = w_proj_q.shape[0] // num_heads

    a = _apply_norm(single_repr, w_ln_a, b_ln_a, eps, norm_kind)
    q = F.linear(a, _to(w_proj_q, input_dtype), bias=_to(b_proj_q, input_dtype))
    k = F.linear(a, _to(w_proj_k, input_dtype), bias=_to(b_proj_k, input_dtype))
    v = F.linear(a, _to(w_proj_v, input_dtype), bias=_to(b_proj_v, input_dtype))
    if w_ln_q is not None or b_ln_q is not None:
        q = _apply_norm(q, w_ln_q, b_ln_q, eps, norm_kind)
    if w_ln_k is not None or b_ln_k is not None:
        k = _apply_norm(k, w_ln_k, b_ln_k, eps, norm_kind)

    q, k, v = (
        t.reshape(BM, N, num_heads, head_dim).transpose(1, 2) for t in (q, k, v)
    )

    multiplicity = max(1, BM // max(pair_repr.shape[0], 1))
    bias, z_proj = pair_repr_to_attention_bias(
        pair_repr,
        mask,
        w_proj_z,
        b_proj_z,
        w_ln_z,
        b_ln_z,
        num_heads=num_heads,
        multiplicity=multiplicity,
        eps=eps,
        inf=inf,
        return_z_proj=return_z_proj,
        is_cached_z_proj=is_cached_z_proj,
        norm_kind=norm_kind,
    )

    scale = head_dim ** -0.5 if attn_scale is None else attn_scale
    scores = torch.einsum("bmid,bmjd->bmij", q, k) * scale
    attn = torch.softmax(scores + bias.to(scores.dtype), dim=-1)
    out = torch.einsum("bmij,bmjd->bmid", attn, v)
    out = out.transpose(1, 2).reshape(BM, N, num_heads * head_dim)

    g = torch.sigmoid(
        F.linear(a, _to(w_proj_g, input_dtype), bias=_to(b_proj_g, input_dtype))
    )
    out = g * out
    o = F.linear(out, _to(w_proj_o, input_dtype), bias=_to(b_proj_o, input_dtype))
    return o.to(input_dtype), (z_proj.to(input_dtype) if z_proj is not None else None)


# ---------------------------------------------------------------------------
# 8. triangle attention (low level, matches cuequivariance_ops_torch)
# ---------------------------------------------------------------------------


def triangle_attention(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    bias: torch.Tensor,
    mask: Optional[torch.Tensor] = None,
    scale: Optional[float] = None,
    return_aux: bool = False,
    *,
    kv_lengths: Optional[torch.Tensor] = None,
):
    r"""Triangle attention.

    Computes the documented 0.14.0 formula::

        Attention_q(Q, K, V, B, M) =
            sum_k softmax_k( s * Q_q . K_k + B_qk  [ + -1e9 where M_k == 0 ] ) V_k

    Args:
        q: ``(B, N, H, Q, D)`` queries (``(N, H, Q, D)`` is also accepted by the
            caller; this function expects the 5-D form).
        k: ``(B, N, H, K, D)`` keys.
        v: ``(B, N, H, K, D)`` values.
        bias: ``(B, 1, H, Q, K)`` (broadcast over ``N``).
        mask: optional ``(B, N, 1, 1, K)`` boolean mask; ``False`` entries get
            ``-1e9`` (``-6e4`` for fp16) added to the logits.
        scale: softmax scale; ``1/sqrt(D)`` when ``None``.
        return_aux: also return ``(softmax_lse, softmax_max)`` in ``float32``.
        kv_lengths: optional ``(B, N, 1, 1, 1)`` int tensor of right-padded key
            lengths (``j < length`` valid).  Mutually exclusive with ``mask``;
            it is translated into the equivalent prefix mask, so the result is
            the same as passing that mask (the wheel only uses it to select a
            faster kernel).

    Returns:
        ``(B, N, H, Q, D)`` output (``dtype == q.dtype``), or the 3-tuple with
        ``return_aux``.

    Dtypes: fp32 / fp64 / fp16 / bf16.
    """
    if q.ndim != 5:
        raise ValueError(f"expected 5-D q, got shape {tuple(q.shape)}")
    if mask is not None and kv_lengths is not None:
        raise ValueError("pass either mask or kv_lengths, not both")
    if kv_lengths is not None:
        lengths = kv_lengths.reshape(kv_lengths.shape[0], kv_lengths.shape[1], 1, 1, 1)
        positions = torch.arange(k.shape[-2], device=k.device).view(1, 1, 1, 1, -1)
        mask = positions < lengths.clamp(min=0, max=k.shape[-2])
    if scale is None:
        scale = 1.0 / (q.shape[-1] ** 0.5)
    key = k.transpose(-1, -2)
    a = torch.matmul(q * scale, key)
    biases = []
    if mask is not None:
        mask_inf = 6e4 if q.dtype == torch.float16 else 1e9
        biases.append(-mask_inf * (~mask.to(torch.bool)).to(dtype=a.dtype))
    biases.append(bias.to(dtype=a.dtype))
    for bb in biases:
        a = a + bb

    if a.shape[-1] == 0:
        out = torch.matmul(a, v)
        lse = q.new_zeros(q.shape[:-1], dtype=torch.float32)
        mx = torch.zeros_like(lse)
    else:
        mx = a.max(dim=-1)[0].to(dtype=torch.float32)
        lse = torch.logsumexp(a, dim=-1).to(dtype=torch.float32)
        out = torch.matmul(torch.softmax(a, dim=-1), v)

    if return_aux:
        return out, lse, mx
    return out


def trimul_triangle_attention(
    z: torch.Tensor,
    mask: Optional[torch.Tensor] = None,
    ln_pair_weight: Optional[torch.Tensor] = None,
    ln_pair_bias: Optional[torch.Tensor] = None,
    ln_attn_weight: Optional[torch.Tensor] = None,
    ln_attn_bias: Optional[torch.Tensor] = None,
    qkv_weight: Optional[torch.Tensor] = None,
    qkv_bias: Optional[torch.Tensor] = None,
    bias_weight: Optional[torch.Tensor] = None,
    gate_weight: Optional[torch.Tensor] = None,
    out_weight: Optional[torch.Tensor] = None,
    out_bias: Optional[torch.Tensor] = None,
    num_heads: int = 4,
    eps: float = 1e-5,
    is_incoming: bool = False,
) -> torch.Tensor:
    r"""AlphaFold2/OpenFold triangle-attention block ("trimul attention") reference.

    The plain ``O(N^3)`` module-level formulation, used as the reference for the
    ``kf_trimul`` / ``triangle_attention`` kernels of the wheel::

        z1     = LayerNorm(z, ln_pair, eps)
        b      = Linear(z1, bias_weight)                  # (B, N, N, H)
        a      = LayerNorm(z, ln_attn, eps)
        qkv    = Linear(a, qkv_weight, qkv_bias)          # (B, N, N, 3*H*D)
        q, k, v= chunk(qkv, 3, -1) -> (B, N, H, N, D)     # per "column" row
        bias   = b.permute(0, 3, 1, 2)                     # (B, H, N, N)
        o      = triangle_attention(q, k, v, bias, mask)
        g      = sigmoid(Linear(z1, gate_weight))          # (B, N, N, H*D)
        z      = z + Linear(g * o, out_weight, out_bias)
        z      = z.transpose(-2, -3) if is_incoming         # "incoming" edge

    Args:
        z: ``(B, N, N, C)`` pair tensor.
        mask: optional ``(B, N, N)`` or ``(B, N, 1, 1, N)`` mask.
        ln_pair_weight/ln_pair_bias: ``(C,)`` norm params feeding the bias MLP.
        ln_attn_weight/ln_attn_bias: ``(C,)`` norm params feeding q/k/v.
        qkv_weight/qkv_bias: ``(3 * H * D, C)`` / ``(3 * H * D,)``.
        bias_weight: ``(H, C)`` per-head bias projection (no bias, as in AF2).
        gate_weight: ``(H * D, C)`` output gate.
        out_weight/out_bias: ``(C, H * D)`` / ``(C,)`` output projection.
        num_heads: ``H``.
        eps: LayerNorm epsilon.
        is_incoming: transpose the pair axes before the update (the "incoming"
            triangle edge variant); the result is transposed back.

    Returns:
        ``(B, N, N, C)`` updated pair tensor (residual included).

    Dtypes: fp32 / fp64 / fp16 / bf16.
    """
    if z.ndim != 4:
        raise ValueError(f"expected (B, N, N, C) pair tensor, got {tuple(z.shape)}")
    dtype = z.dtype
    zz = z.transpose(-2, -3) if is_incoming else z
    b, n, _, c = zz.shape

    z1 = _apply_norm(zz, ln_pair_weight, ln_pair_bias, eps, "layer_norm")
    if bias_weight is None:
        raise ValueError("bias_weight is required")
    bias = F.linear(z1, _to(bias_weight, dtype))  # (B, N, N, H)
    bias = bias.permute(0, 3, 1, 2).contiguous()  # (B, H, N, N)

    a = _apply_norm(zz, ln_attn_weight, ln_attn_bias, eps, "layer_norm")
    if qkv_weight is None:
        raise ValueError("qkv_weight is required")
    qkv = F.linear(a, _to(qkv_weight, dtype), bias=_to(qkv_bias, dtype))
    head_dim = qkv.shape[-1] // (3 * num_heads)
    q, k, v = qkv.chunk(3, dim=-1)
    q, k, v = (
        t.reshape(b, n, n, num_heads, head_dim).transpose(2, 3) for t in (q, k, v)
    )  # (B, N, H, N, D)

    if mask is not None:
        m = mask
        if m.ndim == 3:
            # (B, N, N) -> (B, 1, 1, N, N): broadcast over the query axis and heads
            m = m[:, None, None]
        elif m.ndim == 4:
            m = m[:, None]
    else:
        m = None
    o = triangle_attention(q, k, v, bias[:, None], m)
    o = o.transpose(2, 3).reshape(b, n, n, num_heads * head_dim)  # (B, N, N, H*D)

    if gate_weight is not None:
        g = torch.sigmoid(F.linear(z1, _to(gate_weight, dtype)))
        o = g * o
    if out_weight is not None:
        o = F.linear(o, _to(out_weight, dtype), bias=_to(out_bias, dtype))
    out = zz + o
    return out.transpose(-2, -3) if is_incoming else out
