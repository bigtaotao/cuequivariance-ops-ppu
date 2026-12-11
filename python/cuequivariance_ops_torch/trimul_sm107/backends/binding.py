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


"""The binding and launch contract, DSL-free, one owner for both backends: the tensor facts every check reads (shapes,
strides, element-type tokens, byte ranges, one device) assembled from a backend's two readers -- the native twin's
torch-style attributes, the JIT's DLPack view -- normalized to one vocabulary here, then the admission's identity fields,
the workspace model, the layout and the address contract checked on them.  A mismatch is a ValueError naming it."""

from ..geometry import DIRECT_PITCH_ALIGN, PlaneGeometry
from ..schema.abi import (
    ALIGN,
    DEFAULT_ALIGN,
    RUNTIME_TENSOR_NAMES,
    TENSOR_NAMES,
    WORKSPACE_NAMES,
)
from ..schema.enums import StoreMode
from ..workspace import WorkspaceModel

ITEM_BYTES = {
    "bf16": 2,
    "f32": 4,
}  # the element-type tokens of the facts (and of the descriptor forms)
DTYPE_TOKENS = {
    "bfloat16": "bf16",
    "BFloat16": "bf16",
    "float32": "f32",
    "Float32": "f32",
}  # torch / DSL type names
DEVICE_TOKENS = {
    1: "cpu",
    2: "cuda",
}  # DLDeviceType kDLCPU / kDLCUDA; torch names its device types the same
CUDA = "cuda"
ROW_MAJOR_STRIDE_MULTIPLE = (
    8  # weight row strides: multiples of 8 elements (the declared divisibility)
)
WRITABLE = (
    ("out",) + WORKSPACE_NAMES
)  # the buffers the forward writes: disjoint from every input and from each other


def dtype_token(dtype):
    """A torch dtype (`torch.bfloat16`) or a DSL element type (`BFloat16`) as its token; any other type by its name."""
    name = getattr(dtype, "__name__", None) or str(dtype).rsplit(".", 1)[-1]
    return DTYPE_TOKENS.get(name, name)


def device_token(kind):
    """A torch device type ("cuda") or a DLPack device type (2) as its token."""
    return DEVICE_TOKENS.get(kind, str(kind)) if isinstance(kind, int) else str(kind)


def byte_range(ptr, shape, stride, dtype):
    """(first byte, one past the last byte) of a tensor's storage span, strides taken positive."""
    span = (
        1 + sum((n - 1) * abs(s) for n, s in zip(shape, stride) if n > 0)
        if all(shape)
        else 0
    )
    return ptr, ptr + span * ITEM_BYTES.get(dtype, 1)


def tensor_facts(args, workspace, device_of, layout_of):
    """Shapes, strides, element-type tokens, byte ranges and the device of every argument: `device_of(t)` -> (device type,
    index) and `layout_of(t)` -> (shape, stride, element type) are the backend's readers, the tokens are normalized here."""
    facts = {}
    tensors = dict(zip(RUNTIME_TENSOR_NAMES, args.tensors()))
    tensors["wsb"], tensors["wsf"] = workspace.wsb, workspace.wsf
    devices = {
        (device_token(kind), int(index))
        for kind, index in (device_of(t) for t in tensors.values())
    }
    if len(devices) != 1:
        raise ValueError(f"arguments on several devices: {sorted(devices)}")
    ((kind, index),) = devices
    facts["device_kind"], facts["device"] = kind, index
    for name, t in tensors.items():
        shape, stride, dtype = layout_of(t)
        facts[name] = (
            tuple(int(s) for s in shape),
            tuple(int(s) for s in stride),
            dtype_token(dtype),
        )
        if not hasattr(t, "data_ptr"):
            raise ValueError(
                f"{name}: binding needs the tensor's data_ptr() (address checks)"
            )
        facts["address", name] = byte_range(int(t.data_ptr()), *facts[name])
    return facts


def check_addresses(facts):
    """The address contract: every tensor at its declared alignment (16 B; the mask 2 B), the writable buffers disjoint
    from every input, the output and each other; read-only inputs may alias (one zero stand-in may serve several absent
    bias inputs)."""
    ranges = {name: facts["address", name] for name in TENSOR_NAMES}
    for name, (lo, _hi) in ranges.items():
        align = ALIGN.get(name, DEFAULT_ALIGN)
        if lo % align:
            raise ValueError(f"{name}: address {lo:#x} is not {align}-byte aligned")
    for w in WRITABLE:
        wlo, whi = ranges[w]
        for name, (lo, hi) in ranges.items():
            if name != w and lo < whi and wlo < hi:
                raise ValueError(
                    f"{w} [{wlo:#x}, {whi:#x}) overlaps {name} [{lo:#x}, {hi:#x})"
                )


def check_workspace_model(model, geometry, facts):
    """The caller's workspace model is the program's geometry at the workload's planes: capacities come from the program
    (a workspace carved for another width would let the kernel overrun it)."""
    B, N = facts["x"][0][0], facts["x"][0][1]
    if model.geometry != geometry:
        raise ValueError(
            f"workspace model geometry [C, D] = [{model.geometry.C}, {model.geometry.D}] is not the program's [{geometry.C}, {geometry.D}]"
        )
    if model.planes != PlaneGeometry(B, N, geometry.D):
        raise ValueError(
            f"workspace model planes {model.planes} are not the workload's {PlaneGeometry(B, N, geometry.D)}"
        )


def check_admission(admission, program, facts):
    """The identity fields, then B / N against the tensors; a mismatch is rejected before any other check."""
    if admission.rejections:
        raise ValueError(f"a rejected workload never binds: {admission.rejections}")
    if admission.key != program.key:
        raise ValueError("admission.key != program.key")
    if admission.plan_id != program.plan_id:
        raise ValueError("admission.plan_id != program.plan_id")
    if admission.artifact_id != program.artifact_id:
        raise ValueError("admission.artifact_id != program.artifact_id")
    if admission.evidence_id != program.evidence_id:
        raise ValueError(
            "admission.evidence_id != program.evidence_id (the ledger snapshot the program pins)"
        )
    if program.backend not in {s.backend for s in admission.required_scopes}:
        raise ValueError(
            f"backend {program.backend.value} is not in the admission's required scopes"
        )
    B, N = facts["x"][0][0], facts["x"][0][1]
    if (admission.B, admission.N) != (B, N):
        raise ValueError(
            f"admission (B, N) = ({admission.B}, {admission.N}) but the arguments carry ({B}, {N})"
        )


def check_layout(facts, key, geometry, g_location):
    """The layout contract of the binding and launch contract: contiguous x / out / mask, row-major weights with 8-element
    row strides, contiguous vectors and workspaces of at least the program's capacities at the workload (the plan's gate
    plane location included), bf16 inputs and fp32 wsf, and the key's store mode at an N whose T-plane pitch the
    workspace model shares."""
    if facts["device_kind"] != CUDA:
        raise ValueError(
            f"arguments are not CUDA tensors (device {facts['device_kind']})"
        )
    C, D = key.C, key.D
    B, N = facts["x"][0][0], facts["x"][0][1]
    NN = N * N

    def expect(name, shape, stride, dtype):
        if facts[name] != (shape, stride, dtype):
            raise ValueError(
                f"{name}: expected shape {shape} stride {stride} {dtype}, got {facts[name]}"
            )

    expect("x", (B, N, N, C), (NN * C, N * C, C, 1), "bf16")
    expect("out", (B, N, N, C), (NN * C, N * C, C, 1), "bf16")
    expect("mask", (B, N, N), (NN, N, 1), "bf16")
    for name, rows, cols in (
        ("p_in_weight", 2 * D, C),
        ("g_in_weight", 2 * D, C),
        ("p_out_weight", C, D),
        ("g_out_weight", C, C),
    ):
        shape, stride, dtype = facts[name]
        if (
            shape != (rows, cols)
            or dtype != "bf16"
            or stride[1] != 1
            or stride[0] < cols
            or stride[0] % ROW_MAJOR_STRIDE_MULTIPLE
        ):
            raise ValueError(
                f"{name}: expected a row-major bf16 ({rows}, {cols}) matrix with an 8-element-multiple row stride, got {facts[name]}"
            )
    for name, length in (
        ("norm_in_weight", C),
        ("norm_in_bias", C),
        ("norm_out_weight", D),
        ("norm_out_bias", D),
        ("p_in_bias", 2 * D),
        ("g_in_bias", 2 * D),
        ("p_out_bias", C),
        ("g_out_bias", C),
    ):
        expect(name, (length,), (1,), "bf16")
    ws = WorkspaceModel(geometry, PlaneGeometry(B, N, D), g_location)
    for name, length, dtype in (
        ("wsb", ws.bf16_elements, "bf16"),
        ("wsf", ws.fp32_elements, "f32"),
    ):
        shape, stride, got = facts[name]
        if len(shape) != 1 or stride != (1,) or got != dtype or shape[0] < length:
            raise ValueError(
                f"{name}: expected a contiguous {dtype} vector of at least {length} elements, got {facts[name]}"
            )
    if key.store_mode is StoreMode.TMA_BOX and N % 8:
        raise ValueError(
            f"key {key.tag} stores through TMA boxes but N = {N} is not a multiple of 8"
        )
    if (
        key.store_mode is StoreMode.DIRECT and N % 8 == 0 and N % DIRECT_PITCH_ALIGN
    ):  # the workspace model pitches the T planes by N's store mode (Np = N), the kernel by the key's
        raise ValueError(
            f"key {key.tag} stores directly over a {DIRECT_PITCH_ALIGN}-element T-plane pitch but N = {N} is a multiple of 8 "
            f"and not of {DIRECT_PITCH_ALIGN}: the workspace model pitches its planes at N"
        )
