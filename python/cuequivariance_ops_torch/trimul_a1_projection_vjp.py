# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: LicenseRef-NvidiaProprietary
#
# NVIDIA CORPORATION, its affiliates and licensors retain all intellectual
# property and proprietary rights in and to this material, related
# documentation and any modifications thereto. Any use, reproduction,
# disclosure or distribution of this material and related documentation
# without an express license agreement from NVIDIA CORPORATION or
# its affiliates is strictly prohibited.

"""Fused first-order VJP of the masked dual projection (SM90 TriMul training).

One Triton producer recomputes the gate logits' sigmoid in FP32, reads the two
contraction-gradient carriers contiguously in the routed LayerNorm-2 backward.
The standalone projection op also accepts the batched GEMM backward's layouts
(one contiguous, one with raw transposed strides). The producer writes the
gate/value derivatives into one packed ``[1024, rows]`` BF16 carrier plus FP32
bias partial sums.  Two cuBLAS GEMMs then produce ``grad_x`` and the eight
parameter gradients.  Tiles are fixed so the FP32 partial-sum order, and hence
the result, is deterministic.
"""

from __future__ import annotations

import torch
import triton
import triton.language as tl

from .trimul_cutedsl_torch import _check_bf16

_PAIR_WIDTH = 384
_HIDDEN = 256
_PROJECTION = 2 * _HIDDEN
_CARRIERS = 2 * _PROJECTION
# Flat (channel, row) offsets fit int32 while _CARRIERS * rows <= 2**31.
_INT32_SAFE_MAX_ROWS = 1 << 21
# TILE_C divides _HIDDEN so a channel tile never straddles the A/B halves;
# TILE_J = 128 defines the bias partial-sum decomposition (one row per 128
# consecutive pair rows); TILE_I = 8 keeps the transposed-carrier loads on
# full 32-byte sectors.
_TILE_C, _TILE_I, _TILE_J, _NUM_WARPS = 2, 8, 128, 4
_MAX_GRID_Y = 65_535


@triton.jit
def _gate_vjp_producer_kernel(
    LOGITS,
    GATE_BIAS,
    MASK_FLAT,
    PROJ_A,
    PROJ_B,
    SRC_A,
    SRC_B,
    sa0,
    sa1,
    sa2,
    sa3,
    sb0,
    sb1,
    sb2,
    sb3,
    DCAT,
    WS,
    M,
    S: tl.constexpr,
    TILE_C: tl.constexpr,
    TILE_I: tl.constexpr,
    TILE_J: tl.constexpr,
    A_TR: tl.constexpr,
    B_TR: tl.constexpr,
    WIDE_INDEX: tl.constexpr,
):
    """Bias-add + FP32 sigmoid VJP reading the raw contraction-gradient carriers.

    ``DCAT`` is ``[1024, M]``: rows ``[0, 512)`` receive ``dgate`` and rows
    ``[512, 1024)`` receive ``dvalue`` for the packed ``(a, b)`` gate axis.
    ``WS`` is ``[M // TILE_J, 1024]`` FP32 bias partials of the unrounded
    derivatives.  Each program owns a ``[TILE_C, TILE_I, TILE_J]`` block of the
    ``(channel, i, j)`` grid at one batch index; a transposed carrier
    (``A_TR``/``B_TR``, physical strides ``(M, S*S, 1, S)``) is loaded
    coalesced along ``i`` and permuted in registers.  ``WIDE_INDEX`` forms the
    flat offsets in int64 when ``1024 * M`` exceeds int32.
    """
    pid_c = tl.program_id(0)
    pid_m = tl.program_id(1)
    c0 = pid_c * TILE_C
    c_offs = c0 + tl.arange(0, TILE_C)

    j_per_i: tl.constexpr = S // TILE_J
    i_per_b: tl.constexpr = S // TILE_I
    tiles_per_b: tl.constexpr = i_per_b * j_per_i
    batch = pid_m // tiles_per_b
    rem = pid_m - batch * tiles_per_b
    i0 = (rem // j_per_i) * TILE_I
    j0 = (rem - (rem // j_per_i) * j_per_i) * TILE_J

    cc = c_offs[:, None, None]
    ii = (i0 + tl.arange(0, TILE_I))[None, :, None]
    jj = (j0 + tl.arange(0, TILE_J))[None, None, :]
    m = batch * (S * S) + ii * S + jj  # [1, TILE_I, TILE_J]
    if WIDE_INDEX:
        cc = cc.to(tl.int64)
        m = m.to(tl.int64)

    logit = tl.load(LOGITS + cc * M + m).to(tl.float32)
    bias = tl.load(GATE_BIAS + c_offs).to(tl.float32)
    # Match the reference boundary: round (fp32 logit + bias) to BF16 once
    # before the FP32 sigmoid.
    logit = (logit + bias[:, None, None]).to(tl.bfloat16).to(tl.float32)
    sigmoid = tl.sigmoid(logit)
    complement = 1.0 - sigmoid

    jjT = (j0 + tl.arange(0, TILE_J))[None, :, None]
    iiT = (i0 + tl.arange(0, TILE_I))[None, None, :]

    if c0 < 256:
        if A_TR:
            t = tl.load(SRC_A + cc * sa0 + batch * sa1 + jjT * sa3 + iiT * sa2)
            source = tl.permute(t, (0, 2, 1)).to(tl.float32)
        else:
            source = tl.load(SRC_A + cc * sa0 + batch * sa1 + ii * sa2 + jj * sa3).to(
                tl.float32
            )
        projected = tl.load(PROJ_A + cc * M + m).to(tl.float32)
    else:
        ccB = cc - 256
        if B_TR:
            t = tl.load(SRC_B + ccB * sb0 + batch * sb1 + jjT * sb3 + iiT * sb2)
            source = tl.permute(t, (0, 2, 1)).to(tl.float32)
        else:
            source = tl.load(SRC_B + ccB * sb0 + batch * sb1 + ii * sb2 + jj * sb3).to(
                tl.float32
            )
        projected = tl.load(PROJ_B + ccB * M + m).to(tl.float32)

    feature_mask = tl.load(MASK_FLAT + m).to(tl.float32)  # [1, TILE_I, TILE_J]

    dgate = source * projected * complement
    dvalue = source * feature_mask * sigmoid
    tl.store(DCAT + cc * M + m, dgate.to(tl.bfloat16))
    tl.store(DCAT + (cc + 512) * M + m, dvalue.to(tl.bfloat16))
    partial_gate = tl.sum(dgate, axis=2)  # [TILE_C, TILE_I]
    partial_value = tl.sum(dvalue, axis=2)
    i_vec = i0 + tl.arange(0, TILE_I)
    wrow = (batch * S + i_vec) * (S // TILE_J) + j0 // TILE_J
    tl.store(WS + wrow[None, :] * 1024 + c_offs[:, None], partial_gate)
    tl.store(WS + wrow[None, :] * 1024 + 512 + c_offs[:, None], partial_value)


def _check_abi(
    x: torch.Tensor,
    parameters: tuple[torch.Tensor, ...],
    mask: torch.Tensor,
    projected_a: torch.Tensor,
    projected_b: torch.Tensor,
    grad_a: torch.Tensor,
    grad_b: torch.Tensor,
) -> None:
    """Kernel launch invariants; the forward op already admitted the geometry."""
    if x.ndim != 4 or x.shape[1] != x.shape[2] or x.shape[3] != _PAIR_WIDTH:
        raise ValueError(f"x must be [B, S, S, {_PAIR_WIDTH}], got {tuple(x.shape)}")
    batch, sequence = int(x.shape[0]), int(x.shape[1])
    if (
        sequence % _TILE_J
        or batch * (sequence // _TILE_I) * (sequence // _TILE_J) > _MAX_GRID_Y
    ):
        raise ValueError(f"unsupported B{batch}/S{sequence} for the projection VJP")
    feature_major = (_HIDDEN, batch, sequence, sequence)
    for name, tensor, shape in (
        ("x", x, tuple(x.shape)),
        ("mask", mask, (batch, sequence, sequence)),
        ("projected_a", projected_a, feature_major),
        ("projected_b", projected_b, feature_major),
        ("grad_a", grad_a, feature_major),
        ("grad_b", grad_b, feature_major),
        *(
            (
                f"parameter[{index}]",
                tensor,
                (_HIDDEN, _PAIR_WIDTH) if index % 2 == 0 else (_HIDDEN,),
            )
            for index, tensor in enumerate(parameters)
        ),
    ):
        _check_bf16(name, tensor)
        if tuple(tensor.shape) != shape or tensor.device != x.device:
            raise ValueError(f"{name} must be {shape} on {x.device}")
        if name not in ("grad_a", "grad_b") and not tensor.is_contiguous():
            raise ValueError(f"{name} must be contiguous")


def _raw_layout(grad: torch.Tensor, raw_transposed: tuple[int, ...]) -> torch.Tensor:
    """Return ``grad`` as either a contiguous or a raw transposed carrier."""
    if grad.is_contiguous() or (
        grad.stride() == raw_transposed and grad.storage_offset() == 0
    ):
        return grad
    return grad.contiguous()


@torch.library.custom_op(
    "cuequivariance::trimul_a1_projection_vjp_owner",
    mutates_args=(),
    device_types="cuda",
)
def _projection_vjp(
    x: torch.Tensor,
    a_p_weight: torch.Tensor,
    a_p_bias: torch.Tensor,
    a_g_weight: torch.Tensor,
    a_g_bias: torch.Tensor,
    b_p_weight: torch.Tensor,
    b_p_bias: torch.Tensor,
    b_g_weight: torch.Tensor,
    b_g_bias: torch.Tensor,
    mask: torch.Tensor,
    projected_a: torch.Tensor,
    projected_b: torch.Tensor,
    grad_a: torch.Tensor,
    grad_b: torch.Tensor,
    transposed_half_is_b: bool,
) -> tuple[
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
]:
    """Gradients of x and the eight projection parameters (first order)."""
    del transposed_half_is_b  # the carriers' strides encode the direction
    parameters = (
        a_p_weight,
        a_p_bias,
        a_g_weight,
        a_g_bias,
        b_p_weight,
        b_p_bias,
        b_g_weight,
        b_g_bias,
    )
    _check_abi(x, parameters, mask, projected_a, projected_b, grad_a, grad_b)
    batch, sequence = int(x.shape[0]), int(x.shape[1])
    rows = batch * sequence * sequence
    x_2d = x.reshape(rows, _PAIR_WIDTH)
    gate_weight = torch.cat((a_g_weight, b_g_weight), dim=0)
    value_weight = torch.cat((a_p_weight, b_p_weight), dim=0)
    gate_bias = torch.cat((a_g_bias, b_g_bias), dim=0)
    # Bias-free logits: the producer adds the bias in FP32 (no broadcast copy).
    logits = torch.mm(gate_weight, x_2d.t())
    dcat = torch.empty((_CARRIERS, rows), dtype=x.dtype, device=x.device)
    raw_transposed = (rows, sequence * sequence, 1, sequence)
    grad_a = _raw_layout(grad_a, raw_transposed)
    grad_b = _raw_layout(grad_b, raw_transposed)
    workspace = torch.empty(
        (rows // _TILE_J, _CARRIERS), dtype=torch.float32, device=x.device
    )
    grid = (
        _PROJECTION // _TILE_C,
        batch * (sequence // _TILE_I) * (sequence // _TILE_J),
    )
    with torch.cuda.device(x.device):
        _gate_vjp_producer_kernel[grid](
            logits,
            gate_bias,
            mask.view(-1),
            projected_a.flatten(1),
            projected_b.flatten(1),
            grad_a,
            grad_b,
            *grad_a.stride(),
            *grad_b.stride(),
            dcat,
            workspace,
            rows,
            sequence,
            _TILE_C,
            _TILE_I,
            _TILE_J,
            grad_a.stride() == raw_transposed,
            grad_b.stride() == raw_transposed,
            rows > _INT32_SAFE_MAX_ROWS,
            num_warps=_NUM_WARPS,
        )
    # Fixed-order FP32 column sums, then the reference's BF16 boundary.
    bias1024 = workspace.sum(dim=0)
    weight_stack = torch.cat((gate_weight, value_weight), dim=0)
    grad_x = torch.mm(dcat.t(), weight_stack).reshape(x.shape)
    grad_weight_stack = torch.mm(dcat, x_2d)
    # custom_op outputs must not alias one another: copy each leaf out.
    weights = [
        grad_weight_stack[i * _HIDDEN : (i + 1) * _HIDDEN].clone() for i in range(4)
    ]
    biases = [bias1024[i * _HIDDEN : (i + 1) * _HIDDEN].to(x.dtype) for i in range(4)]
    # Stack order is (a_g, b_g, a_p, b_p); return order is (a_p, a_g, b_p, b_g).
    return (
        grad_x,
        weights[2],
        biases[2],
        weights[0],
        biases[0],
        weights[3],
        biases[3],
        weights[1],
        biases[1],
    )


@torch.library.register_fake("cuequivariance::trimul_a1_projection_vjp_owner")
def _projection_vjp_fake(
    x: torch.Tensor,
    a_p_weight: torch.Tensor,
    a_p_bias: torch.Tensor,
    a_g_weight: torch.Tensor,
    a_g_bias: torch.Tensor,
    b_p_weight: torch.Tensor,
    b_p_bias: torch.Tensor,
    b_g_weight: torch.Tensor,
    b_g_bias: torch.Tensor,
    mask: torch.Tensor,
    projected_a: torch.Tensor,
    projected_b: torch.Tensor,
    grad_a: torch.Tensor,
    grad_b: torch.Tensor,
    transposed_half_is_b: bool,
) -> tuple[
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
]:
    del transposed_half_is_b
    parameters = (
        a_p_weight,
        a_p_bias,
        a_g_weight,
        a_g_bias,
        b_p_weight,
        b_p_bias,
        b_g_weight,
        b_g_bias,
    )
    _check_abi(x, parameters, mask, projected_a, projected_b, grad_a, grad_b)
    return tuple(
        torch.empty_like(template)
        for template in (
            x,
            a_p_weight,
            a_p_bias,
            a_g_weight,
            a_g_bias,
            b_p_weight,
            b_p_bias,
            b_g_weight,
            b_g_bias,
        )
    )


@torch.no_grad()
def warmup_a1_projection_vjp(
    *, device: torch.device, batch: int, sequence: int
) -> None:
    """Warm routed contiguous carriers and both standalone transposed layouts."""
    options = {"device": device, "dtype": torch.bfloat16}
    rows = batch * sequence * sequence
    x = torch.zeros((batch, sequence, sequence, _PAIR_WIDTH), **options)
    parameters = tuple(
        torch.zeros((_HIDDEN, _PAIR_WIDTH) if index % 2 == 0 else (_HIDDEN,), **options)
        for index in range(8)
    )
    mask = torch.ones((batch, sequence, sequence), **options)
    projected = torch.zeros((_HIDDEN, batch, sequence, sequence), **options)
    transposed = torch.zeros((_HIDDEN * rows,), **options).as_strided(
        projected.shape, (rows, sequence * sequence, 1, sequence)
    )
    for grad_a, grad_b, transposed_half_is_b in (
        (projected, projected, False),
        (transposed, projected, False),
        (projected, transposed, True),
    ):
        torch.ops.cuequivariance.trimul_a1_projection_vjp_owner(
            x,
            *parameters,
            mask,
            projected,
            projected,
            grad_a,
            grad_b,
            transposed_half_is_b,
        )
    torch.cuda.synchronize(device)
