# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: LicenseRef-NvidiaProprietary
#
# NVIDIA CORPORATION, its affiliates and licensors retain all intellectual
# property and proprietary rights in and to this material, related
# documentation and any modifications thereto. Any use, reproduction,
# disclosure or distribution of this material and related documentation
# without an express license agreement from NVIDIA CORPORATION or
# its affiliates is strictly prohibited.

"""SM90 TriMul training: the masked dual input projection and its VJP.

Forward: one custom op launches the embedded sm_90a CUBIN of the fused projection
``a = mask * (x W_ap^T + b_ap) * sigmoid(x W_ag^T + b_ag)`` (and likewise for
``b``) into two feature-major ``[Ch, B, S, S]`` BF16 outputs
(``cpp/trimul_cutedsl/a5_projection_sm90``, generated from
``generation_inputs/a5_projection_sm90/kernel.py`` with a dynamic row count, so
one image serves every admitted cell and no CuTeDSL runtime is needed).
Backward: the first-order VJP is the Triton producer in
:mod:`trimul_a1_projection_vjp`; higher-order autograd uses the PyTorch VJP
below.  :func:`warmup` loads the image once before any ``torch.compile`` trace.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F

from .trimul_cutedsl_torch import (
    _aligned_operand,
    _check_bf16,
    _library,
    extension_available,
    sm90_device,
)

_HIDDEN = 256
_PAIR_WIDTH = 384
_TILE_ROWS = 128
_PARAMETER_NAMES = (
    "a_p_weight",
    "a_p_bias",
    "a_g_weight",
    "a_g_bias",
    "b_p_weight",
    "b_p_bias",
    "b_g_weight",
    "b_g_bias",
)
_FAMILY = "a5_projection_sm90"


def _launcher():
    """The embedded-CUBIN launcher of the projection (``_ext.trimul_cutedsl.a5_projection_sm90``)."""
    return getattr(_library(), _FAMILY)


def a5_projection_available(device: torch.device | int) -> bool:
    """Whether the compiled extension carries the SM90 projection image for ``device`` (exact (9, 0))."""
    try:
        return (
            extension_available(_FAMILY)
            and sm90_device(device)
            and bool(_launcher().image_available(90))
        )
    except (AttributeError, ImportError, OSError, RuntimeError):
        return False


def _launch(
    x: torch.Tensor,
    weights: tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor],
    biases: tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor],
    mask: torch.Tensor,
    projected_a: torch.Tensor,
    projected_b: torch.Tensor,
) -> None:
    """One driver-API launch of the embedded image on the current stream (pointer ABI)."""
    launcher = _launcher()
    params = launcher.LaunchParams()
    params.x = x.data_ptr()
    params.a_p_weight, params.a_g_weight, params.b_p_weight, params.b_g_weight = (
        tensor.data_ptr() for tensor in weights
    )
    params.a_p_bias, params.a_g_bias, params.b_p_bias, params.b_g_bias = (
        tensor.data_ptr() for tensor in biases
    )
    params.mask = mask.data_ptr()
    params.projected_a = projected_a.data_ptr()
    params.projected_b = projected_b.data_ptr()
    params.rows = x.shape[0] * x.shape[1] * x.shape[2]
    params.stream = torch.cuda.current_stream(x.device).cuda_stream
    with torch.cuda.device(x.device):
        launcher.launch(params)


def _check_abi(
    x: torch.Tensor, parameters: tuple[torch.Tensor, ...], mask: torch.Tensor
) -> None:
    """Kernel launch invariants (the public leaf admits shapes before this)."""
    if x.ndim != 4 or x.shape[1] != x.shape[2] or x.shape[3] != _PAIR_WIDTH:
        raise ValueError(f"x must be [B, S, S, {_PAIR_WIDTH}], got {tuple(x.shape)}")
    if (x.shape[0] * x.shape[1] * x.shape[2]) % _TILE_ROWS:
        raise ValueError(f"B*S*S must be a multiple of {_TILE_ROWS}")
    if mask.shape != x.shape[:3]:
        raise ValueError(f"mask must be {tuple(x.shape[:3])}, got {tuple(mask.shape)}")
    if mask.requires_grad:
        raise ValueError("mask must not require grad: no mask gradient is produced")
    for name, tensor in zip(("x", *_PARAMETER_NAMES, "mask"), (x, *parameters, mask)):
        _check_bf16(name, tensor)
        if tensor.device != x.device or not tensor.is_contiguous():
            raise ValueError(f"{name} must be contiguous on {x.device}")
    for index, tensor in enumerate(parameters):
        expected = (_HIDDEN, _PAIR_WIDTH) if index % 2 == 0 else (_HIDDEN,)
        if tuple(tensor.shape) != expected:
            raise ValueError(
                f"{_PARAMETER_NAMES[index]} must be {expected}, got {tuple(tensor.shape)}"
            )


@torch.library.custom_op(
    "cuequivariance::trimul_cutedsl_projection_training_split_parameters_no_logits",
    mutates_args=(),
    device_types="cuda",
)
def _dual_projection(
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
    transposed_half_is_b: bool,
) -> tuple[torch.Tensor, torch.Tensor]:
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
    _check_abi(x, parameters, mask)
    # Contiguity is not alignment: an ordinary ``storage[1:].view(256, 384)``
    # parameter is contiguous with ``data_ptr() % 16 == 2`` and passes the
    # public predicate (``.to(bfloat16)`` and ``.contiguous()`` keep the
    # offset). The lowest pointer consumer realigns such an operand (one
    # clone of it, inside this opaque op so torch.compile never sees a
    # pointer) instead of raising for a call the route admitted.
    x, *parameters, mask = (
        _aligned_operand(tensor) for tensor in (x, *parameters, mask)
    )
    projected_a = torch.empty((_HIDDEN, *x.shape[:-1]), dtype=x.dtype, device=x.device)
    projected_b = torch.empty_like(projected_a)
    _launch(
        x,
        tuple(parameters[0::2]),
        tuple(parameters[1::2]),
        mask,
        projected_a,
        projected_b,
    )
    return projected_a, projected_b


@torch.library.register_fake(
    "cuequivariance::trimul_cutedsl_projection_training_split_parameters_no_logits"
)
def _dual_projection_fake(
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
    transposed_half_is_b: bool,
) -> tuple[torch.Tensor, torch.Tensor]:
    del transposed_half_is_b
    _check_abi(
        x,
        (
            a_p_weight,
            a_p_bias,
            a_g_weight,
            a_g_bias,
            b_p_weight,
            b_p_bias,
            b_g_weight,
            b_g_bias,
        ),
        mask,
    )
    projected_a = torch.empty((_HIDDEN, *x.shape[:-1]), dtype=x.dtype, device=x.device)
    return projected_a, torch.empty_like(projected_a)


def _projection_side_vjp(
    x: torch.Tensor,
    projection_weight: torch.Tensor,
    gate_weight: torch.Tensor,
    gate_bias: torch.Tensor,
    mask: torch.Tensor,
    projected: torch.Tensor,
    grad_projected: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Differentiable PyTorch VJP of one projection side (higher-order autograd)."""
    sigmoid = torch.sigmoid(F.linear(x, gate_weight, gate_bias))
    grad_natural = grad_projected.permute(1, 2, 3, 0)
    grad_value = grad_natural * mask.unsqueeze(-1) * sigmoid
    grad_gate = grad_natural * projected.permute(1, 2, 3, 0) * (1.0 - sigmoid)
    x_matrix = x.reshape(-1, x.shape[-1])
    grad_value_matrix = grad_value.reshape(-1, grad_value.shape[-1])
    grad_gate_matrix = grad_gate.reshape(-1, grad_gate.shape[-1])
    reduce_dims = tuple(range(grad_gate.ndim - 1))
    grad_x = (
        grad_value_matrix @ projection_weight + grad_gate_matrix @ gate_weight
    ).reshape_as(x)
    return (
        grad_x,
        grad_value_matrix.T @ x_matrix,
        grad_value.sum(dim=reduce_dims),
        grad_gate_matrix.T @ x_matrix,
        grad_gate.sum(dim=reduce_dims),
    )


def _setup_context(ctx, inputs, output) -> None:
    *tensors, transposed_half_is_b = inputs
    ctx.transposed_half_is_b = transposed_half_is_b
    ctx.set_materialize_grads(False)
    ctx.save_for_backward(*tensors, *output)


def _backward(ctx, grad_a, grad_b):
    (
        x,
        a_p_weight,
        a_p_bias,
        a_g_weight,
        a_g_bias,
        b_p_weight,
        b_p_bias,
        b_g_weight,
        b_g_bias,
        mask,
        projected_a,
        projected_b,
    ) = ctx.saved_tensors
    if not torch.is_grad_enabled() and grad_a is not None and grad_b is not None:
        gradients = torch.ops.cuequivariance.trimul_a1_projection_vjp_owner(
            x,
            a_p_weight,
            a_p_bias,
            a_g_weight,
            a_g_bias,
            b_p_weight,
            b_p_bias,
            b_g_weight,
            b_g_bias,
            mask,
            projected_a,
            projected_b,
            grad_a,
            grad_b,
            ctx.transposed_half_is_b,
        )
        return (*gradients, None, None)
    grad_a = torch.zeros_like(projected_a) if grad_a is None else grad_a
    grad_b = torch.zeros_like(projected_b) if grad_b is None else grad_b
    side_a = _projection_side_vjp(
        x, a_p_weight, a_g_weight, a_g_bias, mask, projected_a, grad_a
    )
    side_b = _projection_side_vjp(
        x, b_p_weight, b_g_weight, b_g_bias, mask, projected_b, grad_b
    )
    return (side_a[0] + side_b[0], *side_a[1:], *side_b[1:], None, None)


torch.library.register_autograd(
    "cuequivariance::trimul_cutedsl_projection_training_split_parameters_no_logits",
    _backward,
    setup_context=_setup_context,
)


def trimul_cutedsl_projection_training_split_parameters_no_logits(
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
    transposed_half_is_b: bool,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Run the masked dual projection; ``transposed_half_is_b`` names the direction."""
    return torch.ops.cuequivariance.trimul_cutedsl_projection_training_split_parameters_no_logits(
        x,
        a_p_weight,
        a_p_bias,
        a_g_weight,
        a_g_bias,
        b_p_weight,
        b_p_bias,
        b_g_weight,
        b_g_bias,
        mask,
        transposed_half_is_b,
    )


@torch.no_grad()
def warmup(*, device: torch.device, batch: int, sequence: int) -> None:
    """Load the embedded image and launch the dual projection once for one cell before ``torch.compile``."""
    options = {"device": device, "dtype": torch.bfloat16}
    x = torch.zeros((batch, sequence, sequence, _PAIR_WIDTH), **options)
    parameters = tuple(
        torch.zeros(
            (_HIDDEN, _PAIR_WIDTH) if name.endswith("weight") else (_HIDDEN,), **options
        )
        for name in _PARAMETER_NAMES
    )
    mask = torch.ones((batch, sequence, sequence), **options)
    with torch.cuda.device(device):
        trimul_cutedsl_projection_training_split_parameters_no_logits(
            x, *parameters, mask, True
        )
    torch.cuda.synchronize(device)
