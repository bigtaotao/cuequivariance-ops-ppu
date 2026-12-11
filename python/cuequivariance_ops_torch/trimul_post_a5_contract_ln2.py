# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: LicenseRef-NvidiaProprietary
#
# NVIDIA CORPORATION, its affiliates and licensors retain all intellectual
# property and proprietary rights in and to this material, related
# documentation and any modifications thereto. Any use, reproduction,
# disclosure or distribution of this material and related documentation
# without an express license agreement from NVIDIA CORPORATION or
# its affiliates is strictly prohibited.

"""First-order VJP of the TriMul contraction + output LayerNorm (SM90 training).

The forward stays compiler-visible (``bmm`` + ``layer_norm``).  A no-copy
``autograd.Function`` anchor returns that tensor unchanged, saves the forward's
BF16 contraction alongside the projections, and replaces only the first-order
backward with the embedded sm_90a CUBINs (the LayerNorm VJP on the saved
contraction, the affine reduction and one fused launch of the two
activation-gradient GEMMs; ``cpp/trimul_cutedsl/post_a5_contract_ln2_sm90``,
generated from ``generation_inputs/post_a5_contract_ln2_sm90/kernel.py``, no
CuTeDSL at run time); higher-order autograd hands the tangent back to the
compiler-visible graph.
"""

from __future__ import annotations

import torch

from .trimul_cutedsl_torch import (
    _aligned_operand,
    _library,
    extension_available,
    sm90_device,
)

_CHANNELS = 256
_EPS = 1.0e-5
_FAMILY = "post_a5_contract_ln2_sm90"


def _launcher():
    """The embedded-CUBIN launcher (``_ext.trimul_cutedsl.post_a5_contract_ln2_sm90``)."""
    return getattr(_library(), _FAMILY)


def ln2_vjp_available(device: torch.device | int) -> bool:
    """Whether the compiled extension carries the SM90 LayerNorm-2 VJP images for ``device`` (exact (9, 0))."""
    try:
        return (
            extension_available(_FAMILY)
            and sm90_device(device)
            and bool(_launcher().image_available(90))
        )
    except (AttributeError, ImportError, OSError, RuntimeError):
        return False


def _launch(
    projected_a: torch.Tensor,
    projected_b: torch.Tensor,
    contracted: torch.Tensor,
    norm_weight: torch.Tensor,
    norm_bias: torch.Tensor,
    grad_normalized: torch.Tensor,
    outgoing: bool,
    eps: float,
    grad_a: torch.Tensor,
    grad_b: torch.Tensor,
    grad_weight: torch.Tensor,
    grad_bias: torch.Tensor,
) -> None:
    """The three launches of the VJP on the current stream (pointer ABI): LayerNorm backward into the
    ``dp`` workspace and per-CTA affine partials, the affine reduction, the fused activation-gradient GEMMs."""
    launcher = _launcher()
    channels, batch, sequence, _ = projected_a.shape
    device = projected_a.device
    # workspaces exactly as the JIT owner allocated them: dP carrier [Ch, B, S, S] and per-CTA affine partials
    dp = torch.empty_like(contracted)
    partial_weight = torch.empty(
        (launcher.NCTA, channels), dtype=torch.float32, device=device
    )
    partial_bias = torch.empty_like(partial_weight)
    params = launcher.LaunchParams()
    params.projected_a = projected_a.data_ptr()
    params.projected_b = projected_b.data_ptr()
    params.contracted = contracted.data_ptr()
    params.norm_weight = norm_weight.data_ptr()
    params.norm_bias = norm_bias.data_ptr()
    params.grad_normalized = grad_normalized.data_ptr()
    params.grad_a = grad_a.data_ptr()
    params.grad_b = grad_b.data_ptr()
    params.grad_norm_weight = grad_weight.data_ptr()
    params.grad_norm_bias = grad_bias.data_ptr()
    params.workspace_dp = dp.data_ptr()
    params.workspace_partial_weight = partial_weight.data_ptr()
    params.workspace_partial_bias = partial_bias.data_ptr()
    params.batch = int(batch)
    params.sequence = int(sequence)
    params.outgoing = bool(outgoing)
    params.eps = float(eps)
    params.stream = torch.cuda.current_stream(device).cuda_stream
    with torch.cuda.device(device):
        launcher.launch(params)


def _check_abi(
    projected_a: torch.Tensor,
    projected_b: torch.Tensor,
    contracted: torch.Tensor,
    norm_weight: torch.Tensor,
    norm_bias: torch.Tensor,
    grad_normalized: torch.Tensor,
    eps: float,
) -> None:
    """Kernel launch invariants (the public leaf admits shapes before this)."""
    if float(eps) != _EPS:
        raise ValueError(f"the contraction/LayerNorm VJP supports eps={_EPS} only")
    channels, batch, rows, columns = (int(size) for size in projected_a.shape)
    if channels != _CHANNELS or rows != columns or rows % 128:
        raise ValueError(
            f"projected_a must be [{_CHANNELS}, B, S, S] with S % 128 == 0, "
            f"got {tuple(projected_a.shape)}"
        )
    device = projected_a.device
    for name, tensor, shape, dtype in (
        ("projected_a", projected_a, (channels, batch, rows, rows), torch.bfloat16),
        ("projected_b", projected_b, (channels, batch, rows, rows), torch.bfloat16),
        ("contracted", contracted, (channels, batch, rows, rows), torch.bfloat16),
        ("norm_weight", norm_weight, (channels,), torch.float32),
        ("norm_bias", norm_bias, (channels,), torch.float32),
        (
            "grad_normalized",
            grad_normalized,
            (batch, rows, rows, channels),
            torch.bfloat16,
        ),
    ):
        if tuple(tensor.shape) != shape or tensor.dtype != dtype:
            raise ValueError(
                f"{name} must be {dtype} {shape}, got {tensor.dtype} {tuple(tensor.shape)}"
            )
        if tensor.device != device or not tensor.is_contiguous():
            raise ValueError(f"{name} must be contiguous on {device}")


@torch.library.custom_op(
    "cuequivariance::trimul_post_a5_contract_ln2_vjp",
    mutates_args=(),
    device_types="cuda",
)
def _contraction_layer_norm_vjp(
    projected_a: torch.Tensor,
    projected_b: torch.Tensor,
    contracted: torch.Tensor,
    norm_weight: torch.Tensor,
    norm_bias: torch.Tensor,
    grad_normalized: torch.Tensor,
    outgoing: bool,
    eps: float,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    _check_abi(
        projected_a,
        projected_b,
        contracted,
        norm_weight,
        norm_bias,
        grad_normalized,
        eps,
    )
    tensors = (
        projected_a,
        projected_b,
        contracted,
        norm_weight,
        norm_bias,
        grad_normalized,
    )
    # Contiguous is not aligned (a storage-offset view): the pointer consumer
    # realigns the operand (one clone) instead of raising for an admitted call.
    (
        projected_a,
        projected_b,
        contracted,
        norm_weight,
        norm_bias,
        grad_normalized,
    ) = (_aligned_operand(tensor) for tensor in tensors)
    grad_a = torch.empty_like(projected_a)
    grad_b = torch.empty_like(projected_b)
    grad_weight = torch.empty_like(norm_weight)
    grad_bias = torch.empty_like(norm_bias)
    _launch(
        projected_a,
        projected_b,
        contracted,
        norm_weight,
        norm_bias,
        grad_normalized,
        bool(outgoing),
        float(eps),
        grad_a,
        grad_b,
        grad_weight,
        grad_bias,
    )
    return grad_a, grad_b, grad_weight, grad_bias


@torch.library.register_fake("cuequivariance::trimul_post_a5_contract_ln2_vjp")
def _contraction_layer_norm_vjp_fake(
    projected_a: torch.Tensor,
    projected_b: torch.Tensor,
    contracted: torch.Tensor,
    norm_weight: torch.Tensor,
    norm_bias: torch.Tensor,
    grad_normalized: torch.Tensor,
    outgoing: bool,
    eps: float,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    del outgoing
    _check_abi(
        projected_a,
        projected_b,
        contracted,
        norm_weight,
        norm_bias,
        grad_normalized,
        eps,
    )
    return (
        torch.empty_like(projected_a),
        torch.empty_like(projected_b),
        torch.empty_like(norm_weight),
        torch.empty_like(norm_bias),
    )


class _FirstOrderVjpAnchor(torch.autograd.Function):
    """Identity on ``normalized`` whose first-order backward is the custom VJP.

    Returning ``normalized`` itself keeps its storage and its compiler-visible
    producer.  The forward's contraction is saved so the backward never
    recomputes it.  With ``create_graph=True`` the tangent is returned to the
    producer instead, so higher-order derivatives stay exact.
    """

    @staticmethod
    def forward(
        ctx,
        normalized,
        projected_a,
        projected_b,
        contracted,
        norm_weight,
        norm_bias,
        outgoing,
        eps,
    ):
        ctx.save_for_backward(
            projected_a, projected_b, contracted, norm_weight, norm_bias
        )
        ctx.outgoing = bool(outgoing)
        ctx.eps = float(eps)
        ctx.set_materialize_grads(False)
        return normalized

    @staticmethod
    def backward(ctx, grad_normalized):
        projected_a, projected_b, contracted, norm_weight, norm_bias = ctx.saved_tensors
        if torch.is_grad_enabled():
            return grad_normalized, None, None, None, None, None, None, None
        if grad_normalized is None:
            grad_normalized = torch.zeros(
                (*projected_a.shape[1:], _CHANNELS),
                dtype=torch.bfloat16,
                device=projected_a.device,
            )
        grad_a, grad_b, grad_weight, grad_bias = (
            torch.ops.cuequivariance.trimul_post_a5_contract_ln2_vjp(
                projected_a,
                projected_b,
                contracted,
                norm_weight,
                norm_bias,
                grad_normalized.to(torch.bfloat16).contiguous(),
                ctx.outgoing,
                ctx.eps,
            )
        )
        return None, grad_a, grad_b, None, grad_weight, grad_bias, None, None


def post_a5_contract_ln2_backward_anchor(
    normalized: torch.Tensor,
    projected_a: torch.Tensor,
    projected_b: torch.Tensor,
    contracted: torch.Tensor,
    norm_weight: torch.Tensor,
    norm_bias: torch.Tensor,
    direction: str,
    eps: float,
) -> torch.Tensor:
    """Return ``normalized`` unchanged with the custom kernel as its first-order VJP.

    ``contracted`` is the feature-major ``[Ch, B, S, S]`` BF16 contraction that
    ``normalized`` was computed from; it is saved for the backward.
    """
    if direction not in ("outgoing", "incoming"):
        raise ValueError("direction must be either 'outgoing' or 'incoming'")
    return _FirstOrderVjpAnchor.apply(
        normalized,
        projected_a,
        projected_b,
        contracted,
        norm_weight,
        norm_bias,
        direction == "outgoing",
        float(eps),
    )


@torch.no_grad()
def warmup_post_a5_contract_ln2(
    *, device: torch.device, batch: int, sequence: int
) -> None:
    """Load the embedded images and launch both directions once for one cell before ``torch.compile``."""
    projected = torch.zeros(
        (_CHANNELS, batch, sequence, sequence), dtype=torch.bfloat16, device=device
    )
    norm_weight = torch.ones((_CHANNELS,), dtype=torch.float32, device=device)
    grad_normalized = torch.zeros(
        (batch, sequence, sequence, _CHANNELS), dtype=torch.bfloat16, device=device
    )
    for outgoing in (True, False):
        torch.ops.cuequivariance.trimul_post_a5_contract_ln2_vjp(
            projected,
            projected,
            projected,
            norm_weight,
            torch.zeros_like(norm_weight),
            grad_normalized,
            outgoing,
            _EPS,
        )
    torch.cuda.synchronize(device)
