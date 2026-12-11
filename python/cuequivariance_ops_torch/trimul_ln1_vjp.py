# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: LicenseRef-NvidiaProprietary
#
# NVIDIA CORPORATION, its affiliates and licensors retain all intellectual
# property and proprietary rights in and to this material, related
# documentation and any modifications thereto. Any use, reproduction,
# disclosure or distribution of this material and related documentation
# without an express license agreement from NVIDIA CORPORATION or
# its affiliates is strictly prohibited.

"""First-order VJP of the TriMul input LayerNorm (SM90 training).

The forward stays compiler-visible (``layer_norm`` + the BF16 cast).  A no-copy
``autograd.Function`` anchor returns the BF16 normalized input twice (one
alias per consumer: the dual projection and the output gate), so its
first-order backward receives both upstream gradients un-summed and runs one
Triton kernel that recomputes the row statistics from the saved FP32 input and
writes the input gradient and the LayerNorm parameter gradients.  Higher-order
autograd hands the tangent back to the compiler-visible graph.
"""

from __future__ import annotations

import torch

from cuequivariance_ops.triton.trimul_ln1_vjp_triton import trimul_ln1_vjp_kernel

from .trimul_cutedsl_torch import _aligned_operand

_PAIR_WIDTH = 384
_PADDED_WIDTH = 512
# Launch shape (H200 sweep, see the MR body): every program streams 64
# consecutive rows XBLOCK at a time through a software-pipelined loop.
_ROWS_PER_PROGRAM = 64
_XBLOCK = 4
_NUM_WARPS = 1
_NUM_STAGES = 2
# Incoming calls use the VJP owner; outgoing calls retain compiler-visible backward.
_ANCHOR_DIRECTIONS = "incoming"


def _check_abi(
    x: torch.Tensor,
    weight: torch.Tensor,
    grad_a: torch.Tensor,
    grad_b: torch.Tensor,
) -> None:
    """Kernel launch invariants (the public leaf admits shapes before this)."""
    if x.ndim != 2 or x.shape[1] != _PAIR_WIDTH or x.dtype != torch.float32:
        raise ValueError(
            f"x must be float32 [rows, {_PAIR_WIDTH}], got {x.dtype} {tuple(x.shape)}"
        )
    if tuple(weight.shape) != (_PAIR_WIDTH,) or weight.dtype != torch.float32:
        raise ValueError(
            f"weight must be float32 [{_PAIR_WIDTH}], got {weight.dtype} {tuple(weight.shape)}"
        )
    for name, tensor in (("grad_a", grad_a), ("grad_b", grad_b)):
        if tensor.shape != x.shape or tensor.dtype != torch.bfloat16:
            raise ValueError(
                f"{name} must be bfloat16 {tuple(x.shape)}, got {tensor.dtype} {tuple(tensor.shape)}"
            )
    for name, tensor in (
        ("x", x),
        ("weight", weight),
        ("grad_a", grad_a),
        ("grad_b", grad_b),
    ):
        if tensor.device != x.device or not tensor.is_contiguous():
            raise ValueError(f"{name} must be contiguous on {x.device}")


def _check_stats(
    x: torch.Tensor, mean: torch.Tensor, rstd: torch.Tensor, use_stats: bool
) -> None:
    if not use_stats:
        return
    for name, tensor in (("mean", mean), ("rstd", rstd)):
        if tuple(tensor.shape) != (x.shape[0],) or tensor.dtype != torch.float32:
            raise ValueError(
                f"{name} must be float32 [{x.shape[0]}], got {tensor.dtype} {tuple(tensor.shape)}"
            )
        if tensor.device != x.device or not tensor.is_contiguous():
            raise ValueError(f"{name} must be contiguous on {x.device}")


@torch.library.custom_op(
    "cuequivariance::trimul_ln1_vjp", mutates_args=(), device_types="cuda"
)
def _ln1_vjp(
    x: torch.Tensor,
    weight: torch.Tensor,
    grad_a: torch.Tensor,
    grad_b: torch.Tensor,
    mean: torch.Tensor,
    rstd: torch.Tensor,
    has_second: bool,
    use_stats: bool,
    eps: float,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    _check_abi(x, weight, grad_a, grad_b)
    _check_stats(x, mean, rstd, use_stats)
    # Contiguous is not aligned (a storage-offset view): the pointer consumer
    # realigns the operand (one clone) instead of raising for an admitted call.
    x, weight, grad_a, grad_b = (
        _aligned_operand(tensor) for tensor in (x, weight, grad_a, grad_b)
    )
    rows = x.shape[0]
    programs = -(-rows // _ROWS_PER_PROGRAM)
    grad_x = torch.empty_like(x)
    partials = torch.empty(
        (2, programs, _PAIR_WIDTH), dtype=torch.float32, device=x.device
    )
    with torch.cuda.device(x.device):
        trimul_ln1_vjp_kernel[(programs,)](
            x,
            weight,
            grad_a,
            grad_b,
            grad_x,
            partials[0],
            partials[1],
            mean,
            rstd,
            rows,
            float(eps),
            N=_PAIR_WIDTH,
            N_PAD=_PADDED_WIDTH,
            ROWS_PER_PROGRAM=_ROWS_PER_PROGRAM,
            XBLOCK=_XBLOCK,
            HAS_B=bool(has_second),
            USE_STATS=bool(use_stats),
            NUM_STAGES=_NUM_STAGES,
            num_warps=_NUM_WARPS,
        )
    # Two independent reductions: custom-op outputs may not alias each other.
    return grad_x, partials[0].sum(dim=0), partials[1].sum(dim=0)


@_ln1_vjp.register_kernel("cpu")
def _ln1_vjp_reference(
    x: torch.Tensor,
    weight: torch.Tensor,
    grad_a: torch.Tensor,
    grad_b: torch.Tensor,
    mean: torch.Tensor,
    rstd: torch.Tensor,
    has_second: bool,
    use_stats: bool,
    eps: float,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """The kernel's formula in PyTorch (FP32), for offline tests and tracing."""
    _check_abi(x, weight, grad_a, grad_b)
    _check_stats(x, mean, rstd, use_stats)
    grad = grad_a.float()
    if has_second:
        grad = grad + grad_b.float()
    if use_stats:
        mean = mean[:, None]
        rstd = rstd[:, None]
    else:
        mean = x.mean(dim=1, keepdim=True)
        rstd = torch.rsqrt((x - mean).square().mean(dim=1, keepdim=True) + eps)
    centered = x - mean
    x_hat = centered * rstd
    g = grad * weight
    grad_x = rstd * (
        g - g.mean(dim=1, keepdim=True) - x_hat * (g * x_hat).mean(dim=1, keepdim=True)
    )
    return grad_x, (grad * x_hat).sum(dim=0), grad.sum(dim=0)


@torch.library.register_fake("cuequivariance::trimul_ln1_vjp")
def _ln1_vjp_fake(
    x: torch.Tensor,
    weight: torch.Tensor,
    grad_a: torch.Tensor,
    grad_b: torch.Tensor,
    mean: torch.Tensor,
    rstd: torch.Tensor,
    has_second: bool,
    use_stats: bool,
    eps: float,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    del has_second, eps
    _check_abi(x, weight, grad_a, grad_b)
    _check_stats(x, mean, rstd, use_stats)
    return torch.empty_like(x), torch.empty_like(weight), torch.empty_like(weight)


def _bf16_rows(grad: torch.Tensor, rows: int) -> torch.Tensor:
    return grad.to(torch.bfloat16).contiguous().view(rows, _PAIR_WIDTH)


class _FirstOrderVjpAnchor(torch.autograd.Function):
    """Identity on the BF16 normalized input, returned once per consumer.

    The two outputs alias ``normalized``, preserving its storage and
    compiler-visible producer. The first-order backward receives one gradient
    per consumer and hands them to
    the custom VJP, whose results flow to ``x`` and the LayerNorm parameters
    directly.  With ``create_graph=True`` the summed tangent is returned to the
    producer, so higher-order derivatives stay exact.
    """

    @staticmethod
    def forward(ctx, normalized, x, weight, bias, eps):
        del bias  # its gradient does not depend on its value
        ctx.save_for_backward(x, weight)
        ctx.eps = float(eps)
        ctx.input_dtype = normalized.dtype
        ctx.set_materialize_grads(False)
        return normalized.view_as(normalized), normalized.view_as(normalized)

    @staticmethod
    def backward(ctx, grad_a, grad_b):
        x, weight = ctx.saved_tensors
        if grad_a is None and grad_b is None:
            return (None,) * 5
        if torch.is_grad_enabled():
            if grad_a is None or grad_b is None:
                tangent = grad_b if grad_a is None else grad_a
            else:
                tangent = grad_a + grad_b
            return (tangent.to(ctx.input_dtype),) + (None,) * 4
        rows = x.shape[:-1].numel()
        first = grad_b if grad_a is None else grad_a
        second = grad_a if grad_b is None else grad_b
        empty = x.new_empty(0)
        grad_x, grad_weight, grad_bias = torch.ops.cuequivariance.trimul_ln1_vjp(
            x.contiguous().view(rows, _PAIR_WIDTH),
            weight,
            _bf16_rows(first, rows),
            _bf16_rows(second, rows),
            empty,
            empty,
            grad_a is not None and grad_b is not None,
            False,
            ctx.eps,
        )
        return None, grad_x.view_as(x), grad_weight, grad_bias, None


def ln1_vjp_admitted(
    x_dtype: torch.dtype,
    x_contiguous: bool,
    pair_width: int,
    weight_dtype: torch.dtype,
    bias_dtype: torch.dtype,
) -> bool:
    """Metadata-only admission of the LayerNorm VJP owner (fails closed).

    The kernel is compiled for the 384-wide FP32 pair rows of the SM90 training
    route and FP32 LayerNorm parameters; every other call keeps the
    compiler-visible LayerNorm backward.
    """
    return (
        x_dtype == torch.float32
        and bool(x_contiguous)
        and pair_width == _PAIR_WIDTH
        and weight_dtype == torch.float32
        and bias_dtype == torch.float32
    )


def ln1_backward_anchor(
    normalized: torch.Tensor,
    x: torch.Tensor,
    weight: torch.Tensor,
    bias: torch.Tensor,
    eps: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Alias the compiler-visible BF16 LayerNorm output once per consumer with the first-order VJP."""
    return _FirstOrderVjpAnchor.apply(normalized, x, weight, bias, float(eps))


def ln1_vjp_takes_direction(direction: str) -> bool:
    """Whether the owner takes this TriMul direction (module constant, trace-time)."""
    return _ANCHOR_DIRECTIONS == "both" or direction == _ANCHOR_DIRECTIONS


@torch.no_grad()
def warmup_ln1_vjp(*, device: torch.device, batch: int, sequence: int) -> None:
    """JIT-compile the kernel (both gradient arities) for one cell before ``torch.compile``."""
    rows = batch * sequence * sequence
    x = torch.zeros((rows, _PAIR_WIDTH), dtype=torch.float32, device=device)
    weight = torch.ones((_PAIR_WIDTH,), dtype=torch.float32, device=device)
    grad = torch.zeros((rows, _PAIR_WIDTH), dtype=torch.bfloat16, device=device)
    empty = x.new_empty(0)
    for has_second in (True, False):
        torch.ops.cuequivariance.trimul_ln1_vjp(
            x,
            weight,
            grad,
            grad,
            empty,
            empty,
            has_second,
            False,
            1.0e-5,
        )
    if device.type == "cuda":
        torch.cuda.synchronize(device)
