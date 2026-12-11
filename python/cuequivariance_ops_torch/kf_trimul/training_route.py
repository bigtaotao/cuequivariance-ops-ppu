# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: LicenseRef-NvidiaProprietary
#
# NVIDIA CORPORATION, its affiliates and licensors retain all intellectual
# property and proprietary rights in and to this material, related
# documentation and any modifications thereto. Any use, reproduction,
# disclosure or distribution of this material and related documentation
# without an express license agreement from NVIDIA CORPORATION or
# its affiliates is strictly prohibited.
"""The public TriMul training route on KF kernels (grad-enabled calls).

Routing is by mode: a grad-enabled call is a training call, and the kernel that owns
its exact (C, D, bias, B, N) cell on the slot's TRAINING list (``shapes.cell_slot``)
decides how it runs, by its ABI (``registry.Kernel.abi``):

* ``"two_op"`` (``kf_trimul.two_op``): the training kernel owns the WHOLE op, forward
  and backward (cuEq 0.12's methodology: the forward saves activations, the backward
  never recomputes them; works under non-reentrant activation checkpointing). Needs
  only the training list; the inference kernels and lists are not consulted.
* ``"fused"``: the forward runs the slot's inference kernel and the backward one
  fused KF training export that recomputes the forward. Needs the cell on BOTH the
  training and the inference lists (each kernel only on cells it was validated on).

Admission (all required, else the existing cuEq route runs):

* the cell is on the slot's training list and its owner (plus, fused, the inference
  kernel) is registered and available;
* a cuEq 0.12 BF16 call (``inference_op.bf16_call``: BF16 tensors, or FP32 under BF16
  autocast rounded to BF16 by the hook), default precision;
* not under ``torch.use_deterministic_algorithms(True)``: the training kernels'
  gradient accumulation order is not guaranteed run to run;
* the mask does not require grad.

Fused forward (``cuequivariance::kf_trimul_train_forward``): the slot's KF inference
export; only the inputs and parameters are saved (no activations). Fused backward
(``cuequivariance::kf_trimul_train_backward``): the fused KF training export with
the real ``grad_output``; it recomputes the forward internally and writes the
gradients of x and of every parameter and bias. Two-op: ``two_op.train_fwd`` /
``two_op.train_bwd``. No backward is itself differentiable: double backward
raises. All are ``torch.library`` custom ops with fake implementations, so the
route traces under ``torch.compile``.
"""

from __future__ import annotations

import torch

from . import inference_op, registry, shapes, two_op

PARAMETER_COUNT = 8
BIAS_COUNT = 4


def admits(x, mask, parameters, biases) -> bool:
    """Training-route admission for a grad-enabled public call (see module docstring)."""
    if not torch.is_grad_enabled():
        return False
    if not x.is_cuda or x.ndim != 4:
        return False
    if not inference_op.bf16_call(x, parameters, biases):
        return False
    if torch.are_deterministic_algorithms_enabled():
        return False
    if mask is not None and mask.requires_grad:
        return False
    device = x.device
    if not registry.has_kernel(device, shapes.TRAINING):
        return False
    b, n, n2, c = x.shape
    d = parameters[6].shape[1]
    present = [t is not None for t in biases]
    if n != n2 or (any(present) and not all(present)):
        return False
    capability = registry.capability(device)
    memory = registry.device_memory(device)
    product = registry.device_product(device)  # cells may be product-gated
    if not shapes.admits_shape(
        capability, shapes.TRAINING, b, n, c, d, all(present), memory, product
    ):
        return False
    owner = registry.kernel_for_cell(device, shapes.TRAINING, b, n, c, d, all(present))
    if owner is None:
        return False
    if owner.abi == two_op.ABI:
        detached = (
            x.detach(),
            mask,
            tuple(p.detach() for p in parameters),
            tuple(t.detach() if t is not None else None for t in biases),
        )
        return (
            two_op.admits(owner, *detached)
            and registry.available(device, shapes.TRAINING)
            and registry.runtime_ready(owner)
        )
    # fused: the forward is the slot's inference kernel on the same exact cell
    if not (
        registry.has_kernel(device, shapes.INFERENCE)
        and shapes.admits_shape(
            capability, shapes.INFERENCE, b, n, c, d, all(present), memory, product
        )
    ):
        return False
    if not inference_op.metadata_supported(
        x.detach(),
        mask,
        tuple(p.detach() for p in parameters),
        tuple(t.detach() if t is not None else None for t in biases),
    ):
        return False
    return (
        registry.available(device, shapes.TRAINING)
        and registry.available(device, shapes.INFERENCE)
        and registry.runtime_ready(owner)
        and registry.runtime_ready(
            registry.kernel_for_cell(device, shapes.INFERENCE, b, n, c, d, all(present))
        )
    )


@torch.library.custom_op(
    "cuequivariance::kf_trimul_train_forward", mutates_args=(), device_types="cuda"
)
def train_forward(
    x: torch.Tensor,
    mask: torch.Tensor,
    parameters: list[torch.Tensor],
    biases: list[torch.Tensor],
    has_bias: bool,
    outgoing: bool,
    eps: float,
) -> torch.Tensor:
    """KF inference export on an admitted training cell (``biases`` empty without bias)."""
    return inference_op.launch(
        x,
        mask,
        tuple(parameters),
        tuple(biases) if has_bias else (None,) * BIAS_COUNT,
        outgoing,
        eps,
    )


@train_forward.register_fake
def _forward_fake(x, mask, parameters, biases, has_bias, outgoing, eps):
    return torch.empty_like(x)


@torch.library.custom_op(
    "cuequivariance::kf_trimul_train_backward", mutates_args=(), device_types="cuda"
)
def train_backward(
    grad_output: torch.Tensor,
    x: torch.Tensor,
    mask: torch.Tensor,
    parameters: list[torch.Tensor],
    biases: list[torch.Tensor],
    has_bias: bool,
    outgoing: bool,
    eps: float,
) -> list[torch.Tensor]:
    """Fused KF training export with the real grad_output: [grad_x, 8 (+4) grads]."""
    from . import training_op

    result = training_op.train_step(
        x,
        mask,
        *parameters,
        *(biases if has_bias else (None,) * BIAS_COUNT),
        grad_output.contiguous(),
        outgoing,
        eps,
    )
    grads = result[1 : 1 + 1 + PARAMETER_COUNT]
    if has_bias:
        grads = grads + result[1 + 1 + PARAMETER_COUNT :]
    return list(grads)


@train_backward.register_fake
def _backward_fake(grad_output, x, mask, parameters, biases, has_bias, outgoing, eps):
    return (
        [torch.empty_like(x)]
        + [torch.empty_like(p) for p in parameters]
        + ([torch.empty_like(b) for b in biases] if has_bias else [])
    )


def _setup_context(ctx, inputs, output):
    x, mask, parameters, biases, has_bias, outgoing, eps = inputs
    ctx.save_for_backward(x, mask, *parameters, *biases)
    ctx.has_bias, ctx.outgoing, ctx.eps = has_bias, outgoing, eps
    ctx.parameter_count, ctx.bias_count = len(parameters), len(biases)


def _backward(ctx, grad_output):
    saved = ctx.saved_tensors
    x, mask = saved[0], saved[1]
    parameters = list(saved[2 : 2 + ctx.parameter_count])
    biases = list(saved[2 + ctx.parameter_count :])
    grads = train_backward(
        grad_output, x, mask, parameters, biases, ctx.has_bias, ctx.outgoing, ctx.eps
    )
    grad_x = grads[0]
    grad_parameters = list(grads[1 : 1 + ctx.parameter_count])
    grad_biases = list(grads[1 + ctx.parameter_count :]) if ctx.has_bias else []
    return grad_x, None, grad_parameters, grad_biases, None, None, None


train_forward.register_autograd(_backward, setup_context=_setup_context)


def _no_double_backward(ctx, *grads):
    raise RuntimeError(
        "The KF TriMul training route does not support double backward "
        "(create_graph=True through its backward); set CUEQ_TRIMUL_KF_CAMPAIGN=0 "
        "before importing cuequivariance_ops_torch to use the existing cuEq route."
    )


def _no_context(ctx, inputs, output):
    pass


train_backward.register_autograd(_no_double_backward, setup_context=_no_context)


def owner_abi(x, parameters, biases) -> str:
    """The ABI of the training kernel owning an admitted call's cell."""
    b, n, _, c = x.shape
    kernel = registry.kernel_for_cell(
        x.device,
        shapes.TRAINING,
        b,
        n,
        c,
        parameters[6].shape[1],
        biases[0] is not None,
    )
    return kernel.abi


def run(x, mask, parameters, biases, outgoing, eps):
    """The training route's output (autograd-enabled) for an admitted call, or None
    when the call keeps the existing route after all (a two-op image that did not load
    at launch: ``two_op.run``)."""
    if owner_abi(x, parameters, biases) == two_op.ABI:
        return two_op.run(x, mask, parameters, biases, outgoing, eps)
    has_bias = biases[0] is not None
    if mask is None:
        mask = torch.ones(x.shape[:-1], dtype=x.dtype, device=x.device)
    elif mask.dtype != torch.bfloat16:
        mask = mask.to(torch.bfloat16)
    return train_forward(
        x,
        mask.contiguous(),
        list(parameters),
        list(biases) if has_bias else [],
        has_bias,
        bool(outgoing),
        float(eps),
    )
