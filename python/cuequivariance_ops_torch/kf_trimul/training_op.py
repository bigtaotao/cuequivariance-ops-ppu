# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: LicenseRef-NvidiaProprietary
#
# NVIDIA CORPORATION, its affiliates and licensors retain all intellectual
# property and proprietary rights in and to this material, related
# documentation and any modifications thereto. Any use, reproduction,
# disclosure or distribution of this material and related documentation
# without an express license agreement from NVIDIA CORPORATION or
# its affiliates is strictly prohibited.
"""Benchmark hook for the frozen Kernel Factory TriMul TRAINING exports.

A training export computes forward AND backward in one DPS call: it takes the
upstream gradient ``grad_output`` as an input and writes the output plus the
gradients of x and all twelve trainable parameters. This module wraps the
export registered for the input's GPU (``kf_trimul.registry``) as one custom op
with an autograd formula whose backward returns the gradients that call
already produced. Admitted shapes: the slot's allow list in ``kf_trimul.shapes``.

Benchmark-only contract: the saved gradients are exact only for the
``grad_output`` passed to the forward. The CI harness passes the same tensor to
the forward (closure) and to ``output.backward(grad_output)``, and its
correctness check compares every gradient against eager PyTorch driven by that
same tensor. This is NOT a general-purpose autograd op.

Selected by the perf harness when PERF_KF_TRAINING=1 for the candidate arm of
training cells. Never reached from the public TriMul API; the op lives in the
``cuequivariance_bench`` namespace and its backward verifies (in eager) that the
incoming gradient is the exact ``grad_output`` tensor the forward consumed.
"""

import torch

from . import registry, shapes

KERNEL_FRAGMENT = "kf_trimul"  # CUPTI names carry the export module path, dots dropped


def kernel(device):
    return registry.kernel_for(device, shapes.TRAINING)


def _cell_kernel(x, parameters, biases):
    """The training kernel of this slot that owns the call's exact cell (sub-slots)."""
    b, n, _, c = x.shape
    return registry.kernel_for_cell(
        x.device,
        shapes.TRAINING,
        b,
        n,
        c,
        parameters[6].shape[1],
        biases[0] is not None,
    )


def require_runtime(device=None):
    k = kernel(torch.device("cuda") if device is None else device)
    if k is None:
        raise RuntimeError("no KF TriMul training kernel is registered for this GPU")
    registry.require_runtime(k)


def release_workspace():
    registry.release_workspace()


def admits_shape(capability, b, n, c, d, has_bias, total_memory=None, product=None):
    """Shape-level admission, independent of device and dtype (unit-testable on CPU).
    ``product`` (``torch.cuda.get_device_name()``) applies the product lists."""
    return shapes.admits_shape(
        capability, shapes.TRAINING, b, n, c, d, has_bias, total_memory, product
    )


def supported(x, parameters, biases):
    """The cell is admitted on this GPU: the slot's exact cells, the memory limit and,
    like the public route (``training_route.admits``), the GPU product
    (``shapes.SUPPORTED_PRODUCTS`` / ``PRODUCT_DENYLIST``): on a product KF does not
    serve (H100 PCIe) this is False and the perf harness keeps the public route."""
    if not x.is_cuda or x.ndim != 4 or x.dtype != torch.bfloat16:
        return False
    if not registry.has_kernel(x.device, shapes.TRAINING):
        return False
    cell_kernel = _cell_kernel(x, parameters, biases)
    if cell_kernel is None:
        return False
    if (
        torch.are_deterministic_algorithms_enabled()
        and not cell_kernel.deterministic_grads
    ):
        # Deterministic-algorithms policy: a kernel whose gradient accumulation
        # order varies run to run declines, so the existing route runs.
        return False
    b, n, n2, c = x.shape
    if n != n2:
        return False
    present = [t is not None for t in biases]
    if any(present) and not all(present):
        return False
    return admits_shape(
        registry.capability(x.device),
        b,
        n,
        c,
        parameters[6].shape[1],
        all(present),
        registry.device_memory(x.device),
        registry.device_product(x.device),
    )


_GRAD_PARAM_NAMES = (
    "norm_in_weight",
    "norm_in_bias",
    "p_in_weight",
    "g_in_weight",
    "norm_out_weight",
    "norm_out_bias",
    "p_out_weight",
    "g_out_weight",
)


# Benchmark-only: outside the public ``cuequivariance::`` namespace on purpose.
@torch.library.custom_op(
    "cuequivariance_bench::trimul_kf_training", mutates_args=(), device_types="cuda"
)
def train_step(
    x: torch.Tensor,
    mask: torch.Tensor,
    norm_in_weight: torch.Tensor,
    norm_in_bias: torch.Tensor,
    p_in_weight: torch.Tensor,
    g_in_weight: torch.Tensor,
    norm_out_weight: torch.Tensor,
    norm_out_bias: torch.Tensor,
    p_out_weight: torch.Tensor,
    g_out_weight: torch.Tensor,
    p_in_bias: torch.Tensor | None,
    g_in_bias: torch.Tensor | None,
    p_out_bias: torch.Tensor | None,
    g_out_bias: torch.Tensor | None,
    grad_output: torch.Tensor,
    outgoing: bool,
    eps: float,
) -> list[torch.Tensor]:
    """Fused TriMul forward + backward on the registered KF training kernel. BENCHMARK-ONLY.

    ``cuequivariance_bench::trimul_kf_training``: the perf harness's candidate arm
    for training cells (``PERF_KF_TRAINING=1``); never reached from the public API.

    Args:
        x, mask, norm_in_weight ... g_out_weight, p_in_bias ... g_out_bias: as for
            ``cuequivariance::trimul_kf_campaign`` (all four biases or none), on a
            slot whose allow list admits the shape.
        grad_output: the upstream gradient ``[B, N, N, C]`` consumed NOW: the
            gradients are computed for exactly this tensor.
        outgoing: True for the outgoing update, False for incoming.
        eps: LayerNorm epsilon.

    Returns:
        ``[output, grad_x, 8 parameter grads, 4 bias grads]`` (bias grads are zero
        when the call has no biases). The registered autograd formula returns the
        saved gradients; its backward raises unless the incoming gradient is the
        very ``grad_output`` tensor (same storage and version).

    Raises:
        ValueError: the input is not admitted (no fallback runs).
        RuntimeError: the registered kernel is unavailable on this install.

    Kernel ABI (destination passing): ``run(x, mask, <8 parameters>, <4 biases>,
    outgoing, has_bias, eps, grad_output, output, grad_x, <12 grads>)``.
    """
    parameters = (
        norm_in_weight,
        norm_in_bias,
        p_in_weight,
        g_in_weight,
        norm_out_weight,
        norm_out_bias,
        p_out_weight,
        g_out_weight,
    )
    biases = (p_in_bias, g_in_bias, p_out_bias, g_out_bias)
    if not supported(x, parameters, biases):
        raise ValueError(
            f"No KF TriMul training export admits this input (x {tuple(x.shape)}, "
            f"D {p_out_weight.shape[1]}): see kf_trimul.registry and kf_trimul.shapes; "
            "no fallback was run."
        )
    if not registry.available(x.device, shapes.TRAINING):
        raise RuntimeError(registry.RUNTIME_ERROR)
    export = registry.entry(
        _cell_kernel(
            x,
            (
                norm_in_weight,
                norm_in_bias,
                p_in_weight,
                g_in_weight,
                norm_out_weight,
                norm_out_bias,
                p_out_weight,
                g_out_weight,
            ),
            (p_in_bias, g_in_bias, p_out_bias, g_out_bias),
        )
    )

    has_bias = p_in_bias is not None
    d = p_out_weight.shape[1]
    c = x.shape[-1]
    with torch.cuda.device(x.device), torch.no_grad():
        if not has_bias:
            # The export's no-bias path never reads these, but its ABI wants tensors.
            p_in_bias = torch.zeros(2 * d, dtype=x.dtype, device=x.device)
            g_in_bias = torch.zeros(2 * d, dtype=x.dtype, device=x.device)
            p_out_bias = torch.zeros(c, dtype=x.dtype, device=x.device)
            g_out_bias = torch.zeros(c, dtype=x.dtype, device=x.device)
        inputs = (
            x,
            mask,
            *parameters,
            p_in_bias,
            g_in_bias,
            p_out_bias,
            g_out_bias,
        )
        # Every input contiguous, then 16-byte aligned (the DPS ABI).
        inputs = tuple(t.contiguous() for t in inputs)
        inputs = tuple(t if t.data_ptr() % 16 == 0 else t.clone() for t in inputs)
        go = grad_output.contiguous()
        if go.data_ptr() % 16:
            go = go.clone()
        output = torch.empty_like(x)
        grads = [torch.empty_like(x)] + [torch.empty_like(t) for t in inputs[2:]]
        export.run(*inputs, bool(outgoing), has_bias, float(eps), go, output, *grads)
        if not has_bias:
            for g in grads[9:]:
                g.zero_()
        return [output, *grads]


@train_step.register_fake
def _fake(
    x,
    mask,
    norm_in_weight,
    norm_in_bias,
    p_in_weight,
    g_in_weight,
    norm_out_weight,
    norm_out_bias,
    p_out_weight,
    g_out_weight,
    p_in_bias,
    g_in_bias,
    p_out_bias,
    g_out_bias,
    grad_output,
    outgoing,
    eps,
):
    d = p_out_weight.shape[1]
    c = x.shape[-1]
    params = (
        norm_in_weight,
        norm_in_bias,
        p_in_weight,
        g_in_weight,
        norm_out_weight,
        norm_out_bias,
        p_out_weight,
        g_out_weight,
    )
    bias_shapes = ((2 * d,), (2 * d,), (c,), (c,))
    return (
        [torch.empty_like(x), torch.empty_like(x)]
        + [torch.empty_like(t) for t in params]
        + [x.new_empty(s) for s in bias_shapes]
    )


def _setup_context(ctx, inputs, output):
    ctx.has_bias = inputs[10] is not None
    grad_output = inputs[14]
    # Identity of the upstream gradient the fused step consumed: backward refuses
    # any other (the saved gradients are only valid for this exact tensor).
    ctx.grad_output_key = (
        None
        if torch.compiler.is_compiling()
        else (grad_output.data_ptr(), grad_output._version, tuple(grad_output.shape))
    )
    ctx.save_for_backward(*output[1:])


def _incoming_output_grad(grads):
    first = grads[0]
    return first[0] if isinstance(first, (list, tuple)) else first


def _backward(ctx, *grads):
    """Return the gradients the fused forward call already produced.

    The incoming gradient must be the very tensor passed to the forward as
    ``grad_output`` (same storage, same version): anything else means the caller
    broke the benchmark-only contract, so this raises instead of returning
    gradients for the wrong upstream gradient. (Checked in eager; compiled
    graphs rely on the harness contract.)
    """
    incoming = _incoming_output_grad(grads)
    expected = ctx.grad_output_key
    if expected is not None and not torch.compiler.is_compiling():
        actual = (
            None
            if incoming is None
            else (incoming.data_ptr(), incoming._version, tuple(incoming.shape))
        )
        if actual != expected:
            raise RuntimeError(
                "cuequivariance_bench::trimul_kf_training is benchmark-only: backward "
                "must receive exactly the grad_output tensor passed to the forward "
                f"(expected storage/version/shape {expected}, got {actual})."
            )
    saved = ctx.saved_tensors  # grad_x, 8 parameter grads, 4 bias grads
    bias_grads = saved[9:] if ctx.has_bias else (None, None, None, None)
    return (
        saved[0],  # x
        None,  # mask
        *saved[1:9],
        *bias_grads,
        None,  # grad_output
        None,  # outgoing
        None,  # eps
    )


train_step.register_autograd(_backward, setup_context=_setup_context)


def train_step_output(
    x,
    mask,
    parameters,
    biases,
    grad_output,
    outgoing,
    eps=1e-5,
):
    """Forward output of the fused step; `.backward(grad_output)` then yields its grads."""
    return train_step(
        x,
        mask,
        *parameters,
        *biases,
        grad_output,
        bool(outgoing),
        float(eps),
    )[0]
