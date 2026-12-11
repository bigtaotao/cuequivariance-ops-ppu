# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: LicenseRef-NvidiaProprietary
#
# NVIDIA CORPORATION, its affiliates and licensors retain all intellectual
# property and proprietary rights in and to this material, related
# documentation and any modifications thereto. Any use, reproduction,
# disclosure or distribution of this material and related documentation
# without an express license agreement from NVIDIA CORPORATION or
# its affiliates is strictly prohibited.

"""SM90 TriMul training output tail: one asymmetric dual GEMM with a fused VJP.

Forward (the precompiled ``dual_gemm_x0_x1`` CUBIN of the inference tail, one
launch): ``out = bf16(sigmoid(fp32(x0 @ Wg^T + bg)) * fp32(x1 @ Wu^T + bu))``
with ``x0`` the LayerNorm-1 pair activation ``[B, S, S, 384]`` and ``x1`` the
LayerNorm-2 contraction ``[B, S, S, 256]``; both projections, both biases, the
sigmoid and the product stay in FP32 and are stored to BF16 once. Only the six
BF16 operands are saved for backward -- no gate, update or output carrier.

Backward (first order): one persistent SM90 producer kernel recomputes both
FP32 projections and emits the feature-major BF16 factors ``dg = dy*u*s*(1-s)``
and ``du = dy*s`` (``s`` the same ``rcp.approx(1 + exp2.approx(-log2(e) g))``
sigmoid as the forward epilogue, ``ds/dg := s*(1-s)`` its stable sigmoid-form
local Jacobian); four cuBLAS GEMMs and two reductions then form ``dx0, dx1,
dWg, dWu, dbg, dbu``. Higher-order gradients recompute the differentiable
FP32 formula from the saved BF16 operands instead of using the opaque producer.

Admission is closed-form over trace-time integers and narrows the inference
shape contract to the native VJP limit: pair 384 / hidden 256, ``S % 128 == 0``,
``2**17 <= B * S * S <= 2**24``, an exact SM90 device and
both extension launchers -- evaluated by the training leaf inside a cell it
already routes to the SM90 owner, and fails closed to the compiler-visible
two-linear tail. Below the row floor the producer's fixed cost
outweighs the forward saving, so those cells keep the incumbent tail.
"""

from __future__ import annotations

from functools import lru_cache

import torch

from .trimul_cutedsl_torch import (
    _aligned_operand,
    _library,
    _tensor1,
    _tensor2,
)
from .trimul_cutedsl_torch import extension_available as _extension_available
from .trimul_cutedsl_torch import sm90_device as _sm90_device
from .trimul_cutedsl_x0x1_tail_torch import (
    _HIDDEN,
    _PAIR_WIDTH,
    _TILE_ROWS,
    _tail_config,
)

# The native tail VJP accepts at most 2**24 rows, tighter than the projection
# VJP's gridDim.y bound of 65535*1024 rows. The shape half (S % 128 == 0 and
# B*S*S >= 2**17) is the tail module's cell_supported.
_BATCH_MIN = 1
_SEQUENCE_MIN = 128
_MAX_ROWS = 1 << 24
# The training tail's own floor: 2**17 pair rows (3adac45 measured every routed
# cell from 2**18 rows with the fused VJP producer; the 2**17..2**18 band is
# measured for training in the MR body, "Training floor 2**17", lane LAGUERRE;
# smaller cells are unmeasured for training). Kept as its own constant beside the
# inference tail's (68fbe317, no-grad route); the training leaf's own predicate
# (SM90_TRAINING_MIN_ROWS) gates this cell before the tail is asked.
_TRAINING_MIN_ROWS = 1 << 17


def forward_extension_available() -> bool:
    """Whether the compiled extension carries the embedded x0x1 forward launcher."""
    return _extension_available("dual_gemm_x0_x1")


def _require_sm90_device(device: torch.device) -> None:
    """Reject direct launches outside the compiled image's exact ISA."""
    if not _sm90_device(device):
        raise RuntimeError("x0x1 training tail requires an SM90 CUDA device")


def _cell_admitted(batch: int, sequence: int, pair_width: int, c_hidden: int) -> bool:
    """Closed-form admission of one square pair cell to the x0x1 training tail.

    ``pair_width == 384 and c_hidden == 256 and sequence % 128 == 0 and
    2**17 <= batch * sequence**2 <= 2**24`` inside the native backward row limit.
    NECESSARY, NOT SUFFICIENT: dtype, layout, device, grad-mode and extension
    guards apply at the call site.
    """
    if any(type(value) is not int for value in (batch, sequence, pair_width, c_hidden)):
        return False
    if pair_width != _PAIR_WIDTH or c_hidden != _HIDDEN:
        return False
    if batch < _BATCH_MIN or sequence < _SEQUENCE_MIN:
        return False
    rows = batch * sequence * sequence
    return sequence % _TILE_ROWS == 0 and _TRAINING_MIN_ROWS <= rows <= _MAX_ROWS


def _validate_inputs(
    x0: torch.Tensor,
    x1: torch.Tensor,
    gate_weight: torch.Tensor,
    update_weight: torch.Tensor,
    gate_bias: torch.Tensor,
    update_bias: torch.Tensor,
    grad_output: torch.Tensor | None = None,
) -> None:
    """Validate real and fake inputs from metadata without concretizing dimensions."""
    if x0.ndim != 4 or x1.ndim != 4:
        raise ValueError("x0 and x1 must be rank-4 [B,S,S,K]")
    checks = (
        (x0.shape[0] >= _BATCH_MIN, f"batch must be >= {_BATCH_MIN}"),
        (x0.shape[1] >= _SEQUENCE_MIN, f"sequence must be >= {_SEQUENCE_MIN}"),
        (
            x0.shape[0] * x0.shape[1] * x0.shape[2] <= _MAX_ROWS,
            f"B*S*S must be <= {_MAX_ROWS} (native tail-VJP row limit)",
        ),
        (x0.shape[1] == x0.shape[2], "x0 pair axes must be square"),
        (x0.shape[1] % _TILE_ROWS == 0, f"sequence must be a multiple of {_TILE_ROWS}"),
        (
            x0.shape[0] * x0.shape[1] * x0.shape[2] >= _TRAINING_MIN_ROWS,
            f"B*S*S must be >= {_TRAINING_MIN_ROWS}",
        ),
        (x0.shape[3] == _PAIR_WIDTH, f"x0 trailing dimension must be {_PAIR_WIDTH}"),
        (x1.shape[0] == x0.shape[0], "x1 batch must match x0"),
        (x1.shape[1] == x0.shape[1], "x1 first pair axis must match x0"),
        (x1.shape[2] == x0.shape[2], "x1 second pair axis must match x0"),
        (x1.shape[3] == _HIDDEN, f"x1 trailing dimension must be {_HIDDEN}"),
        (
            gate_weight.shape[0] == _PAIR_WIDTH,
            "gate_weight output dimension must be 384",
        ),
        (
            gate_weight.shape[1] == _PAIR_WIDTH,
            "gate_weight input dimension must be 384",
        ),
        (
            update_weight.shape[0] == _PAIR_WIDTH,
            "update_weight output dimension must be 384",
        ),
        (
            update_weight.shape[1] == _HIDDEN,
            "update_weight input dimension must be 256",
        ),
        (gate_bias.shape[0] == _PAIR_WIDTH, "gate_bias dimension must be 384"),
        (update_bias.shape[0] == _PAIR_WIDTH, "update_bias dimension must be 384"),
    )
    for condition, message in checks:
        torch._check(condition, lambda message=message: message)
    tensors = (x0, x1, gate_weight, update_weight, gate_bias, update_bias)
    if grad_output is not None:
        if grad_output.shape != x0.shape or grad_output.dtype != torch.bfloat16:
            raise ValueError("grad_output must be BF16 with x0's shape")
        tensors += (grad_output,)
    if any(tensor.dtype != torch.bfloat16 for tensor in tensors):
        raise TypeError("x0x1 output tail operands must all be bfloat16")
    if any(tensor.device != x0.device for tensor in tensors):
        raise ValueError("x0x1 output tail operands must share one device")
    if any(not tensor.is_contiguous() for tensor in tensors):
        raise ValueError("x0x1 output tail operands must be contiguous")


@lru_cache(maxsize=1)
@torch.compiler.assume_constant_result
def producer_extension_available() -> bool:
    try:
        return hasattr(_library(), "x0x1_approx_dual_projection_vjp")
    except (AttributeError, ImportError, RuntimeError):
        return False


def _rows(x0: torch.Tensor) -> int:
    return x0.shape[0] * x0.shape[1] * x0.shape[2]


@torch.library.custom_op(
    "cuequivariance::trimul_cutedsl_x0x1_training_output_tail",
    mutates_args=(),
    device_types="cuda",
)
def _output_tail(
    x0: torch.Tensor,
    x1: torch.Tensor,
    gate_weight: torch.Tensor,
    update_weight: torch.Tensor,
    gate_bias: torch.Tensor,
    update_bias: torch.Tensor,
) -> torch.Tensor:
    _validate_inputs(x0, x1, gate_weight, update_weight, gate_bias, update_bias)
    _require_sm90_device(x0.device)
    x0, x1, gate_weight, update_weight, gate_bias, update_bias = (
        _aligned_operand(tensor)
        for tensor in (x0, x1, gate_weight, update_weight, gate_bias, update_bias)
    )
    rows = _rows(x0)
    out = torch.empty(x0.shape, dtype=torch.bfloat16, device=x0.device)
    launcher = _library().dual_gemm_x0_x1
    params = launcher.LaunchParams()
    params.x0 = _tensor2(x0.view(rows, _PAIR_WIDTH))
    params.x1 = _tensor2(x1.view(rows, _HIDDEN))
    params.w0 = _tensor2(gate_weight)
    params.w1 = _tensor2(update_weight)
    params.bias0 = _tensor1(gate_bias)
    params.bias1 = _tensor1(update_bias)
    params.out = _tensor2(out.view(rows, _PAIR_WIDTH))
    params.stream = torch.cuda.current_stream(x0.device).cuda_stream
    with torch.cuda.device(x0.device):
        launcher.launch(_tail_config(), params)
    return out


@torch.library.register_fake("cuequivariance::trimul_cutedsl_x0x1_training_output_tail")
def _output_tail_fake(
    x0: torch.Tensor,
    x1: torch.Tensor,
    gate_weight: torch.Tensor,
    update_weight: torch.Tensor,
    gate_bias: torch.Tensor,
    update_bias: torch.Tensor,
) -> torch.Tensor:
    _validate_inputs(x0, x1, gate_weight, update_weight, gate_bias, update_bias)
    return x0.new_empty(x0.shape)


def _vjp_producer_impl(
    x0: torch.Tensor,
    x1: torch.Tensor,
    gate_weight: torch.Tensor,
    update_weight: torch.Tensor,
    gate_bias: torch.Tensor,
    update_bias: torch.Tensor,
    grad_output: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    _validate_inputs(
        x0, x1, gate_weight, update_weight, gate_bias, update_bias, grad_output
    )
    _require_sm90_device(x0.device)
    x0, x1, gate_weight, update_weight, gate_bias, update_bias, grad_output = (
        _aligned_operand(tensor)
        for tensor in (
            x0,
            x1,
            gate_weight,
            update_weight,
            gate_bias,
            update_bias,
            grad_output,
        )
    )
    rows = _rows(x0)
    dgate = torch.empty((_PAIR_WIDTH, rows), dtype=torch.bfloat16, device=x0.device)
    dupdate = torch.empty_like(dgate)
    with torch.cuda.device(x0.device):
        _library().x0x1_approx_dual_projection_vjp.launch(
            _tensor2(x0.view(rows, _PAIR_WIDTH)),
            _tensor2(x1.view(rows, _HIDDEN)),
            _tensor2(gate_weight),
            _tensor2(update_weight),
            _tensor1(gate_bias),
            _tensor1(update_bias),
            _tensor2(grad_output.view(rows, _PAIR_WIDTH)),
            _tensor2(dgate),
            _tensor2(dupdate),
            torch.cuda.current_stream(x0.device).cuda_stream,
        )
    return dgate, dupdate


_vjp_producer = torch.library.custom_op(
    "cuequivariance::trimul_cutedsl_x0x1_output_tail_vjp_producer",
    mutates_args=(),
    device_types="cuda",
)(_vjp_producer_impl)


@torch.library.register_fake(
    "cuequivariance::trimul_cutedsl_x0x1_output_tail_vjp_producer"
)
def _vjp_producer_fake(
    x0: torch.Tensor,
    x1: torch.Tensor,
    gate_weight: torch.Tensor,
    update_weight: torch.Tensor,
    gate_bias: torch.Tensor,
    update_bias: torch.Tensor,
    grad_output: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    _validate_inputs(
        x0, x1, gate_weight, update_weight, gate_bias, update_bias, grad_output
    )
    shape = (_PAIR_WIDTH, _rows(x0))
    return x0.new_empty(shape), x0.new_empty(shape)


@torch.library.custom_op(
    "cuequivariance::trimul_cutedsl_x0x1_vjp_with_input_gradients",
    mutates_args=(),
    device_types="cuda",
)
def _vjp_with_input_gradients(
    x0: torch.Tensor,
    x1: torch.Tensor,
    gate_weight: torch.Tensor,
    update_weight: torch.Tensor,
    gate_bias: torch.Tensor,
    update_bias: torch.Tensor,
    grad_output: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Keep the producer and aligned input-gradient GEMMs in one opaque dispatch."""
    gate_weight, update_weight = (
        _aligned_operand(weight) for weight in (gate_weight, update_weight)
    )
    dgate, dupdate = _vjp_producer_impl(
        x0, x1, gate_weight, update_weight, gate_bias, update_bias, grad_output
    )
    return (
        dgate,
        dupdate,
        torch.mm(dgate.transpose(0, 1), gate_weight),
        torch.mm(dupdate.transpose(0, 1), update_weight),
    )


@torch.library.register_fake(
    "cuequivariance::trimul_cutedsl_x0x1_vjp_with_input_gradients"
)
def _vjp_with_input_gradients_fake(
    x0: torch.Tensor,
    x1: torch.Tensor,
    gate_weight: torch.Tensor,
    update_weight: torch.Tensor,
    gate_bias: torch.Tensor,
    update_bias: torch.Tensor,
    grad_output: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    dgate, dupdate = _vjp_producer_fake(
        x0, x1, gate_weight, update_weight, gate_bias, update_bias, grad_output
    )
    return (
        dgate,
        dupdate,
        torch.mm(dgate.transpose(0, 1), gate_weight),
        torch.mm(dupdate.transpose(0, 1), update_weight),
    )


# Bound once at import: the compiled graphs see fixed op handles, never a lookup.
_OUTPUT_TAIL_OP = (
    torch.ops.cuequivariance.trimul_cutedsl_x0x1_training_output_tail.default
)
_VJP_PRODUCER_OP = (
    torch.ops.cuequivariance.trimul_cutedsl_x0x1_output_tail_vjp_producer.default
)
_VJP_WITH_INPUT_GRADS_OP = (
    torch.ops.cuequivariance.trimul_cutedsl_x0x1_vjp_with_input_gradients.default
)


def _setup_context(ctx, inputs, output) -> None:
    del output
    ctx.save_for_backward(*inputs)


def _higher_order_backward(
    inputs: tuple[torch.Tensor, ...], grad_output: torch.Tensor
) -> tuple[torch.Tensor | None, ...]:
    views = tuple(value.view_as(value) for value in inputs)
    with torch.autocast(device_type=inputs[0].device.type, enabled=False):
        x0, x1, gate_weight, update_weight, gate_bias, update_bias = (
            value.float() for value in views
        )
        gate = torch.nn.functional.linear(x0, gate_weight, gate_bias)
        update = torch.nn.functional.linear(x1, update_weight, update_bias)
        sigmoid = torch.reciprocal(1.0 + torch.exp2(gate * -1.4426950408889634))
        output = (sigmoid * update).to(inputs[0].dtype)
        gradients = iter(
            torch.autograd.grad(
                output,
                tuple(value for value in views if value.requires_grad),
                grad_output,
                create_graph=True,
            )
        )
    return tuple(next(gradients) if value.requires_grad else None for value in views)


def _backward(ctx, grad_output: torch.Tensor) -> tuple[torch.Tensor | None, ...]:
    """Keep the input-gradient GEMMs on aligned weights, like the CUBIN producer."""
    if torch.is_grad_enabled():
        return _higher_order_backward(ctx.saved_tensors, grad_output)
    x0, x1, gate_weight, update_weight, gate_bias, update_bias = ctx.saved_tensors
    dgate, dupdate, grad_x0, grad_x1 = _VJP_WITH_INPUT_GRADS_OP(
        x0,
        x1,
        gate_weight,
        update_weight,
        gate_bias,
        update_bias,
        grad_output.to(dtype=torch.bfloat16).contiguous(),
    )
    rows = _rows(x0)
    return (
        grad_x0.view_as(x0),
        grad_x1.view_as(x1),
        torch.mm(dgate, x0.view(rows, _PAIR_WIDTH)),
        torch.mm(dupdate, x1.view(rows, _HIDDEN)),
        # Bias gradients: reduce in FP32 and hand back the leaves' BF16 dtype
        # explicitly (CUDA already accumulates BF16 sums in FP32 internally, so
        # the values are unchanged; a FakeTensor sum under torch 2.11 otherwise
        # reports float32 and the autograd dtype check fails).
        dgate.sum(dim=1, dtype=torch.float32).to(torch.bfloat16),
        dupdate.sum(dim=1, dtype=torch.float32).to(torch.bfloat16),
    )


torch.library.register_autograd(
    "cuequivariance::trimul_cutedsl_x0x1_training_output_tail",
    _backward,
    setup_context=_setup_context,
)


@torch.compiler.assume_constant_result
def x0x1_training_tail_admitted(
    device_index: int,
    batch: int,
    sequence: int,
    pair_width: int,
    c_hidden: int,
) -> bool:
    """Closed-form admission of the training output tail (ints only, fail closed).

    The training leaf asks this only for a cell it already routes to the SM90
    owner (prepared cell, FP32 ``x`` under BF16 autocast, BF16 non-grad mask),
    so the tail can only narrow that cell, never widen it: its own
    :func:`_cell_admitted` predicate (``pair_width == 384 and c_hidden == 256 and
    sequence % 128 == 0 and 2**17 <= batch * sequence**2 <= 2**24``), an
    exact compute-capability (9, 0) device and both embedded
    launchers.  The route's single A/B switch is read by the leaf, not here.
    Every argument is a trace-time constant;
    no tensor reaches this function, so Dynamo folds the decision without
    executing a prefix graph (the lesson of the phantom saved tensors inside a
    non-reentrant checkpoint frame).
    """
    if not _cell_admitted(batch, sequence, pair_width, c_hidden):
        return False
    if not (forward_extension_available() and producer_extension_available()):
        return False
    return torch.cuda.get_device_capability(device_index) == (9, 0)


def trimul_cutedsl_x0x1_training_output_tail(
    x0: torch.Tensor,
    x1: torch.Tensor,
    gate_weight: torch.Tensor,
    update_weight: torch.Tensor,
    gate_bias: torch.Tensor,
    update_bias: torch.Tensor,
) -> torch.Tensor:
    """Fused SM90 training output tail; callers must satisfy :func:`x0x1_training_tail_admitted`."""
    return _OUTPUT_TAIL_OP(x0, x1, gate_weight, update_weight, gate_bias, update_bias)


__all__ = [
    "producer_extension_available",
    "trimul_cutedsl_x0x1_training_output_tail",
    "x0x1_training_tail_admitted",
]
