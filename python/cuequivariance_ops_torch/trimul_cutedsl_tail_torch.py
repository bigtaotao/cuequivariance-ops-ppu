# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: LicenseRef-NvidiaProprietary
#
# NVIDIA CORPORATION, its affiliates and licensors retain all intellectual
# property and proprietary rights in and to this material, related
# documentation and any modifications thereto. Any use, reproduction,
# disclosure or distribution of this material and related documentation
# without an express license agreement from NVIDIA CORPORATION or
# its affiliates is strictly prohibited.

"""Dynamic-M SM90 no-grad TriMul input projection (precompiled CuTeDSL CUBIN).

``out = sigmoid(x @ Wg^T + bg) * (x @ Wv^T + bv)`` for ``x`` of shape
``[B, S, S, 384]``, returned feature-major as ``[512, B, S, S]``. Unlike the
persistent owner it consumes any row count (the transposed destination stride
is rounded up to eight BF16 elements) and applies no mask. Inference only.

Not on the public route since the KUMMER fold: ``triangle_multiplicative_update``
pads an unaligned cell's rows to the persistent owner's tile instead (the mask
fused, one kernel fewer), so this projection serves direct callers only.
"""

from __future__ import annotations

from functools import lru_cache

import torch

from .trimul_cutedsl_torch import (
    _aligned_operand,
    _library,
    _require_bfloat16,
    _tensor1,
    _tensor2,
)
from .trimul_kf_inference_torch import row_floor

_PAIR_WIDTH = 384
_PROJECTION_WIDTH = 512
_TILE_ROWS = 128
_OUTPUT_ALIGNMENT_ELEMENTS = 8


def cell_supported(batch: int, sequence: int, device_index: int) -> bool:
    """Closed-form admission of one square pair cell to the dynamic owner.

    The persistent owner's row floor on any alignment: ``rows >= row_floor(B)``
    (the public route no longer dispatches here; the persistent owner takes
    every cell above the floor on padded rows).
    Measured on H200 at 1500 MHz, complete op vs compiled reference: the
    earlier floors (B1 from S176, B2 from S150, every B >= 3) lose 12-16 %
    below the row floor (B1/S176-S224, B2/S150, B3-B4/S100, B <= 3 at
    S64-S128) because the route's fixed dispatch cost is not repaid; B1/S226
    and B3/S184 are the first admitted unaligned cells on 132 SMs. Shape half
    only; the caller owns the domain, dtype, layout, mode and extension checks.
    """
    return batch * sequence * sequence >= row_floor(batch, device_index)


@lru_cache(maxsize=1)
def _projection_config():
    """The one embedded image: SM90, K=384, N=512, BF16, transposed output, bias."""
    launcher = _library().dual_gemm_x_x
    return launcher.make_kernel_config(
        90,
        _PAIR_WIDTH,
        _PROJECTION_WIDTH,
        _PAIR_WIDTH,
        launcher.DType.BFLOAT16,
        True,
        True,
        False,
    )


@torch.library.custom_op(
    "cuequivariance::trimul_cutedsl_tail_projection",
    mutates_args=(),
    device_types="cuda",
)
def _projection(
    x: torch.Tensor,
    gate_weight: torch.Tensor,
    value_weight: torch.Tensor,
    gate_bias: torch.Tensor,
    value_bias: torch.Tensor,
) -> torch.Tensor:
    if torch.is_grad_enabled():
        raise RuntimeError("trimul_cutedsl_tail_projection is no-grad only")
    _require_bfloat16(x, gate_weight, value_weight, gate_bias, value_bias)
    # Shapes, strides, pointer alignment, devices and the SM90 image are
    # validated by the C++ launcher.
    x, gate_weight, value_weight, gate_bias, value_bias = map(
        _aligned_operand, (x, gate_weight, value_weight, gate_bias, value_bias)
    )
    x_2d = x.view(-1, _PAIR_WIDTH)
    rows = x_2d.shape[0]
    padded_rows = -(-rows // _OUTPUT_ALIGNMENT_ELEMENTS) * _OUTPUT_ALIGNMENT_ELEMENTS
    storage = torch.empty(
        (_PROJECTION_WIDTH, padded_rows), dtype=x.dtype, device=x.device
    )

    launcher = _library().dual_gemm_x_x
    params = launcher.LaunchParams()
    params.x = _tensor2(x_2d)
    params.w0 = _tensor2(gate_weight)
    params.w1 = _tensor2(value_weight)
    params.bias0 = _tensor1(gate_bias)
    params.bias1 = _tensor1(value_bias)
    params.output = _tensor2(storage[:, :rows].T, dynamic_stride_dim=1)
    params.i_dim = x.shape[2]
    params.stream = torch.cuda.current_stream(x.device).cuda_stream
    with torch.cuda.device(x.device):
        launcher.launch(_projection_config(), params)
    return storage[:, :rows].view(_PROJECTION_WIDTH, *x.shape[:-1])


@torch.library.register_fake("cuequivariance::trimul_cutedsl_tail_projection")
def _projection_fake(
    x: torch.Tensor,
    gate_weight: torch.Tensor,
    value_weight: torch.Tensor,
    gate_bias: torch.Tensor,
    value_bias: torch.Tensor,
) -> torch.Tensor:
    rows = x.shape[0] * x.shape[1] * x.shape[2]
    padded_rows = -(-rows // _OUTPUT_ALIGNMENT_ELEMENTS) * _OUTPUT_ALIGNMENT_ELEMENTS
    return torch.empty_strided(
        (_PROJECTION_WIDTH, *x.shape[:-1]),
        (padded_rows, x.shape[1] * x.shape[2], x.shape[2], 1),
        dtype=x.dtype,
        device=x.device,
    )


def trimul_cutedsl_tail_projection(
    x: torch.Tensor,
    gate_weight: torch.Tensor,
    value_weight: torch.Tensor,
    gate_bias: torch.Tensor,
    value_bias: torch.Tensor,
) -> torch.Tensor:
    """Gate/value projection of ``x`` as feature-major ``[512, B, S, S]``.

    Direct callers must pass contiguous BF16 operands on one SM90 device with
    ``x`` of shape ``[B, S, S, 384]``; anything else raises instead of launching.
    """
    return torch.ops.cuequivariance.trimul_cutedsl_tail_projection(
        x, gate_weight, value_weight, gate_bias, value_bias
    )


__all__ = ["cell_supported", "trimul_cutedsl_tail_projection"]
