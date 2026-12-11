# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: LicenseRef-NvidiaProprietary
#
# NVIDIA CORPORATION, its affiliates and licensors retain all intellectual
# property and proprietary rights in and to this material, related
# documentation and any modifications thereto. Any use, reproduction,
# disclosure or distribution of this material and related documentation
# without an express license agreement from NVIDIA CORPORATION or
# its affiliates is strictly prohibited.

"""SM90 no-grad TriMul output tail: one asymmetric dual GEMM (CuTeDSL CUBIN).

``out = sigmoid(x0 @ gate_weight.T + gate_bias) * (x1 @ update_weight.T + update_bias)``
with ``x0`` the LayerNorm-1 pair activation ``[..., 384]`` and ``x1`` the
LayerNorm-2 contraction ``[..., 256]`` over the same rows (a pair
``[B, S, S, .]`` or its flat, tile-padded ``[M, .]`` rows). Both projections, both biases, the
sigmoid and the product stay in FP32 and are stored to BF16 once, replacing the
two BF16 GEMMs and the BF16 sigmoid/product of the compiler-visible two-linear
tail. Inference only: no autograd formula is registered.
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

_PAIR_WIDTH = 384
_HIDDEN = 256
_TILE_ROWS = 128
# Measured H200 floor of the win region (1500 MHz, fresh process per arm):
# B4/S128 and B1/S256 (2**16 rows) lose to the two-linear tail; B8/S128,
# B2/S256 and B1/S384 (2**17 <= rows < 2**18) win 1.10-1.12x over the
# two-linear tail at the complete operator (1.07-1.09x over the BioIR MR229
# node that led those cells before) and 1.044-1.069x at the RFD4 inference
# trunk step; B1/S512 (2**18 rows) and every larger admitted cell wins
# 1.04-1.08x at the trunk step. The alignment condition is on rows, not on
# S: the kernel is row-flat (i_dim unused) and 128-row-aligned cells with
# S % 128 != 0 (B64-B2048/S64, B32/S96, B8-B16/S192, B4/S320) measured
# 1.39-1.42x vs the reference against 1.09-1.25x without the tail. The kernel
# consumes whole 128-row tiles; the dispatcher pads the rows of an unaligned
# cell to the next tile (at most 127 rows) and slices the pad off the output.
_MIN_ROWS = 1 << 17


def cell_supported(batch: int, sequence: int) -> bool:
    """Closed-form admission of one square pair cell to the fused output tail.

    ``rows >= 2**17`` with ``rows = B*S*S``, on any row alignment (the
    dispatcher pads unaligned rows to the next 128-row tile). Shape half only;
    the caller owns the domain, dtype, layout, mode and extension checks.
    """
    return batch * sequence * sequence >= _MIN_ROWS


@lru_cache(maxsize=1)
def _tail_config():
    """The one embedded image: SM90, K0=384, K1=256, N=384, BF16, bias."""
    launcher = _library().dual_gemm_x0_x1
    return launcher.make_kernel_config(
        90,
        _PAIR_WIDTH,
        _PAIR_WIDTH,
        _PAIR_WIDTH,
        launcher.DType.BFLOAT16,
        True,
        K1=_HIDDEN,
    )


@torch.library.custom_op(
    "cuequivariance::trimul_cutedsl_x0x1_output_tail",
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
    if torch.is_grad_enabled():
        raise RuntimeError("trimul_cutedsl_x0x1_output_tail is no-grad only")
    _require_bfloat16(x0, x1, gate_weight, update_weight, gate_bias, update_bias)
    # Shapes, strides, pointer alignment, devices and the SM90 image are
    # validated by the C++ launcher.
    x0, x1, gate_weight, update_weight, gate_bias, update_bias = map(
        _aligned_operand, (x0, x1, gate_weight, update_weight, gate_bias, update_bias)
    )
    rows = x0[..., 0].numel()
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


@torch.library.register_fake("cuequivariance::trimul_cutedsl_x0x1_output_tail")
def _output_tail_fake(
    x0: torch.Tensor,
    x1: torch.Tensor,
    gate_weight: torch.Tensor,
    update_weight: torch.Tensor,
    gate_bias: torch.Tensor,
    update_bias: torch.Tensor,
) -> torch.Tensor:
    return x0.new_empty(x0.shape)


def trimul_cutedsl_x0x1_output_tail(
    x0: torch.Tensor,
    x1: torch.Tensor,
    gate_weight: torch.Tensor,
    update_weight: torch.Tensor,
    gate_bias: torch.Tensor,
    update_bias: torch.Tensor,
) -> torch.Tensor:
    """Fused output tail ``sigmoid(x0 Wg^T + bg) * (x1 Wu^T + bu)`` in BF16.

    Direct callers must pass contiguous BF16 operands on one SM90 device with
    ``x0`` ``[..., 384]`` and ``x1`` ``[..., 256]`` over the same rows, a
    multiple of 128; anything else raises instead of launching.
    """
    return torch.ops.cuequivariance.trimul_cutedsl_x0x1_output_tail(
        x0, x1, gate_weight, update_weight, gate_bias, update_bias
    )


__all__ = ["cell_supported", "trimul_cutedsl_x0x1_output_tail"]
