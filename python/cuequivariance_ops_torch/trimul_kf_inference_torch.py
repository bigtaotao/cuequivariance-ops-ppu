# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: LicenseRef-NvidiaProprietary
#
# NVIDIA CORPORATION, its affiliates and licensors retain all intellectual
# property and proprietary rights in and to this material, related
# documentation and any modifications thereto. Any use, reproduction,
# disclosure or distribution of this material and related documentation
# without an express license agreement from NVIDIA CORPORATION or
# its affiliates is strictly prohibited.

"""Persistent SM90 no-grad TriMul input projection (WGMMA dual GEMM).

``out = sigmoid(x @ Wg^T + bg) * (x @ Wv^T + bv) * mask`` for ``x`` of shape
``[..., C]`` flattened to ``M`` rows (a pair ``[B, S, S, C]`` or its flat
``[B*S*S, C]`` rows), returned feature-major as ``a = out[0:256]`` and
``b = out[256:512]`` of shape ``[256, ...]``. The epilogue is FP32 with a
single BF16 rounding; the mask multiplies the rounded product exactly as the
reference formula does. ``M`` must be a whole number of 128-row producer
tiles: the dispatcher pads a cell whose row count is not (:func:`padded_rows`)
with zero rows and a zero mask, so the pad rows' projections are exactly zero.
Inference only: no autograd formula is registered.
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

_HIDDEN = 256
_TILE_ROWS = 128
# The persistent grid launches one CTA per SM and pays a fixed per-call
# dispatch cost, so a cell must cover this many 128-row tiles per SM before
# the route saves more than its dispatch costs. Measured on H200 at 1500 MHz
# against the compiled reference (complete op, fresh process per arm): a
# single-sample pair wins from three tiles per SM (B1/S240, 57,600 rows on
# 132 SMs, 1.08x; B1/S256 1.15x), a batched pair only from six (B28/S64,
# B12/S96 and B8/S128 at 1.02-1.08x; B16/S64 and B4/S128 at four tiles per
# SM lose 5-7 % because the reference is cheaper per row on many small pair
# matrices). The floor is shared with the dynamic owner (row_floor).
_BREAKEVEN_TILES_SINGLE = 3
_BREAKEVEN_TILES_BATCHED = 6


@lru_cache(maxsize=8)
@torch.compiler.assume_constant_result
def _sm_count(device_index: int) -> int:
    return int(torch.cuda.get_device_properties(device_index).multi_processor_count)


def row_floor(batch: int, device_index: int) -> int:
    """Rows a cell must cover before either SM90 projection owner beats the reference.

    ``(3 if B == 1 else 6) * SMs * 128``: 50,688 / 101,376 rows on 132 SMs.
    """
    tiles = _BREAKEVEN_TILES_SINGLE if batch == 1 else _BREAKEVEN_TILES_BATCHED
    return tiles * _sm_count(device_index) * _TILE_ROWS


def padded_rows(rows: int) -> int:
    """``rows`` rounded up to a whole number of 128-row producer tiles.

    The dispatcher hands the kernel ``padded_rows(B*S*S)`` rows: the pair's
    rows followed by at most 127 zero rows under a zero mask. Equal to ``rows``
    on a 128-aligned cell.
    """
    return -(-rows // _TILE_ROWS) * _TILE_ROWS


def cell_supported(batch: int, sequence: int, device_index: int) -> bool:
    """Closed-form admission of one square pair cell to the persistent owner.

    ``rows = B*S*S`` clears the dispatch break-even of the device:
    ``rows >= row_floor(B)`` on any row alignment (on 132 SMs: B1 from S226,
    B3 from S184, B4 from S160, B16 from S80, B28 from S64; no batch ceiling).
    A cell whose rows are not a multiple of 128 is padded to the next tile by
    the dispatcher (:func:`padded_rows`); the pad is at most 127 rows, below
    0.25 % of the row floor. Shape half only; the caller owns the domain,
    dtype, layout, mode and extension checks.
    """
    return batch * sequence * sequence >= row_floor(batch, device_index)


@torch.library.custom_op(
    "cuequivariance::trimul_kf_inference_projection",
    mutates_args=(),
    device_types="cuda",
)
def _projection(
    x: torch.Tensor,
    gate_weight: torch.Tensor,
    value_weight: torch.Tensor,
    gate_bias: torch.Tensor,
    value_bias: torch.Tensor,
    mask: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    if torch.is_grad_enabled():
        raise RuntimeError("trimul_kf_inference_projection is no-grad only")
    _require_bfloat16(x, gate_weight, value_weight, gate_bias, value_bias, mask)
    # Shapes, row alignment, pointer alignment and devices are checked by the
    # C++ binding; the kernel itself rejects any device other than CC 9.0.
    x, gate_weight, value_weight, gate_bias, value_bias, mask = map(
        _aligned_operand, (x, gate_weight, value_weight, gate_bias, value_bias, mask)
    )
    a = torch.empty((_HIDDEN, *x.shape[:-1]), dtype=x.dtype, device=x.device)
    b = torch.empty_like(a)
    with torch.cuda.device(x.device):
        _library().kf_inference_projection.launch_no_logits(
            _tensor2(x.view(-1, x.shape[-1])),
            _tensor2(gate_weight),
            _tensor2(value_weight),
            _tensor1(gate_bias),
            _tensor1(value_bias),
            _tensor1(mask.view(-1)),
            _tensor2(a.flatten(1)),
            _tensor2(b.flatten(1)),
            torch.cuda.current_stream(x.device).cuda_stream,
        )
    return a, b


@torch.library.register_fake("cuequivariance::trimul_kf_inference_projection")
def _projection_fake(
    x: torch.Tensor,
    gate_weight: torch.Tensor,
    value_weight: torch.Tensor,
    gate_bias: torch.Tensor,
    value_bias: torch.Tensor,
    mask: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    a = torch.empty((_HIDDEN, *x.shape[:-1]), dtype=x.dtype, device=x.device)
    return a, torch.empty_like(a)


def trimul_kf_inference_projection(
    x: torch.Tensor,
    gate_weight: torch.Tensor,
    value_weight: torch.Tensor,
    gate_bias: torch.Tensor,
    value_bias: torch.Tensor,
    mask: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Gate/value projection of ``x`` as feature-major ``[256, ...]`` halves.

    Direct callers must pass contiguous BF16 operands on one SM90 device with
    ``x`` ``[..., C]`` and ``mask`` ``[...]`` of ``M`` rows, ``M % 128 == 0``;
    anything else raises instead of launching.
    """
    return torch.ops.cuequivariance.trimul_kf_inference_projection(
        x, gate_weight, value_weight, gate_bias, value_bias, mask
    )


__all__ = [
    "cell_supported",
    "padded_rows",
    "row_floor",
    "trimul_kf_inference_projection",
]
