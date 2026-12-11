# SPDX-FileCopyrightText: Copyright (c) 2024 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: LicenseRef-NvidiaProprietary
#
# NVIDIA CORPORATION, its affiliates and licensors retain all intellectual
# property and proprietary rights in and to this material, related
# documentation and any modifications thereto. Any use, reproduction,
# disclosure or distribution of this material and related documentation
# without an express license agreement from NVIDIA CORPORATION or
# its affiliates is strictly prohibited.

"""Fused direction join, LayerNorm, and sigmoid gate for Pairformer."""

import triton
import triton.language as tl


@triton.jit
def pairformer_join_norm_gate_kernel(
    incoming,
    outgoing,
    gate_logits,
    weight,
    bias,
    output,
    rows,
    D: tl.constexpr,
    EPS: tl.constexpr,
    BLOCK_ROWS: tl.constexpr,
    TILE_D: tl.constexpr,
):
    """Join ``[D,B,I,J]`` directions and emit gated ``[B,I,J,D]`` rows."""

    row = tl.program_id(0) * BLOCK_ROWS + tl.arange(0, BLOCK_ROWS)
    lane_d = tl.arange(0, TILE_D)
    valid_row = row < rows

    partial_sum = tl.zeros((BLOCK_ROWS, TILE_D), tl.float32)
    partial_square = tl.zeros((BLOCK_ROWS, TILE_D), tl.float32)
    for d0 in range(0, D, TILE_D):
        d = d0 + lane_d
        valid = valid_row[:, None] & (d[None, :] < D)
        incoming_value = tl.load(
            incoming + d[None, :] * rows + row[:, None],
            mask=valid,
            other=0.0,
        ).to(tl.float32)
        outgoing_value = tl.load(
            outgoing + d[None, :] * rows + row[:, None],
            mask=valid,
            other=0.0,
        ).to(tl.float32)
        joined = incoming_value + outgoing_value
        partial_sum += joined
        partial_square += joined * joined

    mean = tl.sum(partial_sum, axis=1) * (1.0 / D)
    second_moment = tl.sum(partial_square, axis=1) * (1.0 / D)
    variance = tl.maximum(second_moment - mean * mean, 0.0)
    rstd = tl.rsqrt(variance + EPS)

    for d0 in range(0, D, TILE_D):
        d = d0 + lane_d
        valid = valid_row[:, None] & (d[None, :] < D)
        incoming_value = tl.load(
            incoming + d[None, :] * rows + row[:, None],
            mask=valid,
            other=0.0,
        ).to(tl.float32)
        outgoing_value = tl.load(
            outgoing + d[None, :] * rows + row[:, None],
            mask=valid,
            other=0.0,
        ).to(tl.float32)
        joined = incoming_value + outgoing_value
        affine_weight = tl.load(weight + d, mask=d < D, other=1.0).to(tl.float32)
        affine_bias = tl.load(bias + d, mask=d < D, other=0.0).to(tl.float32)
        gate_logit = tl.load(
            gate_logits + row[:, None] * D + d[None, :],
            mask=valid,
            other=0.0,
        ).to(tl.float32)
        value = (
            (joined - mean[:, None]) * rstd[:, None] * affine_weight[None, :]
            + affine_bias[None, :]
        ) * tl.sigmoid(gate_logit)
        tl.store(
            output + row[:, None] * D + d[None, :],
            value,
            mask=valid,
        )
