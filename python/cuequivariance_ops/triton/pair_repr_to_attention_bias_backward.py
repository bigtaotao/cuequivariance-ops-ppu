# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: LicenseRef-NvidiaProprietary
#
# NVIDIA CORPORATION, its affiliates and licensors retain all intellectual
# property and proprietary rights in and to this material, related
# documentation and any modifications thereto. Any use, reproduction,
# disclosure or distribution of this material and related documentation
# without an express license agreement from NVIDIA CORPORATION or
# its affiliates is strictly prohibited.

"""Triton kernels for optimized pair-projection backward routes."""

import triton
import triton.language as tl


@triton.jit
def pair_repr_to_attention_bias_recompute_backward_partial_kernel(
    grad_projection_ptr,
    z_ptr,
    weight_ptr,
    ln_weight_ptr,
    ln_bias_ptr,
    grad_z_ptr,
    partial_weight_ptr,
    partial_ln_weight_ptr,
    partial_ln_bias_ptr,
    partial_proj_bias_ptr,
    TOTAL_ROWS: tl.constexpr,
    ROW_PLANE: tl.constexpr,
    NUM_HEADS: tl.constexpr,
    BLOCK_HEADS: tl.constexpr,
    DIM_Z: tl.constexpr,
    BLOCK_Z: tl.constexpr,
    ROWS_PER_PROGRAM: tl.constexpr,
    BLOCK_ROWS: tl.constexpr,
    EPS: tl.constexpr,
    HAS_PROJ_BIAS: tl.constexpr,
    INPUT_PRECISION: tl.constexpr,
):
    """Build H100 recompute-route pair/LN gradient partials.

    This first H100 backward stage recomputes the pair LayerNorm and produces
    dZ plus partial projection, LayerNorm, and optional-bias gradients.
    """
    program = tl.program_id(0)
    offs_z = tl.arange(0, BLOCK_Z)
    offs_head = tl.arange(0, BLOCK_HEADS)
    mask_z = offs_z < DIM_Z
    mask_head = offs_head < NUM_HEADS
    gamma = tl.load(ln_weight_ptr + offs_z, mask=mask_z, other=0.0).to(tl.float32)
    beta = tl.load(ln_bias_ptr + offs_z, mask=mask_z, other=0.0).to(tl.float32)
    weight = tl.load(
        weight_ptr + offs_head[:, None] * DIM_Z + offs_z[None, :],
        mask=mask_head[:, None] & mask_z[None, :],
        other=0.0,
    ).to(tl.float32)
    partial_weight = tl.zeros((BLOCK_HEADS, BLOCK_Z), tl.float32)
    partial_ln_weight = tl.zeros((BLOCK_Z,), tl.float32)
    partial_ln_bias = tl.zeros((BLOCK_Z,), tl.float32)
    if HAS_PROJ_BIAS:
        partial_proj_bias = tl.zeros((BLOCK_HEADS,), tl.float32)
    row_base = program * ROWS_PER_PROGRAM

    for row_offset in range(0, ROWS_PER_PROGRAM, BLOCK_ROWS):
        rows = row_base + row_offset + tl.arange(0, BLOCK_ROWS)
        mask_row = rows < TOTAL_ROWS
        values = tl.load(
            z_ptr + rows[:, None] * DIM_Z + offs_z[None, :],
            mask=mask_row[:, None] & mask_z[None, :],
            other=0.0,
        ).to(tl.float32)
        mean = tl.sum(values, axis=1) / DIM_Z
        centered = tl.where(mask_z[None, :], values - mean[:, None], 0.0)
        variance = tl.sum(centered * centered, axis=1) / DIM_Z
        rstd = tl.rsqrt(variance + EPS)
        normalized = centered * rstd[:, None]
        affine = normalized * gamma[None, :] + beta[None, :]

        batch = rows // ROW_PLANE
        row_in_batch = rows - batch * ROW_PLANE
        grad_projection = tl.load(
            grad_projection_ptr
            + batch[:, None] * NUM_HEADS * ROW_PLANE
            + offs_head[None, :] * ROW_PLANE
            + row_in_batch[:, None],
            mask=mask_row[:, None] & mask_head[None, :],
            other=0.0,
        ).to(tl.float32)
        # Preserve FP32 dot inputs while following the caller's matmul policy.
        grad_affine = tl.dot(
            grad_projection,
            weight,
            out_dtype=tl.float32,
            input_precision=INPUT_PRECISION,
        )
        grad_normalized = grad_affine * gamma[None, :]
        sum_grad = tl.sum(grad_normalized, axis=1)
        sum_grad_norm = tl.sum(grad_normalized * normalized, axis=1)
        grad_z = (
            grad_normalized
            - (sum_grad[:, None] + normalized * sum_grad_norm[:, None]) / DIM_Z
        ) * rstd[:, None]
        tl.store(
            grad_z_ptr + rows[:, None] * DIM_Z + offs_z[None, :],
            grad_z,
            mask=mask_row[:, None] & mask_z[None, :],
        )

        partial_weight += tl.dot(
            tl.trans(grad_projection),
            affine,
            out_dtype=tl.float32,
            input_precision=INPUT_PRECISION,
        )
        partial_ln_weight += tl.sum(grad_affine * normalized, axis=0)
        partial_ln_bias += tl.sum(grad_affine, axis=0)
        if HAS_PROJ_BIAS:
            partial_proj_bias += tl.sum(grad_projection, axis=0)

    tl.store(
        partial_weight_ptr
        + (program * NUM_HEADS + offs_head[:, None]) * DIM_Z
        + offs_z[None, :],
        partial_weight,
        mask=mask_head[:, None] & mask_z[None, :],
    )
    tl.store(
        partial_ln_weight_ptr + program * DIM_Z + offs_z,
        partial_ln_weight,
        mask=mask_z,
    )
    tl.store(
        partial_ln_bias_ptr + program * DIM_Z + offs_z,
        partial_ln_bias,
        mask=mask_z,
    )
    if HAS_PROJ_BIAS:
        tl.store(
            partial_proj_bias_ptr + program * NUM_HEADS + offs_head,
            partial_proj_bias,
            mask=mask_head,
        )


@triton.jit
def pair_repr_to_attention_bias_recompute_backward_reduce_kernel(
    partial_weight_ptr,
    partial_ln_weight_ptr,
    partial_ln_bias_ptr,
    partial_proj_bias_ptr,
    grad_weight_ptr,
    grad_ln_weight_ptr,
    grad_ln_bias_ptr,
    grad_proj_bias_ptr,
    NUM_PROGRAMS: tl.constexpr,
    NUM_HEADS: tl.constexpr,
    DIM_Z: tl.constexpr,
    BLOCK_Z: tl.constexpr,
    HAS_PROJ_BIAS: tl.constexpr,
):
    """Finish the H100 recompute-route projection and LayerNorm gradients."""
    head = tl.program_id(0)
    offs_z = tl.arange(0, BLOCK_Z)
    mask_z = offs_z < DIM_Z
    grad_weight = tl.zeros((BLOCK_Z,), tl.float32)
    grad_ln_weight = tl.zeros((BLOCK_Z,), tl.float32)
    grad_ln_bias = tl.zeros((BLOCK_Z,), tl.float32)
    if HAS_PROJ_BIAS:
        grad_proj_bias = tl.zeros((), tl.float32)
    for program in range(0, NUM_PROGRAMS):
        grad_weight += tl.load(
            partial_weight_ptr + (program * NUM_HEADS + head) * DIM_Z + offs_z,
            mask=mask_z,
            other=0.0,
        )
        if HAS_PROJ_BIAS:
            grad_proj_bias += tl.load(
                partial_proj_bias_ptr + program * NUM_HEADS + head
            )
        if head == 0:
            grad_ln_weight += tl.load(
                partial_ln_weight_ptr + program * DIM_Z + offs_z,
                mask=mask_z,
                other=0.0,
            )
            grad_ln_bias += tl.load(
                partial_ln_bias_ptr + program * DIM_Z + offs_z,
                mask=mask_z,
                other=0.0,
            )
    tl.store(grad_weight_ptr + head * DIM_Z + offs_z, grad_weight, mask=mask_z)
    if HAS_PROJ_BIAS:
        tl.store(grad_proj_bias_ptr + head, grad_proj_bias)
    if head == 0:
        tl.store(grad_ln_weight_ptr + offs_z, grad_ln_weight, mask=mask_z)
        tl.store(grad_ln_bias_ptr + offs_z, grad_ln_bias, mask=mask_z)


@triton.jit
def pair_repr_to_attention_bias_layer_norm_projection_backward_fused_kernel(
    z_ptr,
    grad_projection_ptr,
    mean_ptr,
    rstd_ptr,
    layer_norm_weight_ptr,
    layer_norm_bias_ptr,
    projection_weight_ptr,
    grad_z_ptr,
    partial_projection_weight_ptr,
    partial_projection_bias_ptr,
    partial_layer_norm_weight_ptr,
    partial_layer_norm_bias_ptr,
    rows,
    num_heads,
    pair_dim,
    HAS_PROJECTION_BIAS: tl.constexpr,
    BLOCK_ROWS: tl.constexpr,
    BLOCK_PAIR_DIM: tl.constexpr,
    BLOCK_HEADS: tl.constexpr,
    INPUT_PRECISION: tl.constexpr,
):
    """Run the Blackwell fused pair LayerNorm/projection backward route.

    Unlike the H100 recompute pair above, this kernel consumes the forward-saved
    mean and reciprocal standard deviation while accumulating per-program partials.
    """
    program = tl.program_id(0)
    num_programs = tl.num_programs(0)

    pair_offsets = tl.arange(0, BLOCK_PAIR_DIM)
    head_offsets = tl.arange(0, BLOCK_HEADS)
    pair_mask = pair_offsets < pair_dim
    head_mask = head_offsets < num_heads

    layer_norm_weight = tl.load(
        layer_norm_weight_ptr + pair_offsets, mask=pair_mask, other=0.0
    ).to(tl.float32)
    layer_norm_bias = tl.load(
        layer_norm_bias_ptr + pair_offsets, mask=pair_mask, other=0.0
    ).to(tl.float32)
    projection_weight = tl.load(
        projection_weight_ptr
        + head_offsets[:, None] * pair_dim
        + pair_offsets[None, :],
        mask=head_mask[:, None] & pair_mask[None, :],
        other=0.0,
    ).to(tl.float32)

    projection_weight_grad = tl.zeros([BLOCK_HEADS, BLOCK_PAIR_DIM], tl.float32)
    layer_norm_weight_grad = tl.zeros([BLOCK_PAIR_DIM], tl.float32)
    layer_norm_bias_grad = tl.zeros([BLOCK_PAIR_DIM], tl.float32)
    projection_bias_grad = tl.zeros([BLOCK_HEADS], tl.float32)

    row_tile_count = tl.cdiv(rows, BLOCK_ROWS)
    inverse_pair_dim = 1.0 / pair_dim
    for tile in range(program, row_tile_count, num_programs):
        row_offsets = tile * BLOCK_ROWS + tl.arange(0, BLOCK_ROWS)
        row_mask = row_offsets < rows
        z = tl.load(
            z_ptr + row_offsets[:, None] * pair_dim + pair_offsets[None, :],
            mask=row_mask[:, None] & pair_mask[None, :],
            other=0.0,
        ).to(tl.float32)
        mean = tl.load(mean_ptr + row_offsets, mask=row_mask, other=0.0).to(tl.float32)
        rstd = tl.load(rstd_ptr + row_offsets, mask=row_mask, other=0.0).to(tl.float32)
        grad_projection = tl.load(
            grad_projection_ptr
            + row_offsets[:, None] * num_heads
            + head_offsets[None, :],
            mask=row_mask[:, None] & head_mask[None, :],
            other=0.0,
        )

        normalized = (z - mean[:, None]) * rstd[:, None]
        normalized_affine = (
            normalized * layer_norm_weight[None, :] + layer_norm_bias[None, :]
        )
        grad_affine = tl.dot(
            grad_projection.to(tl.float32),
            projection_weight,
            input_precision=INPUT_PRECISION,
        )

        layer_norm_weight_grad += tl.sum(grad_affine * normalized, axis=0)
        layer_norm_bias_grad += tl.sum(grad_affine, axis=0)

        grad_normalized = grad_affine * layer_norm_weight[None, :]
        correction_1 = tl.sum(grad_normalized, axis=1) * inverse_pair_dim
        correction_2 = tl.sum(grad_normalized * normalized, axis=1) * inverse_pair_dim
        grad_z = rstd[:, None] * (
            grad_normalized - correction_1[:, None] - normalized * correction_2[:, None]
        )
        tl.store(
            grad_z_ptr + row_offsets[:, None] * pair_dim + pair_offsets[None, :],
            grad_z,
            mask=row_mask[:, None] & pair_mask[None, :],
        )

        projection_weight_grad += tl.dot(
            tl.trans(grad_projection.to(tl.float32)),
            normalized_affine,
            input_precision=INPUT_PRECISION,
        )
        if HAS_PROJECTION_BIAS:
            projection_bias_grad += tl.sum(grad_projection.to(tl.float32), axis=0)

    tl.store(
        partial_projection_weight_ptr
        + program * (num_heads * pair_dim)
        + head_offsets[:, None] * pair_dim
        + pair_offsets[None, :],
        projection_weight_grad,
        mask=head_mask[:, None] & pair_mask[None, :],
    )
    tl.store(
        partial_layer_norm_weight_ptr + program * pair_dim + pair_offsets,
        layer_norm_weight_grad,
        mask=pair_mask,
    )
    tl.store(
        partial_layer_norm_bias_ptr + program * pair_dim + pair_offsets,
        layer_norm_bias_grad,
        mask=pair_mask,
    )
    if HAS_PROJECTION_BIAS:
        tl.store(
            partial_projection_bias_ptr + program * num_heads + head_offsets,
            projection_bias_grad,
            mask=head_mask,
        )
