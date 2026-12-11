# SPDX-FileCopyrightText: Copyright (c) 2024 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: LicenseRef-NvidiaProprietary
#
# NVIDIA CORPORATION, its affiliates and licensors retain all intellectual
# property and proprietary rights in and to this material, related
# documentation and any modifications thereto. Any use, reproduction,
# disclosure or distribution of this material and related documentation
# without an express license agreement from NVIDIA CORPORATION or
# its affiliates is strictly prohibited.

"""Triton kernels for attention pair-bias projection."""

import triton
import triton.language as tl


@triton.jit
def _pair_repr_to_attention_bias_prepare_affine_weights_kernel(
    w_proj_z_ptr,
    w_ln_ptr,
    b_ln_ptr,
    prepared_weight_ptr,
    gamma_weight_sum_ptr,
    beta_weight_sum_ptr,
    NUM_HEADS: tl.constexpr,
    PREPARED_HEADS: tl.constexpr,
    DIM_Z: tl.constexpr,
    BLOCK_Z: tl.constexpr,
):
    """Precompute affine projection terms reused by every pair row."""
    offs_z = tl.arange(0, BLOCK_Z)
    offs_head = tl.arange(0, PREPARED_HEADS)
    mask_z = offs_z < DIM_Z
    mask_head = offs_head < NUM_HEADS
    weights = tl.load(
        w_proj_z_ptr + offs_head[None, :] * DIM_Z + offs_z[:, None],
        mask=mask_z[:, None] & mask_head[None, :],
        other=0.0,
    ).to(tl.float32)
    gamma = tl.load(w_ln_ptr + offs_z, mask=mask_z, other=0.0).to(tl.float32)
    beta = tl.load(b_ln_ptr + offs_z, mask=mask_z, other=0.0).to(tl.float32)
    scaled_weights = weights * gamma[:, None]
    tl.store(
        prepared_weight_ptr + offs_z[:, None] * PREPARED_HEADS + offs_head[None, :],
        scaled_weights,
        mask=mask_z[:, None] & mask_head[None, :],
    )
    tl.store(
        gamma_weight_sum_ptr + offs_head,
        tl.sum(scaled_weights, axis=0),
        mask=mask_head,
    )
    tl.store(
        beta_weight_sum_ptr + offs_head,
        tl.sum(weights * beta[:, None], axis=0),
        mask=mask_head,
    )


@triton.jit
def pair_repr_to_attention_bias_fused_forward_kernel(
    z_ptr,
    mask_ptr,
    w_proj_z_ptr,
    b_proj_z_ptr,
    w_ln_ptr,
    b_ln_ptr,
    gamma_weight_sum_ptr,
    beta_weight_sum_ptr,
    U,
    V,
    multiplicity,
    out_mask_ptr,
    z_proj_ptr,
    TILE_V: tl.constexpr,
    TILE_K: tl.constexpr,
    NUM_HEADS: tl.constexpr,
    NUM_HEADS_PER_BLK: tl.constexpr,
    PREPARED_HEADS: tl.constexpr,
    DIM_Z: tl.constexpr,
    INF: tl.constexpr,
    EPS: tl.constexpr,
    HAS_LN_WEIGHT: tl.constexpr,
    HAS_LN_BIAS: tl.constexpr,
    HAS_PROJ_BIAS: tl.constexpr,
    MASK_WITH_MULTIPLICITY: tl.constexpr,
    CACHE_Z_PROJ: tl.constexpr,
    INPUT_PRECISION: tl.constexpr,
    USE_PREPARED_WEIGHTS: tl.constexpr,
    NEEDS_INT64: tl.constexpr = True,
):
    """Fuse pair LayerNorm, linear projection, and padding-mask application.

    Each pair row is normalized over ``DIM_Z``, projected to ``NUM_HEADS``,
    and then receives ``(1 - mask) * -INF``. During measured compiled
    inference, ``USE_PREPARED_WEIGHTS`` algebraically folds the LayerNorm
    affine terms into the projection weights; it does not change those steps.
    """
    pid_v = tl.program_id(0)
    pid_u = tl.program_id(1)
    if NEEDS_INT64:
        pid_v = tl.cast(pid_v, tl.int64)
        pid_u = tl.cast(pid_u, tl.int64)
        U = tl.cast(U, tl.int64)
        V = tl.cast(V, tl.int64)

    head_batch_idx = tl.program_id(2)
    num_head_blks = tl.cdiv(NUM_HEADS, NUM_HEADS_PER_BLK)
    batch_idx = head_batch_idx // num_head_blks
    head_idx = head_batch_idx % num_head_blks
    offs_v = pid_v * TILE_V + tl.arange(0, TILE_V)
    offs_k = tl.arange(0, TILE_K)
    offs_head = head_idx * NUM_HEADS_PER_BLK + tl.arange(0, NUM_HEADS_PER_BLK)
    mask_v = offs_v < V
    mask_head = offs_head < NUM_HEADS
    stride_vz = V * DIM_Z
    stride_uv = U * V
    stride_uvz = U * stride_vz

    row_ptrs = z_ptr + batch_idx * stride_uvz + pid_u * stride_vz + offs_v * DIM_Z
    z_ptrs = row_ptrs[:, None] + offs_k[None, :]
    if USE_PREPARED_WEIGHTS:
        weight_ptrs = (
            w_proj_z_ptr + offs_k[:, None] * PREPARED_HEADS + offs_head[None, :]
        )
    else:
        weight_ptrs = w_proj_z_ptr + offs_head[None, :] * DIM_Z + offs_k[:, None]
        w_ln_ptrs = w_ln_ptr + offs_k
        b_ln_ptrs = b_ln_ptr + offs_k

    anchor = tl.load(row_ptrs, mask=mask_v, other=0.0).to(tl.float32)
    centered_sum = tl.zeros((TILE_V,), tl.float32)
    centered_sum_sq = tl.zeros((TILE_V,), tl.float32)
    acc = tl.zeros((TILE_V, NUM_HEADS_PER_BLK), tl.float32)
    if USE_PREPARED_WEIGHTS:
        gamma_weight_sum = tl.load(
            gamma_weight_sum_ptr + offs_head, mask=mask_head, other=0.0
        ).to(tl.float32)
        beta_weight_sum = tl.load(
            beta_weight_sum_ptr + offs_head, mask=mask_head, other=0.0
        ).to(tl.float32)
    else:
        gamma_weight_sum = tl.zeros((NUM_HEADS_PER_BLK,), tl.float32)
        beta_weight_sum = tl.zeros((NUM_HEADS_PER_BLK,), tl.float32)

    for tile in range(0, tl.cdiv(DIM_Z, TILE_K)):
        mask_k = offs_k < DIM_Z - tile * TILE_K
        if USE_PREPARED_WEIGHTS:
            values = tl.load(
                z_ptrs,
                mask=mask_v[:, None] & mask_k[None, :],
                other=0.0,
                eviction_policy="evict_first",
            ).to(tl.float32)
            scaled_weights = tl.load(
                weight_ptrs,
                mask=mask_k[:, None] & mask_head[None, :],
                other=0.0,
                eviction_policy="evict_last",
            ).to(tl.float32)
        else:
            values = tl.load(
                z_ptrs,
                mask=mask_v[:, None] & mask_k[None, :],
                other=0.0,
            ).to(tl.float32)
            weights = tl.load(
                weight_ptrs,
                mask=mask_k[:, None] & mask_head[None, :],
                other=0.0,
            ).to(tl.float32)
            if HAS_LN_WEIGHT:
                gamma = tl.load(w_ln_ptrs, mask=mask_k, other=0.0).to(tl.float32)
                scaled_weights = weights * gamma[:, None]
            else:
                scaled_weights = weights
            gamma_weight_sum += tl.sum(scaled_weights, axis=0)
            if HAS_LN_BIAS:
                beta = tl.load(b_ln_ptrs, mask=mask_k, other=0.0).to(tl.float32)
                beta_weight_sum += tl.sum(weights * beta[:, None], axis=0)

        # Center around the first valid row element.  The scalar row load is
        # cache-resident with tile 0 and avoids another reduction.
        # Its squared distance from the row mean is at most DIM_Z * variance,
        # so this removes shift-driven cancellation without another reduction.
        centered = tl.where(mask_k[None, :], values - anchor[:, None], 0.0)
        centered_sum += tl.sum(centered, axis=1)
        centered_sum_sq += tl.sum(centered * centered, axis=1)
        acc = tl.dot(centered, scaled_weights, acc, input_precision=INPUT_PRECISION)
        z_ptrs += TILE_K
        if USE_PREPARED_WEIGHTS:
            weight_ptrs += TILE_K * PREPARED_HEADS
        else:
            weight_ptrs += TILE_K
            if HAS_LN_WEIGHT:
                w_ln_ptrs += TILE_K
            if HAS_LN_BIAS:
                b_ln_ptrs += TILE_K

    mean_centered = centered_sum / DIM_Z
    variance = tl.maximum(centered_sum_sq / DIM_Z - mean_centered * mean_centered, 0.0)
    rstd = tl.rsqrt(variance + EPS)
    acc = (acc - mean_centered[:, None] * gamma_weight_sum[None, :]) * rstd[
        :, None
    ] + beta_weight_sum[None, :]
    if HAS_PROJ_BIAS:
        proj_bias = tl.load(b_proj_z_ptr + offs_head, mask=mask_head, other=0.0).to(
            tl.float32
        )
        acc += proj_bias[None, :]

    if CACHE_Z_PROJ:
        z_proj_ptrs = (
            z_proj_ptr
            + batch_idx * NUM_HEADS * stride_uv
            + offs_head[None, :] * stride_uv
            + pid_u * V
            + offs_v[:, None]
        )
        tl.store(
            z_proj_ptrs,
            acc,
            mask=mask_v[:, None] & mask_head[None, :],
        )

    out_ptrs = (
        out_mask_ptr
        + batch_idx * multiplicity * NUM_HEADS * stride_uv
        + offs_head[None, :] * stride_uv
        + pid_u * V
        + offs_v[:, None]
    )
    out_mask = mask_v[:, None] & mask_head[None, :]
    if MASK_WITH_MULTIPLICITY:
        mask_ptrs = mask_ptr + batch_idx * multiplicity * V + offs_v
        for _ in range(multiplicity):
            mask_values = tl.load(mask_ptrs, mask=mask_v, other=0.0).to(tl.float32)
            tl.store(
                out_ptrs,
                acc + (1.0 - mask_values[:, None]) * -INF,
                mask=out_mask,
            )
            out_ptrs += NUM_HEADS * stride_uv
            mask_ptrs += V
    else:
        mask_values = tl.load(
            mask_ptr + batch_idx * V + offs_v, mask=mask_v, other=0.0
        ).to(tl.float32)
        result = acc + (1.0 - mask_values[:, None]) * -INF
        for _ in range(multiplicity):
            tl.store(out_ptrs, result, mask=out_mask)
            out_ptrs += NUM_HEADS * stride_uv


@triton.jit
def pair_repr_to_attention_bias_general_forward_kernel(
    z_ptr,
    mask_ptr,
    w_proj_z_ptr,
    b_proj_z_ptr,
    w_ln_ptr,
    b_ln_ptr,
    U,
    V,
    multiplicity,
    out_mask_ptr,
    z_norm_ptr,
    z_proj_ptr,
    mean_ptr,
    rstd_ptr,
    TILE_V: tl.constexpr,
    TILE_K: tl.constexpr,
    NUM_HEADS: tl.constexpr,
    NUM_HEADS_PER_BLK: tl.constexpr,
    DIM_Z: tl.constexpr,
    INF: tl.constexpr,
    EPS: tl.constexpr,
    ELEMENTWISE_AFFINE: tl.constexpr,
    IS_TRAINING: tl.constexpr,
    HAS_BIAS: tl.constexpr,
    MASK_WITH_MULTIPLICITY: tl.constexpr,
    INPUT_PRECISION: tl.constexpr,
    CACHE_Z_PROJ: tl.constexpr = False,
    NEEDS_INT64: tl.constexpr = True,
):
    """Apply pair LayerNorm, projection, and masking."""
    pid_v = tl.program_id(0)
    pid_u = tl.program_id(1)

    if NEEDS_INT64:
        pid_u = tl.cast(pid_u, tl.int64)
        pid_v = tl.cast(pid_v, tl.int64)
        U = tl.cast(U, tl.int64)
        V = tl.cast(V, tl.int64)

    head_batch_idx = tl.program_id(2)
    NUM_HEAD_BLKS = tl.cdiv(NUM_HEADS, NUM_HEADS_PER_BLK)
    batch_idx = head_batch_idx // NUM_HEAD_BLKS
    head_idx = head_batch_idx % NUM_HEAD_BLKS

    stride_vz = V * DIM_Z
    stride_uv = U * V
    stride_uvz = U * V * DIM_Z

    offs_u = pid_u
    offs_v = pid_v * TILE_V + tl.arange(0, TILE_V)
    offs_k = tl.arange(0, TILE_K)
    offs_z = tl.arange(0, triton.next_power_of_2(DIM_Z))
    mask_z_full = offs_z < DIM_Z
    mask_v = offs_v < V
    offs_head = head_idx * NUM_HEADS_PER_BLK + tl.arange(0, NUM_HEADS_PER_BLK)
    mask_head = offs_head < NUM_HEADS

    z_ptrs = z_ptr + batch_idx * stride_uvz + offs_u * stride_vz
    z_ptrs += offs_v[:, None] * DIM_Z + offs_z[None, :]

    z_tile_full = tl.load(
        z_ptrs, mask=mask_v[:, None] & mask_z_full[None, :], other=0.0
    ).to(tl.float32)

    mean = tl.sum(z_tile_full, axis=1) / DIM_Z
    rstd = z_tile_full - mean[:, None]
    rstd = mask_z_full[None, :].to(tl.float32) * rstd
    rstd = rstd * rstd
    rstd = tl.sum(rstd, axis=1) / DIM_Z
    rstd = tl.rsqrt(rstd + EPS)

    if IS_TRAINING:
        mean_ptrs = mean_ptr + batch_idx * stride_uv
        mean_ptrs += offs_u * V + offs_v
        tl.store(mean_ptrs, mean, mask=mask_v)

        rstd_ptrs = rstd_ptr + batch_idx * stride_uv
        rstd_ptrs += offs_u * V + offs_v
        tl.store(rstd_ptrs, rstd, mask=mask_v)

    z_ptrs = z_ptr + batch_idx * stride_uvz + offs_u * stride_vz
    z_ptrs += offs_v[:, None] * DIM_Z + offs_k[None, :]
    w_ln_ptrs = w_ln_ptr + offs_k
    b_ln_ptrs = b_ln_ptr + offs_k
    w_proj_ptrs = w_proj_z_ptr + (offs_head[None, :] * DIM_Z + offs_k[:, None])

    if IS_TRAINING:
        z_norm_ptrs = z_norm_ptr + batch_idx * stride_uvz + offs_u * stride_vz
        z_norm_ptrs += offs_v[:, None] * DIM_Z + offs_k[None, :]

    num_tiles_k = tl.cdiv(DIM_Z, TILE_K)
    acc = tl.zeros((TILE_V, NUM_HEADS_PER_BLK), dtype=tl.float32)

    for k in range(0, num_tiles_k):
        mask_z = offs_k < (DIM_Z - k * TILE_K)
        z_tile = tl.load(
            z_ptrs, mask=mask_v[:, None] & mask_z[None, :], other=mean[:, None]
        ).to(tl.float32)
        z_tile = (z_tile - mean[:, None]) * rstd[:, None]

        if ELEMENTWISE_AFFINE:
            w_ln_tile = tl.load(w_ln_ptrs, mask=mask_z, other=1.0).to(tl.float32)
            b_ln_tile = tl.load(b_ln_ptrs, mask=mask_z, other=0.0).to(tl.float32)
            z_tile = z_tile * w_ln_tile + b_ln_tile

        if IS_TRAINING:
            tl.store(z_norm_ptrs, z_tile, mask=mask_v[:, None] & mask_z[None, :])

        w_tile = tl.load(
            w_proj_ptrs, mask=mask_head[None, :] & mask_z[:, None], other=0.0
        ).to(tl.float32)

        acc = tl.dot(z_tile, w_tile, acc, input_precision=INPUT_PRECISION)

        z_ptrs += TILE_K
        w_proj_ptrs += TILE_K
        if ELEMENTWISE_AFFINE:
            w_ln_ptrs += TILE_K
            b_ln_ptrs += TILE_K
        if IS_TRAINING:
            z_norm_ptrs += TILE_K

    if HAS_BIAS:
        b_proj_ptrs = b_proj_z_ptr + offs_head
        b_proj_tile = tl.load(b_proj_ptrs, mask=mask_head, other=0.0).to(tl.float32)
        acc += b_proj_tile[None, :]

    offs_v = pid_v * TILE_V + tl.arange(0, TILE_V)
    mask_v = offs_v < V
    offs_head = head_idx * NUM_HEADS_PER_BLK + tl.arange(0, NUM_HEADS_PER_BLK)
    mask_head = offs_head < NUM_HEADS

    if CACHE_Z_PROJ:
        z_proj_ptrs = z_proj_ptr + batch_idx * NUM_HEADS * stride_uv
        z_proj_ptrs += offs_u * V
        z_proj_ptrs += offs_head[None, :] * stride_uv + offs_v[:, None]
        mask_z = mask_head[None, :] & mask_v[:, None]
        tl.store(z_proj_ptrs, acc, mask=mask_z)

    out_mask_ptrs = out_mask_ptr + batch_idx * multiplicity * NUM_HEADS * stride_uv
    out_mask_ptrs += offs_u * V
    out_mask_ptrs += offs_head[None, :] * stride_uv + offs_v[:, None]
    mask_o = mask_head[None, :] & mask_v[:, None]

    if MASK_WITH_MULTIPLICITY:
        mask_ptrs = mask_ptr + batch_idx * multiplicity * V + offs_v

        for _ in range(multiplicity):
            mask_tile = tl.load(mask_ptrs, mask=mask_v, other=0.0).to(tl.float32)
            out_tile = acc + (1.0 - mask_tile[:, None]) * (-INF)
            tl.store(out_mask_ptrs, out_tile, mask=mask_o)

            out_mask_ptrs += NUM_HEADS * stride_uv
            mask_ptrs += V
    else:
        mask_ptrs = mask_ptr + batch_idx * V + offs_v
        mask_tile = tl.load(mask_ptrs, mask=mask_v, other=0.0).to(tl.float32)

        for _ in range(multiplicity):
            out_tile = acc + (1.0 - mask_tile[:, None]) * (-INF)
            tl.store(out_mask_ptrs, out_tile, mask=mask_o)

            out_mask_ptrs += NUM_HEADS * stride_uv


@triton.jit
def pair_repr_to_attention_bias_from_normalized_forward_kernel(
    normalized_ptr,
    pair_mask_ptr,
    weight_ptr,
    bias_ptr,
    U,
    V,
    output_ptr,
    TILE_V: tl.constexpr,
    TILE_K: tl.constexpr,
    NUM_HEADS: tl.constexpr,
    NUM_HEADS_PER_BLK: tl.constexpr,
    DIM_Z: tl.constexpr,
    PAIRWISE_FILL_VALUE: tl.constexpr,
    NATIVE_LOW_PRECISION_DOT: tl.constexpr,
    NEEDS_INT64: tl.constexpr = True,
):
    """Project normalized pairs and replace invalid entries with a fill value."""
    pid_v = tl.program_id(0)
    pid_u = tl.program_id(1)

    if NEEDS_INT64:
        pid_u = tl.cast(pid_u, tl.int64)
        pid_v = tl.cast(pid_v, tl.int64)
        U = tl.cast(U, tl.int64)
        V = tl.cast(V, tl.int64)

    head_batch_idx = tl.program_id(2)
    num_head_blocks = tl.cdiv(NUM_HEADS, NUM_HEADS_PER_BLK)
    batch_idx = head_batch_idx // num_head_blocks
    head_idx = head_batch_idx % num_head_blocks

    stride_vz = V * DIM_Z
    stride_uv = U * V
    stride_uvz = stride_uv * DIM_Z

    offs_u = pid_u
    offs_v = pid_v * TILE_V + tl.arange(0, TILE_V)
    offs_k = tl.arange(0, TILE_K)
    offs_head = head_idx * NUM_HEADS_PER_BLK + tl.arange(0, NUM_HEADS_PER_BLK)
    mask_v = offs_v < V
    mask_head = offs_head < NUM_HEADS

    normalized_ptrs = normalized_ptr + batch_idx * stride_uvz + offs_u * stride_vz
    normalized_ptrs += offs_v[:, None] * DIM_Z + offs_k[None, :]
    weight_ptrs = weight_ptr + offs_head[None, :] * DIM_Z + offs_k[:, None]

    acc = tl.zeros((TILE_V, NUM_HEADS_PER_BLK), dtype=tl.float32)
    for tile_k in range(0, tl.cdiv(DIM_Z, TILE_K)):
        mask_k = offs_k < DIM_Z - tile_k * TILE_K
        normalized_tile = tl.load(
            normalized_ptrs,
            mask=mask_v[:, None] & mask_k[None, :],
            other=0.0,
        )
        weight_tile = tl.load(
            weight_ptrs,
            mask=mask_k[:, None] & mask_head[None, :],
            other=0.0,
        )

        if NATIVE_LOW_PRECISION_DOT:
            acc = tl.dot(normalized_tile, weight_tile, acc)
        else:
            acc = tl.dot(
                normalized_tile.to(tl.float32),
                weight_tile.to(tl.float32),
                acc,
                input_precision="tf32x3",
            )

        normalized_ptrs += TILE_K
        weight_ptrs += TILE_K

    projection_bias = tl.load(bias_ptr + offs_head, mask=mask_head, other=0.0).to(
        tl.float32
    )
    acc += projection_bias[None, :]

    pair_mask_ptrs = pair_mask_ptr + batch_idx * stride_uv + offs_u * V + offs_v
    pair_mask = tl.load(pair_mask_ptrs, mask=mask_v, other=False).to(tl.int1)

    output_ptrs = output_ptr + batch_idx * NUM_HEADS * stride_uv + offs_u * V
    output_ptrs += offs_head[None, :] * stride_uv + offs_v[:, None]
    output_mask = mask_head[None, :] & mask_v[:, None]
    output = tl.where(pair_mask[:, None], acc, PAIRWISE_FILL_VALUE)
    tl.store(output_ptrs, output, mask=output_mask)


@triton.jit
def pair_repr_to_attention_bias_cached_forward_kernel(
    z_proj_ptr,
    mask_ptr,
    U,
    V,
    multiplicity,
    out_mask_ptr,
    TILE_V: tl.constexpr,
    NUM_HEADS: tl.constexpr,
    NUM_HEADS_PER_BLK: tl.constexpr,
    INF: tl.constexpr,
    MASK_WITH_MULTIPLICITY: tl.constexpr,
    NEEDS_INT64: tl.constexpr = True,
):
    """Expand cached pair projections and apply the mask."""
    pid_v = tl.program_id(0)
    pid_u = tl.program_id(1)

    if NEEDS_INT64:
        pid_u = tl.cast(pid_u, tl.int64)
        pid_v = tl.cast(pid_v, tl.int64)
        U = tl.cast(U, tl.int64)
        V = tl.cast(V, tl.int64)

    head_batch_idx = tl.program_id(2)
    NUM_HEAD_BLKS = tl.cdiv(NUM_HEADS, NUM_HEADS_PER_BLK)
    batch_idx = head_batch_idx // NUM_HEAD_BLKS
    head_idx = head_batch_idx % NUM_HEAD_BLKS

    stride_uv = U * V
    stride_uvh = U * V * NUM_HEADS

    offs_u = pid_u
    offs_v = pid_v * TILE_V + tl.arange(0, TILE_V)
    mask_v = offs_v < V
    offs_head = head_idx * NUM_HEADS_PER_BLK + tl.arange(0, NUM_HEADS_PER_BLK)
    mask_head = offs_head < NUM_HEADS

    z_proj_ptrs = z_proj_ptr + batch_idx * stride_uvh + offs_u * V
    z_proj_ptrs += offs_head[:, None] * stride_uv + offs_v[None, :]

    mask_zo = mask_v[None, :] & mask_head[:, None]

    z_proj_tile = tl.load(z_proj_ptrs, mask=mask_zo, other=0.0).to(tl.float32)

    out_mask_ptrs = out_mask_ptr + batch_idx * multiplicity * NUM_HEADS * stride_uv
    out_mask_ptrs += offs_u * V
    out_mask_ptrs += offs_head[:, None] * stride_uv + offs_v[None, :]

    if MASK_WITH_MULTIPLICITY:
        mask_ptrs = mask_ptr + batch_idx * multiplicity * V + offs_v

        for _ in range(multiplicity):
            mask_tile = tl.load(mask_ptrs, mask=mask_v, other=0.0).to(tl.float32)
            out_tile = z_proj_tile + (1.0 - mask_tile[None, :]) * (-INF)
            tl.store(out_mask_ptrs, out_tile, mask=mask_zo)

            out_mask_ptrs += NUM_HEADS * stride_uv
            mask_ptrs += V

    else:
        mask_ptrs = mask_ptr + batch_idx * V + offs_v
        mask_tile = tl.load(mask_ptrs, mask=mask_v, other=0.0).to(tl.float32)

        for _ in range(multiplicity):
            out_tile = z_proj_tile + (1.0 - mask_tile[None, :]) * (-INF)
            tl.store(out_mask_ptrs, out_tile, mask=mask_zo)

            out_mask_ptrs += NUM_HEADS * stride_uv
            mask_ptrs += V
