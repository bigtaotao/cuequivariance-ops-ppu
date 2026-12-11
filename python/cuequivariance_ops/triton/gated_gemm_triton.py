# SPDX-FileCopyrightText: Copyright (c) 2024 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: LicenseRef-NvidiaProprietary
#
# NVIDIA CORPORATION, its affiliates and licensors retain all intellectual
# property and proprietary rights in and to this material, related
# documentation and any modifications thereto. Any use, reproduction,
# disclosure or distribution of this material and related documentation
# without an express license agreement from NVIDIA CORPORATION or
# its affiliates is strictly prohibited.


import triton
import triton.language as tl

from cuequivariance_ops.triton.utils import cvt_tf32_rn

# MXFP8 block scaling constants come from the OCP MX v1.0 microscaling spec
# and NVIDIA's PTX alternate-format documentation:
# https://www.opencompute.org/documents/ocp-microscaling-formats-mx-v1-0-spec-final-pdf
# https://docs.nvidia.com/cuda/parallel-thread-execution/#alternate-floating-point-data-formats
_MXFP8_E4M3_MAX = 448.0
# _MXFP8_E4M3_MAX_INV and _FP32_MIN_NORMAL_EXPONENT are read inside @triton.jit
# kernels, so they must be declared as triton.language.constexpr. Newer Triton
# (3.x) rejects access to non-constexpr module globals from within JIT'd kernels.
# (_MXFP8_E4M3_MAX itself is only used at module scope, so it stays a plain float.)
_MXFP8_E4M3_MAX_INV = tl.constexpr(1.0 / _MXFP8_E4M3_MAX)
_FP32_MIN_NORMAL_EXPONENT = tl.constexpr(-126.0)


@triton.jit
def fused_sigmoid_gated_dual_gemm_forward_kernel(
    # inputs
    x1_ptr,
    x2_ptr,
    w1_ptr,
    w2_ptr,
    b1_ptr,
    b2_ptr,
    mask_ptr,
    M,
    N,
    K,
    # outputs
    o_ptr,
    TILE_M: tl.constexpr,
    TILE_N: tl.constexpr,
    TILE_K: tl.constexpr,
    PRECISION: tl.constexpr,
    APPLY_MASK: tl.constexpr,
    TRANSPOSE_OUT: tl.constexpr,
    TWO_INPUTS: tl.constexpr,
    HAS_B1: tl.constexpr,
    HAS_B2: tl.constexpr,
    NEEDS_INT64: tl.constexpr = True,
):
    # fully gated GEMM kernel with optional mask at the end
    pid_m = tl.program_id(axis=0)
    pid_n = tl.program_id(axis=1)

    if NEEDS_INT64:
        pid_m = tl.cast(pid_m, tl.int64)
        pid_n = tl.cast(pid_n, tl.int64)
        M = tl.cast(M, tl.int64)
        N = tl.cast(N, tl.int64)
        K = tl.cast(K, tl.int64)

    start_m = pid_m * TILE_M
    start_n = pid_n * TILE_N

    offs_xm = start_m + tl.arange(0, TILE_M)

    offs_wn = start_n + tl.arange(0, TILE_N)
    offs_k = tl.arange(0, TILE_K)

    if NEEDS_INT64:
        offs_xm = tl.cast(offs_xm, tl.int64)
        offs_wn = tl.cast(offs_wn, tl.int64)
        offs_k = tl.cast(offs_k, tl.int64)

    x1_ptrs = x1_ptr + (offs_xm[:, None] * K + offs_k[None, :])
    if TWO_INPUTS:
        x2_ptrs = x2_ptr + (offs_xm[:, None] * K + offs_k[None, :])

    w_tile_offs = offs_wn[None, :] * K + offs_k[:, None]

    acc_1 = tl.zeros((TILE_M, TILE_N), dtype=tl.float32)
    acc_2 = tl.zeros((TILE_M, TILE_N), dtype=tl.float32)

    mask_m = offs_xm < M

    if TWO_INPUTS:
        for _ in range(0, tl.cdiv(K, TILE_K)):
            x1 = tl.load(x1_ptrs, mask=mask_m[:, None], other=0.0).to(
                w1_ptr.type.element_ty
            )
            w1_ptrs = w1_ptr + w_tile_offs
            w1 = tl.load(w1_ptrs)
            if PRECISION == 0:
                acc_1 = tl.dot(x1, w1, acc_1)
            elif PRECISION == 1:
                x1 = cvt_tf32_rn(x1)
                w1 = cvt_tf32_rn(w1)
                acc_1 = tl.dot(x1, w1, acc_1, input_precision="tf32")
            elif PRECISION == 2:
                acc_1 = tl.dot(x1, w1, acc_1, input_precision="tf32x3")
            elif PRECISION == 3:
                acc_1 = tl.dot(x1, w1, acc_1, input_precision="ieee")
            else:
                tl.static_assert(
                    False,
                    "PRECISION must be 0 (default), 1 (tf32), 2 (tf32x3) or 3 (ieee)",
                )

            x1_ptrs += TILE_K
            w1_ptr += TILE_K

        for _ in range(0, tl.cdiv(K, TILE_K)):
            x2 = tl.load(x2_ptrs, mask=mask_m[:, None], other=0.0).to(
                w2_ptr.type.element_ty
            )
            w2_ptrs = w2_ptr + w_tile_offs
            w2 = tl.load(w2_ptrs)
            if PRECISION == 0:
                acc_2 = tl.dot(x2, w2, acc_2)
            elif PRECISION == 1:
                x2 = cvt_tf32_rn(x2)
                w2 = cvt_tf32_rn(w2)
                acc_2 = tl.dot(x2, w2, acc_2, input_precision="tf32")
            elif PRECISION == 2:
                acc_2 = tl.dot(x2, w2, acc_2, input_precision="tf32x3")
            elif PRECISION == 3:
                acc_2 = tl.dot(x2, w2, acc_2, input_precision="ieee")
            else:
                tl.static_assert(
                    False,
                    "PRECISION must be 0 (default), 1 (tf32), 2 (tf32x3) or 3 (ieee)",
                )

            x2_ptrs += TILE_K
            w2_ptr += TILE_K

    else:
        for _ in range(0, tl.cdiv(K, TILE_K)):
            x = tl.load(x1_ptrs, mask=mask_m[:, None], other=0.0).to(
                w1_ptr.type.element_ty
            )

            w1_ptrs = w1_ptr + w_tile_offs
            w1 = tl.load(w1_ptrs)
            if PRECISION == 0:
                acc_1 = tl.dot(x, w1, acc_1)
            elif PRECISION == 1:
                x = cvt_tf32_rn(x)
                w1 = cvt_tf32_rn(w1)
                acc_1 = tl.dot(x, w1, acc_1, input_precision="tf32")
            elif PRECISION == 2:
                acc_1 = tl.dot(x, w1, acc_1, input_precision="tf32x3")
            elif PRECISION == 3:
                acc_1 = tl.dot(x, w1, acc_1, input_precision="ieee")
            else:
                tl.static_assert(
                    False,
                    "PRECISION must be 0 (default), 1 (tf32), 2 (tf32x3) or 3 (ieee)",
                )

            w2_ptrs = w2_ptr + w_tile_offs
            w2 = tl.load(w2_ptrs)
            if PRECISION == 0:
                acc_2 = tl.dot(x, w2, acc_2)
            elif PRECISION == 1:
                x = cvt_tf32_rn(x)
                w2 = cvt_tf32_rn(w2)
                acc_2 = tl.dot(x, w2, acc_2, input_precision="tf32")
            elif PRECISION == 2:
                acc_2 = tl.dot(x, w2, acc_2, input_precision="tf32x3")
            elif PRECISION == 3:
                acc_2 = tl.dot(x, w2, acc_2, input_precision="ieee")
            else:
                tl.static_assert(
                    False,
                    "PRECISION must be 0 (default), 1 (tf32), 2 (tf32x3) or 3 (ieee)",
                )

            x1_ptrs += TILE_K
            w1_ptr += TILE_K
            w2_ptr += TILE_K

    offs_om = pid_m * TILE_M + tl.arange(0, TILE_M)
    offs_on = pid_n * TILE_N + tl.arange(0, TILE_N)

    if NEEDS_INT64:
        offs_om = tl.cast(offs_om, tl.int64)
        offs_on = tl.cast(offs_on, tl.int64)

    if HAS_B1:
        b1_ptrs = b1_ptr + offs_on
        b1_tile = tl.load(b1_ptrs).to(tl.float32)
        acc_1 += b1_tile

    if HAS_B2:
        b2_ptrs = b2_ptr + offs_on
        b2_tile = tl.load(b2_ptrs).to(tl.float32)
        acc_2 += b2_tile

    acc_1 = 1.0 / (1.0 + tl.exp(-acc_1))
    acc_gated = acc_1 * acc_2

    if APPLY_MASK:
        mask = tl.load(mask_ptr + offs_om, mask=mask_m, other=0.0).to(tl.float32)
        acc_gated = acc_gated * mask[:, None]

    if TRANSPOSE_OUT:
        o_ptrs = o_ptr + offs_on[None, :] * M + offs_om[:, None]
    else:
        o_ptrs = o_ptr + offs_om[:, None] * N + offs_on[None, :]

    o_mask = offs_om[:, None] < M
    tl.store(o_ptrs, acc_gated, mask=o_mask)


@triton.jit
def _mxfp8_to_ue8m0_rceil(scale_input):
    return tl.inline_asm_elementwise(
        "cvt.rp.satfinite.ue8m0x2.f32   $0, $1, $1;",
        constraints=("=h,f"),
        args=[scale_input],
        dtype=tl.uint8,
        is_pure=True,
        pack=1,
    )


@triton.jit
def _mxfp8_ue8m0_to_fp32_scale(scale_e8m0):
    # UE8M0 stores a power-of-two FP32 exponent field directly; byte 127 is
    # the exponent bias for scale 1.0, so shifting into bits 30:23 reconstructs
    # the scale value.
    scale_i32 = scale_e8m0.to(tl.int32) << 23
    scale_fp32 = scale_i32.to(tl.float32, bitcast=True)
    return tl.maximum(scale_fp32, tl.exp2(_FP32_MIN_NORMAL_EXPONENT))


@triton.jit
def _mxfp8_quantize_m_axis(
    acc_gated,
    offs_om,
    M: tl.constexpr,
    TILE_M: tl.constexpr,
    TILE_N: tl.constexpr,
):
    valid_m = offs_om < M
    acc_for_quant = tl.where(valid_m[:, None], acc_gated, 0.0)
    acc_blocks = tl.reshape(acc_for_quant, (TILE_M // 32, 32, TILE_N))
    amax = tl.max(tl.abs(acc_blocks), axis=1)
    scale_input = tl.maximum(
        amax * _MXFP8_E4M3_MAX_INV, tl.exp2(_FP32_MIN_NORMAL_EXPONENT)
    )
    scale_e8m0 = _mxfp8_to_ue8m0_rceil(scale_input)
    scale_fp32 = _mxfp8_ue8m0_to_fp32_scale(scale_e8m0)
    scaled_blocks = acc_blocks / scale_fp32[:, None, :]
    payload_blocks = scaled_blocks.to(tl.float8e4nv)
    payload = tl.reshape(payload_blocks, (TILE_M, TILE_N))
    return payload, scale_e8m0


@triton.jit
def _mxfp8_quantize_n_axis(
    acc_gated,
    offs_on,
    N: tl.constexpr,
    TILE_M: tl.constexpr,
    TILE_N: tl.constexpr,
):
    valid_n = offs_on < N
    acc_for_quant = tl.where(valid_n[None, :], acc_gated, 0.0)
    acc_blocks = tl.reshape(acc_for_quant, (TILE_M, TILE_N // 32, 32))
    amax = tl.max(tl.abs(acc_blocks), axis=2)
    scale_input = tl.maximum(
        amax * _MXFP8_E4M3_MAX_INV, tl.exp2(_FP32_MIN_NORMAL_EXPONENT)
    )
    scale_e8m0 = _mxfp8_to_ue8m0_rceil(scale_input)
    scale_fp32 = _mxfp8_ue8m0_to_fp32_scale(scale_e8m0)
    scaled_blocks = acc_blocks / scale_fp32[:, :, None]
    payload_blocks = scaled_blocks.to(tl.float8e4nv)
    payload = tl.reshape(payload_blocks, (TILE_M, TILE_N))
    return payload, scale_e8m0


@triton.jit
def fused_sigmoid_gated_dual_gemm_forward_mxfp8_kernel(
    # inputs
    x1_ptr,
    x2_ptr,
    w1_ptr,
    w2_ptr,
    b1_ptr,
    b2_ptr,
    mask_ptr,
    M,
    N,
    K,
    # outputs
    o_payload_ptr,
    o_scale_ptr,
    scale_stride_major,
    TILE_M: tl.constexpr,
    TILE_N: tl.constexpr,
    TILE_K: tl.constexpr,
    PRECISION: tl.constexpr,
    APPLY_MASK: tl.constexpr,
    TRANSPOSE_OUT: tl.constexpr,
    TWO_INPUTS: tl.constexpr,
    HAS_B1: tl.constexpr,
    HAS_B2: tl.constexpr,
    SCALE_LAYOUT: tl.constexpr = "unswizzled",
    SCALE_MATRIX_ROWS: tl.constexpr = 0,
    SCALE_MATRIX_COLS: tl.constexpr = 0,
    SPATIAL_TRANSPOSE_OUT: tl.constexpr = False,
    SPATIAL_SIZE: tl.constexpr = 0,
    SPATIAL_BATCH: tl.constexpr = 1,
    NEEDS_INT64: tl.constexpr = True,
):
    pid_m = tl.program_id(axis=0)
    pid_n = tl.program_id(axis=1)

    if NEEDS_INT64:
        pid_m = tl.cast(pid_m, tl.int64)
        pid_n = tl.cast(pid_n, tl.int64)
        M = tl.cast(M, tl.int64)
        N = tl.cast(N, tl.int64)
        K = tl.cast(K, tl.int64)
        scale_stride_major = tl.cast(scale_stride_major, tl.int64)

    start_n = pid_n * TILE_N

    offs_lane = tl.arange(0, TILE_M)
    offs_payload_m = offs_lane
    mask_m = offs_lane < 0
    if SPATIAL_TRANSPOSE_OUT:
        tile_rows = TILE_M // 32
        c_tiles = tl.cdiv(SPATIAL_SIZE, tile_rows)
        r_tiles = SPATIAL_SIZE // 32
        tiles_per_batch = c_tiles * r_tiles
        pid_b = pid_m // tiles_per_batch
        pid_tile = pid_m - pid_b * tiles_per_batch
        pid_r_tile = pid_tile // c_tiles
        pid_c_tile = pid_tile - pid_r_tile * c_tiles

        spatial_lane = offs_lane % 32
        spatial_group = offs_lane // 32
        spatial_r = pid_r_tile * 32 + spatial_lane
        spatial_c = pid_c_tile * tile_rows + spatial_group
        offs_xm = (
            pid_b * SPATIAL_SIZE * SPATIAL_SIZE + spatial_r * SPATIAL_SIZE + spatial_c
        )
        offs_payload_m = (
            pid_b * SPATIAL_SIZE * SPATIAL_SIZE + spatial_c * SPATIAL_SIZE + spatial_r
        )
        mask_m = (
            (pid_b < SPATIAL_BATCH)
            & (spatial_r < SPATIAL_SIZE)
            & (spatial_c < SPATIAL_SIZE)
        )
    else:
        start_m = pid_m * TILE_M
        offs_xm = start_m + offs_lane
        offs_payload_m = offs_xm
        mask_m = offs_xm < M

    offs_wn = start_n + tl.arange(0, TILE_N)
    offs_k = tl.arange(0, TILE_K)

    if NEEDS_INT64:
        offs_xm = tl.cast(offs_xm, tl.int64)
        offs_payload_m = tl.cast(offs_payload_m, tl.int64)
        offs_wn = tl.cast(offs_wn, tl.int64)
        offs_k = tl.cast(offs_k, tl.int64)

    x1_ptrs = x1_ptr + (offs_xm[:, None] * K + offs_k[None, :])
    if TWO_INPUTS:
        x2_ptrs = x2_ptr + (offs_xm[:, None] * K + offs_k[None, :])

    w_tile_offs = offs_wn[None, :] * K + offs_k[:, None]

    acc_1 = tl.zeros((TILE_M, TILE_N), dtype=tl.float32)
    acc_2 = tl.zeros((TILE_M, TILE_N), dtype=tl.float32)

    if TWO_INPUTS:
        for _ in range(0, tl.cdiv(K, TILE_K)):
            x1 = tl.load(x1_ptrs, mask=mask_m[:, None], other=0.0).to(
                w1_ptr.type.element_ty
            )
            w1_ptrs = w1_ptr + w_tile_offs
            w1 = tl.load(w1_ptrs)
            if PRECISION == 0:
                acc_1 = tl.dot(x1, w1, acc_1)
            elif PRECISION == 1:
                x1 = cvt_tf32_rn(x1)
                w1 = cvt_tf32_rn(w1)
                acc_1 = tl.dot(x1, w1, acc_1, input_precision="tf32")
            elif PRECISION == 2:
                acc_1 = tl.dot(x1, w1, acc_1, input_precision="tf32x3")
            elif PRECISION == 3:
                acc_1 = tl.dot(x1, w1, acc_1, input_precision="ieee")
            else:
                tl.static_assert(
                    False,
                    "PRECISION must be 0 (default), 1 (tf32), 2 (tf32x3) or 3 (ieee)",
                )

            x1_ptrs += TILE_K
            w1_ptr += TILE_K

        for _ in range(0, tl.cdiv(K, TILE_K)):
            x2 = tl.load(x2_ptrs, mask=mask_m[:, None], other=0.0).to(
                w2_ptr.type.element_ty
            )
            w2_ptrs = w2_ptr + w_tile_offs
            w2 = tl.load(w2_ptrs)
            if PRECISION == 0:
                acc_2 = tl.dot(x2, w2, acc_2)
            elif PRECISION == 1:
                x2 = cvt_tf32_rn(x2)
                w2 = cvt_tf32_rn(w2)
                acc_2 = tl.dot(x2, w2, acc_2, input_precision="tf32")
            elif PRECISION == 2:
                acc_2 = tl.dot(x2, w2, acc_2, input_precision="tf32x3")
            elif PRECISION == 3:
                acc_2 = tl.dot(x2, w2, acc_2, input_precision="ieee")
            else:
                tl.static_assert(
                    False,
                    "PRECISION must be 0 (default), 1 (tf32), 2 (tf32x3) or 3 (ieee)",
                )

            x2_ptrs += TILE_K
            w2_ptr += TILE_K

    else:
        for _ in range(0, tl.cdiv(K, TILE_K)):
            x = tl.load(x1_ptrs, mask=mask_m[:, None], other=0.0).to(
                w1_ptr.type.element_ty
            )

            w1_ptrs = w1_ptr + w_tile_offs
            w1 = tl.load(w1_ptrs)
            if PRECISION == 0:
                acc_1 = tl.dot(x, w1, acc_1)
            elif PRECISION == 1:
                x = cvt_tf32_rn(x)
                w1 = cvt_tf32_rn(w1)
                acc_1 = tl.dot(x, w1, acc_1, input_precision="tf32")
            elif PRECISION == 2:
                acc_1 = tl.dot(x, w1, acc_1, input_precision="tf32x3")
            elif PRECISION == 3:
                acc_1 = tl.dot(x, w1, acc_1, input_precision="ieee")
            else:
                tl.static_assert(
                    False,
                    "PRECISION must be 0 (default), 1 (tf32), 2 (tf32x3) or 3 (ieee)",
                )

            w2_ptrs = w2_ptr + w_tile_offs
            w2 = tl.load(w2_ptrs)
            if PRECISION == 0:
                acc_2 = tl.dot(x, w2, acc_2)
            elif PRECISION == 1:
                x = cvt_tf32_rn(x)
                w2 = cvt_tf32_rn(w2)
                acc_2 = tl.dot(x, w2, acc_2, input_precision="tf32")
            elif PRECISION == 2:
                acc_2 = tl.dot(x, w2, acc_2, input_precision="tf32x3")
            elif PRECISION == 3:
                acc_2 = tl.dot(x, w2, acc_2, input_precision="ieee")
            else:
                tl.static_assert(
                    False,
                    "PRECISION must be 0 (default), 1 (tf32), 2 (tf32x3) or 3 (ieee)",
                )

            x1_ptrs += TILE_K
            w1_ptr += TILE_K
            w2_ptr += TILE_K

    offs_om = pid_m * TILE_M + tl.arange(0, TILE_M)
    offs_on = pid_n * TILE_N + tl.arange(0, TILE_N)

    if NEEDS_INT64:
        offs_om = tl.cast(offs_om, tl.int64)
        offs_on = tl.cast(offs_on, tl.int64)

    if HAS_B1:
        b1_ptrs = b1_ptr + offs_on
        b1_tile = tl.load(b1_ptrs).to(tl.float32)
        acc_1 += b1_tile

    if HAS_B2:
        b2_ptrs = b2_ptr + offs_on
        b2_tile = tl.load(b2_ptrs).to(tl.float32)
        acc_2 += b2_tile

    acc_1 = 1.0 / (1.0 + tl.exp(-acc_1))
    acc_gated = acc_1 * acc_2

    if APPLY_MASK:
        mask_offs = offs_xm if SPATIAL_TRANSPOSE_OUT else offs_om
        mask = tl.load(mask_ptr + mask_offs, mask=mask_m, other=0.0).to(tl.float32)
        acc_gated = acc_gated * mask[:, None]

    if TRANSPOSE_OUT:
        # Scale blocks are written in payload M-axis order. For spatial transpose
        # this differs from the producer tile id, so validity must follow the
        # transposed payload row offsets.
        payload, scale_e8m0 = _mxfp8_quantize_m_axis(
            acc_gated, offs_payload_m, M, TILE_M, TILE_N
        )
        o_ptrs = o_payload_ptr + offs_on[None, :] * M + offs_payload_m[:, None]
        if SPATIAL_TRANSPOSE_OUT:
            scale_group = tl.arange(0, TILE_M // 32)
            scale_c = pid_c_tile * (TILE_M // 32) + scale_group
            scale_m = (
                pid_b * SPATIAL_SIZE * (SPATIAL_SIZE // 32)
                + scale_c * (SPATIAL_SIZE // 32)
                + pid_r_tile
            )
        else:
            scale_c = tl.arange(0, TILE_M // 32)
            scale_m = (pid_m * (TILE_M // 32)) + scale_c
        if SCALE_LAYOUT == "swizzled":
            scale_blocks_per_matrix = SCALE_MATRIX_ROWS * SCALE_MATRIX_COLS
            matrix_id = scale_m // scale_blocks_per_matrix
            matrix_block = scale_m - matrix_id * scale_blocks_per_matrix
            scale_row = matrix_block // SCALE_MATRIX_COLS
            scale_col = matrix_block - scale_row * SCALE_MATRIX_COLS

            padded_rows = tl.cdiv(SCALE_MATRIX_ROWS, 128) * 128
            padded_cols = tl.cdiv(SCALE_MATRIX_COLS, 4) * 4
            col_blocks = padded_cols // 4
            row_block = scale_row // 128
            row_sub4 = (scale_row // 32) & 3
            row_lane = scale_row & 31
            col_block = scale_col // 4
            col_sub = scale_col & 3
            swizzled_scale_m = (
                matrix_id * padded_rows * padded_cols
                + (
                    ((row_block * col_blocks + col_block) * 32 + row_lane) * 4
                    + row_sub4
                )
                * 4
                + col_sub
            )
            scale_ptrs = (
                o_scale_ptr
                + offs_on[None, :] * scale_stride_major
                + swizzled_scale_m[:, None]
            )
        else:
            scale_ptrs = (
                o_scale_ptr + offs_on[None, :] * scale_stride_major + scale_m[:, None]
            )
        if SPATIAL_TRANSPOSE_OUT:
            scale_mask = (scale_m[:, None] < scale_stride_major) & (
                scale_c[:, None] < SPATIAL_SIZE
            )
        else:
            scale_mask = scale_m[:, None] < scale_stride_major
    else:
        payload, scale_e8m0 = _mxfp8_quantize_n_axis(
            acc_gated, offs_on, N, TILE_M, TILE_N
        )
        o_ptrs = o_payload_ptr + offs_om[:, None] * N + offs_on[None, :]
        scale_n = (pid_n * (TILE_N // 32)) + tl.arange(0, TILE_N // 32)
        scale_ptrs = (
            o_scale_ptr + offs_om[:, None] * scale_stride_major + scale_n[None, :]
        )
        scale_mask = (offs_om[:, None] < M) & (scale_n[None, :] < scale_stride_major)

    o_mask = mask_m[:, None]
    tl.store(o_ptrs, payload, mask=o_mask)
    tl.store(scale_ptrs, scale_e8m0, mask=scale_mask)


@triton.jit
def fused_sigmoid_gated_dual_gemm_backward_pregemm_kernel(
    # inputs
    grad_o_ptr,
    x1_ptr,
    x2_ptr,
    w1_ptr,
    w2_ptr,
    b1_ptr,
    b2_ptr,
    mask_ptr,
    M,
    N,
    K,
    # outputs
    grad_xw1_ptr,
    grad_xw2_ptr,
    grad_mask_ptr,
    TILE_M: tl.constexpr,
    TILE_N: tl.constexpr,
    TILE_K: tl.constexpr,
    PRECISION: tl.constexpr,
    APPLY_MASK: tl.constexpr,
    TRANSPOSE_OUT: tl.constexpr,
    TWO_INPUTS: tl.constexpr,
    HAS_B1: tl.constexpr,
    HAS_B2: tl.constexpr,
    NEEDS_INT64: tl.constexpr = True,
):
    # fully gated GEMM kernel with optional mask at the end
    pid_m = tl.program_id(axis=0)
    pid_n = tl.program_id(axis=1)

    if NEEDS_INT64:
        pid_m = tl.cast(pid_m, tl.int64)
        pid_n = tl.cast(pid_n, tl.int64)
        M = tl.cast(M, tl.int64)
        N = tl.cast(N, tl.int64)
        K = tl.cast(K, tl.int64)

    start_m = pid_m * TILE_M
    start_n = pid_n * TILE_N

    offs_xm = start_m + tl.arange(0, TILE_M)
    offs_wn = start_n + tl.arange(0, TILE_N)
    offs_k = tl.arange(0, TILE_K)

    if NEEDS_INT64:
        offs_xm = tl.cast(offs_xm, tl.int64)
        offs_wn = tl.cast(offs_wn, tl.int64)
        offs_k = tl.cast(offs_k, tl.int64)

    x1_ptrs = x1_ptr + (offs_xm[:, None] * K + offs_k[None, :])
    if TWO_INPUTS:
        x2_ptrs = x2_ptr + (offs_xm[:, None] * K + offs_k[None, :])
    w_tile_offs = offs_wn[None, :] * K + offs_k[:, None]

    acc_1 = tl.zeros((TILE_M, TILE_N), dtype=tl.float32)
    acc_2 = tl.zeros((TILE_M, TILE_N), dtype=tl.float32)

    mask_m = offs_xm < M

    if TWO_INPUTS:
        # recompute acc1 and acc2
        for _ in range(0, tl.cdiv(K, TILE_K)):
            x1 = tl.load(x1_ptrs, mask=mask_m[:, None], other=0.0).to(
                w1_ptr.type.element_ty
            )
            w1_ptrs = w1_ptr + w_tile_offs
            w1 = tl.load(w1_ptrs)

            if PRECISION == 0:
                acc_1 = tl.dot(x1, w1, acc_1)
            elif PRECISION == 1:
                x1 = cvt_tf32_rn(x1)
                w1 = cvt_tf32_rn(w1)
                acc_1 = tl.dot(x1, w1, acc_1, input_precision="tf32")
            elif PRECISION == 2:
                acc_1 = tl.dot(x1, w1, acc_1, input_precision="tf32x3")
            elif PRECISION == 3:
                acc_1 = tl.dot(x1, w1, acc_1, input_precision="ieee")
            else:
                tl.static_assert(
                    False,
                    "PRECISION must be 0 (default), 1 (tf32), 2 (tf32x3) or 3 (ieee)",
                )

            x1_ptrs += TILE_K
            w1_ptr += TILE_K

        for _ in range(0, tl.cdiv(K, TILE_K)):
            x2 = tl.load(x2_ptrs, mask=mask_m[:, None], other=0.0).to(
                w2_ptr.type.element_ty
            )
            w2_ptrs = w2_ptr + w_tile_offs
            w2 = tl.load(w2_ptrs)

            if PRECISION == 0:
                acc_2 = tl.dot(x2, w2, acc_2)
            elif PRECISION == 1:
                x2 = cvt_tf32_rn(x2)
                w2 = cvt_tf32_rn(w2)
                acc_2 = tl.dot(x2, w2, acc_2, input_precision="tf32")
            elif PRECISION == 2:
                acc_2 = tl.dot(x2, w2, acc_2, input_precision="tf32x3")
            elif PRECISION == 3:
                acc_2 = tl.dot(x2, w2, acc_2, input_precision="ieee")
            else:
                tl.static_assert(
                    False,
                    "PRECISION must be 0 (default), 1 (tf32), 2 (tf32x3) or 3 (ieee)",
                )

            x2_ptrs += TILE_K
            w2_ptr += TILE_K

    else:
        # recompute acc1 and acc2
        for _ in range(0, tl.cdiv(K, TILE_K)):
            x = tl.load(x1_ptrs, mask=mask_m[:, None], other=0.0).to(
                w1_ptr.type.element_ty
            )

            w1_ptrs = w1_ptr + w_tile_offs
            w1 = tl.load(w1_ptrs)
            if PRECISION == 0:
                acc_1 = tl.dot(x, w1, acc_1)
            elif PRECISION == 1:
                x = cvt_tf32_rn(x)
                w1 = cvt_tf32_rn(w1)
                acc_1 = tl.dot(x, w1, acc_1, input_precision="tf32")
            elif PRECISION == 2:
                acc_1 = tl.dot(x, w1, acc_1, input_precision="tf32x3")
            elif PRECISION == 3:
                acc_1 = tl.dot(x, w1, acc_1, input_precision="ieee")
            else:
                tl.static_assert(
                    False,
                    "PRECISION must be 0 (default), 1 (tf32), 2 (tf32x3) or 3 (ieee)",
                )

            w2_ptrs = w2_ptr + w_tile_offs
            w2 = tl.load(w2_ptrs)
            if PRECISION == 0:
                acc_2 = tl.dot(x, w2, acc_2)
            elif PRECISION == 1:
                x = cvt_tf32_rn(x)
                w2 = cvt_tf32_rn(w2)
                acc_2 = tl.dot(x, w2, acc_2, input_precision="tf32")
            elif PRECISION == 2:
                acc_2 = tl.dot(x, w2, acc_2, input_precision="tf32x3")
            elif PRECISION == 3:
                acc_2 = tl.dot(x, w2, acc_2, input_precision="ieee")
            else:
                tl.static_assert(
                    False,
                    "PRECISION must be 0 (default), 1 (tf32), 2 (tf32x3) or 3 (ieee)",
                )

            x1_ptrs += TILE_K
            w1_ptr += TILE_K
            w2_ptr += TILE_K

    offs_om = pid_m * TILE_M + tl.arange(0, TILE_M)
    offs_on = pid_n * TILE_N + tl.arange(0, TILE_N)

    if NEEDS_INT64:
        offs_om = tl.cast(offs_om, tl.int64)
        offs_on = tl.cast(offs_on, tl.int64)

    if HAS_B1:
        b1_ptrs = b1_ptr + offs_on
        b1_tile = tl.load(b1_ptrs).to(tl.float32)
        acc_1 += b1_tile

    if HAS_B2:
        b2_ptrs = b2_ptr + offs_on
        b2_tile = tl.load(b2_ptrs).to(tl.float32)
        acc_2 += b2_tile

    if TRANSPOSE_OUT:
        grad_o_ptrs = grad_o_ptr + offs_on[None, :] * M + offs_om[:, None]
    else:
        grad_o_ptrs = grad_o_ptr + offs_om[:, None] * N + offs_on[None, :]

    grad_o = tl.load(grad_o_ptrs, mask=mask_m[:, None], other=0.0).to(tl.float32)

    acc_sig = 1.0 / (1.0 + tl.exp(-acc_1))

    if APPLY_MASK:
        tmp = acc_sig * acc_2
        grad_mask = grad_o * tmp
        grad_mask = tl.sum(grad_mask, axis=1)
        grad_mask_ptrs = grad_mask_ptr + pid_n * M + offs_om
        tl.store(grad_mask_ptrs, grad_mask, mask=mask_m)

        mask = tl.load(mask_ptr + offs_om, mask=mask_m, other=0.0).to(tl.float32)
        grad_o = grad_o * mask[:, None]

    grad_xw2 = grad_o * acc_sig
    grad_xw2_ptrs = grad_xw2_ptr + offs_om[:, None] * N + offs_on[None, :]
    tl.store(grad_xw2_ptrs, grad_xw2, mask=mask_m[:, None])

    tmp = (1.0 - acc_sig) * acc_sig
    grad_xw1 = grad_o * acc_2 * tmp
    grad_xw1_ptrs = grad_xw1_ptr + offs_om[:, None] * N + offs_on[None, :]
    tl.store(grad_xw1_ptrs, grad_xw1, mask=mask_m[:, None])
