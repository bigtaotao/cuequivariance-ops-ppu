# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: LicenseRef-NvidiaProprietary
#
# NVIDIA CORPORATION, its affiliates and licensors retain all intellectual
# property and proprietary rights in and to this material, related
# documentation and any modifications thereto. Any use, reproduction,
# disclosure or distribution of this material and related documentation
# without an express license agreement from NVIDIA CORPORATION or
# its affiliates is strictly prohibited.

"""Fused LayerNorm backward over rows of a pair tensor (TriMul input LayerNorm).

One Triton kernel reads the FP32 input rows once, recomputes the row
statistics, sums up to two BF16 upstream gradients of the normalized output,
writes the FP32 input gradient and accumulates per-program partial sums of the
weight and bias gradients; the caller reduces the partials.  Each program owns
``ROWS_PER_PROGRAM`` consecutive rows and streams them ``XBLOCK`` at a time
through a software-pipelined loop (the structure Inductor's own fused
LayerNorm-backward kernels use on Hopper).

Unlike the transpose-oriented LayerNorm backward, this owner consumes FP32
pair rows and up to two BF16 gradient carriers without first summing them or
transposing the output. It emits FP32 input gradients and parameter-gradient
partials. The routed owner recomputes statistics; the saved-statistics mode
remains a standalone primitive ABI. Only incoming TriMul uses this owner;
outgoing retains compiler-visible backward.
"""

import triton
import triton.language as tl


@triton.jit
def trimul_ln1_vjp_kernel(
    x_ptr,
    weight_ptr,
    grad_a_ptr,
    grad_b_ptr,
    grad_x_ptr,
    grad_weight_partial_ptr,
    grad_bias_partial_ptr,
    mean_ptr,
    rstd_ptr,
    rows,
    eps,
    N: tl.constexpr,
    N_PAD: tl.constexpr,
    ROWS_PER_PROGRAM: tl.constexpr,
    XBLOCK: tl.constexpr,
    HAS_B: tl.constexpr,
    USE_STATS: tl.constexpr,
    NUM_STAGES: tl.constexpr,
):
    """grad_x, partial grad_weight/grad_bias of ``layer_norm(x)`` over ``N`` columns.

    Program ``p`` owns rows ``[p * ROWS_PER_PROGRAM, (p + 1) * ROWS_PER_PROGRAM)``
    and writes its partial sums to row ``p`` of the two partial buffers.  ``x``
    and ``grad_x`` are FP32 ``[rows, N]``; ``grad_a``/``grad_b`` are BF16
    ``[rows, N]`` gradients of the same normalized output (``grad_b`` is read
    only when ``HAS_B``); ``weight`` is FP32 ``[N]``.  With ``USE_STATS`` the
    forward's FP32 ``mean``/``rstd`` ``[rows]`` are read instead of recomputed.
    """
    program = tl.program_id(0)
    cols = tl.arange(0, N_PAD)[None, :]
    col_mask = cols < N
    weight = tl.load(weight_ptr + cols, mask=col_mask, other=0.0).to(tl.float32)
    grad_weight_acc = tl.zeros([1, N_PAD], dtype=tl.float32)
    grad_bias_acc = tl.zeros([1, N_PAD], dtype=tl.float32)
    first_row = program * ROWS_PER_PROGRAM
    for step in tl.range(0, ROWS_PER_PROGRAM, XBLOCK, num_stages=NUM_STAGES):
        row_ids = first_row + step + tl.arange(0, XBLOCK)[:, None]
        mask = (row_ids < rows) & col_mask
        offsets = row_ids.to(tl.int64) * N + cols
        x = tl.load(x_ptr + offsets, mask=mask, other=0.0).to(tl.float32)
        grad = tl.load(grad_a_ptr + offsets, mask=mask, other=0.0).to(tl.float32)
        if HAS_B:
            grad += tl.load(grad_b_ptr + offsets, mask=mask, other=0.0).to(tl.float32)
        if USE_STATS:
            row_mask = row_ids < rows
            mean = tl.load(mean_ptr + row_ids, mask=row_mask, other=0.0).to(tl.float32)
            rstd = tl.load(rstd_ptr + row_ids, mask=row_mask, other=0.0).to(tl.float32)
            centered = tl.where(mask, x - mean, 0.0)
        else:
            mean = tl.sum(x, axis=1)[:, None] / N
            centered = tl.where(mask, x - mean, 0.0)
            variance = tl.sum(centered * centered, axis=1)[:, None] / N
            rstd = tl.rsqrt(variance + eps)
        x_hat = centered * rstd
        g = grad * weight
        mean_g = tl.sum(g, axis=1)[:, None] / N
        mean_gx = tl.sum(g * x_hat, axis=1)[:, None] / N
        grad_x = rstd * (g - mean_g - x_hat * mean_gx)
        tl.store(grad_x_ptr + offsets, grad_x, mask=mask)
        grad_weight_acc += tl.sum(grad * x_hat, axis=0)[None, :]
        grad_bias_acc += tl.sum(grad, axis=0)[None, :]
    partial = program.to(tl.int64) * N + cols
    tl.store(grad_weight_partial_ptr + partial, grad_weight_acc, mask=col_mask)
    tl.store(grad_bias_partial_ptr + partial, grad_bias_acc, mask=col_mask)
