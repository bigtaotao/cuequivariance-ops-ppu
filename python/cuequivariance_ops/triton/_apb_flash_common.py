# SPDX-FileCopyrightText: Copyright (c) 2024 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: LicenseRef-NvidiaProprietary
#
# NVIDIA CORPORATION, its affiliates and licensors retain all intellectual
# property and proprietary rights in and to this material, related
# documentation and any modifications thereto. Any use, reproduction,
# disclosure or distribution of this material and related documentation
# without an express license agreement from NVIDIA CORPORATION or
# its affiliates is strictly prohibited.
#

"""Shared Triton building blocks for the APB whole-operation kernels."""

import triton
import triton.language as tl


@triton.jit
def _matmul_kernel(
    A,
    B,
    C,
    BIAS,
    M: tl.constexpr,
    N: tl.constexpr,
    K: tl.constexpr,
    LDA: tl.constexpr,
    LDB: tl.constexpr,
    LDC: tl.constexpr,
    A_T: tl.constexpr,
    B_T: tl.constexpr,
    ADD_C: tl.constexpr,
    HAS_BIAS: tl.constexpr,
    ROUND_BEFORE_BIAS: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
    USE_LOWP_MMA: tl.constexpr = False,
):
    """Run APB projection GEMMs with the route's explicit rounding boundaries.

    The PyTorch launcher uses this shared kernel for gate/output projections and
    their backward GEMMs when a dedicated fused attention kernel is not selected.
    """
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)
    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    offs_k = tl.arange(0, BLOCK_K)
    acc = tl.zeros((BLOCK_M, BLOCK_N), tl.float32)

    for k0 in range(0, K, BLOCK_K):
        k = k0 + offs_k
        if A_T:
            a_ptrs = A + k[None, :] * LDA + offs_m[:, None]
        else:
            a_ptrs = A + offs_m[:, None] * LDA + k[None, :]
        if B_T:
            b_ptrs = B + offs_n[None, :] * LDB + k[:, None]
        else:
            b_ptrs = B + k[:, None] * LDB + offs_n[None, :]
        a = tl.load(a_ptrs, mask=(offs_m[:, None] < M) & (k[None, :] < K), other=0.0)
        b = tl.load(b_ptrs, mask=(k[:, None] < K) & (offs_n[None, :] < N), other=0.0)
        if USE_LOWP_MMA:
            acc += tl.dot(
                a.to(A.dtype.element_ty),
                b.to(A.dtype.element_ty),
                input_precision="tf32",
            )
        else:
            acc += tl.dot(a.to(tl.float32), b.to(tl.float32), input_precision="tf32")

    if ADD_C:
        old = tl.load(
            C + offs_m[:, None] * LDC + offs_n[None, :],
            mask=(offs_m[:, None] < M) & (offs_n[None, :] < N),
            other=0.0,
        ).to(tl.float32)
        acc += old
    if HAS_BIAS:
        # Some public paths historically materialize the matmul result before an
        # in-place bias add. Preserve that rounding point while folding the add into
        # this producer launch (notably the low-precision output projection).
        if ROUND_BEFORE_BIAS:
            acc = acc.to(C.dtype.element_ty).to(tl.float32)
        bias = tl.load(BIAS + offs_n, mask=offs_n < N, other=0.0).to(tl.float32)
        acc += bias[None, :]
    tl.store(
        C + offs_m[:, None] * LDC + offs_n[None, :],
        acc,
        mask=(offs_m[:, None] < M) & (offs_n[None, :] < N),
    )
