# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: LicenseRef-NvidiaProprietary
#
# NVIDIA CORPORATION, its affiliates and licensors retain all intellectual
# property and proprietary rights in and to this material, related
# documentation and any modifications thereto. Any use, reproduction,
# disclosure or distribution of this material and related documentation
# without an express license agreement from NVIDIA CORPORATION or
# its affiliates is strictly prohibited.
# ruff: noqa


# sm107 (Rubin) family of the TriMul inference export: ProjGemmAR restructured for CC 10.7, the other kernels
# shared with the sm100 family.
"""BF16 triangle multiplicative update (inference) for sm_107a.

Custom device work is written in CuTe DSL (tcgen05 GEMMs with fused epilogues,
layer norms, gating, masking, transposes); the triangular contraction uses a
CuTe tcgen05 batched GEMM.

Pipeline (M = B*N*N rows), LayerNorms folded algebraically into the GEMMs:
  1. wfold     : gamma-folded, k-centered bf16 weights + fp32 bias vectors  [CuTe DSL]
  2. proj GEMM : tcgen05 GEMM x Wcat^T; stats warps compute rstd(x) per row;
                 epilogue T[h,b,d,r] = (p+bp)*sigmoid(g+bg)*mask (channel-major)
                                                                   [CuTe DSL]
  3. bmm       : prod[b,d] = A_d B_d^T (outgoing) / A_d^T B_d (incoming) [CuTe DSL]
  4. out GEMM  : dual tcgen05 GEMM prod Wpo^T, x Wgo^T; stats warps compute rstd of
                 prod over d per position; epilogue (..+bpo)*sigmoid(..+bgo)  [CuTe DSL]

For C >= 256 and C == 32 both fused GEMMs use cta_group::2 MMA over 2-CTA clusters
(each CTA stages only half of the B tile); epilogues use packed f32x2 FMAs.
"""
