/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: LicenseRef-NvidiaProprietary
 *
 * NVIDIA CORPORATION, its affiliates and licensors retain all intellectual
 * property and proprietary rights in and to this material, related
 * documentation and any modifications thereto. Any use, reproduction,
 * disclosure or distribution of this material and related documentation
 * without an express license agreement from NVIDIA CORPORATION or
 * its affiliates is strictly prohibited.
 */

#pragma once

#include <cuda_bf16.h>
#include <cuda_fp16.h>

#include "utils.h"

// SM120 triangle-attention entries.
//
// The CUDA-free SM120 dispatcher normalizes dense, arbitrary Boolean, and
// prefix-length masking and selects a pre-defined DispatchPlan. The plan's
// catalog row (sm120_fwd_catalog.h) is its compile-time kernel configuration,
// so shape-specific tuning remains resolved before device launch. Set
// CUEQ_TRIATTN_TRACE_DISPATCH=1 to
// print each distinct selected plan once.
//
// Triangle bias follows the SM100f convention: callers convert it to the Q/K/V
// element type before launch, so BF16 Q/K/V consumes BF16 bias and FP16 Q/K/V
// consumes FP16 bias. FP32 user bias is supported by a frontend cast, not by a
// native FP32-bias kernel path.
//
// SM120 uses mma.sync; the SM100f tcgen05 kernels do not run on SM120.
namespace cudnn_fmha {

// Forward pass. DType is the q/k/v/o element type (BF16 or FP16).
template <typename DType>
void run_fmha_sm120(DType* q_ptr,
                    DType* k_ptr,
                    DType* v_ptr,
                    DType* o_ptr,
                    bool* mask_bias_ptr,
                    int* actual_s_kv_ptr,
                    DType* triangle_bias_ptr,
                    float* softmax_lse_ptr,
                    float* softmax_max_ptr,
                    const uint32_t B,
                    const uint32_t I,
                    const uint32_t H,
                    const uint32_t S_qo,
                    const uint32_t S_kv,
                    const uint32_t D,
                    const cudnn_fmha::strides_t& q_strides,
                    const cudnn_fmha::strides_t& k_strides,
                    const cudnn_fmha::strides_t& v_strides,
                    const cudnn_fmha::strides_t& o_strides,
                    const float bmm_scale,
                    void* stream_ = nullptr);

extern template void run_fmha_sm120<__nv_bfloat16>(__nv_bfloat16*,
                                                   __nv_bfloat16*,
                                                   __nv_bfloat16*,
                                                   __nv_bfloat16*,
                                                   bool*,
                                                   int*,
                                                   __nv_bfloat16*,
                                                   float*,
                                                   float*,
                                                   const uint32_t,
                                                   const uint32_t,
                                                   const uint32_t,
                                                   const uint32_t,
                                                   const uint32_t,
                                                   const uint32_t,
                                                   const cudnn_fmha::strides_t&,
                                                   const cudnn_fmha::strides_t&,
                                                   const cudnn_fmha::strides_t&,
                                                   const cudnn_fmha::strides_t&,
                                                   const float,
                                                   void*);

extern template void run_fmha_sm120<__half>(__half*,
                                            __half*,
                                            __half*,
                                            __half*,
                                            bool*,
                                            int*,
                                            __half*,
                                            float*,
                                            float*,
                                            const uint32_t,
                                            const uint32_t,
                                            const uint32_t,
                                            const uint32_t,
                                            const uint32_t,
                                            const uint32_t,
                                            const cudnn_fmha::strides_t&,
                                            const cudnn_fmha::strides_t&,
                                            const cudnn_fmha::strides_t&,
                                            const cudnn_fmha::strides_t&,
                                            const float,
                                            void*);

template <class DType>
__attribute__((visibility("default"))) void run_fmha_bwd_sm120(
  DType* do_ptr,
  DType* o_ptr,
  float* softmax_lse_ptr,
  DType* q_ptr,
  DType* k_ptr,
  DType* v_ptr,
  bool* mask_bias_ptr,
  int* actual_s_kv_ptr,
  DType* triangle_bias_ptr,
  DType* dq_ptr,
  DType* dk_ptr,
  DType* dv_ptr,
  float* triangle_dbias_ptr,
  float* do_o_dot_ptr,
  float* dq_fp32_buf_ptr,
  uint32_t B,
  uint32_t I,
  uint32_t H,
  uint32_t S_qo,
  uint32_t S_kv,
  uint32_t D,
  const cudnn_fmha::strides_t& q_strides,
  const cudnn_fmha::strides_t& k_strides,
  const cudnn_fmha::strides_t& v_strides,
  const cudnn_fmha::strides_t& o_strides,
  const cudnn_fmha::strides_t& do_strides,
  float bmm_scale,
  void* stream);

extern template void run_fmha_bwd_sm120<__nv_bfloat16>(__nv_bfloat16*,
                                                       __nv_bfloat16*,
                                                       float*,
                                                       __nv_bfloat16*,
                                                       __nv_bfloat16*,
                                                       __nv_bfloat16*,
                                                       bool*,
                                                       int*,
                                                       __nv_bfloat16*,
                                                       __nv_bfloat16*,
                                                       __nv_bfloat16*,
                                                       __nv_bfloat16*,
                                                       float*,
                                                       float*,
                                                       float*,
                                                       uint32_t,
                                                       uint32_t,
                                                       uint32_t,
                                                       uint32_t,
                                                       uint32_t,
                                                       uint32_t,
                                                       const cudnn_fmha::strides_t&,
                                                       const cudnn_fmha::strides_t&,
                                                       const cudnn_fmha::strides_t&,
                                                       const cudnn_fmha::strides_t&,
                                                       const cudnn_fmha::strides_t&,
                                                       float,
                                                       void*);

extern template void run_fmha_bwd_sm120<__half>(__half*,
                                                __half*,
                                                float*,
                                                __half*,
                                                __half*,
                                                __half*,
                                                bool*,
                                                int*,
                                                __half*,
                                                __half*,
                                                __half*,
                                                __half*,
                                                float*,
                                                float*,
                                                float*,
                                                uint32_t,
                                                uint32_t,
                                                uint32_t,
                                                uint32_t,
                                                uint32_t,
                                                uint32_t,
                                                const cudnn_fmha::strides_t&,
                                                const cudnn_fmha::strides_t&,
                                                const cudnn_fmha::strides_t&,
                                                const cudnn_fmha::strides_t&,
                                                const cudnn_fmha::strides_t&,
                                                float,
                                                void*);

}  // namespace cudnn_fmha
