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

#include <utility>
#include <vector>

#include "sm107_dispatch.h"
#include "utils.h"

namespace cudnn_fmha {

// Head dimensions and canonical scales the compiled sm107 forward family serves (empty when the
// build has no sm_107a image).
__attribute__((visibility("default"))) std::vector<std::pair<uint32_t, float>> sm107_fwd_profiles();

// Launch footprint of the kernel row run_fmha_sm107 selects for a grid, shape and normalized
// tier on the current device (zeros when the build has no sm_107a image or the tier has no row).
struct sm107_fwd_footprint_t {
  uint32_t required_smem_bytes;  // dynamic shared memory the row's storage needs
  uint32_t launch_smem_bytes;    // dynamic shared memory the launcher requests
  uint32_t tmem_columns;
  uint32_t threads;
  uint32_t min_blocks_per_sm;
  sm107_query_tiling_t query_tiling;
};
__attribute__((visibility("default"))) sm107_fwd_footprint_t sm107_fwd_footprint(
  uint32_t B,
  uint32_t I,
  uint32_t H,
  uint32_t D,
  uint32_t S_qo,
  uint32_t S_kv,
  bool fast,
  sm107_mask_mode_t mask_mode);

// BF16 forward on CC 10.7: `fast` selects the packed-BF16 (true) or FP32 (false) softmax policy;
// the mask policy is normalized from the mask/length inputs.
template <typename DType>
void run_fmha_sm107(DType* q_ptr,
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
                    bool fast,
                    void* stream_ = nullptr);

extern template void run_fmha_sm107<__nv_bfloat16>(__nv_bfloat16*,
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
                                                   bool,
                                                   void*);

}  // namespace cudnn_fmha
