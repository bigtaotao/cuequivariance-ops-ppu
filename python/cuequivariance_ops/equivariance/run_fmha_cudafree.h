/*
 * SPDX-FileCopyrightText: Copyright (c) 2025 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: LicenseRef-NvidiaProprietary
 *
 * NVIDIA CORPORATION, its affiliates and licensors retain all intellectual
 * property and proprietary rights in and to this material, related
 * documentation and any modifications thereto. Any use, reproduction,
 * disclosure or distribution of this material and related documentation
 * without an express license agreement from NVIDIA CORPORATION or
 * its affiliates is strictly prohibited.
 */
#ifndef CUDNN_FMHA_RUN_FMHA_CUDAFREE_H
#define CUDNN_FMHA_RUN_FMHA_CUDAFREE_H

#include <cstdint>  // for uint32_t
#include <optional>
#include <vector>

namespace cudnn_fmha {
using DType = void;

enum class Datatype : uint32_t {
  kFloat32  = 0,
  kFloat64  = 1,
  kFloat16  = 2,
  kBFloat16 = 3,
  kInt32    = 4,
  kInt64    = 5
};

enum class FwdBackend : uint32_t { kGeneric = 0, kSm100f = 1, kSm120f = 2, kSm107a = 3 };

// Resolve the forward backend for a given device capability. `is_bf16` tells BF16 from FP16
// within 16 bits and `bmm_scale` is the softmax scale: the sm107a family is BF16-only and
// qualified for the canonical 1/sqrt(D) of each head dimension.
__attribute__((visibility("default"))) FwdBackend select_fmha_fwd_backend(int bits,
                                                                          bool is_bf16,
                                                                          uint32_t D,
                                                                          uint32_t S_kv,
                                                                          float bmm_scale,
                                                                          int device_major,
                                                                          int device_minor);

__attribute__((visibility("default"))) void run_fmha_for_dtype(
  Datatype dtype,
  DType* q_ptr,              // [B, N, H, S_qo, D]
  DType* k_ptr,              // [B, N, H, S_kv, D]
  DType* v_ptr,              // [B, N, H, S_kv, D]
  DType* o_ptr,              // [B, N, H, S_qo, D] output
  bool* mask_bias_ptr,       // [B, N, 1, 1, S_kv]
  float* triangle_bias_ptr,  // [B, 1, H, S_qo, S_kv]
  float* softmax_lse_ptr,    // [B, N, H, S_qo, 1] output
  float* softmax_max_ptr,    // [B, N, H, S_qo, 1] output
  const uint32_t B,
  const uint32_t I,
  const uint32_t H,
  const uint32_t S_qo,
  const uint32_t S_kv,
  const uint32_t D,
  const float bmm_scale,
  bool use_tf32,
  void* stream = nullptr);

__attribute__((visibility("default"))) void run_fmha_bwd_for_dtype(
  Datatype dtype,
  DType* do_ptr,              // [B, N, H, S_qo, D]
  DType* o_ptr,               // [B, N, H, S_qo, D]
  float* softmax_lse_ptr,     // [B, N, H, S_qo, 1]
  DType* q_ptr,               // [B, N, H, S_qo, D]
  DType* k_ptr,               // [B, N, H, S_kv, D]
  DType* v_ptr,               // [B, N, H, S_kv, D]
  bool* mask_bias_ptr,        // [B, N, 1, 1, S_kv]
  float* triangle_bias_ptr,   // [B, 1, H, S_qo, S_kv]
  DType* dq_ptr,              // [B, N, H, S_qo, D] output
  DType* dk_ptr,              // [B, N, H, S_kv, D] output
  DType* dv_ptr,              // [B, N, H, S_kv, D] output
  float* triangle_dbias_ptr,  // [B, 1, H, S_qo, S_kv] output
  float* do_o_dot_ptr,        // [B, N, H, S_qo, 1] worspace
  float* dq_fp32_buf_ptr,     // [B, N, H, S_qo, D] workspace
  const uint32_t B,
  const uint32_t I,
  const uint32_t H,
  const uint32_t S_qo,
  const uint32_t S_kv,
  const uint32_t D,
  const float bmm_scale,
  bool use_tf32,
  void* stream,
  bool zero_init_dbias_dq_buf = true);

// Shared sanity checking functions for kernel requirements
// These can be called from bindings before invoking kernel functions
__attribute__((visibility("default"))) void validate_fmha_fwd_params(
  int bits,          // Bit width of dtype (16 for FP16/BF16, 32 for FP32, 64 for FP64)
  uint32_t D,        // Head dimension
  bool use_tf32,     // Whether TF32 is requested
  bool use_sm100f);  // Whether SM100f kernel will be used (allows D<=256 for FP16/BF16)

__attribute__((visibility("default"))) void validate_fmha_bwd_params(
  int bits,        // Bit width of dtype (16 for FP16/BF16, 32 for FP32, 64 for FP64)
  bool use_tf32);  // Whether TF32 is requested

// Q [B, I, H, S_qo, D] and K [B, I, H, S_kv, D] extents, before the bindings narrow them
__attribute__((visibility("default"))) void validate_fmha_extents(
  int64_t B, int64_t I, int64_t H, int64_t S_qo, int64_t S_kv, int64_t D);

// Shared kernel selection helpers
// Determine whether to use SM100 kernels based on conditions
__attribute__((visibility("default"))) bool should_use_sm100f_fwd(
  int bits,  // Bit width of dtype (16 for FP16/BF16, 32 for FP32, 64 for FP64)
  bool has_triangle_bias_same_type,  // Whether triangle_bias has same dtype as q/k/v
  uint32_t D,                        // Head dimension
  uint32_t S_kv,                     // Key/value sequence length
  bool mask_or_lengths_supported,    // Dense mask requires lengths; length-only is also valid.
  void* stream,                      // CUDA stream (for device capability check)
  const std::optional<std::vector<int>> device_cc =
    std::nullopt);  // Device capability (compute capability version)

__attribute__((visibility("default"))) bool should_use_sm100f_bwd(
  int bits,  // Bit width of dtype (16 for FP16/BF16, 32 for FP32, 64 for FP64)
  bool has_triangle_bias_same_type,  // Whether triangle_bias has same dtype as q/k/v
  uint32_t D,                        // Head dimension
  bool has_dbias_fp32_buf,           // Whether dbias_fp32_buf_ptr is provided
  void* stream,                      // CUDA stream (for device capability check)
  const std::optional<std::vector<int>> device_cc =
    std::nullopt);  // Device capability (compute capability version)

// True on Rubin hardware when this build lacks sm_107f triangle-attention kernels.
__attribute__((visibility("default"))) bool is_rubin_without_sm107f_support(void* stream);

// Determine whether to use the SM120f forward kernel (compute capability 12.0).
// Mirrors should_use_sm100f_fwd's numeric gating: BF16/FP16, a triangle
// bias with the same dtype as Q/K/V, D in {16, 32, 64, 128}, and positive
// S_kv % 8 == 0. There is no mask-shape restriction: dense input, a
// materialized Boolean mask, and length-only int32 prefixes.
__attribute__((visibility("default"))) bool should_use_sm120f_fwd(
  int bits,  // Bit width of dtype (16 for FP16/BF16, 32 for FP32, 64 for FP64)
  bool has_triangle_bias_same_type,  // Whether triangle_bias has the same dtype as Q/K/V
  uint32_t D,                        // Head dimension
  uint32_t S_kv,                     // Key/value sequence length
  void* stream,                      // CUDA stream (for device capability check)
  const std::optional<std::vector<int>> device_cc =
    std::nullopt);  // Device capability (compute capability version)

// Determine whether the SM120f FP16/BF16 backward family can handle the input.
// Like the forward gate, every {mask, lengths} combination is a complete contract.
__attribute__((visibility("default"))) bool should_use_sm120f_bwd(
  int bits,
  bool has_triangle_bias_same_type,
  uint32_t D,
  uint32_t S_kv,
  void* stream,
  const std::optional<std::vector<int>> device_cc = std::nullopt);

// Determine whether to use the sm107a forward family (compute capability 10.7, BF16 only):
// D in {16, 32, 64, 128} with its canonical scale, positive S_kv % 8 == 0, and S_kv > 64 for
// D <= 64 (lengths that fit the 64-key tile are rejected by the 128-key profiles). Dense Boolean
// masks are consumed in-kernel through an int32 lengths workspace; prefix lengths arrive as
// actual_s_kv.
__attribute__((visibility("default"))) bool should_use_sm107a_fwd(
  int bits,      // Bit width of dtype (16 for FP16/BF16, 32 for FP32, 64 for FP64)
  bool is_bf16,  // Whether the 16-bit dtype is BF16 (the family compiles BF16 only)
  bool has_triangle_bias_same_type,  // Whether triangle_bias has the same dtype as Q/K/V
  uint32_t D,                        // Head dimension
  uint32_t S_kv,                     // Key/value sequence length
  float bmm_scale,                   // Softmax scale
  void* stream,                      // CUDA stream (for device capability check)
  const std::optional<std::vector<int>> device_cc =
    std::nullopt);  // Device capability (compute capability version)

// CUDA-free wrapper for the sm107a forward family (BF16 only). `fast` selects the packed-BF16
// softmax (true) or the FP32 softmax (false).
__attribute__((visibility("default"))) void run_fmha_sm107_for_dtype(
  Datatype dtype,
  void* q_ptr,              // [B, N, H, S_qo, D]
  void* k_ptr,              // [B, N, H, S_kv, D]
  void* v_ptr,              // [B, N, H, S_kv, D]
  void* o_ptr,              // [B, N, H, S_qo, D] output
  bool* mask_bias_ptr,      // [B, N, 1, 1, S_kv] (can be nullptr)
  int* actual_s_kv_ptr,     // [B, N] lengths, or the lengths workspace of a Boolean mask
  void* triangle_bias_ptr,  // [B, 1, H, S_qo, S_kv] (same dtype as q/k/v)
  float* softmax_lse_ptr,   // [B, N, H, S_qo, 1] output
  float* softmax_max_ptr,   // [B, N, H, S_qo, 1] output
  uint32_t B,
  uint32_t I,
  uint32_t H,
  uint32_t S_qo,
  uint32_t S_kv,
  uint32_t D,
  const uint64_t qo_strides[5],
  const uint64_t kv_strides[5],
  float bmm_scale,
  void* stream,
  bool fast);

// CUDA-free wrappers for SM100 kernels (can be called from non-CUDA code)
__attribute__((visibility("default"))) void run_fmha_sm100_for_dtype(
  Datatype dtype,
  void* q_ptr,              // [B, N, H, S_qo, D]
  void* k_ptr,              // [B, N, H, S_kv, D]
  void* v_ptr,              // [B, N, H, S_kv, D]
  void* o_ptr,              // [B, N, H, S_qo, D] output
  bool* mask_bias_ptr,      // [B, N, 1, 1, S_kv] (can be nullptr)
  int* actual_s_kv_ptr,     // [B, N] (can be nullptr)
  void* triangle_bias_ptr,  // [B, 1, H, S_qo, S_kv] (same dtype as q/k/v)
  float* softmax_lse_ptr,   // [B, N, H, S_qo, 1] output
  float* softmax_max_ptr,   // [B, N, H, S_qo, 1] output
  uint32_t B,
  uint32_t I,
  uint32_t H,
  uint32_t S_qo,
  uint32_t S_kv,
  uint32_t D,
  const uint64_t qo_strides[5],
  const uint64_t kv_strides[5],
  float bmm_scale,
  void* stream);

// Layout contract shared by SM100f and SM120f: the loaders issue 16-byte
// vector loads along D, so D must be stride-1, outer strides 16B aligned, and the
// S row stride within int32. Both bindings query this rather than restating it.
__attribute__((visibility("default"))) bool has_vectorizable_qkv_strides(
  const uint64_t qo_strides[5], const uint64_t kv_strides[5], uint32_t element_bytes);

// CUDA-free wrapper for the SM120f kernel (can be called from non-CUDA code).
__attribute__((visibility("default"))) void run_fmha_sm120_for_dtype(
  Datatype dtype,
  void* q_ptr,              // [B, N, H, S_qo, D]
  void* k_ptr,              // [B, N, H, S_kv, D]
  void* v_ptr,              // [B, N, H, S_kv, D]
  void* o_ptr,              // [B, N, H, S_qo, D] output
  bool* mask_bias_ptr,      // [B, N, 1, 1, S_kv] (can be nullptr)
  int* actual_s_kv_ptr,     // [B, N]; supported dims may pass this with a null mask
  void* triangle_bias_ptr,  // [B, 1, H, S_qo, S_kv] (same dtype as q/k/v)
  float* softmax_lse_ptr,   // [B, N, H, S_qo, 1] output
  float* softmax_max_ptr,   // [B, N, H, S_qo, 1] output
  uint32_t B,
  uint32_t I,
  uint32_t H,
  uint32_t S_qo,
  uint32_t S_kv,
  uint32_t D,
  const uint64_t qo_strides[5],
  const uint64_t kv_strides[5],
  float bmm_scale,
  void* stream);

// CUDA-free wrapper for the SM120f backward kernels.
__attribute__((visibility("default"))) void run_fmha_bwd_sm120_for_dtype(
  Datatype dtype,
  void* do_ptr,               // [B, N, H, S_qo, D]
  void* o_ptr,                // [B, N, H, S_qo, D]
  float* softmax_lse_ptr,     // [B, N, H, S_qo, 1]
  void* q_ptr,                // [B, N, H, S_qo, D]
  void* k_ptr,                // [B, N, H, S_kv, D]
  void* v_ptr,                // [B, N, H, S_kv, D]
  bool* mask_bias_ptr,        // [B, N, 1, 1, S_kv] (can be nullptr)
  int* actual_s_kv_ptr,       // [B, N] native prefix lengths (can be nullptr)
  void* triangle_bias_ptr,    // [B, 1, H, S_qo, S_kv] (same dtype as q/k/v)
  void* dq_ptr,               // [B, N, H, S_qo, D] output (same dtype as q)
  void* dk_ptr,               // [B, N, H, S_kv, D] output (same dtype as k)
  void* dv_ptr,               // [B, N, H, S_kv, D] output (same dtype as v)
  float* triangle_dbias_ptr,  // [B, 1, H, S_qo, S_kv] output/workspace (FP32)
  float* do_o_dot_ptr,        // [B, N, H, S_qo, 1] workspace (FP32)
  uint32_t B,
  uint32_t I,
  uint32_t H,
  uint32_t S_qo,
  uint32_t S_kv,
  uint32_t D,
  const uint64_t qo_strides[5],
  const uint64_t kv_strides[5],
  float bmm_scale,
  void* stream);

__attribute__((visibility("default"))) void run_fmha_bwd_sm100_for_dtype(
  Datatype dtype,
  void* q_ptr,                // [B, N, H, S_qo, D]
  void* k_ptr,                // [B, N, H, S_kv, D]
  void* v_ptr,                // [B, N, H, S_kv, D]
  void* o_ptr,                // [B, N, H, S_qo, D]
  bool* mask_bias_ptr,        // [B, N, 1, 1, S_kv] (can be nullptr)
  int* actual_s_kv_ptr,       // [B, N] (can be nullptr)
  void* triangle_bias_ptr,    // [B, 1, H, S_qo, S_kv] (same dtype as q/k/v)
  float* softmax_lse_ptr,     // [B, N, H, S_qo, 1]
  void* do_ptr,               // [B, N, H, S_qo, D]
  void* dq_ptr,               // [B, N, H, S_qo, D] output
  void* dk_ptr,               // [B, N, H, S_kv, D] output
  void* dv_ptr,               // [B, N, H, S_kv, D] output
  void* triangle_dbias_ptr,   // [B, 1, H, S_qo, S_kv] output (same dtype as q/k/v)
  float* do_o_dot_ptr,        // [B, N, H, S_qo, 1] workspace
  float* dq_fp32_buf_ptr,     // [B, N, H, S_qo, D] workspace
  float* dbias_fp32_buf_ptr,  // [B, 1, H, padded_S_qo, padded_S_kv] workspace
  uint32_t B,
  uint32_t I,
  uint32_t H,
  uint32_t S_qo,
  uint32_t S_kv,
  uint32_t D,
  const uint64_t qo_strides[5],
  const uint64_t kv_strides[5],
  float bmm_scale,
  bool zero_init_dbias_dq_buf,  // Whether to zero initialize dq_fp32_buf and dbias_fp32_buf
  void* stream);

// Returns true if FP32 bias is needed for forward pass, false if same-dtype bias is used (SM100
// + SM120 cases) Takes minimal arguments needed to determine bias dtype requirement for forward
// pass
__attribute__((visibility("default"))) bool needs_fp32_bias_fwd(
  int bits,       // Bit width of dtype (16 for FP16/BF16, 32 for FP32, 64 for FP64)
  uint32_t D,     // Head dimension
  uint32_t S_kv,  // Key/value sequence length (for forward pass constraint)
  void* stream);  // CUDA stream (for device capability check)

// Returns true if FP32 bias input is needed for backward pass, false if same-dtype bias is used
// (SM100 + SM120 cases) Takes minimal arguments needed to determine bias input dtype requirement
// for backward pass.
__attribute__((visibility("default"))) bool needs_fp32_bias_bwd(
  int bits,                 // Bit width of dtype (16 for FP16/BF16, 32 for FP32, 64 for FP64)
  uint32_t D,               // Head dimension
  uint32_t S_kv,            // Key/value sequence length (required by SM120)
  bool has_dbias_fp32_buf,  // Whether dbias FP32 workspace buffer is provided (required for SM100)
  void* stream);            // CUDA stream (for device capability check)

// Returns true if backward requires a separate FP32 dQ workspace. SM120f writes dQ directly
// in the 16-bit output; FP32 writes dQ directly in its FP32 output.
__attribute__((visibility("default"))) bool needs_fp32_dq_bwd(int bits,
                                                              uint32_t D,
                                                              uint32_t S_kv,
                                                              void* stream);

// Returns true if backward returns dBias in FP32. SM100f returns same-dtype dBias;
// SM120f and the generic kernels return FP32 dBias.
__attribute__((visibility("default"))) bool needs_fp32_dbias_bwd(int bits,
                                                                 uint32_t D,
                                                                 bool has_dbias_fp32_buf,
                                                                 void* stream);

}  // namespace cudnn_fmha

#endif  // CUDNN_FMHA_RUN_FMHA_CUDAFREE_H
