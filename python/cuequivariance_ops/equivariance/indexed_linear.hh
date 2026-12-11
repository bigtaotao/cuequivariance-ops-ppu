/*
 * Copyright (c) 2025, NVIDIA CORPORATION. All rights reserved.
 *
 * This source code and/or documentation ("Licensed Deliverables") are
 * subject to NVIDIA intellectual property rights under U.S. and
 * international Copyright laws.
 */

#pragma once

#include "common/dtypes.hh"  // for Datatype
#include <cstddef>

#ifndef CUEQUIVARIANCE_OPS_WITH_CUBLAS
#pragma message( \
    "indexed_linear functions require cuBLAS support. Set CUEQUIVARIANCE_OPS_WITH_CUBLAS=1 environment variable before building to enable indexed_linear functionality. When cuBLAS is disabled, indexed_linear functions will return error codes.")
#endif

namespace kernelcatcher::equivariance::indexed_linear {
using namespace kernelcatcher::utils;  // for Datatype

inline constexpr size_t kIndexedLinearCubTempAlignment     = 256;
inline constexpr size_t kIndexedLinearCubTempFallbackBytes = 1024;

inline size_t indexed_linear_fixed_workspace_size(int C)
{
  return static_cast<size_t>(C) * (3 * sizeof(void*) + sizeof(int));
}

inline size_t indexed_linear_workspace_size_for_cub_temp(int C, size_t cub_temp_bytes)
{
  return indexed_linear_fixed_workspace_size(C) + cub_temp_bytes + kIndexedLinearCubTempAlignment;
}

size_t get_indexed_linear_cub_temp_bytes(int C, void* stream);
size_t get_indexed_linear_workspace_size(int C, void* stream);

#define KC_INDEXED_LINEAR_DECL_ARGUMENTS                                                  \
  const void *ptr_A, const void *ptr_B, const int *counts, void *ptr_C, Datatype dtype_A, \
    Datatype dtype_B, Datatype dtype_D, int Z, int C, int u, int v, double coefficient,   \
    int compute_type, void *workspace, size_t workspace_size, void *stream

#define KC_INDEXED_LINEAR_ARGUMENTS                                                              \
  ptr_A, ptr_B, counts, ptr_C, dtype_A, dtype_B, dtype_D, Z, C, u, v, coefficient, compute_type, \
    workspace, workspace_size, stream

int run_indexed_linear_B(  // ptr_A  Zu
                           // ptr_B  Cuv or Cvu
                           // ptr_C  Zv
  bool transpose_B,
  KC_INDEXED_LINEAR_DECL_ARGUMENTS);

int run_indexed_linear_C(  // ptr_A  Zu
                           // ptr_B  Zv
                           // ptr_C  Cuv
  KC_INDEXED_LINEAR_DECL_ARGUMENTS);

}  // namespace kernelcatcher::equivariance::indexed_linear
