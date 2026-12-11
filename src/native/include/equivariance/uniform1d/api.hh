/*
 * Copyright (c) 2025, NVIDIA CORPORATION. All rights reserved.
 *
 * This source code and/or documentation ("Licensed Deliverables") are
 * subject to NVIDIA intellectual property rights under U.S. and
 * international Copyright laws.
 */

#pragma once

#include "../common/dtypes.hh"  // for Datatype
#include "batch_dimension.hh"   // for BatchDimension
#include <cstdint>
#include <string>
#include <vector>

namespace kernelcatcher::equivariance::uniform_1d {
using namespace kernelcatcher::utils;

enum class Dimension : int { kScalar = 0, kOneDimensional = 1 };

#define KC_UNIFORM_1D_PROBLEM_ARGUMENTS                                                          \
  std::string const &name, Datatype math_dtype, int operand_extent, int num_inputs,              \
    int num_outputs, int num_index, std::vector<Dimension> const &buffer_dim,                    \
    std::vector<int> const &buffer_num_segments,                                                 \
    std::vector<std::vector<BatchDimension>> const &batch_dim,                                   \
    std::vector<std::vector<int>> const &index_configuration,                                    \
    std::vector<int> const &index_extent, std::vector<Datatype> const &dtypes,                   \
    std::vector<std::vector<int>> const &operations, std::vector<int> const &num_paths,          \
    std::vector<int> const &path_indices_start, std::vector<int> const &path_coefficients_start, \
    std::vector<int> const &path_indices, std::vector<double> const &path_coefficients,          \
    std::vector<int> const &batch_sizes

#define KC_UNIFORM_1D_CPU_ARGUMENTS                                   \
  KC_UNIFORM_1D_PROBLEM_ARGUMENTS, std::vector<void*> const &buffers, \
    std::vector<size_t> const &buffer_bytes, bool zero_output_buffers

extern int run_uniform_1d_cpu(KC_UNIFORM_1D_CPU_ARGUMENTS);

extern int run_uniform_1d_cuda(KC_UNIFORM_1D_CPU_ARGUMENTS,
                               bool ignore_first_batch_size_in_cache_key,
                               void* stream);

extern int64_t compile_uniform_1d_cuda(KC_UNIFORM_1D_PROBLEM_ARGUMENTS);

extern int execute_uniform_1d_cuda(int64_t handle,
                                   int first_batch_size,
                                   std::vector<void*> const& buffers,
                                   std::vector<size_t> const& buffer_bytes,
                                   bool zero_output_buffers,
                                   void* stream);

}  // namespace kernelcatcher::equivariance::uniform_1d
