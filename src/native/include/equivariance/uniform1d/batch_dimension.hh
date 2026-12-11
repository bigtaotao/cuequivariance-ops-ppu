/*
 * Copyright (c) 2023-2024, NVIDIA CORPORATION. All rights reserved.
 *
 * This source code and/or documentation ("Licensed Deliverables") are
 * subject to NVIDIA intellectual property rights under U.S. and
 * international Copyright laws.
 */

#pragma once

namespace kernelcatcher::utils {

/**
 * Describes how a buffer's batch axis is indexed in the generated CUDA kernel.
 *
 * For each batch axis i, BatchDimension defines a function idx(i) that computes
 * the index used to access the buffer at that axis. The kernel provides two
 * iteration variables: batch_idx_i and (in deterministic/transposed mode) tr_idx_i.
 *
 * BatchDimension itself only encodes batched/shared/indirect indexing. The notion of a
 * "transposed axis" (CSR/indptr iteration using tr_idx_i) is provided separately by
 * kernel-generation metadata.
 *
 * The indexing forms a recursive expression language:
 *   - Base cases: kBatched, kShared evaluate to primitive expressions
 *   - Recursive case: kIndexed composes with another index buffer's indexing
 *
 * Given an index buffer reference r and axis i, the generated index expression is:
 *   kBatched:    batch_idx_i
 *   kShared:     0
 *   kIndexed:    idx_r[idx(i) of buffer r]   (recursive composition)
 *
 * Special rule (deterministic/transposed mode): when kIndexed references the *primary*
 * transposed index buffer for axis i (CSR indptr), it short-circuits to tr_idx_i without
 * dereferencing.
 */
enum class BatchDimension : int {
  // idx(i) = batch_idx_i
  // Identity mapping from iteration variable to buffer index.
  kBatched = 0,

  // idx(i) = 0
  // Constant index; buffer is broadcast across this axis.
  kShared = 1,

  // idx(i) = idx_r[idx(i) of r]  where r is the referenced index buffer
  // Indirect indexing through another buffer. The index into r is computed
  // recursively based on r's own BatchDimension for axis i.
  kIndexed = 2,
};

}  // namespace kernelcatcher::utils
