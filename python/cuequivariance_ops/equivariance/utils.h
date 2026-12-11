/*
 * SPDX-FileCopyrightText: Copyright (c) 2024 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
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

#include <cstdint>
#include <initializer_list>
#include <stdexcept>
#include <string>
#include <type_traits>

#define __FLT_MIN__ 1.17549435082228750796873653722224568e-38F
#define __FLT_MAX__ 3.40282346638528859811704183484516925e+38F

#define FORT_MIN(a, b)      ((a) < (b) ? (a) : (b))
#define FORT_MAX(a, b)      ((a) > (b) ? (a) : (b))
#define FORT_DIV_UP(a, b)   (((a) + (b)-1) / (b))
#define FORT_ROUND_UP(a, b) ((((a) + (b)-1) / (b)) * (b))

namespace cudnn_fmha {

typedef struct AttentionDescriptorWithHeadsPerK {
  // Input parameters
  // b - batch
  // q_h - num heads of q/dq/o/do
  // k_h - num heads of k/dk
  // v_h - num heads of v/dv
  // s_q - max sequence length of q
  // s_kv - max sequence length of kv
  // d - hidden dim (head dim)
  uint32_t b, i, q_h, k_h, v_h, s_q, s_kv, d, q_heads_per_k;
} AttentionDescriptorWithHeadsPerK_t;

typedef struct AttentionDescriptor {
  // Input parameters
  // b - batch
  // q_h - num heads of q/dq/o/do
  // k_h - num heads of k/dk
  // v_h - num heads of v/dv
  // s_q - max sequence length of q
  // s_kv - max sequence length of kv
  // d - hidden dim (head dim)
  uint32_t b, i, q_h, k_h, v_h, s_q, s_kv, d;
} AttentionDescriptor_t;

typedef struct MatrixDescriptor {
  uint32_t Batch, Rows, Columns;
  uint32_t leading_stride;
  uint32_t batch_stride;
} MatrixDescriptor_t;

typedef struct tensor_descriptor {
  static const int MAX_DIMS = 12;

  int64_t num_dims;
  int64_t dims[MAX_DIMS];
  int64_t strides[MAX_DIMS];
} tensor_descriptor;

// Address width of the generic sm80 and the SM120f kernels: NARROW keeps their 32-bit address
// products; WIDE forms every coordinate x stride product of the generic kernels and every product
// of a caller-supplied S-row stride in the SM120f kernels in 64 bits.
enum class offset_width_t { NARROW, WIDE };

template <offset_width_t W>
using offset_t = std::conditional_t<W == offset_width_t::WIDE, int64_t, int>;

// An in-tile load offset of the SM120f kernels.
template <offset_width_t W>
using tile_offset_t = std::conditional_t<W == offset_width_t::WIDE, int64_t, uint32_t>;

typedef struct strides_t {
  int64_t strides[5];

#ifdef __CUDACC__
  template <offset_width_t W>
  __host__ __device__ offset_t<W> at(int i) const
  {
    return static_cast<offset_t<W>>(strides[i]);
  }
  int __host__ __device__ operator[](int i) const { return strides[i]; }
  int64_t __host__ __device__ _0() const { return strides[0]; }
  int64_t __host__ __device__ _1() const { return strides[1]; }
  int64_t __host__ __device__ _2() const { return strides[2]; }
  int __host__ __device__ _3() const { return strides[3]; }
  int __host__ __device__ _4() const { return strides[4]; }
#else
  int64_t operator[](int i) const { return strides[i]; }
#endif

  // operator[] narrows to int: device code reads a stride that can pass 2^31 through _0()/_1()/_2()
  // or at<offset_width_t::WIDE>(); host code reads strides[] at full width.
} strides_t;

// gridDim.y and gridDim.z hold at most 65535 blocks.
inline unsigned int grid_yz(uint64_t blocks, const char* what)
{
  if (blocks > 65535) {
    throw std::runtime_error(std::string("triangle_attention: ") + what + " = " +
                             std::to_string(blocks) +
                             " exceeds the 65535 blocks of a launch-grid dimension");
  }
  return static_cast<unsigned int>(blocks);
}

// The kernels fold B * I into one launch-grid dimension.
inline unsigned int folded_batch_grid(uint32_t B, uint32_t I)
{
  return grid_yz(uint64_t(B) * I, "B * I");
}

// The generic sm80 kernels run NARROW unless one of their 32-bit address products could reach 2^31
// for the contiguous strides their launchers build: the q/k/v/o batch and I strides (read as int,
// multiplied only when B or I exceeds 1), the head and row terms (FP32 bytes at most), and the
// stats, bias and mask offsets. Row terms run to the end of the last 128-row tile.
inline offset_width_t generic_offset_width(
  uint32_t B, uint32_t I, uint32_t H, uint32_t S_qo, uint32_t S_kv, uint32_t D, bool has_mask)
{
  constexpr uint64_t limit = uint64_t(1) << 31;
  const uint64_t b = B, i = I, h = H, d = D;
  const uint64_t pad_qo = FORT_ROUND_UP(uint64_t(S_qo), 128);
  const uint64_t pad_kv = FORT_ROUND_UP(uint64_t(S_kv), 128);
  const auto fits       = [&](uint64_t s, uint64_t pad) {
    return (b < 2 || i * h * s * d < limit) && (i < 2 || h * s * d < limit) &&
           h * pad * d * 4 < limit;
  };
  const bool narrow = fits(S_qo, pad_qo) && fits(S_kv, pad_kv) && b * i * h * pad_qo * 4 < limit &&
                      b * h * pad_qo * pad_kv < limit && (!has_mask || b * i * pad_kv < limit);
  return narrow ? offset_width_t::NARROW : offset_width_t::WIDE;
}

// The SM120f kernels run NARROW unless an S-row stride reaches kSm120NarrowRowStrideLimit. NARROW
// keeps the row-stride products that can stay 32-bit (in-tile load offsets, the K/V and Q/dO tile
// advances, the shared-memory O store and dQ rows) in 32 bits; the largest, the forward's K/V tile
// advance, is 64 rows x stride x 16 bits. The kernels static_assert their products against the
// limit. dQ, dK and dV share Q, K and V's strides.
constexpr int64_t kSm120NarrowRowStrideLimit = int64_t(1) << 21;

inline offset_width_t sm120_offset_width(std::initializer_list<strides_t> operands)
{
  for (const strides_t& s : operands) {
    if (static_cast<uint64_t>(s.strides[3]) >= uint64_t(kSm120NarrowRowStrideLimit)) {
      return offset_width_t::WIDE;
    }
  }
  return offset_width_t::NARROW;
}

// The warp-tiled generator labels the transposed MMA B-operand's row stride in
// _4() rather than _3(). Converts an advertised [B,I,H,S,D] stride vector into
// that convention: K in the forward, K and V in the backward.
inline strides_t transposed_row_strides(const strides_t& s)
{
  return {{s.strides[0], s.strides[1], s.strides[2], s.strides[4], s.strides[3]}};
}

#ifdef __CUDACC__

typedef struct FastDivisor {
  uint32_t val, shr, mul;
} FastDivisor_t;

inline __device__ void fastDivMod(const FastDivisor_t& d,
                                  uint32_t val,
                                  uint32_t& div,
                                  uint32_t& mod)
{
  div = __umulhi((uint32_t)2 * val, d.mul) >> d.shr;
  mod = val - div * d.val;
}

inline __host__ int clz(int x)
{
  for (int i = 31; i >= 0; --i) {
    if ((1 << i) & x) { return 31 - i; }
  }
  return 32;
}

inline __host__ int find_log_2(int x, bool round_up = false)
{
  int a = 31 - clz(x);
  if (round_up) { a += (x & (x - 1)) ? 1 : 0; }
  return a;
}

inline __host__ void setFastDivisor(FastDivisor_t& d, uint32_t val)
{
  uint32_t p = 31 + find_log_2(2 * val, true);
  uint32_t m = (uint32_t)(((1ull << p) + (uint32_t)(2 * val) - 1) / (uint32_t)(2 * val));

  d.val = val;
  d.mul = m;
  d.shr = p - 32;
}

inline int32_t get_smem_limit()
{
  int32_t device;
  int32_t maxSharedMem;
  cudaGetDevice(&device);
  cudaDeviceGetAttribute(&maxSharedMem, cudaDevAttrMaxSharedMemoryPerBlock, device);
  return maxSharedMem;
}

// Helper function to report CUDA errors
extern void report_cuda_error(cudaError_t error, const char* file, int line, const char* call);

// Helper function to check CUDA errors
inline void check_cuda_error(cudaError_t error, const char* file, int line, const char* call)
{
  if (error != cudaSuccess) { report_cuda_error(error, file, line, call); }
}

// Macro to make error checking easier
#define CUDA_CHECK(call) check_cuda_error(call, __FILE__, __LINE__, #call)

typedef enum { FP16 = 0, BF16 = 1, TF32 = 2 } qkv_type_t;

inline __device__ char* get_smem_loc_epilogue(char* smem_addr,
                                              int local_block_id,
                                              int tid,
                                              int local_row,
                                              int column,
                                              size_t element_size,
                                              int block_size,
                                              int bytes_per_ld_qkv,
                                              int row_per_tile)
{
  if (element_size * block_size == 256) {
    // Case 1: 2 * swizzle tile size = block size -> half block per swizzle tile
    int swizzle_col = local_row ^ (column % 8);

    // (local_block_id * 2 + (column / 8)) * row_per_tile * 128: gives offset of corresponding
    // swizzle tile tid * bytes_per_ld_qkv: tid gives number of loads in block swizzle_col * 16B:
    // swizzle_col gives transformed column
    return smem_addr + (local_block_id * 2 + (column / 8)) * row_per_tile * 128 +
           tid * bytes_per_ld_qkv + swizzle_col * 16;
  } else if (element_size * block_size == 128) {
    // Case 2: swizzle tile size = block size -> one block per swizzle tile
    int swizzle_col = local_row ^ (column % 8);

    // local_block_id * row_per_tile * 128: gives offset of corresponding swizzle tile
    // tid * bytes_per_ld_qkv: tid gives number of loads in block
    // swizzle_col * 16B: swizzle_col gives transformed column
    return smem_addr + local_block_id * row_per_tile * 128 + tid * bytes_per_ld_qkv +
           swizzle_col * 16;
  } else if (bytes_per_ld_qkv == 64) {
    int swizzle_col = (local_row / 2) ^ (column);

    return smem_addr + tid * bytes_per_ld_qkv + swizzle_col * 16;
  } else {
    // Case 3: swizzle tile size / 2 = block size -> two blocks per swizzle tile
    int swizzle_col = local_row ^ (column + local_block_id * 4 % 8);

    // (local_block_id / 2) * row_per_tile * 128: gives offset of corresponding swizzle tile
    // tid * bytes_per_ld_qkv: tid gives number of loads in block
    // swizzle_col * 16B: swizzle_col gives transformed column
    return smem_addr + (local_block_id / 2) * row_per_tile * 128 + tid * bytes_per_ld_qkv +
           swizzle_col * 16;
  }
}

#endif  // __CUDACC__

}  // namespace cudnn_fmha
