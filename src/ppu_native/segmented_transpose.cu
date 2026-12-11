/*
 * Copyright (c) 2024, NVIDIA CORPORATION. All rights reserved.
 *
 * This source code and/or documentation ("Licensed Deliverables") are
 * subject to NVIDIA intellectual property rights under U.S. and
 * international Copyright laws.
 *
 * ---------------------------------------------------------------------------
 * RECONSTRUCTED from the proprietary binary `libcue_ops.so`
 * (cuequivariance-ops-cu13 == 0.14.0, LicenseRef-NvidiaProprietary).
 * No original C++ source was available; every non-trivial formula below carries
 * a citation of the form
 *
 *     [PTX <file>]            -> decompiled kernel PTX (sm_100/120/121a fatbin PTX,
 *                                sliced into src/native/ptx/*.ptx)
 *     [PTX <file> @Lnn]       -> line number in that slice
 *     [HOST <addr>]           -> x86-64 disassembly of the exported host wrapper
 *                                in the same .so (address = file offset in .text)
 *
 * Original kernels and their mangled names (verified 1:1 against the .so
 * dynamic symbol table, file decomp/all_syms.txt):
 *
 *   _ZN13kernelcatcher14tensor_product26segmented_transpose_kernelI<DataT>Li4ELb<B>ELi<ILP>EEEvPT_PKS2_PKiill
 *   _ZN13kernelcatcher14tensor_product35segmented_transpose_fallback_kernelI<DataT>Li4ELb<B>EEEvPT_PKS2_PKiill
 *   _ZN13kernelcatcher14tensor_product19segmented_transposeI<DataT>EEvPT_PKS2_PKiillbP11CUstream_st
 *   _ZN13kernelcatcher14tensor_product8smem_tmpE      (extern __shared__ base)
 *
 * Instantiation matrix in the .so (exactly 26 + 8 entries):
 *   float            : ILP = 1,2,4      x B = false,true
 *   double           : ILP = 1,2        x B = false,true
 *   __half           : ILP = 1,2,4,8    x B = false,true
 *   __nv_bfloat16    : ILP = 1,2,4,8    x B = false,true
 *   fallback_kernel  : all 4 dtypes     x B = false,true   (no ILP)
 * Note ILP_max * sizeof(DataT) == 16 for every dtype -> the per-thread access
 * is capped at one 16-byte vector, which is what the host dispatch below checks.
 *
 * Template parameter N: PTX proves N is *not* a vector-width cap.
 *   * every instantiation in the .so has N = 4, for all four data types;
 *   * ILP reaches 8 for 2-byte types, i.e. ILP > N, so N cannot bound ILP;
 *   * no instruction in any body depends on the value 4 except the
 *     `ld.global.v4.u32` of the segment record itself.
 * => Reading adopted: N == number of int32 words per segment record, i.e. the
 *    segment_info record is one int4 (`N` fields). [PTX ...v1_b0 @L62]
 *    AMBIGUOUS: the alternative reading is "N = vector width in elements of a
 *    `VecT<DataT,N>` used only by the host to reason about 16 B alignment"
 *    (then the body would be N-independent, as observed, but N would be
 *    pointless for double, where 4*8 = 32 B > 16 B). Both readings are
 *    consistent with the PTX; only the first explains fp16 needing ILP = 8.
 *
 * ---------------------------------------------------------------------------
 * Reconstructed algorithm (identical for every DataT / ILP / B):
 *
 *   grid  = (batch_size, 1, 1)         one CTA per "row" of `stride` elements
 *   block = (128, 1, 1)                literal 128 (no %ntid.x anywhere in PTX)
 *   smem  = 2 * align_up(stride*sizeof(DataT), 16)
 *
 *   [0, byte_shift)          buffer for the input row
 *   [byte_shift, 2*byte_shift) buffer for the transposed output row
 *   byte_shift = (stride*sizeof(DataT) + 15) & ~15
 *
 *   phase 1  smem_in[i]  = in [batch_id*stride + i]
 *   phase 2  for each segment (off, v1, v2, _) of segment_info:
 *                v1 == 1  -> smem_out[off+j] = smem_in[off+j]      j < v2
 *                v2 == 1  -> smem_out[off+j] = smem_in[off+j]      j < v1
 *                else     -> smem_out[off+j] = smem_in[off + f(j)]
 *                            B == false : f(j) = (j % v1) * v2 + (j / v1)
 *                            B == true  : f(j) = (j % v2) * v1 + (j / v2)
 *   phase 3  out[batch_id*stride + i] = smem_out[i]
 *
 * Meaning of the two B variants: with j = a*v1 + b (a < v2, b < v1),
 *   B == false: out[off + a*v1 + b] = in[off + b*v2 + a]
 *               -> out is the (v2 x v1), in the (v1 x v2) row-major block;
 *   B == true : out[off + a*v2 + b] = in[off + b*v1 + a]   (a < v1, b < v2)
 *               -> out is the (v1 x v2), in the (v2 x v1) row-major block;
 *   the two are exact inverses of each other, which is why
 *   cuequivariance_ops_torch/segmented_transpose.py:54 runs the backward pass
 *   with `not input_contiguous_as_info` on the same segment_info.
 */

#include "common/cudart.hpp"
#include "equivariance/segmented_transpose.cuh"

#include <cstdint>

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#if !defined(KC_PORT_GENERIC_BACKEND)
#define KC_PORT_GENERIC_BACKEND 0
#endif

#if !defined(KC_PORT_WITH_NVTX)
#define KC_PORT_WITH_NVTX 0
#endif

#if KC_PORT_WITH_NVTX
#include "common/nvtx.hpp"
#endif

namespace kernelcatcher::tensor_product {

/**
 * @brief dynamic shared memory base.
 *
 * [PTX every slice @ declaration] `.extern .shared .align 16 .b8
 *      _ZN13kernelcatcher14tensor_product8smem_tmpE[];`
 * and every body addresses it with a 32-bit shared-space move:
 * [PTX segmented_transpose_f32_v1_b0 @L46] `mov.b32 %r11, _ZN...8smem_tmpE;`
 * => it must be a namespace-scope `extern __shared__` declaration (not a
 *    function-local one), otherwise the mangled name would carry function scope.
 */
extern __shared__ __align__(16) uint8_t smem_tmp[];

namespace detail {

/// [PTX every slice] every cooperative loop steps by the literal 128 and
/// `%ntid.x` is never read -> the block size is a compile-time constant.
constexpr int32_t kBlockSize = 128;

/// number of int32 words per segment_info record == template parameter N.
/// [PTX segmented_transpose_f32_v1_b0 @L69] `ld.global.v4.u32 {%r14,%r15,%r16,%r17},
///      [%rd17];` with `%rd17 = segment_info + (s*4)*4` -> 4 fields per segment.
constexpr int32_t kSegInfoWords = 4;

/// [PTX segmented_transpose_f32_v1_b0 @L24-L30]
///   shl.b64 %rd8, %rd6, 2      ; stride * sizeof(float)
///   add.s64 %rd9, %rd8, 15
///   ...                        ; signed round-to-zero correction
///   and.b32 %r1, %r7, -16      ; (stride*sizeof(DataT) + 15) & ~15
__host__ __device__ __forceinline__ constexpr int32_t align_up_16(int64_t n)
{
  return static_cast<int32_t>((n + 15) & ~static_cast<int64_t>(15));
}

/// Vector type of exactly BYTES bytes. Chosen so that the generated access
/// widths match the PTX: 4 B -> ld.u32, 8 B -> ld.v2.u32, 16 B -> ld.v4.u32
/// (e.g. fp16 with ILP = 8 uses `ld.global.v4.u32` == 16 B).
template <int BYTES>
struct byte_vector;

template <>
struct byte_vector<2> {
  using type = uint16_t;
};
template <>
struct byte_vector<4> {
  using type = uint32_t;
};
template <>
struct byte_vector<8> {
  using type = uint2;
};
template <>
struct byte_vector<16> {
  using type = uint4;
};

/// Bit-copy word of sizeof(DataT) bytes. The PTX of phase 2 is *untyped*
/// (ld.shared.b16 for fp16/bf16, .b32 for fp32, .b64 for fp64 -> [PTX
/// segmented_transpose_f32_v1_b0 @L82]; [PTX ..._fallback_f32_b0 @L53];
/// dump, double/ILP=2 slice @L82 = ld.shared.b64), i.e. the segment copy moves bits, not
/// values. Reproduced with this word type so no implicit conversion can appear.
template <int BYTES>
struct bit_word;
template <>
struct bit_word<2> {
  using type = uint16_t;
};
template <>
struct bit_word<4> {
  using type = uint32_t;
};
template <>
struct bit_word<8> {
  using type = uint64_t;
};

/**
 * @brief row copy that is vectorised `ILP` elements per thread.
 *
 * Requires the host to have verified `is_aligned<DataT, ILP*sizeof(DataT)>`
 * (both pointers and `stride`), which is exactly what the host wrapper does
 * [HOST 0x43409-0x4342b] before picking this kernel.
 *
 * [PTX segmented_transpose_f32_v4_b0 @L32-L55] (ILP = 4, float)
 *   mul.wide.u32 %rd26, %r2, 4      ; i0 = tid * ILP
 *   setp.le.s64  %p2, %rd6, %rd26   ; if (stride <= i0) skip
 *   ld.global.v4.u32 {..}, [%rd13]  ; 16 B per thread
 *   st.shared.v4.u32 [%rd14], {..}
 *   add.s64 %rd24, %rd24, 512       ; i += 128 * ILP   (elements)
 *   setp.gt.s64 %p3, %rd6, %rd24
 * [PTX segmented_transpose_f32_v1_b0 @L151-L157] identical shape, `ld.shared.u32`
 * + `st.global.u32`, step 512 B == 128 * 1 element, i.e. the same helper used in
 * the opposite direction.
 */
template <int ILP, typename DataT>
__device__ __forceinline__ void copy_row(DataT* dst, const DataT* src, int64_t n, int32_t tid)
{
#if KC_PORT_GENERIC_BACKEND
  // Generic / no-vector backend (真武 810E / hgcc, or any target where the
  // 16 B vector moves are not desirable): element-wise, semantically identical,
  // only the access width degenerates. No TMA / no `uint4` is used anywhere in
  // this file, so this is the only thing that has to change for such targets.
  (void)ILP;
  // [PTX every slice] every loop carries `.pragma "nounroll"` -> the source had
  // `#pragma unroll 1`; reproduced here so the emitted loops keep the same shape.
#pragma unroll 1
  for (int64_t i = tid; i < n; i += kBlockSize) { dst[i] = src[i]; }
#else
  using VecT = typename byte_vector<ILP * static_cast<int>(sizeof(DataT))>::type;
  constexpr int64_t kStep = static_cast<int64_t>(kBlockSize) * ILP;
#pragma unroll 1
  for (int64_t i = static_cast<int64_t>(tid) * ILP; i < n; i += kStep) {
    *reinterpret_cast<VecT*>(dst + i) = *reinterpret_cast<const VecT*>(src + i);
  }
#endif
}

/**
 * @brief the shared-memory permutation of one batch row (phase 2).
 *
 * [PTX segmented_transpose_f32_v1_b0 @L63-L136], for B == false:
 *   @L69  ld.global.v4.u32 {%r14,%r15,%r16,%r17}   ; (off, v1, v2, unused)
 *   @L71  setp.ne.b32 %p5, %r15, 1                 ; v1 == 1 ?
 *   @L73  setp.ge.s32 %p11, %r2, %r16              ; tid < v2
 *   @L82-L84  add.s32 %r36,%r47,%r14 ; ld.shared.b32 ; add.s32 %r41,%r39,%r1 ; st.shared.b32
 *             -> smem_out[off+j] = smem_in[off+j],  j = tid, tid+128, ... < v2
 *   @L90  setp.eq.b32 %p6, %r16, 1                 ; else v2 == 1 ?
 *   @L118-L129 -> same 1-D copy with extent v1 (ld/st at L126-L128)
 *   --- 2-D branch, both dims > 1 ---
 *   @L92  mul.lo.s32 %r4, %r16, %r15               ; n = v2 * v1
 *   @L101 div.s32  %r21, %r50, %r15                ; j / v1
 *   @L102 mul.lo.s32 %r22, %r21, %r15
 *   @L103 sub.s32  %r23, %r50, %r22                ; j % v1
 *   @L104 mad.lo.s32 %r24, %r23, %r16, %r14        ; (j%v1) * v2 + off
 *   @L105 add.s32  %r25, %r24, %r21                ; + j/v1   -> f(j), B == false
 *   @L109-L110 ld.shared / st.shared at smem_out + (off + j)
 * For B == true the same block becomes [PTX segmented_transpose_f32_v1_b1 @L101-L105]
 *   div.s32  %r21, %r50, %r16                      ; j / v2
 *   sub.s32  %r23, %r50, %r22                      ; j % v2
 *   add.s32  %r24, %r21, %r14                      ; off + j/v2
 *   mad.lo.s32 %r25, %r23, %r15, %r24              ; (j%v2) * v1 + off + j/v2
 * i.e. B only swaps the roles of v1 and v2 in the source index; the
 * destination index `off + j` is identical in both variants.
 *
 * Note the destination pointer is strength-reduced in the PTX
 * (`add.s32 %r49, %r49, 512` == +128 elements [PTX ...v1_b0 @L112]), so writes are coalesced while
 * the reads are the strided side.
 */
template <typename DataT, bool B>
__device__ __forceinline__ void transpose_segments(DataT* dst,
                                                   const DataT* src,
                                                   const int32_t* segment_info,
                                                   int32_t num_segments,
                                                   int32_t tid)
{
  using WordT = typename bit_word<static_cast<int>(sizeof(DataT))>::type;
  const WordT* const sw = reinterpret_cast<const WordT*>(src);
  WordT* const dw = reinterpret_cast<WordT*>(dst);
#pragma unroll 1
  for (int32_t s = 0; s < num_segments; ++s) {
    const int4 info = *reinterpret_cast<const int4*>(segment_info + kSegInfoWords * s);
    const int32_t off = info.x;
    const int32_t v1 = info.y;
    const int32_t v2 = info.z;
    // info.w is loaded by the PTX but never used (no 4th field is read anywhere).
    if (v1 == 1) {
#pragma unroll 1
      for (int32_t j = tid; j < v2; j += kBlockSize) { dw[off + j] = sw[off + j]; }
    } else if (v2 == 1) {
#pragma unroll 1
      for (int32_t j = tid; j < v1; j += kBlockSize) { dw[off + j] = sw[off + j]; }
    } else {
      const int32_t n = v1 * v2;
#pragma unroll 1
      for (int32_t j = tid; j < n; j += kBlockSize) {
        int32_t src_idx;
        if constexpr (B) {
          src_idx = off + (j % v2) * v1 + (j / v2);
        } else {
          src_idx = off + (j % v1) * v2 + (j / v1);
        }
        dw[off + j] = sw[src_idx];
      }
    }
  }
}

}  // namespace detail

/**
 * @brief shared-memory (two-pass) transpose of one batch row per CTA.
 *
 * Signature is fixed by the mangled name:
 *   ...segmented_transpose_kernelIfLi4ELb0ELi1EEEvPT_PKS2_PKiill
 *   -> (DataT*, const DataT*, const int32_t*, int32_t, int64_t, int64_t)
 * [PTX ...v1_b0 @L2-L7] params 0/1/2 = u64 pointers, 3 = u32, 4/5 = u64.
 */
template <typename DataT, int N, bool B, int ILP>
__global__ void segmented_transpose_kernel(DataT* tensor_transpose,
                                          const DataT* tensor,
                                          const int32_t* segment_info,
                                          int32_t num_segments,
                                          int64_t batch_size,
                                          int64_t stride)
{
  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  const int64_t batch_id = static_cast<int64_t>(blockIdx.x);

  // [PTX ...v1_b0 @L22] setp.le.s64 %p1, %rd7, %rd1 ; @%p1 bra EXIT
  if (batch_size <= batch_id) { return; }

  // [PTX ...v1_b0 @L24-L30] byte_shift = (stride*sizeof(DataT)+15) & ~15
  const int32_t byte_shift = detail::align_up_16(stride * static_cast<int64_t>(sizeof(DataT)));

  // [PTX ...v1_b0 @L35] mul.lo.s64 %rd2, %rd6, %rd1  -> row base, 64-bit
  const int64_t batch_offset = batch_id * stride;

  DataT* const smem_in  = reinterpret_cast<DataT*>(smem_tmp);
  DataT* const smem_out = reinterpret_cast<DataT*>(smem_tmp + byte_shift);

  // ---- phase 1: global -> shared -------------------------------------------
  // [PTX ...v1_b0 @L37-L55]
  detail::copy_row<ILP>(smem_in, tensor + batch_offset, stride, tid);

  // [PTX ...v1_b0 @L57] bar.sync 0
  __syncthreads();

  // ---- phase 2: permute inside shared memory -------------------------------
  // [PTX ...v1_b0 @L58-L59] setp.lt.s32 %p4, %r5, 1 ; @%p4 bra (skip phase 2)
  if (num_segments > 0) {
    detail::transpose_segments<DataT, B>(smem_out, smem_in, segment_info, num_segments, tid);
  }

  // [PTX ...v1_b0 @L137-L138] bar.sync 0, executed by every thread
  __syncthreads();

  // ---- phase 3: shared -> global ------------------------------------------
  // [PTX ...v1_b0 @L140-L160]
  detail::copy_row<ILP>(tensor_transpose + batch_offset, smem_out, stride, tid);
}

/**
 * @brief no-shared-memory variant; used when 2*align16(stride*sizeof) does not
 *        fit into the device's opt-in shared memory per block.
 *
 * Mangling fixes the template list to <DataT, int N, bool B> (no ILP).
 * The whole row is read/written straight from global memory; the only legal
 * access pattern is the segment copy itself.
 *
 * [PTX segmented_transpose_fallback_f32_b0 @L20-L27]
 *   cvta.to.global ...            ; pointers are used as generic -> global
 *   setp.le.s64 %p1, %rd8, %rd10  ; batch_size <= blockIdx.x -> exit
 *   setp.lt.s32 %p2, %r6, 1       ; num_segments < 1 -> exit
 *   or.pred %p3, %p1, %p2
 * [.. @L46] 1-D branches use a *32-bit* element base:
 *   add.s32 %r3, %r8, %r2         ; off + (int32)(stride*blockIdx.x)
 * [.. @L83-L94] the transposing branch uses the 64-bit base plus a 32-bit
 *   relative index: `cvt.s64.s32 %rd14, %r8; add.s64 %rd15, %rd4, %rd14` with
 *   `%rd4 = stride*blockIdx.x + tid`.
 * That asymmetry is reproduced verbatim below.
 */
template <typename DataT, int N, bool B>
__global__ void segmented_transpose_fallback_kernel(DataT* tensor_transpose,
                                                   const DataT* tensor,
                                                   const int32_t* segment_info,
                                                   int32_t num_segments,
                                                   int64_t batch_size,
                                                   int64_t stride)
{
  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  const int64_t batch_id = static_cast<int64_t>(blockIdx.x);
  if (batch_size <= batch_id) { return; }
  if (num_segments < 1) { return; }

  const int64_t batch_offset = stride * batch_id;
  // [PTX fallback_f32_b0 @L30] cvt.u32.u64 %r2, %rd3  -> 32-bit truncation.
  // AMBIGUOUS: the truncation is what the PTX does; the "correct" reading would
  // be a 64-bit base, and the two differ only for tensors with >= 2^31 elements.
  const int32_t batch_offset_32 = static_cast<int32_t>(batch_offset);
  const int64_t tid_offset = batch_offset + tid;
  using WordT = typename detail::bit_word<static_cast<int>(sizeof(DataT))>::type;
  const WordT* const tw = reinterpret_cast<const WordT*>(tensor);
  WordT* const ow = reinterpret_cast<WordT*>(tensor_transpose);

#pragma unroll 1
  for (int32_t s = 0; s < num_segments; ++s) {
    const int4 info = *reinterpret_cast<const int4*>(segment_info + detail::kSegInfoWords * s);
    const int32_t off = info.x;
    const int32_t v1 = info.y;
    const int32_t v2 = info.z;
    if (v1 == 1) {
      const int64_t base = static_cast<int64_t>(off) + batch_offset;
#pragma unroll 1
      for (int32_t j = tid; j < v2; j += detail::kBlockSize) {
        const int64_t i = base + j;
        ow[i] = tw[i];
      }
    } else if (v2 == 1) {
      const int64_t base = static_cast<int64_t>(off) + batch_offset;
#pragma unroll 1
      for (int32_t j = tid; j < v1; j += detail::kBlockSize) {
        const int64_t i = base + j;
        ow[i] = tw[i];
      }
    } else {
      const int32_t n = v1 * v2;
      int64_t dst_idx = tid_offset + off;
#pragma unroll 1
      for (int32_t j = tid; j < n; j += detail::kBlockSize) {
        int32_t src_idx;
        if constexpr (B) {
          src_idx = off + (j % v2) * v1 + (j / v2);
        } else {
          src_idx = off + (j % v1) * v2 + (j / v1);
        }
        ow[dst_idx] = tw[batch_offset + src_idx];
        dst_idx += detail::kBlockSize;
      }
    }
  }
}

namespace detail {

/**
 * @brief grid/block/shared-memory computation + kernel selection.
 *
 * [HOST 0x412a0-0x41540] (launcher of the 16 B variant, float):
 *   test r8,r8 / jne        -> `if (batch_size == 0) return;`
 *   lea rax,[r9*4]          -> stride * sizeof(DataT)
 *   lea rbx,[rax+0x1e] ; add rax,0xf ; cmovns ; sar rbx,4 ; shl rbx,5
 *                           -> ((stride*sizeof+15)/16)*32 == 2*align16(stride*sizeof)
 *   cmp rax,rbx / jl        -> compare against the device opt-in smem limit
 *   mov esi,8 ; call        -> cudaFuncSetAttribute(kernel, 8 == MaxDynamicSharedMemorySize, smem)
 *   movabs rdx,0x100000080  -> blockDim = (128, 1)
 *   mov [rsp+0xa4],r12d     -> gridDim  = (batch_size, 1)
 *   call 227030             -> __cudaPushCallConfiguration(grid, block, smem, stream)
 * [HOST 0x417c8-0x41854] the smem-too-large branch launches the fallback kernel
 *   with `xor r8d,r8d` (smem = 0) and the same grid/block, no opt-in call.
 * [HOST 0x4131d-0x4134b] the limit itself comes from a cached device property
 *   queried with attribute 0x61 (= 97 = cudaDevAttrMaxSharedMemoryPerBlockOptin),
 *   i.e. utils::get_max_smem_per_block_optin().
 */
template <typename DataT, int N, int ILP>
void launch(DataT* tensor_transpose,
            const DataT* tensor,
            const int32_t* segment_info,
            int32_t num_segments,
            int64_t batch_size,
            int64_t stride,
            bool input_contiguous_as_info,
            cudaStream_t stream)
{
  // [HOST 0x412d1] if (batch_size == 0) return;
  if (batch_size == 0) { return; }

  const int32_t byte_shift = align_up_16(stride * static_cast<int64_t>(sizeof(DataT)));
  const size_t smem_bytes = static_cast<size_t>(byte_shift) * 2;

  const dim3 grid(static_cast<unsigned int>(batch_size), 1, 1);
  const dim3 block(static_cast<unsigned int>(kBlockSize), 1, 1);

  // Note on B polarity vs input_contiguous_as_info (verified against
  // cuequivariance_torch/primitives/transpose.py:_transpose_segments_fx):
  //   input_contiguous_as_info == true : input is (v1, v2) row-major -> output is (v2, v1)
  //       => out[off + j] = in[off + (j % v1) * v2 + (j / v1)]  (B == false)
  //   input_contiguous_as_info == false: input is (v2, v1) row-major -> output is (v1, v2)
  //       => out[off + j] = in[off + (j % v2) * v1 + (j / v2)]  (B == true)
  if (smem_bytes > static_cast<size_t>(utils::get_max_smem_per_block_optin())) {
    if (input_contiguous_as_info) {
      segmented_transpose_fallback_kernel<DataT, N, false>
        <<<grid, block, 0, stream>>>(tensor_transpose, tensor, segment_info, num_segments,
                                    batch_size, stride);
    } else {
      segmented_transpose_fallback_kernel<DataT, N, true>
        <<<grid, block, 0, stream>>>(tensor_transpose, tensor, segment_info, num_segments,
                                    batch_size, stride);
    }
    return;
  }

  if (input_contiguous_as_info) {
    utils::set_smem_optin(static_cast<int32_t>(smem_bytes),
                          segmented_transpose_kernel<DataT, N, false, ILP>);
    segmented_transpose_kernel<DataT, N, false, ILP>
      <<<grid, block, smem_bytes, stream>>>(tensor_transpose, tensor, segment_info, num_segments,
                                           batch_size, stride);
  } else {
    utils::set_smem_optin(static_cast<int32_t>(smem_bytes),
                          segmented_transpose_kernel<DataT, N, true, ILP>);
    segmented_transpose_kernel<DataT, N, true, ILP>
      <<<grid, block, smem_bytes, stream>>>(tensor_transpose, tensor, segment_info, num_segments,
                                           batch_size, stride);
  }
}

}  // namespace detail

/**
 * @brief host entry point, signature fixed by the API header
 *        (equivariance/segmented_transpose.cuh:16).
 *
 * Vector-width selection, recovered from the exported wrapper:
 * [HOST 0x43409-0x4342b] (float)
 *      mov rax,rbp ; or rax,r12 ; test al,0xf ; jne next      ; (out|in) % 16
 *      lea rdx,[r9*4] ; and edx,0xc ; jne next                ; (stride*4) % 16
 *   -> `utils::is_aligned<DataT,16>({out,in},{stride})` exactly (see
 *      common/cudart.hpp::is_aligned: ALIGN % sizeof, each pointer, then
 *      (size*sizeof) % ALIGN); success selects the 16-byte kernel.
 * [HOST 0x43470-0x434c1] then `(out|in) % 8` and `stride % 2` -> the 8-byte
 *      kernel, otherwise the 4-byte (i.e. scalar) kernel.
 * [HOST double 0x44d83-0x44dec] only two levels: 16 B (== stride even) -> ILP 2,
 *      else ILP 1.
 * [HOST half 0x4ac95-0x4ad38] four levels: 16 B -> ILP 8, 8 B -> 4, 4 B -> 2,
 *      else 1.
 * => the chain is uniform: take the largest access width W in {16,8,4,2} bytes
 *    with is_aligned<DataT,W>({out,in},{stride}) and use ILP = W/sizeof(DataT);
 *    W == sizeof(DataT) needs no check (any DataT* is at least that aligned).
 *    This reproduces the .so instantiation set exactly:
 *    float -> {4,2,1}, double -> {2,1}, __half/__nv_bfloat16 -> {8,4,2,1}.
 */
template <typename DataT>
void segmented_transpose(DataT* tensor_transpose,
                         const DataT* tensor,
                         const int32_t* segment_info,
                         int32_t num_segments,
                         int64_t batch_size,
                         int64_t stride,
                         bool input_contiguous_as_info,
                         cudaStream_t stream)
{
#if KC_PORT_WITH_NVTX
  // [HOST 0x433e5/0x433f6] the wrapper opens the profiler range whose name is the
  // literal "kernelcatcher::tensor_product::segmented_transpose"
  // (.rodata @0x2b6590) and closes it with utils::pop_range() on every exit path.
  utils::range_guard range("kernelcatcher::tensor_product::segmented_transpose");
#endif
  constexpr int kMaxILP = 16 / static_cast<int>(sizeof(DataT));  // 8 / 4 / 2
  const size_t stride_z = static_cast<size_t>(stride);

  if (utils::is_aligned<DataT, 16>({tensor_transpose, tensor}, {stride_z})) {
    detail::launch<DataT, detail::kSegInfoWords, kMaxILP>(
      tensor_transpose, tensor, segment_info, num_segments, batch_size, stride,
      input_contiguous_as_info, stream);
  } else if constexpr (kMaxILP >= 4) {
    if (utils::is_aligned<DataT, 8>({tensor_transpose, tensor}, {stride_z})) {
      detail::launch<DataT, detail::kSegInfoWords, 8 / static_cast<int>(sizeof(DataT))>(
        tensor_transpose, tensor, segment_info, num_segments, batch_size, stride,
        input_contiguous_as_info, stream);
    } else if constexpr (kMaxILP >= 8) {
      if (utils::is_aligned<DataT, 4>({tensor_transpose, tensor}, {stride_z})) {
        detail::launch<DataT, detail::kSegInfoWords, 4 / static_cast<int>(sizeof(DataT))>(
          tensor_transpose, tensor, segment_info, num_segments, batch_size, stride,
          input_contiguous_as_info, stream);
      } else {
        detail::launch<DataT, detail::kSegInfoWords, 1>(
          tensor_transpose, tensor, segment_info, num_segments, batch_size, stride,
          input_contiguous_as_info, stream);
      }
    } else {
      detail::launch<DataT, detail::kSegInfoWords, 1>(
        tensor_transpose, tensor, segment_info, num_segments, batch_size, stride,
        input_contiguous_as_info, stream);
    }
  } else {
    detail::launch<DataT, detail::kSegInfoWords, 1>(
      tensor_transpose, tensor, segment_info, num_segments, batch_size, stride,
      input_contiguous_as_info, stream);
  }

  // [HOST 0x4344a] the wrapper checks cudaGetLastError() right after the launch
  // and throws a formatted exception on failure.
  RAFT_CUDA_TRY(cudaGetLastError());
}

// ---------------------------------------------------------------------------
// explicit instantiations: exactly the symbols present in libcue_ops.so
// (decomp/all_syms.txt, 26 vectorised + 8 fallback).
// ---------------------------------------------------------------------------

// clang-format off
template void segmented_transpose<float>(
  float*, const float*, const int32_t*, int32_t, int64_t, int64_t, bool, cudaStream_t);
template void segmented_transpose<double>(
  double*, const double*, const int32_t*, int32_t, int64_t, int64_t, bool, cudaStream_t);
template void segmented_transpose<__half>(
  __half*, const __half*, const int32_t*, int32_t, int64_t, int64_t, bool, cudaStream_t);
template void segmented_transpose<__nv_bfloat16>(
  __nv_bfloat16*, const __nv_bfloat16*, const int32_t*, int32_t, int64_t, int64_t, bool,
  cudaStream_t);

#define KC_SEGMENTED_TRANSPOSE_INSTANTIATE_KERNEL(DataT, ILP)                                     \
  template __global__ void segmented_transpose_kernel<DataT, 4, false, ILP>(                      \
    DataT*, const DataT*, const int32_t*, int32_t, int64_t, int64_t);                             \
  template __global__ void segmented_transpose_kernel<DataT, 4, true, ILP>(                       \
    DataT*, const DataT*, const int32_t*, int32_t, int64_t, int64_t);

#define KC_SEGMENTED_TRANSPOSE_INSTANTIATE_FALLBACK(DataT)                                        \
  template __global__ void segmented_transpose_fallback_kernel<DataT, 4, false>(                  \
    DataT*, const DataT*, const int32_t*, int32_t, int64_t, int64_t);                             \
  template __global__ void segmented_transpose_fallback_kernel<DataT, 4, true>(                   \
    DataT*, const DataT*, const int32_t*, int32_t, int64_t, int64_t);

// float: 16 B == 4 elements -> ILP in {1,2,4}
KC_SEGMENTED_TRANSPOSE_INSTANTIATE_KERNEL(float, 1)
KC_SEGMENTED_TRANSPOSE_INSTANTIATE_KERNEL(float, 2)
KC_SEGMENTED_TRANSPOSE_INSTANTIATE_KERNEL(float, 4)
// double: 16 B == 2 elements -> ILP in {1,2}
KC_SEGMENTED_TRANSPOSE_INSTANTIATE_KERNEL(double, 1)
KC_SEGMENTED_TRANSPOSE_INSTANTIATE_KERNEL(double, 2)
// 2-byte types: 16 B == 8 elements -> ILP in {1,2,4,8}
KC_SEGMENTED_TRANSPOSE_INSTANTIATE_KERNEL(__half, 1)
KC_SEGMENTED_TRANSPOSE_INSTANTIATE_KERNEL(__half, 2)
KC_SEGMENTED_TRANSPOSE_INSTANTIATE_KERNEL(__half, 4)
KC_SEGMENTED_TRANSPOSE_INSTANTIATE_KERNEL(__half, 8)
KC_SEGMENTED_TRANSPOSE_INSTANTIATE_KERNEL(__nv_bfloat16, 1)
KC_SEGMENTED_TRANSPOSE_INSTANTIATE_KERNEL(__nv_bfloat16, 2)
KC_SEGMENTED_TRANSPOSE_INSTANTIATE_KERNEL(__nv_bfloat16, 4)
KC_SEGMENTED_TRANSPOSE_INSTANTIATE_KERNEL(__nv_bfloat16, 8)

KC_SEGMENTED_TRANSPOSE_INSTANTIATE_FALLBACK(float)
KC_SEGMENTED_TRANSPOSE_INSTANTIATE_FALLBACK(double)
KC_SEGMENTED_TRANSPOSE_INSTANTIATE_FALLBACK(__half)
KC_SEGMENTED_TRANSPOSE_INSTANTIATE_FALLBACK(__nv_bfloat16)

#undef KC_SEGMENTED_TRANSPOSE_INSTANTIATE_KERNEL
#undef KC_SEGMENTED_TRANSPOSE_INSTANTIATE_FALLBACK
// clang-format on

}  // namespace kernelcatcher::tensor_product
