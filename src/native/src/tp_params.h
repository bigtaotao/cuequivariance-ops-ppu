// SPDX-FileCopyrightText: Copyright (c) 2026 portkit contributors
// SPDX-License-Identifier: Apache-2.0
//
// Reconstructed kernel-parameter structs of cuEquivariance 0.14.0 `libcue_ops.so`
// (namespace kernelcatcher::tensor_product).
//
// ---------------------------------------------------------------------------
// How these layouts were recovered
// ---------------------------------------------------------------------------
// The public headers only declare the *host* entry points
// (`equivariance/fused_tensor_product.cuh`); the kernel parameter structs are
// internal.  They were reconstructed from the `.param` space of the kernels in
// the whole-module PTX dump (`libcue_ops.ptx.all`, sliced copies in
// `src/native/ptx/`).  For every kernel the PTX prologue is a flat sequence of
//
//     ld.param.b64  %rd<N>, [<kern>_param_0 + K];
//     ld.param.v2.b64 {%rd<N>, %rd<M>}, [<kern>_param_0 + K];
//
// so the byte offsets, the field widths and (from the address arithmetic that
// follows) the field *roles* are all directly observable.  Each field below is
// annotated with the PTX evidence.
//
// `tp_info<MathT>` and `tp_data_sizes` are NOT reconstructed here: they are
// given verbatim by the shipped headers (`common/common.hpp` and
// `equivariance/fused_tensor_product.cuh`).  Their layout is confirmed by the
// same evidence and is quoted in the comments for cross-reference.
// ---------------------------------------------------------------------------

#pragma once

#include <cstdint>

#include <cuda_bf16.h>
#include <cuda_fp16.h>

#include "common/common.hpp"                 // kernelcatcher::tensor_product::tp_info<>
#include "equivariance/fused_tensor_product.cuh"  // tp_data_sizes

namespace kernelcatcher::tensor_product {

// ===========================================================================
// tp_info<MathT>   (verbatim from common/common.hpp; layout re-verified)
// ===========================================================================
//   +0   const int32_t* path_csr_offsets        num_target_segments + 1 entries
//   +8   const int32_t* path_offsets_and_dims   8 x int32 per path
//   +16  const MathT*   path_cg_values          1 per path
//   +24  int32_t        num_target_segments
//   +28  int32_t        num_paths
//   sizeof == 32, alignas(16)
//
// PTX evidence (fwd fallback, all modes):
//   ld.param.v2.b64 {%rd18, %rd19}, [..._param_1]        -> +0, +8
//   ld.param.b64     %rd20,        [..._param_1+16]      -> +16
//   ld.param.v2.b32 {%r13, %r14},  [..._param_1+24]      -> +24 (=num_target_segments,
//                                                           compared against warp id),
//                                                           +28 (=num_paths)
//
// `path_offsets_and_dims` is built by the python front-end
// (cuequivariance_ops_torch/fused_tensor_product.py, `FusedTensorProductOp4.__init__`):
//
//   path_offsets_and_dims.append((
//       operand_segment_offsets[0][indices[0]],   # f0  offset in operand 0 (in_a)
//       operand_segment_offsets[1][indices[1]],   # f1  offset in operand 1 (in_b)
//       operand_segment_offsets[2][indices[2]],   # f2  offset in operand 2 (in_w)
//       operand_segment_offsets[3][indices[3]],   # f3  offset in operand 3 (out)
//       u,                                        # f4  extent of subscript 'u'
//       v,                                        # f5  extent of subscript 'v'
//       w,                                        # f6  extent of subscript 'w'
//       -1,                                       # f7  unused (padding / reserved)
//   ))
//
// which is exactly what the PTX reads as two `ld.global...v4.u32` (32 B stride
// per path, `shl.b32 %r29, %r50, 3` = 8 ints per path).
//
// `path_csr_offsets` groups *paths by target offset*: python
// `path_offsets_to_csr()` sorts by the target operand's offset and stores the
// run boundaries, i.e. all paths that write the same target element form one
// contiguous run handled by one warp.
//
// `tp_data_sizes` (verbatim from the header, offsets confirmed by PTX):
//   +0  int64 batch_size      (not read by the kernels: the batch slab index is
//                              blockIdx.x, the host checks the grid instead)
//   +8  bool  shared_a        `ld.param.v2.b8 {%rs1,%rs2}, [..._param_2+8]`
//   +9  bool  shared_b
//   +10 bool  shared_w        `ld.param.b8 %rs3, [..._param_2+10]`
//   +12 int32 stride_a        `ld.param.b32 %r12, [..._param_2+12]`
//   +16 int32 stride_b        `ld.param.b32 %r13, [..._param_2+16]`
//   +20 int32 stride_w        `ld.param.b32 %r14, [..._param_2+20]`
//   +24 int32 stride_o        `ld.param.b32 %r15, [..._param_2+24]`
//   sizeof == 28, padded to 32 by alignas(16)
//
// Semantics of the shared flags (PTX, fwd fallback mode 0):
//     setp.eq.b16 %p1, %rs1, 0;
//     mul.lo.s64  %rd22, %rd21(stride_a), %rd20(blockIdx.x);
//     selp.b64    %rd5, %rd22, 0, %p1;        // shared_a ? 0 : stride_a * blockIdx
// i.e. `shared_x == true` means "every batch slice uses the same slab of x".

// ===========================================================================
// fused_tensor_product_fwd_params
// ===========================================================================
//
// PTX evidence (`fwd_fallback_mode*_f32.ptx`, `.param ... _param_0[32]`):
//   ld.param.v2.b64 {%rd1,  %rd19}, [..._param_0]      -> +0, +8
//   ld.param.v2.b64 {%rd17, %rd18}, [..._param_0+16]   -> +16, +24
// roles, from the address arithmetic:
//   +0   read-modify-write with `st.global.b32` inside the innermost loop  -> out
//   +8   indexed by `f0 + k` and used as the first multiplicand            -> in_a
//   +16  indexed by `f1 + j` and used as the second multiplicand           -> in_b
//   +24  indexed by `f2 + k*v + j*w + m` and used as 3rd multiplicand      -> weight
//
// Order of the *template* parameters is <DataAT, DataBT, DataWeightT, DataOutT>
// (same order as the host entry point).  All shipped instantiations use four
// identical dtypes, so the mangled names cannot disambiguate further.
template <typename DataAT, typename DataBT, typename DataWeightT, typename DataOutT>
struct __attribute__((aligned(16))) fused_tensor_product_fwd_params {
  DataOutT* __restrict__ out;         // +0
  const DataAT* __restrict__ in_a;    // +8
  const DataBT* __restrict__ in_b;    // +16
  const DataWeightT* __restrict__ weight;  // +24
};

// ===========================================================================
// fused_tensor_product_bwd_params
// ===========================================================================
//
// PTX evidence (`bwd_fallback_mode0_f32.ptx`, `.param ... _param_0[64]`):
//   ld.param.v2.b64 {%rd1,  %rd3 }, [..._param_0]      -> +0,  +8
//   ld.param.v2.b64 {%rd5,  %rd61}, [..._param_0+16]   -> +16, +24
//   ld.param.v2.b64 {%rd59, %rd60}, [..._param_0+32]   -> +32, +40
//   ld.param.b64    %rd58,          [..._param_0+48]   -> +48
//   (+56 never loaded -> trailing padding of the alignas(16) struct: 7*8 = 56 -> 64)
//
// Roles (from the three dgrad loops, in program order grad_weight -> grad_in_a
// -> grad_in_b; each is guarded by its own `setp.eq.b64 %p, %rdN, 0` null test
// because the python front-end passes `None`/`torch.empty` per `needs_grad_*`):
//   +0   `atom.global.add.f32` target of the 2nd loop   -> grad_in_a
//   +8   `atom.global.add.f32` target of the 3rd loop   -> grad_in_b
//   +16  `atom.global.add.f32` target of the 1st loop   -> grad_weight
//   +24  base advanced by `stride_o * blockIdx.x`       -> grad_out
//   +32  base advanced by shared-a-gated `stride_a`     -> in_a
//   +40  base advanced by shared-b-gated `stride_b`     -> in_b
//   +48  base advanced by shared-w-gated `stride_w`     -> weight
template <typename DataAT, typename DataBT, typename DataWeightT, typename DataOutT>
struct __attribute__((aligned(16))) fused_tensor_product_bwd_params {
  DataAT* __restrict__ grad_in_a;          // +0
  DataBT* __restrict__ grad_in_b;          // +8
  DataWeightT* __restrict__ grad_weight;   // +16
  const DataOutT* __restrict__ grad_out;   // +24
  const DataAT* __restrict__ in_a;         // +32
  const DataBT* __restrict__ in_b;         // +40
  const DataWeightT* __restrict__ weight;  // +48
};

// ===========================================================================
// fused_tensor_product_bwd_bwd_params
// ===========================================================================
//
// PTX evidence (`bwd_bwd_fallback_mode0_f32.ptx`, `.param ... _param_0[96]`):
//   ld.param.v2.b64 {%rd112,%rd113}, [..._param_0]     -> +0,  +8
//   ld.param.v2.b64 {%rd114,%rd115}, [..._param_0+16]  -> +16, +24
//   ld.param.v2.b64 {%rd116,%rd117}, [..._param_0+32]  -> +32, +40
//   ld.param.v2.b64 {%rd118,%rd119}, [..._param_0+48]  -> +48, +56
//   ld.param.v2.b64 {%rd120,%rd121}, [..._param_0+64]  -> +64, +72
//   ld.param.b64    %rd122,          [..._param_0+80]  -> +80
//   11 pointers = 88 B, padded to 96 by alignas(16) -- matches the 11 pointer
//   arguments of the host entry point one-for-one, in the same order.
//
// 13 `setp.eq.b64` null tests are emitted (the 11 above plus two re-tests in
// inner loops), i.e. every output pointer is independently optional, exactly as
// the python front-end drives it through `needs_grad_*` flags.
template <typename DataAT, typename DataBT, typename DataWeightT, typename DataOutT>
struct __attribute__((aligned(16))) fused_tensor_product_bwd_bwd_params {
  DataAT* __restrict__ grad_in_a;                      // +0
  DataBT* __restrict__ grad_in_b;                      // +8
  DataWeightT* __restrict__ grad_weight;               // +16
  DataOutT* __restrict__ grad_grad_out;                // +24
  const DataAT* __restrict__ grad_grad_in_a;           // +32
  const DataBT* __restrict__ grad_grad_in_b;           // +40
  const DataWeightT* __restrict__ grad_grad_weight;    // +48
  const DataOutT* __restrict__ grad_out;               // +56
  const DataAT* __restrict__ in_a;                     // +64
  const DataBT* __restrict__ in_b;                     // +72
  const DataWeightT* __restrict__ weight;              // +80
};

// ---------------------------------------------------------------------------
// Compile-time proof that the reconstruction matches the binary's `.param`
// sizes.  If any of these fire, the struct above no longer describes
// libcue_ops 0.14.0.
// ---------------------------------------------------------------------------
static_assert(sizeof(tp_info<float>) == 32, "tp_info<float> must be 32 bytes");
static_assert(sizeof(tp_info<double>) == 32, "tp_info<double> must be 32 bytes");
static_assert(sizeof(tp_data_sizes) == 32, "tp_data_sizes must be 32 bytes (28 + pad)");

static_assert(sizeof(fused_tensor_product_fwd_params<float, float, float, float>) == 32,
              "fwd params .param_0 is 32 B in the PTX");
static_assert(sizeof(fused_tensor_product_bwd_params<float, float, float, float>) == 64,
              "bwd params .param_0 is 64 B in the PTX (56 + pad)");
static_assert(sizeof(fused_tensor_product_bwd_bwd_params<float, float, float, float>) == 96,
              "bwd_bwd params .param_0 is 96 B in the PTX (88 + pad)");

// (`offsetof` is a macro and the template argument list contains commas, so the
// struct types have to be aliased first.)
using fwd4 = fused_tensor_product_fwd_params<float, float, float, float>;
using bwd4 = fused_tensor_product_bwd_params<float, float, float, float>;
using bwdbwd4 = fused_tensor_product_bwd_bwd_params<float, float, float, float>;

static_assert(offsetof(fwd4, out) == 0, "fwd +0");
static_assert(offsetof(fwd4, in_a) == 8, "fwd +8");
static_assert(offsetof(fwd4, in_b) == 16, "fwd +16");
static_assert(offsetof(fwd4, weight) == 24, "fwd +24");

static_assert(offsetof(bwd4, grad_in_a) == 0, "bwd +0");
static_assert(offsetof(bwd4, grad_in_b) == 8, "bwd +8");
static_assert(offsetof(bwd4, grad_weight) == 16, "bwd +16");
static_assert(offsetof(bwd4, grad_out) == 24, "bwd +24");
static_assert(offsetof(bwd4, in_a) == 32, "bwd +32");
static_assert(offsetof(bwd4, in_b) == 40, "bwd +40");
static_assert(offsetof(bwd4, weight) == 48, "bwd +48");

static_assert(offsetof(bwdbwd4, grad_in_a) == 0, "bwd_bwd +0");
static_assert(offsetof(bwdbwd4, grad_in_b) == 8, "bwd_bwd +8");
static_assert(offsetof(bwdbwd4, grad_weight) == 16, "bwd_bwd +16");
static_assert(offsetof(bwdbwd4, grad_grad_out) == 24, "bwd_bwd +24");
static_assert(offsetof(bwdbwd4, grad_grad_in_a) == 32, "bwd_bwd +32");
static_assert(offsetof(bwdbwd4, grad_grad_in_b) == 40, "bwd_bwd +40");
static_assert(offsetof(bwdbwd4, grad_grad_weight) == 48, "bwd_bwd +48");
static_assert(offsetof(bwdbwd4, grad_out) == 56, "bwd_bwd +56");
static_assert(offsetof(bwdbwd4, in_a) == 64, "bwd_bwd +64");
static_assert(offsetof(bwdbwd4, in_b) == 72, "bwd_bwd +72");
static_assert(offsetof(bwdbwd4, weight) == 80, "bwd_bwd +80");

}  // namespace kernelcatcher::tensor_product
