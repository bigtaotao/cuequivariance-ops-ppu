// SPDX-FileCopyrightText: Copyright (c) 2026 portkit contributors
// SPDX-License-Identifier: Apache-2.0
//
// Reconstruction of the cuEquivariance 0.14.0 fused tensor-product *fallback*
// kernels (libcue_ops.so, namespace kernelcatcher::tensor_product):
//
//   * fused_tensor_product_fwd_fallback_kernel
//   * fused_tensor_product_fallback_bwd_kernel
//   * fused_tensor_product_fallback_bwd_bwd_kernel
//
// plus the host entry points declared in `equivariance/fused_tensor_product.cuh`
// (the same 15 explicit instantiations the shipped .so exports).
//
// ===========================================================================
// 1.  The contract, as read out of the PTX
// ===========================================================================
// `tp_info<MathT>` describes a *segmented* tensor product: a list of paths,
// grouped by "target" segment through `path_csr_offsets`.  For every path the
// python front-end emits 8 int32 in `path_offsets_and_dims` (see tp_params.h):
//
//   f0 = segment offset in operand 0 (in_a)
//   f1 = segment offset in operand 1 (in_b)
//   f2 = segment offset in operand 2 (weight)
//   f3 = segment offset in operand 3 (out)
//   f4 = extent of subscript 'u'
//   f5 = extent of subscript 'v'
//   f6 = extent of subscript 'w'
//   f7 = -1 (unused)
//
// and one MathT CG coefficient per path.  Per path the kernels evaluate
//
//   out[f3 + <sub_o>] += cg * A[f0 + <sub_a>] * B[f1 + <sub_b>] * W[f2 + <sub_w>]   (1)
//
// where `sub_*` are the per-operand *subscript strings* chosen by the
// ConnectionMode (§3) and `<s>` is the row-major flat offset built from the
// index variables (u, v, w) restricted to the letters occurring in `s`.
//
// PTX proof for mode kUVW (= 0), `src/native/ptx/fwd_fallback_mode0_f32.ptx`:
//   * A  is indexed by `f0 + k`              (`add.s64 %rd43, %rd9, %rd42`;
//                                             `ld.global.b32 %r9, [%rd45]`)
//   * B  is indexed by `f1 + j`              (`add.s64 %rd47, %rd11, %rd46`)
//   * W  is indexed by `f2 + k*v + j*w + m`  (`mad.lo.s32 %r46, %r45, %r25, %r51`
//                                             with r45 = j + k*r24, r25 = w,
//                                             r51 = m)  -> rank-3 "[u][v][w]"
//   * out is indexed by `f3 + m`             (`mad.lo.s64 %rd13, %rd41, %rd37, %rd8`)
//   * accumulation is `out += cg * (A*B*W)`:
//         `fma.rn.f32 %r42, %r40, %r27, %r41;  st.global.b32 [%rd53], %r42;`
//     i.e. the output buffer is read-modified-written, hence the host layer
//     zeroes it first (see §5).
//
// ===========================================================================
// 2.  Batch / "shared" handling and launch geometry
// ===========================================================================
// `gridDim.x == batch_size`, `blockDim.x == 256` (8 warps); each warp owns one
// "target segment" and strides by the number of warps in the block.  PTX (fwd
// mode 0):
//
//   setp.eq.b16 %p1, %rs1, 0;          // rs1 = sizes.shared_a
//   mul.lo.s64  %rd22, %rd21, %rd20;   // rd21 = sizes.stride_a, rd20 = blockIdx.x
//   selp.b64    %rd5, %rd22, 0, %p1;   // shared_a ? 0 : stride_a * blockIdx.x
//   ...
//   add.s32 %r49, %r49, 8;             // warp-loop step == warps per block
//
// so an operand slab is either shared by all batch elements or picked by
// `batch * stride_x`; the output slab is always `batch * stride_o`.
//
// ===========================================================================
// 3.  What each ConnectionMode changes
// ===========================================================================
// The enum (`common/common.hpp`) names the *subscript string of each operand*:
// kUVW == in_a:"u", in_b:"v", weight:"uvw", out:"w".  The letters missing from
// the output subscript are the contracted ones.  `1` (in the enum name) means
// "this operand has no free index in this mode" -> empty subscript string.
// kUUU / kUVUV / k1V1V / kU1U1 / kUUVV are 3-operand modes: there is no weight
// operand at all (python passes a 0x0 dummy tensor), hence
// `tp_mode_has_in2() == false` and the weight pointer must not be dereferenced.
//
// The table was cross-checked three independent ways:
//   (a) the loop bounds the compiler actually emits, e.g.
//         mode 0  m-loop bound = f6 (`setp.lt.s32 %p13, %r51, %r25`)  -> out:"w"
//         mode 3  m-loop bound = f4                                    -> out:"u"
//         mode 4  m-loop bound = f5 (`%r38`)                           -> out:"v"
//         mode 5  m-loop bound = f6 (`%r35`)                           -> out:"w"
//         mode 6  m-loop bound = f4 (`%r11`, elementwise product)      -> out:"u"
//         mode 8  m-loop bound = f5 (`%r12`), A loaded *without* a lane
//                 offset (`add.s64 %rd30, %rd9, %rd29`, no `+ laneid`)
//                                                                      -> in_a:"", out:"v"
//         mode 10 B indexed by `k*v + j` (`mad.lo.s32 %r18, %r1, %r30, %r99`,
//                 r30 = f5)                                            -> in_b:"uv", out:"v"
//   (b) the number of `ld.param` pointer slots (3 for op3 modes, 4 for op4),
//   (c) the python front-end shipped in the same 0.14.0 wheel
//       (`cuequivariance_ops_torch/fused_tensor_product.py`,
//        `op3_mode_mappings` / `op4_mode_mappings` / `dims_dict`), which states
//       the contract per mode verbatim, e.g. "u_v_uvw_w" for kUVW.
//
// ===========================================================================
// 4.  Deliberate deviations (performance only, never semantics)
// ===========================================================================
// * The binary splits each warp into two 16-lane halves: one half walks the
//   contracted index with stride 2 and the halves are combined with
//   `shfl.sync.idx` (mode 0: `shl.b32 %r3, 65537, %r51` builds the {l, l+16}
//   member mask, `shfl.sync.idx.b32 %r39|%p12, %r60, %r2, 31, %r3`).  We let
//   all 32 lanes walk the output index instead -- same arithmetic, one fewer
//   reduction.
// * The binary hard-codes a separate loop nest per mode; we drive one loop nest
//   from the compile-time subscript strings so a reader can check (1) directly.
//   Everything is constexpr, so the SASS collapses to the same shape.
// * The binary mixes `atom.global.add.f32` and plain read-modify-write stores.
//   We always read-modify-write (after zeroing on the host) -- correct because
//   every target element belongs to exactly one CSR group, i.e. is owned by
//   exactly one warp.
//
// ===========================================================================
// 5.  Who zeroes what
// ===========================================================================
// The forward kernel accumulates into `out`, so `fused_tensor_product_fwd()`
// memsets the whole `batch * stride_o` slab first (the torch front-end passes
// `torch.empty(...)`).  `fused_tensor_product_bwd()` zeroes the three grad
// slabs it will touch (`shared_x` slabs are only `stride_x` long).
// `fused_tensor_product_bwd_bwd()` additionally zeroes `grad_grad_out`.

#include <cstdint>
#include <cstddef>

#include <cuda_runtime.h>

#include "common/common.hpp"
#include "equivariance/fused_tensor_product.cuh"
#include "tp_params.h"
#include "tp_mode_table.h"

namespace kernelcatcher::tensor_product {
namespace tp_detail {

// ---------------------------------------------------------------------------
// dtype conversion: DataT <-> MathT (all arithmetic happens in MathT)
// ---------------------------------------------------------------------------
template <typename MathT, typename DataT>
struct tp_cast {
  __host__ __device__ __forceinline__ static MathT load(const DataT* p) { return static_cast<MathT>(*p); }
  __host__ __device__ __forceinline__ static void store(DataT* p, MathT v) { *p = static_cast<DataT>(v); }
};

template <typename MathT>
struct tp_cast<MathT, __half> {
  __host__ __device__ __forceinline__ static MathT load(const __half* p)
  {
    return static_cast<MathT>(__half2float(*p));
  }
  __host__ __device__ __forceinline__ static void store(__half* p, MathT v)
  {
    *p = __float2half(static_cast<float>(v));
  }
};

template <typename MathT>
struct tp_cast<MathT, __nv_bfloat16> {
  __host__ __device__ __forceinline__ static MathT load(const __nv_bfloat16* p)
  {
    return static_cast<MathT>(__bfloat162float(*p));
  }
  __host__ __device__ __forceinline__ static void store(__nv_bfloat16* p, MathT v)
  {
    *p = __float2bfloat16(static_cast<float>(v));
  }
};

// Helpers below are TU-local: the shipped .so exports only the 27 public
// entry points, so keep the plumbing out of the dynamic symbol table.

template <typename MathT, typename DstT>
struct tp_atomic;

template <typename MathT>
struct tp_atomic<MathT, float> {
  __device__ __forceinline__ static void add(float* p, MathT v) {
    atomicAdd(p, static_cast<float>(v));
  }
};

template <typename MathT>
struct tp_atomic<MathT, double> {
  __device__ __forceinline__ static void add(double* p, MathT v) {
    unsigned long long* a = reinterpret_cast<unsigned long long*>(p);
    unsigned long long old = *a, assumed;
    do {
      assumed = old;
      double sum = __longlong_as_double(static_cast<long long>(assumed)) + static_cast<double>(v);
      old = atomicCAS(a, assumed, static_cast<unsigned long long>(__double_as_longlong(sum)));
    } while (assumed != old);
  }
};

template <typename MathT>
struct tp_atomic<MathT, __half> {
  __device__ __forceinline__ static void add(__half* p, MathT v) {
    unsigned long long addr = reinterpret_cast<unsigned long long>(p);
    unsigned int* aligned = reinterpret_cast<unsigned int*>(addr & ~3ULL);
    const bool hi = (addr & 2ULL) != 0;
    unsigned int old = *aligned, assumed;
    do {
      assumed = old;
      unsigned short raw = hi ? static_cast<unsigned short>(assumed >> 16)
                              : static_cast<unsigned short>(assumed & 0xFFFFu);
      __half cur = *reinterpret_cast<__half*>(&raw);
      __half nxt = __float2half(__half2float(cur) + static_cast<float>(v));
      unsigned short nraw = *reinterpret_cast<unsigned short*>(&nxt);
      unsigned int repl = hi ? ((assumed & 0x0000FFFFu) | (static_cast<unsigned int>(nraw) << 16))
                             : ((assumed & 0xFFFF0000u) | static_cast<unsigned int>(nraw));
      old = atomicCAS(aligned, assumed, repl);
    } while (assumed != old);
  }
};

template <typename MathT>
struct tp_atomic<MathT, __nv_bfloat16> {
  __device__ __forceinline__ static void add(__nv_bfloat16* p, MathT v) {
    unsigned long long addr = reinterpret_cast<unsigned long long>(p);
    unsigned int* aligned = reinterpret_cast<unsigned int*>(addr & ~3ULL);
    const bool hi = (addr & 2ULL) != 0;
    unsigned int old = *aligned, assumed;
    do {
      assumed = old;
      unsigned short raw = hi ? static_cast<unsigned short>(assumed >> 16)
                              : static_cast<unsigned short>(assumed & 0xFFFFu);
      __nv_bfloat16 cur = *reinterpret_cast<__nv_bfloat16*>(&raw);
      __nv_bfloat16 nxt = __float2bfloat16(__bfloat162float(cur) + static_cast<float>(v));
      unsigned short nraw = *reinterpret_cast<unsigned short*>(&nxt);
      unsigned int repl = hi ? ((assumed & 0x0000FFFFu) | (static_cast<unsigned int>(nraw) << 16))
                             : ((assumed & 0xFFFF0000u) | static_cast<unsigned int>(nraw));
      old = atomicCAS(aligned, assumed, repl);
    } while (assumed != old);
  }
};

#define KC_TP_LOCAL __attribute__((visibility("hidden")))

constexpr int kTpThreads = 256;  // §2: PTX warp stride is 8
constexpr int kTpWarps = kTpThreads / 32;

// Per-batch slab offsets (§2).
struct tp_slab_bases {
  long long a, b, w, o;
};

__host__ __device__ __forceinline__ tp_slab_bases tp_make_bases(const tp_data_sizes& sizes,
                                                               long long batch)
{
  tp_slab_bases s;
  s.a = sizes.shared_a ? 0LL : static_cast<long long>(sizes.stride_a) * batch;
  s.b = sizes.shared_b ? 0LL : static_cast<long long>(sizes.stride_b) * batch;
  s.w = sizes.shared_w ? 0LL : static_cast<long long>(sizes.stride_w) * batch;
  s.o = static_cast<long long>(sizes.stride_o) * batch;
  return s;
}

}  // namespace tp_detail

// ===========================================================================
//                               forward kernel
// ===========================================================================
template <typename T, typename T0, typename T1, typename T2, typename T3, ConnectionModeT kMode,
          int kUnroll>
__global__ void fused_tensor_product_fwd_fallback_kernel(
  fused_tensor_product_fwd_params<T, T0, T1, T2> params, tp_info<T3> info, tp_data_sizes sizes)
{
  using namespace tp_detail;
  using MathT = T3;
  constexpr const char* kSubA = tp_mode_traits<kMode>::sub_a;
  constexpr const char* kSubB = tp_mode_traits<kMode>::sub_b;
  constexpr const char* kSubW = tp_mode_traits<kMode>::sub_w;
  constexpr const char* kSubO = tp_mode_traits<kMode>::sub_o;
  constexpr int kUsedLetters = tp_used_mask<kMode>();
  (void)kUnroll;

  const int lane = static_cast<int>(threadIdx.x) & 31;
  const int warp = static_cast<int>(threadIdx.x) >> 5;
  const tp_slab_bases base = tp_make_bases(sizes, static_cast<long long>(blockIdx.x));

  for (int seg = warp; seg < info.num_target_segments; seg += kTpWarps) {
    const int32_t p_begin = info.path_csr_offsets[seg];
    const int32_t p_end = info.path_csr_offsets[seg + 1];

    for (int32_t p = p_begin; p < p_end; ++p) {
      const tp_path_geom g = tp_decode_path(info.path_offsets_and_dims + 8 * p);
      const MathT cg = tp_cast<MathT, MathT>::load(info.path_cg_values + p);

      const int out_n = tp_sub_extent(kSubO, g.du, g.dv, g.dw);
      for (int flat = lane; flat < out_n; flat += 32) {
        const MathT acc = tp_sum_contracted<MathT>(
          kSubO, flat, g.du, g.dv, g.dw, kUsedLetters, [&](int iu, int iv, int iw) -> MathT {
            MathT v = tp_cast<MathT, T>::load(
              params.in_a + base.a + g.a_off + tp_sub_offset(kSubA, iu, iv, iw, g.du, g.dv, g.dw));
            v *= tp_cast<MathT, T0>::load(
              params.in_b + base.b + g.b_off + tp_sub_offset(kSubB, iu, iv, iw, g.du, g.dv, g.dw));
            if constexpr (tp_mode_has_in2<kMode>()) {
              v *= tp_cast<MathT, T1>::load(params.weight + base.w + g.w_off +
                                            tp_sub_offset(kSubW, iu, iv, iw, g.du, g.dv, g.dw));
            }
            return v;
          });

        // (1): out[f3 + flat] += cg * acc
        T2* dst = params.out + base.o + g.o_off + flat;
        tp_cast<MathT, T2>::store(dst, tp_cast<MathT, T2>::load(dst) + cg * acc);
      }
    }
  }
}

// ===========================================================================
//                              backward kernel
// ===========================================================================
//
// The adjoint of (1) for one path is
//
//   grad_A[f0 + <sub_a>] += cg * sum_{contracted} B * W * grad_out       (2a)
//   grad_B[f1 + <sub_b>] += cg * sum_{contracted} A * W * grad_out       (2b)
//   grad_W[f2 + <sub_w>] += cg * sum_{contracted} A * B * grad_out       (2c)
//
// i.e. the target operand takes the place of `out` and `grad_out` joins the
// multiplicands.  This is exactly what the binary does: each of the three loops
// in `bwd_fallback_mode0_f32.ptx` reads its own `tp_info` (the same path list
// grouped by the target operand: `path_csr_offsets` of `_param_1`/`_param_2`/
// `_param_3`, checked via the three `setp.ge.s32 %p, %r<warp>, %r1|%r2|%r3`
// group heads) and multiplies the *other two* inputs by the `stride_o`-batched
// pointer `_param_0+24` (= grad_out, `add.s64 %rd21, %rd6, %rd63`).
//
// The binary's loop order is (weight, in_a, in_b); we use the declared order.
template <typename DstT, typename T, typename T0, typename T1, typename T2, typename T3,
          ConnectionModeT kMode, int kTarget>
__device__ __forceinline__ void tp_bwd_one_target(const fused_tensor_product_bwd_params<T, T0, T1, T2>& params,
                                                  const tp_info<T3>& tgt_info,
                                                  const tp_data_sizes& sizes, DstT* grad,
                                                  int lane, int warp)
{
  using namespace tp_detail;
  using MathT = T3;
  constexpr const char* kSubA = tp_mode_traits<kMode>::sub_a;
  constexpr const char* kSubB = tp_mode_traits<kMode>::sub_b;
  constexpr const char* kSubW = tp_mode_traits<kMode>::sub_w;
  constexpr const char* kSubO = tp_mode_traits<kMode>::sub_o;

  const tp_slab_bases base = tp_make_bases(sizes, static_cast<long long>(blockIdx.x));
  constexpr int kUsedLetters = tp_used_mask<kMode>();
  const char* tgt_sub = kTarget == 0 ? kSubA : (kTarget == 1 ? kSubB : kSubW);
  constexpr bool kHasW = tp_mode_has_in2<kMode>();

  for (int seg = warp; seg < tgt_info.num_target_segments; seg += kTpWarps) {
    const int32_t p_begin = tgt_info.path_csr_offsets[seg];
    const int32_t p_end = tgt_info.path_csr_offsets[seg + 1];

    for (int32_t p = p_begin; p < p_end; ++p) {
      const tp_path_geom g = tp_decode_path(tgt_info.path_offsets_and_dims + 8 * p);
      const MathT cg = tp_cast<MathT, MathT>::load(tgt_info.path_cg_values + p);

      const int n = tp_sub_extent(tgt_sub, g.du, g.dv, g.dw);
      const int tgt_off = kTarget == 0 ? g.a_off : (kTarget == 1 ? g.b_off : g.w_off);
      const long long tgt_base = kTarget == 0 ? base.a : (kTarget == 1 ? base.b : base.w);

      for (int flat = lane; flat < n; flat += 32) {
        const MathT acc = tp_sum_contracted<MathT>(
          tgt_sub, flat, g.du, g.dv, g.dw, kUsedLetters, [&](int iu, int iv, int iw) -> MathT {
            MathT v = tp_cast<MathT, T2>::load(
              params.grad_out + base.o + g.o_off + tp_sub_offset(kSubO, iu, iv, iw, g.du, g.dv, g.dw));
            if constexpr (kTarget != 0) {
              v *= tp_cast<MathT, T>::load(params.in_a + base.a + g.a_off +
                                           tp_sub_offset(kSubA, iu, iv, iw, g.du, g.dv, g.dw));
            }
            if constexpr (kTarget != 1) {
              v *= tp_cast<MathT, T0>::load(params.in_b + base.b + g.b_off +
                                            tp_sub_offset(kSubB, iu, iv, iw, g.du, g.dv, g.dw));
            }
            if constexpr (kHasW) {
              if constexpr (kTarget != 2) {
                v *= tp_cast<MathT, T1>::load(params.weight + base.w + g.w_off +
                                              tp_sub_offset(kSubW, iu, iv, iw, g.du, g.dv, g.dw));
              }
            }
            return v;
          });

        DstT* dst = grad + tgt_base + tgt_off + flat;
        const bool tgt_shared = (kTarget == 0 ? sizes.shared_a : (kTarget == 1 ? sizes.shared_b : sizes.shared_w));
        if (tgt_shared && sizes.batch_size > 1) {
          tp_atomic<MathT, DstT>::add(dst, cg * acc);
        } else {
          tp_cast<MathT, DstT>::store(dst, tp_cast<MathT, DstT>::load(dst) + cg * acc);
        }
      }
    }
  }
}

template <typename T, typename T0, typename T1, typename T2, typename T3, ConnectionModeT kMode,
          int kUnroll>
__global__ void fused_tensor_product_fallback_bwd_kernel(
  fused_tensor_product_bwd_params<T, T0, T1, T2> params, tp_info<T3> info_bwd_dgrad_a,
  tp_info<T3> info_bwd_dgrad_b, tp_info<T3> info_bwd_dgrad_w, tp_data_sizes sizes)
{
  using namespace tp_detail;
  const int lane = static_cast<int>(threadIdx.x) & 31;
  const int warp = static_cast<int>(threadIdx.x) >> 5;

  if (params.grad_in_a != nullptr)
    tp_bwd_one_target<T, T, T0, T1, T2, T3, kMode, 0>(params, info_bwd_dgrad_a, sizes,
                                                      params.grad_in_a, lane, warp);

  if (params.grad_in_b != nullptr)
    tp_bwd_one_target<T0, T, T0, T1, T2, T3, kMode, 1>(params, info_bwd_dgrad_b, sizes,
                                                       params.grad_in_b, lane, warp);

  if constexpr (tp_mode_has_in2<kMode>()) {
    if (params.grad_weight != nullptr)
      tp_bwd_one_target<T1, T, T0, T1, T2, T3, kMode, 2>(params, info_bwd_dgrad_w, sizes,
                                                         params.grad_weight, lane, warp);
  }
}

// ===========================================================================
//                           double backward kernel
// ===========================================================================
//
// out = cg*A*B*W is trilinear, so with the second-order cotangents
// (ggA, ggB, ggW) = dL/d(grad_A, grad_B, grad_W):
//
//   grad_grad_out[<sub_o>] += cg * ( ggA*B*W + A*ggB*W + A*B*ggW )        (3a)
//   grad_A[<sub_a>]        += cg * ( ggB*W*gO + B*ggW*gO )                (3b)
//   grad_B[<sub_b>]        += cg * ( ggA*W*gO + A*ggW*gO )                (3c)
//   grad_W[<sub_w>]        += cg * ( ggA*B*gO + A*ggB*gO )                (3d)
//
// with gO = grad_out; each line is contracted over the complement of the
// target's subscript.
//
// PTX-verified: the kernel takes exactly four `tp_info`s (`info_fwd` plus the
// three `info_bwd_dgrad_*`) -- one grouping per target of (3a..3d) -- plus the
// 11-pointer parameter block (see tp_params.h).  Derived (not instruction-
// verified): the per-term structure (3a..3d), because the compiler fuses each
// target's two-three products into a single basic block.  Spot check:
// `bwd_bwd_fallback_mode0_f32.ptx` has 6 `atom.global.add.f32` + 9
// `st.global.b32` versus 3+3 in the bwd kernel, consistent with 4 targets of
// 2-3 terms each.
template <typename DstT, typename T, typename T0, typename T1, typename T2, typename T3,
          ConnectionModeT kMode, int kTarget>
__device__ __forceinline__ void tp_bwd_bwd_one_target(
  const fused_tensor_product_bwd_bwd_params<T, T0, T1, T2>& params, const tp_info<T3>& tgt_info,
  const tp_data_sizes& sizes, DstT* grad, int lane, int warp)
{
  using namespace tp_detail;
  using MathT = T3;
  constexpr const char* kSubA = tp_mode_traits<kMode>::sub_a;
  constexpr const char* kSubB = tp_mode_traits<kMode>::sub_b;
  constexpr const char* kSubW = tp_mode_traits<kMode>::sub_w;
  constexpr const char* kSubO = tp_mode_traits<kMode>::sub_o;
  constexpr bool kHasW = tp_mode_has_in2<kMode>();
  constexpr int kUsedLetters = tp_used_mask<kMode>();

  const tp_slab_bases base = tp_make_bases(sizes, static_cast<long long>(blockIdx.x));
  const char* tgt_sub = kTarget == 0 ? kSubA
                                     : (kTarget == 1 ? kSubB : (kTarget == 2 ? kSubW : kSubO));

  for (int seg = warp; seg < tgt_info.num_target_segments; seg += kTpWarps) {
    const int32_t p_begin = tgt_info.path_csr_offsets[seg];
    const int32_t p_end = tgt_info.path_csr_offsets[seg + 1];

    for (int32_t p = p_begin; p < p_end; ++p) {
      const tp_path_geom g = tp_decode_path(tgt_info.path_offsets_and_dims + 8 * p);
      const MathT cg = tp_cast<MathT, MathT>::load(tgt_info.path_cg_values + p);

      const int n = tp_sub_extent(tgt_sub, g.du, g.dv, g.dw);
      const int tgt_off = kTarget == 0 ? g.a_off
                                       : (kTarget == 1 ? g.b_off : (kTarget == 2 ? g.w_off : g.o_off));
      const long long tgt_base = kTarget == 0 ? base.a
                                              : (kTarget == 1 ? base.b
                                                              : (kTarget == 2 ? base.w : base.o));

      for (int flat = lane; flat < n; flat += 32) {
        const MathT acc = tp_sum_contracted<MathT>(
          tgt_sub, flat, g.du, g.dv, g.dw, kUsedLetters, [&](int iu, int iv, int iw) -> MathT {
            const int oa = tp_sub_offset(kSubA, iu, iv, iw, g.du, g.dv, g.dw);
            const int ob = tp_sub_offset(kSubB, iu, iv, iw, g.du, g.dv, g.dw);
            const int ow = tp_sub_offset(kSubW, iu, iv, iw, g.du, g.dv, g.dw);
            const int oo = tp_sub_offset(kSubO, iu, iv, iw, g.du, g.dv, g.dw);

            if constexpr (kTarget == 3) {  // (3a) grad_grad_out
              const MathT A = tp_cast<MathT, T>::load(params.in_a + base.a + g.a_off + oa);
              const MathT B = tp_cast<MathT, T0>::load(params.in_b + base.b + g.b_off + ob);
              const MathT gA = params.grad_grad_in_a ? tp_cast<MathT, T>::load(params.grad_grad_in_a + base.a + g.a_off + oa) : MathT(0);
              const MathT gB = params.grad_grad_in_b ? tp_cast<MathT, T0>::load(params.grad_grad_in_b + base.b + g.b_off + ob) : MathT(0);
              MathT r = gA * B + A * gB;
              if constexpr (kHasW) {
                const MathT W = tp_cast<MathT, T1>::load(params.weight + base.w + g.w_off + ow);
                const MathT gW = params.grad_grad_weight ? tp_cast<MathT, T1>::load(params.grad_grad_weight + base.w + g.w_off + ow) : MathT(0);
                r = r * W + A * B * gW;  // (ggA*B + A*ggB)*W + A*B*ggW
              }
              return r;
            } else {
              const MathT gO =
                tp_cast<MathT, T2>::load(params.grad_out + base.o + g.o_off + oo);
              if constexpr (kTarget == 0) {  // (3b) grad_A
                const MathT B = tp_cast<MathT, T0>::load(params.in_b + base.b + g.b_off + ob);
                const MathT gB = params.grad_grad_in_b ? tp_cast<MathT, T0>::load(params.grad_grad_in_b + base.b + g.b_off + ob) : MathT(0);
                MathT r = gB * gO;
                if constexpr (kHasW) {
                  const MathT W = tp_cast<MathT, T1>::load(params.weight + base.w + g.w_off + ow);
                  const MathT gW = params.grad_grad_weight ? tp_cast<MathT, T1>::load(params.grad_grad_weight + base.w + g.w_off + ow) : MathT(0);
                  r = r * W + B * gW * gO;
                }
                return r;
              } else if constexpr (kTarget == 1) {  // (3c) grad_B
                const MathT A = tp_cast<MathT, T>::load(params.in_a + base.a + g.a_off + oa);
                const MathT gA = params.grad_grad_in_a ? tp_cast<MathT, T>::load(params.grad_grad_in_a + base.a + g.a_off + oa) : MathT(0);
                MathT r = gA * gO;
                if constexpr (kHasW) {
                  const MathT W = tp_cast<MathT, T1>::load(params.weight + base.w + g.w_off + ow);
                  const MathT gW = params.grad_grad_weight ? tp_cast<MathT, T1>::load(params.grad_grad_weight + base.w + g.w_off + ow) : MathT(0);
                  r = r * W + A * gW * gO;
                }
                return r;
              } else {  // (3d) grad_W
                const MathT A = tp_cast<MathT, T>::load(params.in_a + base.a + g.a_off + oa);
                const MathT B = tp_cast<MathT, T0>::load(params.in_b + base.b + g.b_off + ob);
                const MathT gA = params.grad_grad_in_a ? tp_cast<MathT, T>::load(params.grad_grad_in_a + base.a + g.a_off + oa) : MathT(0);
                const MathT gB = params.grad_grad_in_b ? tp_cast<MathT, T0>::load(params.grad_grad_in_b + base.b + g.b_off + ob) : MathT(0);
                return (gA * B + A * gB) * gO;
              }
            }
          });

        DstT* dst = grad + tgt_base + tgt_off + flat;
        const bool tgt_shared = (kTarget == 0 ? sizes.shared_a : (kTarget == 1 ? sizes.shared_b : (kTarget == 2 ? sizes.shared_w : false)));
        if (tgt_shared && sizes.batch_size > 1) {
          tp_atomic<MathT, DstT>::add(dst, cg * acc);
        } else {
          tp_cast<MathT, DstT>::store(dst, tp_cast<MathT, DstT>::load(dst) + cg * acc);
        }
      }
    }
  }
}

template <typename T, typename T0, typename T1, typename T2, typename T3, ConnectionModeT kMode,
          int kUnroll>
__global__ void fused_tensor_product_fallback_bwd_bwd_kernel(
  fused_tensor_product_bwd_bwd_params<T, T0, T1, T2> params, tp_info<T3> info_fwd,
  tp_info<T3> info_bwd_dgrad_a, tp_info<T3> info_bwd_dgrad_b, tp_info<T3> info_bwd_dgrad_w,
  tp_data_sizes sizes)
{
  using namespace tp_detail;
  const int lane = static_cast<int>(threadIdx.x) & 31;
  const int warp = static_cast<int>(threadIdx.x) >> 5;

  if (params.grad_in_a != nullptr)
    tp_bwd_bwd_one_target<T, T, T0, T1, T2, T3, kMode, 0>(params, info_bwd_dgrad_a, sizes,
                                                          params.grad_in_a, lane, warp);
  if (params.grad_in_b != nullptr)
    tp_bwd_bwd_one_target<T0, T, T0, T1, T2, T3, kMode, 1>(params, info_bwd_dgrad_b, sizes,
                                                           params.grad_in_b, lane, warp);
  if constexpr (tp_mode_has_in2<kMode>()) {
    if (params.grad_weight != nullptr)
      tp_bwd_bwd_one_target<T1, T, T0, T1, T2, T3, kMode, 2>(params, info_bwd_dgrad_w, sizes,
                                                             params.grad_weight, lane, warp);
  }
  if (params.grad_grad_out != nullptr)
    tp_bwd_bwd_one_target<T2, T, T0, T1, T2, T3, kMode, 3>(params, info_fwd, sizes,
                                                           params.grad_grad_out, lane, warp);
}

// ===========================================================================
//                            host launch wrappers
// ===========================================================================
namespace tp_detail {

constexpr int kTpUnroll = 8;  // the `Li8E` of the mangled kernel names

template <ConnectionModeT kMode, typename T, typename T0, typename T1, typename T2, typename T3>
KC_TP_LOCAL inline void launch_fwd(const fused_tensor_product_fwd_params<T, T0, T1, T2>& params,
                       const tp_info<T3>& info, const tp_data_sizes& sizes, cudaStream_t stream)
{
  const dim3 grid(static_cast<unsigned>(sizes.batch_size > 0 ? sizes.batch_size : 1));
  const dim3 block(kTpThreads);
  fused_tensor_product_fwd_fallback_kernel<T, T0, T1, T2, T3, kMode, kTpUnroll>
    <<<grid, block, 0, stream>>>(params, info, sizes);
}

template <ConnectionModeT kMode, typename T, typename T0, typename T1, typename T2, typename T3>
KC_TP_LOCAL inline void launch_bwd(const fused_tensor_product_bwd_params<T, T0, T1, T2>& params,
                       const tp_info<T3>& ia, const tp_info<T3>& ib, const tp_info<T3>& iw,
                       const tp_data_sizes& sizes, cudaStream_t stream)
{
  const dim3 grid(static_cast<unsigned>(sizes.batch_size > 0 ? sizes.batch_size : 1));
  const dim3 block(kTpThreads);
  fused_tensor_product_fallback_bwd_kernel<T, T0, T1, T2, T3, kMode, kTpUnroll>
    <<<grid, block, 0, stream>>>(params, ia, ib, iw, sizes);
}

template <ConnectionModeT kMode, typename T, typename T0, typename T1, typename T2, typename T3>
KC_TP_LOCAL inline void launch_bwd_bwd(const fused_tensor_product_bwd_bwd_params<T, T0, T1, T2>& params,
                           const tp_info<T3>& i0, const tp_info<T3>& i1, const tp_info<T3>& i2,
                           const tp_info<T3>& i3, const tp_data_sizes& sizes, cudaStream_t stream)
{
  const dim3 grid(static_cast<unsigned>(sizes.batch_size > 0 ? sizes.batch_size : 1));
  const dim3 block(kTpThreads);
  fused_tensor_product_fallback_bwd_bwd_kernel<T, T0, T1, T2, T3, kMode, kTpUnroll>
    <<<grid, block, 0, stream>>>(params, i0, i1, i2, i3, sizes);
}

// Zero a slab the kernels accumulate into (§5).
template <typename DataT>
KC_TP_LOCAL inline void tp_zero(DataT* p, long long n, cudaStream_t stream)
{
  if (p != nullptr && n > 0) cudaMemsetAsync(p, 0, static_cast<size_t>(n) * sizeof(DataT), stream);
}

KC_TP_LOCAL inline long long tp_slab_len(int shared, int32_t stride, int64_t batch)
{
  if (shared) return stride;
  return static_cast<long long>(stride) * (batch > 0 ? batch : 1);
}

// Mode dispatch: 11 modes x 3 entry points, exactly the set the .so contains.
#define KC_TP_DISPATCH_ALL(MACRO) \
  MACRO(kUVW) MACRO(k1VW) MACRO(kU1W) MACRO(kUVU) MACRO(kUVV) MACRO(kUUW) MACRO(kUUU) \
  MACRO(kUVUV) MACRO(k1V1V) MACRO(kU1U1) MACRO(kUUVV)

}  // namespace tp_detail

// ---------------------------------------------------------------------------
// fused_tensor_product_fwd
// ---------------------------------------------------------------------------
template <typename DataAT, typename DataBT, typename DataWeightT, typename DataOutT, typename MathT>
void fused_tensor_product_fwd(DataOutT* out, const DataAT* in_a, const DataBT* in_b,
                              const DataWeightT* weight, ConnectionModeT mode,
                              const tp_info<MathT>& info, const tp_data_sizes& sizes,
                              cudaStream_t stream)
{
  using namespace tp_detail;
  fused_tensor_product_fwd_params<DataAT, DataBT, DataWeightT, DataOutT> p{out, in_a, in_b, weight};
  tp_zero(out, tp_slab_len(false, sizes.stride_o, sizes.batch_size), stream);

  switch (mode) {
#define KC_TP_CASE(M)                                          \
  case ConnectionModeT::M:                                     \
    launch_fwd<ConnectionModeT::M>(p, info, sizes, stream);     \
    return;
    KC_TP_DISPATCH_ALL(KC_TP_CASE)
#undef KC_TP_CASE
  }
}

// ---------------------------------------------------------------------------
// fused_tensor_product_bwd
// ---------------------------------------------------------------------------
template <typename DataAT, typename DataBT, typename DataWeightT, typename DataOutT, typename MathT>
void fused_tensor_product_bwd(DataAT* grad_in_a, DataBT* grad_in_b, DataWeightT* grad_weight,
                              const DataOutT* grad_out, const DataAT* in_a, const DataBT* in_b,
                              const DataWeightT* weight, ConnectionModeT mode,
                              const tp_info<MathT>& info_bwd_dgrad_a,
                              const tp_info<MathT>& info_bwd_dgrad_b,
                              const tp_info<MathT>& info_bwd_dgrad_w, const tp_data_sizes& sizes,
                              cudaStream_t stream)
{
  using namespace tp_detail;
  fused_tensor_product_bwd_params<DataAT, DataBT, DataWeightT, DataOutT> p{
    grad_in_a, grad_in_b, grad_weight, grad_out, in_a, in_b, weight};

  tp_zero(grad_in_a, tp_slab_len(sizes.shared_a, sizes.stride_a, sizes.batch_size), stream);
  tp_zero(grad_in_b, tp_slab_len(sizes.shared_b, sizes.stride_b, sizes.batch_size), stream);
  // 3-operand modes have no weight operand: the front-end then passes a 0x0
  // dummy tensor and stride_w == 0, so this is a no-op (and the kernel below
  // never dereferences `weight` for those modes, see tp_mode_has_in2<>).
  tp_zero(grad_weight, tp_slab_len(sizes.shared_w, sizes.stride_w, sizes.batch_size), stream);

  switch (mode) {
#define KC_TP_CASE(M)                                                                        \
  case ConnectionModeT::M:                                                                   \
    launch_bwd<ConnectionModeT::M>(p, info_bwd_dgrad_a, info_bwd_dgrad_b, info_bwd_dgrad_w,   \
                                   sizes, stream);                                            \
    return;
    KC_TP_DISPATCH_ALL(KC_TP_CASE)
#undef KC_TP_CASE
  }
}

// ---------------------------------------------------------------------------
// fused_tensor_product_bwd_bwd
// ---------------------------------------------------------------------------
template <typename DataAT, typename DataBT, typename DataWeightT, typename DataOutT, typename MathT>
void fused_tensor_product_bwd_bwd(DataAT* grad_in_a, DataBT* grad_in_b, DataWeightT* grad_weight,
                                  DataOutT* grad_grad_out, const DataAT* grad_grad_in_a,
                                  const DataBT* grad_grad_in_b,
                                  const DataWeightT* grad_grad_weight, const DataOutT* grad_out,
                                  const DataAT* in_a, const DataBT* in_b,
                                  const DataWeightT* weight, ConnectionModeT mode,
                                  const tp_info<MathT>& info_fwd,
                                  const tp_info<MathT>& info_bwd_dgrad_a,
                                  const tp_info<MathT>& info_bwd_dgrad_b,
                                  const tp_info<MathT>& info_bwd_dgrad_w,
                                  const tp_data_sizes& sizes, cudaStream_t stream)
{
  using namespace tp_detail;
  fused_tensor_product_bwd_bwd_params<DataAT, DataBT, DataWeightT, DataOutT> p{
    grad_in_a,   grad_in_b,          grad_weight,   grad_grad_out, grad_grad_in_a,
    grad_grad_in_b, grad_grad_weight, grad_out,     in_a,          in_b,
    weight};
  (void)grad_grad_in_a;
  (void)grad_grad_in_b;
  (void)grad_grad_weight;

  tp_zero(grad_in_a, tp_slab_len(sizes.shared_a, sizes.stride_a, sizes.batch_size), stream);
  tp_zero(grad_in_b, tp_slab_len(sizes.shared_b, sizes.stride_b, sizes.batch_size), stream);
  tp_zero(grad_weight, tp_slab_len(sizes.shared_w, sizes.stride_w, sizes.batch_size), stream);
  tp_zero(grad_grad_out, tp_slab_len(0, sizes.stride_o, sizes.batch_size), stream);

  switch (mode) {
#define KC_TP_CASE(M)                                                                       \
  case ConnectionModeT::M:                                                                  \
    launch_bwd_bwd<ConnectionModeT::M>(p, info_fwd, info_bwd_dgrad_a, info_bwd_dgrad_b,      \
                                       info_bwd_dgrad_w, sizes, stream);                     \
    return;
    KC_TP_DISPATCH_ALL(KC_TP_CASE)
#undef KC_TP_CASE
  }
}

// ===========================================================================
//                        explicit instantiations (as in the .so)
// ===========================================================================
// `nm -DC libcue_ops.so | grep fused_tensor_product` lists exactly these five
// dtype combinations for each of the three entry points.
#define KC_TP_INSTANTIATE(DATA, MATH)                                                     \
  template void fused_tensor_product_fwd<DATA, DATA, DATA, DATA, MATH>(                    \
    DATA*, const DATA*, const DATA*, const DATA*, ConnectionModeT, const tp_info<MATH>&,   \
    const tp_data_sizes&, cudaStream_t);                                                   \
  template void fused_tensor_product_bwd<DATA, DATA, DATA, DATA, MATH>(                    \
    DATA*, DATA*, DATA*, const DATA*, const DATA*, const DATA*, const DATA*, ConnectionModeT, \
    const tp_info<MATH>&, const tp_info<MATH>&, const tp_info<MATH>&, const tp_data_sizes&,  \
    cudaStream_t);                                                                          \
  template void fused_tensor_product_bwd_bwd<DATA, DATA, DATA, DATA, MATH>(                \
    DATA*, DATA*, DATA*, DATA*, const DATA*, const DATA*, const DATA*, const DATA*,         \
    const DATA*, const DATA*, const DATA*, ConnectionModeT, const tp_info<MATH>&,           \
    const tp_info<MATH>&, const tp_info<MATH>&, const tp_info<MATH>&, const tp_data_sizes&,  \
    cudaStream_t);

KC_TP_INSTANTIATE(float, float)
KC_TP_INSTANTIATE(float, double)
KC_TP_INSTANTIATE(double, double)
KC_TP_INSTANTIATE(__half, float)
KC_TP_INSTANTIATE(__nv_bfloat16, float)
#undef KC_TP_INSTANTIATE

}  // namespace kernelcatcher::tensor_product
