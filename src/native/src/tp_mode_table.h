// SPDX-FileCopyrightText: Copyright (c) 2026 portkit contributors
// SPDX-License-Identifier: Apache-2.0
//
// The *semantics* half of the fused tensor-product reconstruction: what each
// `ConnectionModeT` means, and the subscript/index algebra that turns a
// `path_offsets_and_dims` record into flat offsets.
//
// This file deliberately contains no CUDA-only types so that it can also be
// compiled by a plain host compiler -- `tests/tp_cpu_conformance.cpp` uses it to
// check the table against a hand-written per-mode einsum, without a GPU.
//
// Where the table comes from
// --------------------------
// The enum (`common/common.hpp`) names the per-operand subscript strings:
//
//     kUVW  == in_a:"u", in_b:"v", weight:"uvw", out:"w"
//
// with `1` meaning "this operand has no free index in this mode" (an empty
// subscript string) and with kUUU / kUVUV / k1V1V / kU1U1 / kUUVV being
// 3-operand modes in which the weight operand does not exist at all.
//
// Evidence, in decreasing strength:
//   1. the python front-end shipped in the same 0.14.0 wheel states the
//      contract verbatim (`cuequivariance_ops_torch/fused_tensor_product.py`,
//      `op3_mode_mappings` / `op4_mode_mappings` + `dims_dict`), e.g.
//      "u_v_uvw_w" for kUVW -- and it is what *builds* the int arrays the
//      kernels consume;
//   2. the PTX loop bounds: the output-loop bound is f4/f5/f6 according to the
//      output subscript ('u'/'v'/'w') in every mode where it is observable
//      (see the comments in the table below);
//   3. the PTX pointer count: 3 `ld.param` pointers for the 3-operand modes,
//      4 for the 4-operand ones (`fwd_fallback_mode6_f32.ptx` loads only
//      `_param_0`, `_param_0+16`), which pins down `has_in2`;
//   4. the per-mode code size, which separates the modes into exactly the same
//      two groups (op3: 130 lines, op4: 240-400 lines for f32 fallback).

#pragma once

#include "common/common.hpp"
#include <cstdint>

#if defined(__CUDACC__)
#define KC_HD __host__ __device__
#else
#define KC_HD
#endif

namespace kernelcatcher::tensor_product {
namespace tp_detail {

// ---------------------------------------------------------------------------
// subscript algebra
//
// A subscript string is a (possibly empty, possibly repeated-letter) sequence of
// 'u', 'v', 'w'.  A segment's element index is row-major over that sequence with
// extents f4 (u), f5 (v), f6 (w).
// ---------------------------------------------------------------------------
KC_HD constexpr int tp_sub_len(const char* s)
{
  int n = 0;
  while (s != nullptr && s[n] != '\0') ++n;
  return n;
}

KC_HD constexpr bool tp_sub_has(const char* s, char c)
{
  for (int i = 0; i < tp_sub_len(s); ++i)
    if (s[i] == c) return true;
  return false;
}

KC_HD constexpr int tp_dim_of(char c, int du, int dv, int dw)
{
  return c == 'u' ? du : (c == 'v' ? dv : (c == 'w' ? dw : 1));
}

KC_HD constexpr int tp_sub_extent(const char* s, int du, int dv, int dw)
{
  int n = 1;
  for (int i = 0; i < tp_sub_len(s); ++i) n *= tp_dim_of(s[i], du, dv, dw);
  return n;
}

// row-major flat offset for the index variables (iu, iv, iw)
KC_HD constexpr int tp_sub_offset(const char* s, int iu, int iv, int iw, int du, int dv, int dw)
{
  int off = 0;
  int stride = 1;
  for (int i = tp_sub_len(s) - 1; i >= 0; --i) {
    const int idx = s[i] == 'u' ? iu : (s[i] == 'v' ? iv : iw);
    off += idx * stride;
    stride *= tp_dim_of(s[i], du, dv, dw);
  }
  return off;
}

// inverse of tp_sub_offset
KC_HD constexpr void tp_sub_decompose(const char* s, int flat, int du, int dv, int dw, int& iu,
                                      int& iv, int& iw)
{
  iu = 0;
  iv = 0;
  iw = 0;
  int stride = 1;
  for (int i = tp_sub_len(s) - 1; i >= 0; --i) {
    const int dim = tp_dim_of(s[i], du, dv, dw) > 0 ? tp_dim_of(s[i], du, dv, dw) : 1;
    const int idx = (flat / stride) % dim;
    if (s[i] == 'u')
      iu = idx;
    else if (s[i] == 'v')
      iv = idx;
    else
      iw = idx;
    stride *= dim;
  }
}

// ---------------------------------------------------------------------------
// per-mode subscript table
// ---------------------------------------------------------------------------
template <ConnectionModeT M>
struct tp_mode_traits;  // undefined for unknown modes

// clang-format off
//
//  enum      in_a  in_b  weight  out    PTX loop-bound cross-check (f32 fallback)
//  --------  ----  ----  ------  -----  ----------------------------------------
#define KC_TP_MODE_TABLE(F)                    \
  F(kUVW,  "u",  "v",  "uvw", "w")   /* 0  */  \
  F(k1VW,  "",   "v",  "vw",  "w")   /* 1  */  \
  F(kU1W,  "u",  "",   "uw",  "w")   /* 2  */  \
  F(kUVU,  "u",  "v",  "uv",  "u")   /* 3  */  \
  F(kUVV,  "u",  "v",  "uv",  "v")   /* 4  */  \
  F(kUUW,  "u",  "u",  "uw",  "w")   /* 5  */  \
  F(kUUU,  "u",  "u",  "",    "u")   /* 6  */  \
  F(kUVUV, "u",  "v",  "",    "uv")  /* 7  */  \
  F(k1V1V, "",   "v",  "",    "v")   /* 8  */  \
  F(kU1U1, "u",  "",   "",    "u")   /* 9  */  \
  F(kUUVV, "u",  "uv", "",    "v")   /* 10 */
// clang-format on
//
//  mode 0  out-loop bound f6 (`setp.lt.s32 %p13, %r51, %r25`, r25 = f6)
//  mode 1  inner loops bound f5 then f6      (`%r35`, `%r36`)
//  mode 2  inner loops bound f4 then f6      (`%r34`, `%r36`)
//  mode 3  out-loop bound f4                 (`%r27`, also the k bound)
//  mode 4  out-loop bound f5                 (`setp.lt.s32 %p15, %r114, %r38`)
//  mode 5  inner loops bound f4 then f6      (`%r33`, `%r35`)
//  mode 6  out-loop bound f4                 (`setp.lt.s32 %p6, %r23, %r11`)
//  mode 7  out-loop written on `k*f5 + j`    (`mad.lo.s32 %r18, %r1, %r30, %r99`)
//  mode 8  out-loop bound f5, in_a read once (`%r12`, `add.s64 %rd30, %rd9, %rd29`)
//  mode 9  out-loop bound f4, in_b read once (`%r11`, `add.s64 %rd30, %rd8, %rd29`)
//  mode 10 in_b indexed by `k*f5 + j`        (`mad.lo.s32 %r18, %r1, %r30, %r99`)

#define KC_TP_DEFINE_MODE(ENUM, SA, SB, SW, SO)  \
  template <>                                    \
  struct tp_mode_traits<ConnectionModeT::ENUM> { \
    static constexpr const char* sub_a = SA;     \
    static constexpr const char* sub_b = SB;     \
    static constexpr const char* sub_w = SW;     \
    static constexpr const char* sub_o = SO;     \
  };
KC_TP_MODE_TABLE(KC_TP_DEFINE_MODE)
#undef KC_TP_DEFINE_MODE

template <ConnectionModeT M>
KC_HD constexpr bool tp_mode_has_in2()
{
  return tp_sub_len(tp_mode_traits<M>::sub_w) > 0;
}

// Bit mask of the index letters that actually occur in one of the operands'
// subscripts (bit0 = 'u', bit1 = 'v', bit2 = 'w').
//
// The contraction must only enumerate letters that some operand uses: for a
// letter that no operand mentions, the front-end stores the *segment extent* of
// an empty subscript, which is 1 -- so enumerating it would only multiply by 1.
// Making that explicit keeps the kernel correct even if a caller feeds a stale
// (larger) f4/f5/f6, which the fallback kernels tolerate but must not depend on.
KC_HD constexpr int tp_used_mask_of(const char* sa, const char* sb, const char* sw)
{
  int m = 0;
  if (tp_sub_has(sa, 'u') || tp_sub_has(sb, 'u') || tp_sub_has(sw, 'u')) m |= 1;
  if (tp_sub_has(sa, 'v') || tp_sub_has(sb, 'v') || tp_sub_has(sw, 'v')) m |= 2;
  if (tp_sub_has(sa, 'w') || tp_sub_has(sb, 'w') || tp_sub_has(sw, 'w')) m |= 4;
  return m;
}

template <ConnectionModeT M>
KC_HD constexpr int tp_used_mask()
{
  return tp_used_mask_of(tp_mode_traits<M>::sub_a, tp_mode_traits<M>::sub_b,
                         tp_mode_traits<M>::sub_w);
}

// ---------------------------------------------------------------------------
// one decoded path
// ---------------------------------------------------------------------------
struct tp_path_geom {
  int a_off, b_off, w_off, o_off;  // f0..f3
  int du, dv, dw;                  // f4..f6, sanitised
};

KC_HD inline tp_path_geom tp_decode_path(const int32_t* f)
{
  tp_path_geom p;
  p.a_off = f[0];
  p.b_off = f[1];
  p.w_off = f[2];
  p.o_off = f[3];
  // f4..f6 are -1 for a subscript that does not exist (3-operand modes).
  p.du = f[4] < 0 ? 1 : f[4];
  p.dv = f[5] < 0 ? 1 : f[5];
  p.dw = f[6] < 0 ? 1 : f[6];
  return p;
}

// Sum of `fn(iu, iv, iw)` over the *contracted* index space, for one element
// `flat` of the segment whose subscript is `out_sub`.  The index variables that
// occur in `out_sub` are held fixed at the values decoded from `flat`; the
// others are enumerated iff `used_letters` says some operand uses them.
template <typename MathT, typename Fn>
KC_HD MathT tp_sum_contracted(const char* out_sub, int flat, int du, int dv, int dw,
                              int used_letters, Fn&& fn)
{
  int iu = 0, iv = 0, iw = 0;
  tp_sub_decompose(out_sub, flat, du, dv, dw, iu, iv, iw);

  const bool u_free = tp_sub_has(out_sub, 'u');
  const bool v_free = tp_sub_has(out_sub, 'v');
  const bool w_free = tp_sub_has(out_sub, 'w');
  const int nu = (u_free || (used_letters & 1) == 0) ? 1 : du;
  const int nv = (v_free || (used_letters & 2) == 0) ? 1 : dv;
  const int nw = (w_free || (used_letters & 4) == 0) ? 1 : dw;

  MathT acc = MathT(0);
  for (int ku = 0; ku < nu; ++ku)
    for (int kv = 0; kv < nv; ++kv)
      for (int kw = 0; kw < nw; ++kw) {
        const int x = u_free ? iu : ku;
        const int y = v_free ? iv : kv;
        const int z = w_free ? iw : kw;
        acc += fn(x, y, z);
      }
  return acc;
}

}  // namespace tp_detail
}  // namespace kernelcatcher::tensor_product
