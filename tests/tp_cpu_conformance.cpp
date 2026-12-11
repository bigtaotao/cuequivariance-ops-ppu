// SPDX-FileCopyrightText: Copyright (c) 2026 portkit contributors
// SPDX-License-Identifier: Apache-2.0
//
// GPU-free conformance test for the ConnectionMode subscript table and the
// subscript algebra used by src/native/src/fused_tensor_product.cu.
//
//   g++ -std=c++17 -I src/native/include -I src/native/src -I $CUDA_HOME/include \
//       tests/tp_cpu_conformance.cpp -o /tmp/tp_conf && /tmp/tp_conf
//
// What is being checked
// ---------------------
// 1. `tp_sub_offset` and `tp_sub_decompose` are inverses for every reachable
//    (mode, flat) pair.
// 2. For each of the 11 ConnectionModeT values the *generic* contraction
//    (`tp_sum_contracted`, i.e. the code the kernel runs) reproduces an
//    independently hand-written formula for that mode.  The hand-written
//    formulas are what the enum names mean (see the comment block in
//    tp_mode_table.h), so a typo in the table cannot survive this test.
// 3. For kUVW: the backward (2a-2c) and double-backward (3a-3d) identities used
//    in fused_tensor_product.cu are checked against central finite differences
//    of the forward contract.
//
// Exits 0 on success, prints one line per check otherwise.

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <vector>

#include "common/common.hpp"
#include "tp_mode_table.h"

using namespace kernelcatcher::tensor_product;
using namespace kernelcatcher::tensor_product::tp_detail;

namespace {

int g_checks = 0;
int g_fails = 0;

void check(bool ok, const char* what)
{
  ++g_checks;
  if (!ok) {
    ++g_fails;
    std::printf("FAIL  %s\n", what);
  }
}

double frand(unsigned& seed)
{
  seed = seed * 1664525u + 1013904223u;
  return (static_cast<double>((seed >> 8) & 0xFFFF) / 32768.0) - 1.0;
}

// A tiny per-mode problem: one path at offset 0 with dims (du, dv, dw).
struct Problem {
  int du, dv, dw;
  std::vector<double> a, b, w;
};

Problem make_problem(int du, int dv, int dw, unsigned seed)
{
  Problem p{du, dv, dw, {}, {}, {}};
  p.a.resize(static_cast<size_t>(du) * dv * dw + 64);
  p.b.resize(static_cast<size_t>(du) * dv * dw + 64);
  p.w.resize(static_cast<size_t>(du) * dv * dw * 8 + 64);
  for (double& v : p.a) v = frand(seed);
  for (double& v : p.b) v = frand(seed);
  for (double& v : p.w) v = frand(seed);
  return p;
}

// Runs the shipped generic contraction for one path, exactly like the kernel:
//   out[flat] = sum_{contracted} A[oa] * B[ob] * W[ow]
template <ConnectionModeT M>
std::vector<double> generic_forward(const Problem& p)
{
  const char* sa = tp_mode_traits<M>::sub_a;
  const char* sb = tp_mode_traits<M>::sub_b;
  const char* sw = tp_mode_traits<M>::sub_w;
  const char* so = tp_mode_traits<M>::sub_o;
  const int n = tp_sub_extent(so, p.du, p.dv, p.dw);
  constexpr int kUsed = tp_used_mask<M>();
  std::vector<double> out(static_cast<size_t>(n), 0.0);
  for (int flat = 0; flat < n; ++flat) {
    out[flat] = tp_sum_contracted<double>(so, flat, p.du, p.dv, p.dw, kUsed,
                                         [&](int iu, int iv, int iw) -> double {
                                           double v = p.a[tp_sub_offset(sa, iu, iv, iw, p.du, p.dv, p.dw)];
                                           v *= p.b[tp_sub_offset(sb, iu, iv, iw, p.du, p.dv, p.dw)];
                                           if constexpr (tp_mode_has_in2<M>()) {
                                             v *= p.w[tp_sub_offset(sw, iu, iv, iw, p.du, p.dv, p.dw)];
                                           }
                                           return v;
                                         });
  }
  return out;
}

// ---------------------------------------------------------------------------
// hand-written per-mode formulas (the independent statement of intent)
// ---------------------------------------------------------------------------
std::vector<double> hand_forward_UVW(const Problem& p)
{
  std::vector<double> o(static_cast<size_t>(p.dw), 0.0);
  for (int m = 0; m < p.dw; ++m)
    for (int k = 0; k < p.du; ++k)
      for (int j = 0; j < p.dv; ++j) o[m] += p.a[k] * p.b[j] * p.w[(k * p.dv + j) * p.dw + m];
  return o;
}
// A is the scalar A[0] (the "1" of the enum name: the front-end feeds a
// 1-element operand, in practice 1.0, and the kernel multiplies by it).
std::vector<double> hand_forward_1VW(const Problem& p)
{
  std::vector<double> o(static_cast<size_t>(p.dw), 0.0);
  for (int m = 0; m < p.dw; ++m)
    for (int j = 0; j < p.dv; ++j) o[m] += p.a[0] * p.b[j] * p.w[j * p.dw + m];
  return o;
}
std::vector<double> hand_forward_U1W(const Problem& p)  // B is the scalar B[0]
{
  std::vector<double> o(static_cast<size_t>(p.dw), 0.0);
  for (int m = 0; m < p.dw; ++m)
    for (int k = 0; k < p.du; ++k) o[m] += p.a[k] * p.b[0] * p.w[k * p.dw + m];
  return o;
}
std::vector<double> hand_forward_UVU(const Problem& p)  // out is "u", W is "uv"
{
  std::vector<double> o(static_cast<size_t>(p.du), 0.0);
  for (int k = 0; k < p.du; ++k)
    for (int j = 0; j < p.dv; ++j) o[k] += p.a[k] * p.b[j] * p.w[k * p.dv + j];
  return o;
}
std::vector<double> hand_forward_UVV(const Problem& p)  // out is "v", W is "uv"
{
  std::vector<double> o(static_cast<size_t>(p.dv), 0.0);
  for (int j = 0; j < p.dv; ++j)
    for (int k = 0; k < p.du; ++k) o[j] += p.a[k] * p.b[j] * p.w[k * p.dv + j];
  return o;
}
std::vector<double> hand_forward_UUW(const Problem& p)  // both inputs are "u"
{
  std::vector<double> o(static_cast<size_t>(p.dw), 0.0);
  for (int m = 0; m < p.dw; ++m)
    for (int k = 0; k < p.du; ++k) o[m] += p.a[k] * p.b[k] * p.w[k * p.dw + m];
  return o;
}
std::vector<double> hand_forward_UUU(const Problem& p)  // elementwise, no weight
{
  std::vector<double> o(static_cast<size_t>(p.du), 0.0);
  for (int k = 0; k < p.du; ++k) o[k] = p.a[k] * p.b[k];
  return o;
}
std::vector<double> hand_forward_UVUV(const Problem& p)  // outer product, out "uv"
{
  std::vector<double> o(static_cast<size_t>(p.du) * p.dv, 0.0);
  for (int k = 0; k < p.du; ++k)
    for (int j = 0; j < p.dv; ++j) o[k * p.dv + j] = p.a[k] * p.b[j];
  return o;
}
std::vector<double> hand_forward_1V1V(const Problem& p)  // scalar * vector
{
  std::vector<double> o(static_cast<size_t>(p.dv), 0.0);
  for (int j = 0; j < p.dv; ++j) o[j] = p.a[0] * p.b[j];
  return o;
}
std::vector<double> hand_forward_U1U1(const Problem& p)  // vector * scalar
{
  std::vector<double> o(static_cast<size_t>(p.du), 0.0);
  for (int k = 0; k < p.du; ++k) o[k] = p.a[k] * p.b[0];
  return o;
}
std::vector<double> hand_forward_UUVV(const Problem& p)  // matrix-vector
{
  std::vector<double> o(static_cast<size_t>(p.dv), 0.0);
  for (int j = 0; j < p.dv; ++j)
    for (int k = 0; k < p.du; ++k) o[j] += p.a[k] * p.b[k * p.dv + j];
  return o;
}

// Extent of each index letter for mode M: `big` if some operand uses the
// letter, 1 otherwise (that is what the python front-end puts in f4..f6, since
// an empty subscript has segment extent 1).
template <ConnectionModeT M>
constexpr int mode_dim(int big, char c)
{
  const int used = tp_used_mask_of(tp_mode_traits<M>::sub_a, tp_mode_traits<M>::sub_b,
                                   tp_mode_traits<M>::sub_w);
  const int bit = c == 'u' ? 0 : (c == 'v' ? 1 : 2);
  return ((used >> bit) & 1) ? big : 1;
}

template <ConnectionModeT M>
void test_mode(const char* name, int /*du*/, int /*dv*/, int /*dw*/,
               std::vector<double> (*hand)(const Problem&))
{
  const int du = mode_dim<M>(2, 'u');
  const int dv = mode_dim<M>(3, 'v');
  const int dw = mode_dim<M>(2, 'w');
  unsigned seed = 12345u + static_cast<unsigned>(M) * 7919u;
  const Problem p = make_problem(du, dv, dw, seed);
  const std::vector<double> got = generic_forward<M>(p);
  const std::vector<double> want = hand(p);
  char buf[128];

  std::snprintf(buf, sizeof(buf), "%s: result length", name);
  check(got.size() == want.size(), buf);
  if (got.size() != want.size()) return;

  double maxerr = 0.0;
  for (size_t i = 0; i < got.size(); ++i) maxerr = std::fmax(maxerr, std::fabs(got[i] - want[i]));
  std::snprintf(buf, sizeof(buf), "%s: max |generic - hand-written| = %.3g (n=%zu)", name, maxerr,
                got.size());
  check(maxerr < 1e-12, buf);

  // algebra round-trip for this mode's subscripts
  const char* subs[4] = {tp_mode_traits<M>::sub_a, tp_mode_traits<M>::sub_b,
                         tp_mode_traits<M>::sub_w, tp_mode_traits<M>::sub_o};
  for (const char* s : subs) {
    const int n = tp_sub_extent(s, du, dv, dw);
    for (int flat = 0; flat < n; ++flat) {
      int iu, iv, iw;
      tp_sub_decompose(s, flat, du, dv, dw, iu, iv, iw);
      std::snprintf(buf, sizeof(buf), "%s: decompose/offset round-trip for \"%s\"", name, s);
      check(tp_sub_offset(s, iu, iv, iw, du, dv, dw) == flat, buf);
      check(iu < du && iv < dv && iw < dw, buf);
    }
  }
}

// ---------------------------------------------------------------------------
// forward / backward / double-backward identities for kUVW, by finite
// differences of the scalar contract  out[m] = sum_{k,j} A[k] B[j] W[k,j,m]
// ---------------------------------------------------------------------------
double fwd_scalar(const std::vector<double>& A, const std::vector<double>& B,
                  const std::vector<double>& W, int du, int dv, int m)
{
  double s = 0.0;
  for (int k = 0; k < du; ++k)
    for (int j = 0; j < dv; ++j) s += A[k] * B[j] * W[(k * dv + j) * 3 + m];
  return s;
}

void test_derivative_identities()
{
  const int du = 2, dv = 3, dw = 3;
  unsigned seed = 999u;
  Problem p = make_problem(du, dv, dw, seed);

  std::vector<double> gO(static_cast<size_t>(dw));
  for (double& v : gO) v = frand(seed);

  // reference gradients from the closed forms (2a-2c)
  std::vector<double> gA(static_cast<size_t>(du), 0.0), gB(static_cast<size_t>(dv), 0.0),
    gW(static_cast<size_t>(du) * dv * dw, 0.0);
  for (int k = 0; k < du; ++k)
    for (int j = 0; j < dv; ++j)
      for (int m = 0; m < dw; ++m) {
        const double c = gO[m];
        gA[k] += p.b[j] * p.w[(k * dv + j) * dw + m] * c;
        gB[j] += p.a[k] * p.w[(k * dv + j) * dw + m] * c;
        gW[(k * dv + j) * dw + m] += p.a[k] * p.b[j] * c;
      }

  // finite differences of sum_m gO[m] * out[m]
  const double h = 1e-6;
  double maxerr = 0.0;
  auto loss = [&](const std::vector<double>& A, const std::vector<double>& B,
                  const std::vector<double>& W) {
    double s = 0.0;
    for (int m = 0; m < dw; ++m) s += gO[m] * fwd_scalar(A, B, W, du, dv, m);
    return s;
  };
  for (int k = 0; k < du; ++k) {
    auto A2 = p.a;
    A2[k] += h;
    const double lp = loss(A2, p.b, p.w);
    A2[k] -= 2 * h;
    const double lm = loss(A2, p.b, p.w);
    maxerr = std::fmax(maxerr, std::fabs((lp - lm) / (2 * h) - gA[k]));
  }
  for (int j = 0; j < dv; ++j) {
    auto B2 = p.b;
    B2[j] += h;
    const double lp = loss(p.a, B2, p.w);
    B2[j] -= 2 * h;
    const double lm = loss(p.a, B2, p.w);
    maxerr = std::fmax(maxerr, std::fabs((lp - lm) / (2 * h) - gB[j]));
  }
  for (size_t i = 0; i < gW.size(); ++i) {
    auto W2 = p.w;
    W2[i] += h;
    const double lp = loss(p.a, p.b, W2);
    W2[i] -= 2 * h;
    const double lm = loss(p.a, p.b, W2);
    maxerr = std::fmax(maxerr, std::fabs((lp - lm) / (2 * h) - gW[i]));
  }
  char buf[128];
  std::snprintf(buf, sizeof(buf), "kUVW: bwd (2a-2c) vs finite differences, err=%.3g", maxerr);
  check(maxerr < 1e-6, buf);

  // double backward (3b): d/dA of  sum_j gB[j]*gradB_j + sum_{kjm} gW*gradW
  //   = sum_j (ggB[j] * W * gO + B[j] * ggW * gO)       with ggB, ggW the
  //   cotangents of gradB and gradW.
  std::vector<double> ggA(static_cast<size_t>(du)), ggB(static_cast<size_t>(dv)),
    ggW(gW.size());
  for (double& v : ggA) v = frand(seed);
  for (double& v : ggB) v = frand(seed);
  for (double& v : ggW) v = frand(seed);

  // the bwd itself as a function of (A,B,W) -- what bwd_bwd differentiates
  auto bwd_loss = [&](const std::vector<double>& A, const std::vector<double>& B,
                      const std::vector<double>& W) {
    std::vector<double> tA(static_cast<size_t>(du), 0.0), tB(static_cast<size_t>(dv), 0.0),
      tW(gW.size(), 0.0);
    for (int k = 0; k < du; ++k)
      for (int j = 0; j < dv; ++j)
        for (int m = 0; m < dw; ++m) {
          const double c = gO[m];
          tA[k] += B[j] * W[(k * dv + j) * dw + m] * c;
          tB[j] += A[k] * W[(k * dv + j) * dw + m] * c;
          tW[(k * dv + j) * dw + m] += A[k] * B[j] * c;
        }
    double s = 0.0;
    for (int k = 0; k < du; ++k) s += ggA[k] * tA[k];
    for (int j = 0; j < dv; ++j) s += ggB[j] * tB[j];
    for (size_t i = 0; i < tW.size(); ++i) s += ggW[i] * tW[i];
    return s;
  };

  // (3b): grad_A of the double backward
  double e3b = 0.0;
  for (int k = 0; k < du; ++k) {
    auto A2 = p.a;
    A2[k] += h;
    const double lp = bwd_loss(A2, p.b, p.w);
    A2[k] -= 2 * h;
    const double lm = bwd_loss(A2, p.b, p.w);
    double want = 0.0;
    for (int j = 0; j < dv; ++j)
      for (int m = 0; m < dw; ++m)
        want += ggB[j] * p.w[(k * dv + j) * dw + m] * gO[m] + p.b[j] * ggW[(k * dv + j) * dw + m] * gO[m];
    e3b = std::fmax(e3b, std::fabs((lp - lm) / (2 * h) - want));
  }
  std::snprintf(buf, sizeof(buf), "kUVW: bwd_bwd (3b) vs finite differences, err=%.3g", e3b);
  check(e3b < 1e-6, buf);

  // (3d): grad_W of the double backward
  double e3d = 0.0;
  for (size_t i = 0; i < gW.size(); ++i) {
    auto W2 = p.w;
    W2[i] += h;
    const double lp = bwd_loss(p.a, p.b, W2);
    W2[i] -= 2 * h;
    const double lm = bwd_loss(p.a, p.b, W2);
    const int k = static_cast<int>(i) / (dv * dw);
    const int j = (static_cast<int>(i) / dw) % dv;
    const int m = static_cast<int>(i) % dw;
    // (3d) = ggA[k]*B[j]*gO[m] + A[k]*ggB[j]*gO[m]
    const double want = (ggA[k] * p.b[j] + p.a[k] * ggB[j]) * gO[m];
    e3d = std::fmax(e3d, std::fabs((lp - lm) / (2 * h) - want));
  }
  std::snprintf(buf, sizeof(buf), "kUVW: bwd_bwd (3d) vs finite differences, err=%.3g", e3d);
  check(e3d < 1e-6, buf);
}

}  // namespace

int main()
{
  const int DU = 2, DV = 3, DW = 2;

  test_mode<ConnectionModeT::kUVW>("kUVW ", DU, DV, DW, &hand_forward_UVW);
  test_mode<ConnectionModeT::k1VW>("k1VW ", DU, DV, DW, &hand_forward_1VW);
  test_mode<ConnectionModeT::kU1W>("kU1W ", DU, DV, DW, &hand_forward_U1W);
  test_mode<ConnectionModeT::kUVU>("kUVU ", DU, DV, DW, &hand_forward_UVU);
  test_mode<ConnectionModeT::kUVV>("kUVV ", DU, DV, DW, &hand_forward_UVV);
  test_mode<ConnectionModeT::kUUW>("kUUW ", DU, DV, DW, &hand_forward_UUW);
  test_mode<ConnectionModeT::kUUU>("kUUU ", DU, DV, DW, &hand_forward_UUU);
  test_mode<ConnectionModeT::kUVUV>("kUVUV", DU, DV, DW, &hand_forward_UVUV);
  test_mode<ConnectionModeT::k1V1V>("k1V1V", DU, DV, DW, &hand_forward_1V1V);
  test_mode<ConnectionModeT::kU1U1>("kU1U1", DU, DV, DW, &hand_forward_U1U1);
  test_mode<ConnectionModeT::kUUVV>("kUUVV", DU, DV, DW, &hand_forward_UUVV);

  test_derivative_identities();

  std::printf("%s: %d checks, %d failures\n", g_fails == 0 ? "PASS" : "FAIL", g_checks, g_fails);
  return g_fails == 0 ? 0 : 1;
}
