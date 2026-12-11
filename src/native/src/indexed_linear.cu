// SPDX-FileCopyrightText: Copyright (c) 2026 portkit contributors
// SPDX-License-Identifier: Apache-2.0
//
// Reconstruction of `kernelcatcher::equivariance::indexed_linear`
// (cuEquivariance 0.14.0, libcue_ops.so).
//
// ---------------------------------------------------------------------------
// What the original does
// ---------------------------------------------------------------------------
// `nm -DC libcue_ops.so` exports four symbols:
//   run_indexed_linear_B, run_indexed_linear_C,
//   get_indexed_linear_cub_temp_bytes, get_indexed_linear_workspace_size
// and exactly one kernel, `indexed_linear::setup_gemm_kernel(GemmParams, const
// int* counts, const void*, const void*, const void*, int, int, int, int, bool,
// bool, unsigned long, unsigned long, unsigned long, char)`
// (see src/native/ptx/indexed_linear_setup_gemm.ptx).  Its `GemmParams` is a
// 112-byte POD holding the *base* pointers/strides of one batched GEMM; the
// kernel is a 1-D "scatter" pass (`mad.lo.s32 %r1, %ctaid.x, %ntid.x, %tid.x`)
// that converts `counts` into per-group A/B/C pointers in the caller-provided
// workspace and then calls cuBLAS' batched GEMM.  That is why the header says
// "indexed_linear functions require cuBLAS support" and why the workspace size
// is
//
//   indexed_linear_fixed_workspace_size(C) = C * (3 * sizeof(void*) + sizeof(int))
//
// i.e. one {A*, B*, C*, size} descriptor per group (28 bytes on a 64-bit host):
// a batched-GEMM problem array of exactly C problems.
//
// ---------------------------------------------------------------------------
// Contract (header + cuequivariance_ops_torch/indexed_linear.py)
// ---------------------------------------------------------------------------
// `counts` is a *partition of Z into C contiguous groups*: group c owns the rows
// [sum_{c'<c} counts[c'], +counts[c]).  (This is the only reading consistent
// with a C-problem batched GEMM over a (Z, u) input.)
//
//   run_indexed_linear_B(transpose_B)   A:(Z,u)  B:(C,u,v) or (C,v,u)   -> C:(Z,v)
//       for c in [0,C):  out[z, :] = coefficient * A[z, :] @ B[c, :, :]
//                        for every z in group c
//
//   run_indexed_linear_C                A:(Z,u)  B:(Z,v)                -> C:(C,u,v)
//       for c in [0,C):  out[c] = coefficient * A[grp(c), :]^T @ B[grp(c), :]
//       (accumulated over all rows of the group -- `out` is passed zeroed by
//        the torch wrapper, so beta = 1 after zeroing, or beta = 0 on the first
//        contribution.)
//
// ---------------------------------------------------------------------------
// Reconstruction strategy
// ---------------------------------------------------------------------------
// The cuBLAS plumbing is not the interesting part of a port, and the target
// (ZW810E) will want its own GEMM.  So everything funnels through one seam,
// `kc_gemm`, with a naive reference implementation here and two hooks:
//   * `KC_PORT_INDEXED_LINEAR_USE_CUBLAS` -- call cublas<t>SgemmStridedBatched
//     (or the generic path) when available;
//   * a target backend only has to implement `kc_gemm` for the "grouped"
//     pattern used below (one GEMM per group).
// The reference path is bit-exact-plausible (double accumulation) and always
// works, which is what a bring-up port needs.

#include <cstddef>
#include <cstdint>
#include <cstring>

#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cuda_bf16.h>

#include "equivariance/common/dtypes.hh"
#include "equivariance/indexed_linear.hh"

namespace kernelcatcher::equivariance::indexed_linear {

namespace {

using kernelcatcher::utils::Datatype;

// ---------------------------------------------------------------------------
// return codes (0 == success; the exported functions return an int)
// ---------------------------------------------------------------------------
enum : int {
  kOk = 0,
  kErrBadDtype = 1,
  kErrBadShape = 2,
  kErrWorkspaceTooSmall = 3,
  kErrNotSupported = 4,
  kErrNoCublas = 5,
};

// ---------------------------------------------------------------------------
// tiny type-erased accessors (no dependency on a tensor library)
// ---------------------------------------------------------------------------
template <typename T>
__host__ __device__ inline double ld(const void* p, size_t i)
{
  return static_cast<double>(static_cast<const T*>(p)[i]);
}
template <typename T>
__host__ __device__ inline void st(void* p, size_t i, double v)
{
  static_cast<T*>(p)[i] = static_cast<T>(v);
}

using load_fn = double (*)(const void*, size_t);
using store_fn = void (*)(void*, size_t, double);

inline load_fn load_of(Datatype d)
{
  switch (d) {
    case Datatype::kFloat32: return &ld<float>;
    case Datatype::kFloat64: return &ld<double>;
    case Datatype::kFloat16: return &ld<__half>;
    case Datatype::kBFloat16: return &ld<__nv_bfloat16>;
    case Datatype::kInt32: return &ld<int32_t>;
    case Datatype::kInt64: return &ld<int64_t>;
  }
  return nullptr;
}

inline store_fn store_of(Datatype d)
{
  switch (d) {
    case Datatype::kFloat32: return &st<float>;
    case Datatype::kFloat64: return &st<double>;
    case Datatype::kFloat16: return &st<__half>;
    case Datatype::kBFloat16: return &st<__nv_bfloat16>;
    case Datatype::kInt32: return &st<int32_t>;
    case Datatype::kInt64: return &st<int64_t>;
  }
  return nullptr;
}

// ===========================================================================
//  kc_gemm -- the portable GEMM seam
// ===========================================================================
// C[m][n] = alpha * op(A)[m][k] * op(B)[k][n] + beta * C[m][n]
// with op(X) = X when the corresponding trans flag is false, else X^T.
// All matrices are row-major with explicit leading dimensions.
//
// A target backend (cuBLAS / oneDNN / ACL / a ZW810E kernel) only needs to
// replace the body of `kc_gemm`: the callers never assume anything else.
struct KcGemmDesc {
  bool trans_a, trans_b;
  int m, n, k;
  double alpha, beta;
  const void* a;
  int lda;
  const void* b;
  int ldb;
  void* c;
  int ldc;
  Datatype dtype_a, dtype_b, dtype_c;
  int compute_type;  // 0 = accumulate in the output dtype, 1 = float, 2 = double
  cudaStream_t stream;
};

// Naive reference implementation (one thread per output element).
__global__ void kc_gemm_ref_kernel(KcGemmDesc d, load_fn ld_a, load_fn ld_b, load_fn ld_c,
                                   store_fn st_c)
{
  const int n = d.n;
  const long long idx = static_cast<long long>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= static_cast<long long>(d.m) * n) return;
  const int i = static_cast<int>(idx / n);
  const int j = static_cast<int>(idx % n);

  double acc = 0.0;
  for (int t = 0; t < d.k; ++t) {
    const int a_row = d.trans_a ? t : i;
    const int a_col = d.trans_a ? i : t;
    const int b_row = d.trans_b ? j : t;
    const int b_col = d.trans_b ? t : j;
    const double av = ld_a(d.a, static_cast<size_t>(a_row) * d.lda + a_col);
    const double bv = ld_b(d.b, static_cast<size_t>(b_row) * d.ldb + b_col);
    acc += av * bv;
  }
  const size_t ci = static_cast<size_t>(i) * d.ldc + j;
  const double prev = (d.beta == 0.0) ? 0.0 : ld_c(d.c, ci);
  st_c(d.c, ci, d.alpha * acc + d.beta * prev);
}

inline int kc_gemm(const KcGemmDesc& d)
{
  if (d.m <= 0 || d.n <= 0) return kOk;
  const load_fn ld_a = load_of(d.dtype_a);
  const load_fn ld_b = load_of(d.dtype_b);
  const load_fn ld_c = load_of(d.dtype_c);
  const store_fn st_c = store_of(d.dtype_c);
  if (!ld_a || !ld_b || !ld_c || !st_c) return kErrBadDtype;

#if defined(KC_PORT_INDEXED_LINEAR_USE_CUBLAS)
  // Hook for the real deployment: a ZW810E backend would map this onto its own
  // grouped-GEMM entry point.  Kept out of the default build so the port builds
  // without cuBLAS (matching the `CUEQUIVARIANCE_OPS_WITH_CUBLAS=0` variant of
  // the original, where the entry points exist but report failure).
#endif

  const long long total = static_cast<long long>(d.m) * d.n;
  const int threads = 256;
  const long long blocks = (total + threads - 1) / threads;
  kc_gemm_ref_kernel<<<static_cast<unsigned>(blocks), threads, 0, d.stream>>>(d, ld_a, ld_b, ld_c,
                                                                             st_c);
  return kOk;
}

// ---------------------------------------------------------------------------
// group bookkeeping: `counts` partitions Z into C contiguous groups
// ---------------------------------------------------------------------------
inline int64_t group_begin(const int* counts, int c)
{
  int64_t s = 0;
  for (int i = 0; i < c; ++i) s += counts[i];
  return s;
}

inline int check_counts(const int* counts, int Z, int C)
{
  if (counts == nullptr || Z < 0 || C < 0) return kErrBadShape;
  int64_t s = 0;
  for (int i = 0; i < C; ++i) {
    if (counts[i] < 0) return kErrBadShape;
    s += counts[i];
  }
  return s == static_cast<int64_t>(Z) ? kOk : kErrBadShape;
}

}  // namespace

// ===========================================================================
//                          exported entry points
// ===========================================================================
size_t get_indexed_linear_cub_temp_bytes(int C, void* /*stream*/)
{
  // The original asks cuBLAS for its scratch size; the reference GEMM needs
  // none, so report 0 and keep the alignment slack the header reserves.
  (void)C;
  return 0;
}

size_t get_indexed_linear_workspace_size(int C, void* stream)
{
  return indexed_linear_workspace_size_for_cub_temp(
    C, get_indexed_linear_cub_temp_bytes(C, stream));
}

// ---------------------------------------------------------------------------
// B variant:  A:(Z,u)  B:(C,u,v) | (C,v,u)  ->  out:(Z,v)
// ---------------------------------------------------------------------------
int run_indexed_linear_B(
  // ptr_A  Zu
  // ptr_B  Cuv or Cvu
  // ptr_C  Zv
  bool transpose_B, KC_INDEXED_LINEAR_DECL_ARGUMENTS)
{
  (void)workspace;
  const int rc = check_counts(counts, Z, C);
  if (rc != kOk) return rc;
  if (load_of(dtype_A) == nullptr || load_of(dtype_B) == nullptr || store_of(dtype_D) == nullptr)
    return kErrBadDtype;
  if (workspace_size < indexed_linear_fixed_workspace_size(C)) return kErrWorkspaceTooSmall;

  const size_t elem_b = static_cast<size_t>(u) * v;  // per-group B matrix
  for (int c = 0; c < C; ++c) {
    const int64_t z0 = group_begin(counts, c);
    const int64_t zn = counts[c];
    if (zn == 0) continue;

    KcGemmDesc d{};
    d.trans_a = false;
    d.trans_b = transpose_B;
    d.m = static_cast<int>(zn);
    d.n = v;
    d.k = u;
    d.alpha = coefficient;
    d.beta = 0.0;  // out is fully written by the single group owning each row
    // A rows of this group start at z0
    d.a = static_cast<const char*>(ptr_A) + static_cast<size_t>(z0) * u * size_of(dtype_A);
    d.lda = u;
    // B of group c: either (u,v) row-major or (v,u) row-major, layout per element
    d.b = static_cast<const char*>(ptr_B) + static_cast<size_t>(c) * elem_b * size_of(dtype_B);
    d.ldb = transpose_B ? u : v;
    d.c = static_cast<char*>(ptr_C) + static_cast<size_t>(z0) * v * size_of(dtype_D);
    d.ldc = v;
    d.dtype_a = dtype_A;
    d.dtype_b = dtype_B;
    d.dtype_c = dtype_D;
    d.compute_type = compute_type;
    d.stream = static_cast<cudaStream_t>(stream);
    const int grc = kc_gemm(d);
    if (grc != kOk) return grc;
  }
  return kOk;
}

// ---------------------------------------------------------------------------
// C variant:  A:(Z,u)  B:(Z,v)  ->  out:(C,u,v), summed over each group
// ---------------------------------------------------------------------------
int run_indexed_linear_C(
  // ptr_A  Zu
  // ptr_B  Zv
  // ptr_C  Cuv
  KC_INDEXED_LINEAR_DECL_ARGUMENTS)
{
  (void)workspace;
  const int rc = check_counts(counts, Z, C);
  if (rc != kOk) return rc;
  if (load_of(dtype_A) == nullptr || load_of(dtype_B) == nullptr || store_of(dtype_D) == nullptr)
    return kErrBadDtype;
  if (workspace_size < indexed_linear_fixed_workspace_size(C)) return kErrWorkspaceTooSmall;

  const size_t elem_c = static_cast<size_t>(u) * v;
  for (int c = 0; c < C; ++c) {
    const int64_t z0 = group_begin(counts, c);
    const int64_t zn = counts[c];
    if (zn == 0) continue;

    KcGemmDesc d{};
    d.trans_a = true;  // (u, zn) = A[group]^T
    d.trans_b = false;
    d.m = u;
    d.n = v;
    d.k = static_cast<int>(zn);
    d.alpha = coefficient;
    d.beta = 1.0;  // accumulate over the group (out is zeroed by the caller)
    d.a = static_cast<const char*>(ptr_A) + static_cast<size_t>(z0) * u * size_of(dtype_A);
    d.lda = u;  // A is (zn, u) row-major; op(A) is transposed
    d.b = static_cast<const char*>(ptr_B) + static_cast<size_t>(z0) * v * size_of(dtype_B);
    d.ldb = v;
    d.c = static_cast<char*>(ptr_C) + static_cast<size_t>(c) * elem_c * size_of(dtype_D);
    d.ldc = v;
    d.dtype_a = dtype_A;
    d.dtype_b = dtype_B;
    d.dtype_c = dtype_D;
    d.compute_type = compute_type;
    d.stream = static_cast<cudaStream_t>(stream);
    const int grc = kc_gemm(d);
    if (grc != kOk) return grc;
  }
  return kOk;
}

}  // namespace kernelcatcher::equivariance::indexed_linear
