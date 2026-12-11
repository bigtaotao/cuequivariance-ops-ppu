// SPDX-FileCopyrightText: Copyright (c) 2026 portkit contributors
// SPDX-License-Identifier: Apache-2.0
//
// PPU-ZW810E (SDK 2.2.1 / acBLAS via libcublas.so.13) implementation of
// `kernelcatcher::equivariance::indexed_linear`.
//
// Fixes over upstream bring-up scaffold:
//   1. Handles both host and device `counts` pointers safely.
//   2. Accelerates fp16/bf16/fp32/fp64 grouped GEMMs via PPU libcublas.so.13
//      (acBLAS TensorCore `cublasGemmEx`).
//   3. Typed device fallback kernel (zero host-function-pointer UB) for int or
//      exotic mixed dtypes.

#include <cstddef>
#include <cstdint>
#include <cstring>
#include <mutex>
#include <vector>

#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cuda_bf16.h>
#include <cublas_v2.h>

#include "equivariance/common/dtypes.hh"
#include "equivariance/indexed_linear.hh"

namespace kernelcatcher::equivariance::indexed_linear {

namespace {

using kernelcatcher::utils::Datatype;

enum : int {
  kOk = 0,
  kErrBadDtype = 1,
  kErrBadShape = 2,
  kErrWorkspaceTooSmall = 3,
  kErrNotSupported = 4,
  kErrNoCublas = 5,
};

inline bool valid_dtype(Datatype d) {
  switch (d) {
    case Datatype::kFloat32:
    case Datatype::kFloat64:
    case Datatype::kFloat16:
    case Datatype::kBFloat16:
    case Datatype::kInt32:
    case Datatype::kInt64:
      return true;
  }
  return false;
}

inline bool to_cuda_dtype(Datatype d, cudaDataType_t& out) {
  switch (d) {
    case Datatype::kFloat32: out = CUDA_R_32F; return true;
    case Datatype::kFloat64: out = CUDA_R_64F; return true;
    case Datatype::kFloat16: out = CUDA_R_16F; return true;
    case Datatype::kBFloat16: out = CUDA_R_16BF; return true;
    default: return false;
  }
}

__device__ __forceinline__ double dev_ld(const void* p, size_t i, Datatype d) {
  switch (d) {
    case Datatype::kFloat32: return static_cast<double>(static_cast<const float*>(p)[i]);
    case Datatype::kFloat64: return static_cast<const double*>(p)[i];
    case Datatype::kFloat16: return static_cast<double>(__half2float(static_cast<const __half*>(p)[i]));
    case Datatype::kBFloat16: return static_cast<double>(__bfloat162float(static_cast<const __nv_bfloat16*>(p)[i]));
    case Datatype::kInt32: return static_cast<double>(static_cast<const int32_t*>(p)[i]);
    case Datatype::kInt64: return static_cast<double>(static_cast<const int64_t*>(p)[i]);
  }
  return 0.0;
}

__device__ __forceinline__ void dev_st(void* p, size_t i, double v, Datatype d) {
  switch (d) {
    case Datatype::kFloat32: static_cast<float*>(p)[i] = static_cast<float>(v); break;
    case Datatype::kFloat64: static_cast<double*>(p)[i] = v; break;
    case Datatype::kFloat16: static_cast<__half*>(p)[i] = __float2half_rn(static_cast<float>(v)); break;
    case Datatype::kBFloat16: static_cast<__nv_bfloat16*>(p)[i] = __float2bfloat16_rn(static_cast<float>(v)); break;
    case Datatype::kInt32: static_cast<int32_t*>(p)[i] = static_cast<int32_t>(v); break;
    case Datatype::kInt64: static_cast<int64_t*>(p)[i] = static_cast<int64_t>(v); break;
  }
}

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
  int compute_type;
  cudaStream_t stream;
};

__global__ void kc_gemm_typed_kernel(KcGemmDesc d) {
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
    const double av = dev_ld(d.a, static_cast<size_t>(a_row) * d.lda + a_col, d.dtype_a);
    const double bv = dev_ld(d.b, static_cast<size_t>(b_row) * d.ldb + b_col, d.dtype_b);
    acc += av * bv;
  }
  const size_t ci = static_cast<size_t>(i) * d.ldc + j;
  const double prev = (d.beta == 0.0) ? 0.0 : dev_ld(d.c, ci, d.dtype_c);
  dev_st(d.c, ci, d.alpha * acc + d.beta * prev, d.dtype_c);
}

struct CublasPool {
  static constexpr int kMaxDevs = 64;
  std::mutex mu;
  cublasHandle_t handles[kMaxDevs] = {};

  cublasHandle_t get() {
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= kMaxDevs) dev = 0;
    std::lock_guard<std::mutex> lk(mu);
    if (!handles[dev]) {
      if (cublasCreate(&handles[dev]) != CUBLAS_STATUS_SUCCESS) {
        handles[dev] = nullptr;
      }
    }
    return handles[dev];
  }
};

CublasPool& cublas_pool() {
  static CublasPool pool;
  return pool;
}

inline int kc_gemm(const KcGemmDesc& d) {
  if (d.m <= 0 || d.n <= 0) return kOk;
  if (!valid_dtype(d.dtype_a) || !valid_dtype(d.dtype_b) || !valid_dtype(d.dtype_c)) {
    return kErrBadDtype;
  }

  cudaDataType_t dt_a{}, dt_b{}, dt_c{};
  const bool can_cublas =
      to_cuda_dtype(d.dtype_a, dt_a) &&
      to_cuda_dtype(d.dtype_b, dt_b) &&
      to_cuda_dtype(d.dtype_c, dt_c) &&
      (d.dtype_a == d.dtype_b && d.dtype_b == d.dtype_c);

  if (can_cublas && d.k > 0) {
    cublasHandle_t h = cublas_pool().get();
    if (h != nullptr) {
      std::lock_guard<std::mutex> lk(cublas_pool().mu);
      cublasSetStream(h, d.stream);
      // Row-major C(m, n) = alpha * op(A)(m, k) @ op(B)(k, n) + beta * C(m, n)
      // <=> Col-major C^T(n, m) = alpha * op(B)^T(n, k) @ op(A)^T(k, m) + beta * C^T(n, m)
      // Memory layout:
      //   A is (m, k) row-major if !trans_a => (k, m) col-major -> op_A_cm = N
      //   A is (k, m) row-major if  trans_a => (m, k) col-major -> op_A_cm = T
      //   B is (k, n) row-major if !trans_b => (n, k) col-major -> op_B_cm = N
      //   B is (n, k) row-major if  trans_b => (k, n) col-major -> op_B_cm = T
      const cublasOperation_t op_b_cm = d.trans_b ? CUBLAS_OP_T : CUBLAS_OP_N;
      const cublasOperation_t op_a_cm = d.trans_a ? CUBLAS_OP_T : CUBLAS_OP_N;
      cublasStatus_t st = CUBLAS_STATUS_NOT_SUPPORTED;
      if (d.dtype_c == Datatype::kFloat64) {
        const double alpha = d.alpha;
        const double beta = d.beta;
        st = cublasGemmEx(
            h, op_b_cm, op_a_cm,
            d.n, d.m, d.k,
            &alpha,
            d.b, dt_b, d.ldb,
            d.a, dt_a, d.lda,
            &beta,
            d.c, dt_c, d.ldc,
            CUBLAS_COMPUTE_64F, CUBLAS_GEMM_DEFAULT);
      } else {
        const float alpha = static_cast<float>(d.alpha);
        const float beta = static_cast<float>(d.beta);
        st = cublasGemmEx(
            h, op_b_cm, op_a_cm,
            d.n, d.m, d.k,
            &alpha,
            d.b, dt_b, d.ldb,
            d.a, dt_a, d.lda,
            &beta,
            d.c, dt_c, d.ldc,
            CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT);
      }
      if (st == CUBLAS_STATUS_SUCCESS) return kOk;
    }
  }

  const long long total = static_cast<long long>(d.m) * d.n;
  const int threads = 256;
  const long long blocks = (total + threads - 1) / threads;
  kc_gemm_typed_kernel<<<static_cast<unsigned>(blocks), threads, 0, d.stream>>>(d);
  return kOk;
}

inline int load_counts_to_host(const int* counts, int Z, int C, cudaStream_t stream,
                               std::vector<int>& out_counts) {
  if (counts == nullptr || Z < 0 || C < 0) return kErrBadShape;
  out_counts.assign(static_cast<size_t>(C), 0);
  if (C == 0) return Z == 0 ? kOk : kErrBadShape;

  cudaPointerAttributes attr{};
  cudaError_t err = cudaPointerGetAttributes(&attr, counts);
  if (err != cudaSuccess) {
    cudaGetLastError();  // clear sticky error for unregistered host pointer
    std::memcpy(out_counts.data(), counts, static_cast<size_t>(C) * sizeof(int));
  } else if (attr.type == cudaMemoryTypeDevice || attr.type == cudaMemoryTypeManaged) {
    if (cudaMemcpyAsync(out_counts.data(), counts, static_cast<size_t>(C) * sizeof(int),
                        cudaMemcpyDeviceToHost, stream) != cudaSuccess) {
      return kErrBadShape;
    }
    if (cudaStreamSynchronize(stream) != cudaSuccess) return kErrBadShape;
  } else {
    std::memcpy(out_counts.data(), counts, static_cast<size_t>(C) * sizeof(int));
  }

  int64_t sum = 0;
  for (int i = 0; i < C; ++i) {
    if (out_counts[i] < 0) return kErrBadShape;
    sum += out_counts[i];
  }
  return sum == static_cast<int64_t>(Z) ? kOk : kErrBadShape;
}

}  // namespace

size_t get_indexed_linear_cub_temp_bytes(int C, void* /*stream*/) {
  (void)C;
  return 0;
}

size_t get_indexed_linear_workspace_size(int C, void* stream) {
  return indexed_linear_workspace_size_for_cub_temp(
      C, get_indexed_linear_cub_temp_bytes(C, stream));
}

int run_indexed_linear_B(bool transpose_B, KC_INDEXED_LINEAR_DECL_ARGUMENTS) {
  (void)workspace;
  cudaStream_t cu_stream = static_cast<cudaStream_t>(stream);
  std::vector<int> h_counts;
  const int rc = load_counts_to_host(counts, Z, C, cu_stream, h_counts);
  if (rc != kOk) return rc;
  if (!valid_dtype(dtype_A) || !valid_dtype(dtype_B) || !valid_dtype(dtype_D)) return kErrBadDtype;
  if (workspace_size < indexed_linear_fixed_workspace_size(C)) return kErrWorkspaceTooSmall;

  const size_t elem_b = static_cast<size_t>(u) * v;
  int64_t z0 = 0;
  for (int c = 0; c < C; ++c) {
    const int64_t zn = h_counts[c];
    if (zn > 0) {
      KcGemmDesc d{};
      d.trans_a = false;
      d.trans_b = transpose_B;
      d.m = static_cast<int>(zn);
      d.n = v;
      d.k = u;
      d.alpha = coefficient;
      d.beta = 0.0;
      d.a = static_cast<const char*>(ptr_A) + static_cast<size_t>(z0) * u * size_of(dtype_A);
      d.lda = u;
      d.b = static_cast<const char*>(ptr_B) + static_cast<size_t>(c) * elem_b * size_of(dtype_B);
      d.ldb = transpose_B ? u : v;
      d.c = static_cast<char*>(ptr_C) + static_cast<size_t>(z0) * v * size_of(dtype_D);
      d.ldc = v;
      d.dtype_a = dtype_A;
      d.dtype_b = dtype_B;
      d.dtype_c = dtype_D;
      d.compute_type = compute_type;
      d.stream = cu_stream;
      const int grc = kc_gemm(d);
      if (grc != kOk) return grc;
    }
    z0 += zn;
  }
  return kOk;
}

int run_indexed_linear_C(KC_INDEXED_LINEAR_DECL_ARGUMENTS) {
  (void)workspace;
  cudaStream_t cu_stream = static_cast<cudaStream_t>(stream);
  std::vector<int> h_counts;
  const int rc = load_counts_to_host(counts, Z, C, cu_stream, h_counts);
  if (rc != kOk) return rc;
  if (!valid_dtype(dtype_A) || !valid_dtype(dtype_B) || !valid_dtype(dtype_D)) return kErrBadDtype;
  if (workspace_size < indexed_linear_fixed_workspace_size(C)) return kErrWorkspaceTooSmall;

  const size_t elem_c = static_cast<size_t>(u) * v;
  int64_t z0 = 0;
  for (int c = 0; c < C; ++c) {
    const int64_t zn = h_counts[c];
    if (zn > 0) {
      KcGemmDesc d{};
      d.trans_a = true;
      d.trans_b = false;
      d.m = u;
      d.n = v;
      d.k = static_cast<int>(zn);
      d.alpha = coefficient;
      d.beta = 1.0;
      d.a = static_cast<const char*>(ptr_A) + static_cast<size_t>(z0) * u * size_of(dtype_A);
      d.lda = u;
      d.b = static_cast<const char*>(ptr_B) + static_cast<size_t>(z0) * v * size_of(dtype_B);
      d.ldb = v;
      d.c = static_cast<char*>(ptr_C) + static_cast<size_t>(c) * elem_c * size_of(dtype_D);
      d.ldc = v;
      d.dtype_a = dtype_A;
      d.dtype_b = dtype_B;
      d.dtype_c = dtype_D;
      d.compute_type = compute_type;
      d.stream = cu_stream;
      const int grc = kc_gemm(d);
      if (grc != kOk) return grc;
    }
    z0 += zn;
  }
  return kOk;
}

}  // namespace kernelcatcher::equivariance::indexed_linear
