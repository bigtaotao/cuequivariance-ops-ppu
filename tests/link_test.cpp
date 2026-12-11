// SPDX-FileCopyrightText: Copyright (c) 2026 portkit contributors
// SPDX-License-Identifier: Apache-2.0
//
// Link/ABI smoke test for `cue_ops_port`.
//
// It takes the address of *every* symbol that cuEquivariance 0.14.0's
// libcue_ops.so exports for the reconstructed subset, with the explicit
// template arguments the shipped library instantiates
// (`nm -DC libcue_ops.so | grep -E 'fused_tensor_product|segmented_transpose|
//  indexed_linear|uniform_1d'`).  If the reconstruction drifts from the
// original signatures this file stops compiling; if a definition goes missing
// it stops linking.  It does not touch a GPU, so it can run on a build host.
//
//   $ ./cue_ops_port_link_test    ->  prints the symbol count and exits 0

#include <cstdio>
#include <cstdint>

#include <cuda_runtime.h>

#include "equivariance/fused_tensor_product.cuh"
#include "equivariance/indexed_linear.hh"
#include "equivariance/segmented_transpose.cuh"
#include "equivariance/uniform1d/api.hh"

using namespace kernelcatcher;
using namespace kernelcatcher::tensor_product;

namespace {

volatile void* g_sink[64];
int g_n = 0;

template <typename Fn>
void keep(Fn fn)
{
  g_sink[g_n % 64] = reinterpret_cast<void*>(fn);
  ++g_n;
}

}  // namespace

int main()
{
  // ---- fused tensor product: 5 dtype combinations x 3 entry points --------
#define KC_FP(DATA, MATH)                                                                      \
  keep(static_cast<void (*)(DATA*, const DATA*, const DATA*, const DATA*, ConnectionModeT,     \
                            const tp_info<MATH>&, const tp_data_sizes&, cudaStream_t)>(        \
    &fused_tensor_product_fwd<DATA, DATA, DATA, DATA, MATH>));                                 \
  keep(static_cast<void (*)(DATA*, DATA*, DATA*, const DATA*, const DATA*, const DATA*,         \
                            const DATA*, ConnectionModeT, const tp_info<MATH>&,                 \
                            const tp_info<MATH>&, const tp_info<MATH>&, const tp_data_sizes&,   \
                            cudaStream_t)>(&fused_tensor_product_bwd<DATA, DATA, DATA, DATA,     \
                                                                     MATH>));                    \
  keep(static_cast<void (*)(DATA*, DATA*, DATA*, DATA*, const DATA*, const DATA*, const DATA*,  \
                            const DATA*, const DATA*, const DATA*, const DATA*, ConnectionModeT, \
                            const tp_info<MATH>&, const tp_info<MATH>&, const tp_info<MATH>&,   \
                            const tp_info<MATH>&, const tp_data_sizes&, cudaStream_t)>(         \
    &fused_tensor_product_bwd_bwd<DATA, DATA, DATA, DATA, MATH>));

  KC_FP(float, float)
  KC_FP(float, double)
  KC_FP(double, double)
  KC_FP(__half, float)
  KC_FP(__nv_bfloat16, float)
#undef KC_FP

  // ---- segmented transpose: 4 dtypes ------------------------------------
  keep(static_cast<void (*)(float*, const float*, const int32_t*, int32_t, int64_t, int64_t, bool,
                            cudaStream_t)>(&segmented_transpose<float>));
  keep(static_cast<void (*)(double*, const double*, const int32_t*, int32_t, int64_t, int64_t, bool,
                            cudaStream_t)>(&segmented_transpose<double>));
  keep(static_cast<void (*)(__half*, const __half*, const int32_t*, int32_t, int64_t, int64_t, bool,
                            cudaStream_t)>(&segmented_transpose<__half>));
  keep(static_cast<void (*)(__nv_bfloat16*, const __nv_bfloat16*, const int32_t*, int32_t, int64_t,
                            int64_t, bool, cudaStream_t)>(&segmented_transpose<__nv_bfloat16>));

  // ---- indexed linear ---------------------------------------------------
  keep(reinterpret_cast<void*>(&equivariance::indexed_linear::run_indexed_linear_B));
  keep(reinterpret_cast<void*>(&equivariance::indexed_linear::run_indexed_linear_C));
  keep(reinterpret_cast<void*>(&equivariance::indexed_linear::get_indexed_linear_cub_temp_bytes));
  keep(reinterpret_cast<void*>(&equivariance::indexed_linear::get_indexed_linear_workspace_size));

  // ---- uniform_1d -------------------------------------------------------
  keep(reinterpret_cast<void*>(&equivariance::uniform_1d::run_uniform_1d_cpu));
  keep(reinterpret_cast<void*>(&equivariance::uniform_1d::run_uniform_1d_cuda));
  keep(reinterpret_cast<void*>(&equivariance::uniform_1d::compile_uniform_1d_cuda));
  keep(reinterpret_cast<void*>(&equivariance::uniform_1d::execute_uniform_1d_cuda));

  std::printf("cue_ops_port: resolved %d exported symbols\n", g_n);
  return g_n == 27 ? 0 : 1;  // 15 + 4 + 4 + 4, the reconstructed subset
}
