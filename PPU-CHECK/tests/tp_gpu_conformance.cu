// SPDX-FileCopyrightText: Copyright (c) 2026 portkit contributors
// SPDX-License-Identifier: Apache-2.0
//
// 真武 810E（PPU）上的设备端一致性测试
//
// 干什么：
//   用重建的 libcue_ops_port（或直接编译本仓库源码）在 **设备上** 跑
//   fused_tensor_product 的 fwd / bwd，把结果与同一份重建代码的 **CPU 参考路径**
//   逐元素比较；另外对 kUVW 额外用一个"手写公式"交叉验证（防止 CPU 参考与被测代码
//   同错）。
//
// 为什么这样验：
//   CPU 参考路径（tp_sum_contracted / tp_sub_offset）已经由 tests/tp_cpu_conformance.cpp
//   对 11 种 ConnectionModeT 的**手写 einsum** 验证过（见 tests/README.md）。
//   所以在 PPU 上只要证明"设备结果 == CPU 参考"，就同时证明了设备端索引代数、参数
//   布局、launch 几何、累加语义都对。
//
// 编译（NVIDIA 侧自检）：
//   nvcc -std=c++17 -O2 -arch=sm_80 \
//        -I src/native/include -I src/native/src \
//        PPU-CHECK/tests/tp_gpu_conformance.cu \
//        src/native/src/fused_tensor_product.cu -o tp_gpu_conf
//
// 编译（PPU 侧）：
//   sailify --input PPU-CHECK/tests/tp_gpu_conformance.cu --output build/tp_gpu_conf.cpp
//   hgcc -std=c++17 -O2 --gpu-architecture=ppu_10 \
//        -I src/native/include -I src/native/src \
//        build/tp_gpu_conf.cpp src/native/src/fused_tensor_product.cu -o tp_gpu_conf \
//        -L$PPU_SDK/lib -lhggcrt1 -lhggc -lacblas
//
// 退出码：0 = 全过；1 = 有失败（会打印前若干条 diff）。

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

#include <cuda_runtime.h>

#include "common/common.hpp"
#include "equivariance/fused_tensor_product.cuh"
#include "tp_mode_table.h"

using namespace kernelcatcher::tensor_product;
using namespace kernelcatcher::tensor_product::tp_detail;

static const char* mode_name(ConnectionModeT m) {
  switch (m) {
    case ConnectionModeT::kUVW:  return "UVW";
    case ConnectionModeT::k1VW:  return "1VW";
    case ConnectionModeT::kU1W:  return "U1W";
    case ConnectionModeT::kUVU:  return "UVU";
    case ConnectionModeT::kUVV:  return "UVV";
    case ConnectionModeT::kUUW:  return "UUW";
    case ConnectionModeT::kUUU:  return "UUU";
    case ConnectionModeT::kUVUV: return "UVUV";
    case ConnectionModeT::k1V1V: return "1V1V";
    case ConnectionModeT::kU1U1: return "U1U1";
    case ConnectionModeT::kUUVV: return "UUVV";
  }
  return "?";
}

// ---------------------------------------------------------------------------
// 基础设施
// ---------------------------------------------------------------------------
static int g_checks = 0;
static int g_fails = 0;

#define CK(cond, ...)                          \
  do {                                         \
    ++g_checks;                                \
    if (!(cond)) {                             \
      ++g_fails;                               \
      std::printf("FAIL  " __VA_ARGS__);       \
      std::printf("\n");                       \
    }                                          \
  } while (0)

#define CUDA_CK(call)                                                          \
  do {                                                                         \
    cudaError_t e_ = (call);                                                   \
    if (e_ != cudaSuccess) {                                                   \
      std::printf("FAIL  %s -> %s\n", #call, cudaGetErrorString(e_));          \
      ++g_fails;                                                               \
    }                                                                          \
    ++g_checks;                                                                \
  } while (0)

template <typename T>
struct DevBuf {
  T* p = nullptr;
  size_t n = 0;
  explicit DevBuf(size_t count) : n(count) {
    CUDA_CK(cudaMalloc(reinterpret_cast<void**>(&p), sizeof(T) * (count ? count : 1)));
  }
  ~DevBuf() { if (p) cudaFree(p); }
  void from_host(const std::vector<T>& v) {
    CUDA_CK(cudaMemcpy(p, v.data(), sizeof(T) * v.size(), cudaMemcpyHostToDevice));
  }
  void to_host(std::vector<T>& v) const {
    v.resize(n);
    CUDA_CK(cudaMemcpy(v.data(), p, sizeof(T) * n, cudaMemcpyDeviceToHost));
  }
  DevBuf(const DevBuf&) = delete;
  DevBuf& operator=(const DevBuf&) = delete;
};

static unsigned g_seed = 12345u;
static double frand() {
  g_seed = g_seed * 1664525u + 1013904223u;
  return (static_cast<double>((g_seed >> 8) & 0xFFFF) / 32768.0) - 1.0;
}

// 一个极小的 segmented 问题：2 个 target segment，每个 segment 里 2 条 path。
// 段偏移刻意错开，用来暴露"段基址/路径偏移"用错的问题。
struct Problem {
  int du, dv, dw;
  int batch;
  int nseg;
  std::vector<int32_t> csr;        // [nseg + 1]
  std::vector<int32_t> pod;        // [npaths * 8]
  std::vector<double>  cg;         // [npaths]  (用 double 存，测试里再转 float)
  std::vector<float>   a, b, w;    // host 侧原始缓冲（按 max slab 分配）
  int stride_a = 0, stride_b = 0, stride_w = 0, stride_o = 0;
};

static Problem make_problem(int du, int dv, int dw, int batch) {
  Problem p{};
  p.du = du; p.dv = dv; p.dw = dw; p.batch = batch; p.nseg = 2;

  // 每个 slab 都留 8 个元素的余量：path 的段内偏移最大到 2，越界会让"索引算错"直接
  // 变成数值错误，而不是静默读取到相邻 slab。
  const int slack = 8;
  const int a_len = du * dv + slack;
  const int b_len = dv * dw + slack;
  const int w_len = du * dv * dw + slack;
  const int o_len = du * dv + slack;   // 最宽的 out 下标是 "uv"（extent = du*dv）

  p.stride_a = a_len;
  p.stride_b = b_len;
  p.stride_w = w_len;
  p.stride_o = o_len * p.nseg;

  const int total_a = p.stride_a * (batch > 1 ? batch : 1);
  const int total_b = p.stride_b * (batch > 1 ? batch : 1);
  const int total_w = p.stride_w * (batch > 1 ? batch : 1);
  p.a.assign(total_a, 0.0f);
  p.b.assign(total_b, 0.0f);
  p.w.assign(total_w, 0.0f);
  for (float& v : p.a) v = static_cast<float>(frand());
  for (float& v : p.b) v = static_cast<float>(frand());
  for (float& v : p.w) v = static_cast<float>(frand());

  // path 0: 段 0，全部偏移 0
  // path 1: 段 0，偏移错开 1
  // path 2/3: 段 1，偏移 0 与 2
  p.csr = {0, 2, 4};
  p.pod.assign(8 * 4, 0);
  const int offs[4][4] = {
      {0, 0, 0, 0},
      {1, 1, 1, 1},
      {0, 0, 0, 0},
      {2, 2, 2, 2},
  };
  for (int i = 0; i < 4; ++i) {
    int32_t* f = p.pod.data() + 8 * i;
    f[0] = offs[i][0];
    f[1] = offs[i][1];
    f[2] = offs[i][2];
    f[3] = offs[i][3];
    f[4] = du;   // u extent
    f[5] = dv;   // v extent
    f[6] = dw;   // w extent
    f[7] = -1;
  }
  p.cg = {0.5, -0.25, 1.0, 0.75};
  return p;
}

// 每段的输出偏移（path 的 f3 已经给了段内偏移；段本身的基址由段长度累加）
static int segment_out_base(const Problem& p, int seg) { return seg * p.stride_o / p.nseg; }

// ---------------------------------------------------------------------------
// CPU 参考：与设备代码共用同一套下标代数，但独立于 kernel 实现
// ---------------------------------------------------------------------------
template <ConnectionModeT M>
static std::vector<float> cpu_forward(const Problem& p) {
  const char* sa = tp_mode_traits<M>::sub_a;
  const char* sb = tp_mode_traits<M>::sub_b;
  const char* sw = tp_mode_traits<M>::sub_w;
  const char* so = tp_mode_traits<M>::sub_o;
  constexpr int used = tp_used_mask<M>();

  std::vector<float> out(static_cast<size_t>(p.stride_o) * p.batch, 0.0f);
  for (int seg = 0; seg < p.nseg; ++seg) {
    for (int32_t pi = p.csr[seg]; pi < p.csr[seg + 1]; ++pi) {
      const int32_t* f = p.pod.data() + 8 * pi;
      const int a_off = f[0], b_off = f[1], w_off = f[2], o_off = f[3];
      const int du = f[4] < 0 ? 1 : f[4];
      const int dv = f[5] < 0 ? 1 : f[5];
      const int dw = f[6] < 0 ? 1 : f[6];
      const float cg = static_cast<float>(p.cg[pi]);
      const int out_n = tp_sub_extent(so, du, dv, dw);
      for (int b = 0; b < p.batch; ++b) {
        float* ob = out.data() + static_cast<size_t>(b) * p.stride_o + segment_out_base(p, seg);
        const float* ab = p.a.data() + static_cast<size_t>(b) * p.stride_a;
        const float* bb = p.b.data() + static_cast<size_t>(b) * p.stride_b;
        const float* wb = p.w.data() + static_cast<size_t>(b) * p.stride_w;
        for (int flat = 0; flat < out_n; ++flat) {
          float acc = 0.0f;
          tp_sum_contracted<float>(
              so, flat, du, dv, dw, used, [&](int iu, int iv, int iw) -> float {
                float v = ab[a_off + tp_sub_offset(sa, iu, iv, iw, du, dv, dw)];
                v *= bb[b_off + tp_sub_offset(sb, iu, iv, iw, du, dv, dw)];
                if (tp_mode_has_in2<M>())
                  v *= wb[w_off + tp_sub_offset(sw, iu, iv, iw, du, dv, dw)];
                return v;
              });
          ob[o_off + flat] += cg * acc;
        }
      }
    }
  }
  return out;
}

// kUVW 的手写公式（独立于 tp_detail），只用段 0 / path 0 / batch 0 做锚点
static std::vector<float> hand_forward_uvw_seg0(const Problem& p) {
  std::vector<float> o(static_cast<size_t>(p.dw), 0.0f);
  const int32_t* f = p.pod.data();
  for (int m = 0; m < p.dw; ++m)
    for (int k = 0; k < p.du; ++k)
      for (int j = 0; j < p.dv; ++j)
        o[m] += static_cast<float>(p.cg[0]) *
                p.a[f[0] + k] * p.b[f[1] + j] *
                p.w[f[2] + (k * p.dv + j) * p.dw + m];
  return o;
}

// ---------------------------------------------------------------------------
// 设备端执行
// ---------------------------------------------------------------------------
struct DevProblem {
  DevBuf<int32_t> csr, pod;
  DevBuf<float>   cg, a, b, w, out;
  tp_info<float>  info{};
  tp_data_sizes   sizes{};

  explicit DevProblem(const Problem& p)
      : csr(p.csr.size()), pod(p.pod.size()), cg(p.cg.size()),
        a(p.a.size()), b(p.b.size()), w(p.w.size()),
        out(static_cast<size_t>(p.stride_o) * p.batch) {
    csr.from_host(p.csr);
    pod.from_host(p.pod);
    std::vector<float> cgf(p.cg.begin(), p.cg.end());
    cg.from_host(cgf);
    a.from_host(p.a); b.from_host(p.b); w.from_host(p.w);

    info.path_csr_offsets = csr.p;
    info.path_offsets_and_dims = pod.p;
    info.path_cg_values = cg.p;
    info.num_target_segments = p.nseg;
    info.num_paths = static_cast<int>(p.cg.size());

    sizes.batch_size = p.batch;
    sizes.shared_a = (p.batch == 1);
    sizes.shared_b = (p.batch == 1);
    sizes.shared_w = (p.batch == 1);
    sizes.stride_a = p.stride_a;
    sizes.stride_b = p.stride_b;
    sizes.stride_w = p.stride_w;
    sizes.stride_o = p.stride_o;
  }

  std::vector<float> run_fwd(ConnectionModeT mode) {
    fused_tensor_product_fwd<float, float, float, float, float>(
        out.p, a.p, b.p, w.p, mode, info, sizes, nullptr);
    CUDA_CK(cudaDeviceSynchronize());
    std::vector<float> h;
    out.to_host(h);
    return h;
  }
};

template <ConnectionModeT M>
static void check_fwd(ConnectionModeT mode, const char* name, const Problem& p, bool batched) {
  DevProblem d(p);
  const std::vector<float> got = d.run_fwd(mode);
  const std::vector<float> want = cpu_forward<M>(p);

  double max_abs = 0.0;
  int bad = 0;
  for (size_t i = 0; i < want.size(); ++i) {
    const double e = std::fabs(static_cast<double>(got[i]) - static_cast<double>(want[i]));
    max_abs = e > max_abs ? e : max_abs;
    if (e > 1e-5) ++bad;
  }
  CK(bad == 0, "fwd %-6s batched=%d mode=%s: %d/%zu elements differ, max|diff|=%.3e",
     name, batched ? 1 : 0, mode_name(mode), bad, want.size(), max_abs);
  std::printf("  [%s] fwd %-6s batched=%d  max|diff|=%.3e\n", bad == 0 ? "ok" : "XX", name,
              batched ? 1 : 0, max_abs);
}

// bwd：用随机 grad_out，比较 dA / dB / dW 与 CPU 参考
template <ConnectionModeT M>
static void check_bwd(const Problem& p) {
  DevProblem d(p);
  // 先算前向（bwd 的 kernel 需要 in_a/in_b/weight，不需要 out）
  (void)d.run_fwd(M);

  std::vector<float> go(static_cast<size_t>(p.stride_o) * p.batch);
  for (float& v : go) v = static_cast<float>(frand());
  DevBuf<float> grad_out(go.size());
  grad_out.from_host(go);

  DevBuf<float> ga(d.a.n), gb(d.b.n), gw(d.w.n);
  fused_tensor_product_bwd<float, float, float, float, float>(
      ga.p, gb.p, gw.p, grad_out.p, d.a.p, d.b.p, d.w.p, M,
      d.info, d.info, d.info, d.sizes, nullptr);
  CUDA_CK(cudaDeviceSynchronize());

  std::vector<float> hga, hgb, hgw;
  ga.to_host(hga); gb.to_host(hgb); gw.to_host(hgw);

  // CPU 参考：out = cg * Σ a*b*w ⇒
  //   dA = cg * Σ_{j,m} go * b * w ;  dB = cg * Σ_{k,m} go * a * w ;
  //   dW = cg * Σ go * a * b
  std::vector<float> ra(hga.size(), 0.f), rb(hgb.size(), 0.f), rw(hgw.size(), 0.f);
  const char* sa = tp_mode_traits<M>::sub_a;
  const char* sb = tp_mode_traits<M>::sub_b;
  const char* sw = tp_mode_traits<M>::sub_w;
  const char* so = tp_mode_traits<M>::sub_o;
  constexpr int used = tp_used_mask<M>();

  for (int seg = 0; seg < p.nseg; ++seg)
    for (int32_t pi = p.csr[seg]; pi < p.csr[seg + 1]; ++pi) {
      const int32_t* f = p.pod.data() + 8 * pi;
      const int a_off = f[0], b_off = f[1], w_off = f[2], o_off = f[3];
      const int du = f[4] < 0 ? 1 : f[4];
      const int dv = f[5] < 0 ? 1 : f[5];
      const int dw = f[6] < 0 ? 1 : f[6];
      const float cg = static_cast<float>(p.cg[pi]);
      const int out_n = tp_sub_extent(so, du, dv, dw);
      for (int b = 0; b < p.batch; ++b) {
        const float* gob = go.data() + static_cast<size_t>(b) * p.stride_o +
                           segment_out_base(p, seg) + o_off;
        const float* ab = p.a.data() + static_cast<size_t>(b) * p.stride_a;
        const float* bb = p.b.data() + static_cast<size_t>(b) * p.stride_b;
        const float* wb = p.w.data() + static_cast<size_t>(b) * p.stride_w;
        float* rab = ra.data() + static_cast<size_t>(b) * p.stride_a;
        float* rbb = rb.data() + static_cast<size_t>(b) * p.stride_b;
        float* rwb = rw.data() + static_cast<size_t>(b) * p.stride_w;
        for (int flat = 0; flat < out_n; ++flat) {
          tp_sum_contracted<float>(
              so, flat, du, dv, dw, used, [&](int iu, int iv, int iw) -> float {
                const float g = cg * gob[flat];
                const int ia = a_off + tp_sub_offset(sa, iu, iv, iw, du, dv, dw);
                const int ib = b_off + tp_sub_offset(sb, iu, iv, iw, du, dv, dw);
                if (tp_mode_has_in2<M>()) {
                  const int iwgt = w_off + tp_sub_offset(sw, iu, iv, iw, du, dv, dw);
                  rab[ia] += g * bb[ib] * wb[iwgt];
                  rbb[ib] += g * ab[ia] * wb[iwgt];
                  rwb[iwgt] += g * ab[ia] * bb[ib];
                } else {
                  rab[ia] += g * bb[ib];
                  rbb[ib] += g * ab[ia];
                }
                return 0.0f;
              });
        }
      }
    }

  auto cmp = [&](const std::vector<float>& got, const std::vector<float>& want,
                 const char* what) {
    double max_abs = 0.0;
    int bad = 0;
    for (size_t i = 0; i < want.size(); ++i) {
      const double e = std::fabs(static_cast<double>(got[i]) - static_cast<double>(want[i]));
      max_abs = e > max_abs ? e : max_abs;
      if (e > 1e-4) ++bad;
    }
    CK(bad == 0, "bwd %s mode=%s: %d/%zu differ, max|diff|=%.3e", what,
       mode_name(M), bad, want.size(), max_abs);
    std::printf("  [%s] bwd %-4s mode=%-5s max|diff|=%.3e\n", bad == 0 ? "ok" : "XX", what,
                mode_name(M), max_abs);
  };
  cmp(hga, ra, "dA");
  cmp(hgb, rb, "dB");
  if (tp_mode_has_in2<M>()) cmp(hgw, rw, "dW");
}

// ---------------------------------------------------------------------------
int main() {
  int dev = 0;
  cudaError_t e = cudaGetDevice(&dev);
  if (e != cudaSuccess) {
    std::printf("FATAL: cudaGetDevice -> %s\n", cudaGetErrorString(e));
    return 2;
  }
  cudaDeviceProp prop{};
  cudaGetDeviceProperties(&prop, dev);
  std::printf("device: %s  sm_%d%d  warp=%d  smem/block=%zu\n", prop.name, prop.major,
              prop.minor, prop.warpSize, static_cast<size_t>(prop.sharedMemPerBlock));
  std::printf("NOTE: warpSize 必须是 32；本仓库所有 kernel 都按 32 写死。\n\n");

  // (1) 单 batch：跑全部 11 种 mode 的前向
  const Problem p1 = make_problem(/*du=*/3, /*dv=*/2, /*dw=*/4, /*batch=*/1);
  std::printf("== 1) fwd, batch=1, 11 modes\n");
  check_fwd<ConnectionModeT::kUVW>(ConnectionModeT::kUVW, "UVW", p1, false);
  check_fwd<ConnectionModeT::k1VW>(ConnectionModeT::k1VW, "1VW", p1, false);
  check_fwd<ConnectionModeT::kU1W>(ConnectionModeT::kU1W, "U1W", p1, false);
  check_fwd<ConnectionModeT::kUVU>(ConnectionModeT::kUVU, "UVU", p1, false);
  check_fwd<ConnectionModeT::kUVV>(ConnectionModeT::kUVV, "UVV", p1, false);
  check_fwd<ConnectionModeT::kUUW>(ConnectionModeT::kUUW, "UUW", p1, false);
  check_fwd<ConnectionModeT::kUUU>(ConnectionModeT::kUUU, "UUU", p1, false);
  check_fwd<ConnectionModeT::kUVUV>(ConnectionModeT::kUVUV, "UVUV", p1, false);
  check_fwd<ConnectionModeT::k1V1V>(ConnectionModeT::k1V1V, "1V1V", p1, false);
  check_fwd<ConnectionModeT::kU1U1>(ConnectionModeT::kU1U1, "U1U1", p1, false);
  check_fwd<ConnectionModeT::kUUVV>(ConnectionModeT::kUUVV, "UUVV", p1, false);

  // (2) 手写公式锚点（kUVW / 段 0 / path 0 / batch 0）
  std::printf("\n== 2) kUVW hand-written anchor\n");
  {
    DevProblem d(p1);
    const std::vector<float> got = d.run_fwd(ConnectionModeT::kUVW);
    const std::vector<float> want = hand_forward_uvw_seg0(p1);
    double max_abs = 0.0;
    for (size_t i = 0; i < want.size(); ++i)
      max_abs = std::max(max_abs, std::fabs(double(got[i]) - double(want[i])));
    CK(max_abs < 1e-6, "hand formula mismatch: max|diff|=%.3e", max_abs);
    std::printf("  [%s] hand anchor max|diff|=%.3e\n", max_abs < 1e-6 ? "ok" : "XX", max_abs);
  }

  // (3) 多 batch（shared=false，走 stride_* 路径）
  std::printf("\n== 3) fwd, batch=3, non-shared operands\n");
  const Problem p3 = make_problem(3, 2, 4, /*batch=*/3);
  check_fwd<ConnectionModeT::kUVW>(ConnectionModeT::kUVW, "UVW", p3, true);
  check_fwd<ConnectionModeT::kUUW>(ConnectionModeT::kUUW, "UUW", p3, true);

  // (4) 反向（原子加路径）
  std::printf("\n== 4) bwd, batch=1\n");
  check_bwd<ConnectionModeT::kUVW>(p1);
  check_bwd<ConnectionModeT::kUUW>(p1);
  check_bwd<ConnectionModeT::kUVUV>(p1);

  std::printf("\n----------------------------------------\n");
  std::printf("checks: %d   fails: %d\n", g_checks, g_fails);
  std::printf("%s\n", g_fails == 0 ? "RESULT: PASS" : "RESULT: FAIL");
  return g_fails == 0 ? 0 : 1;
}
