// kc_port.h — 真武 810E (T-Head PPU / SAIL SDK) 与 NVIDIA CUDA 的公共适配层
//
// 目标：同一份重建源码，两边都能编。
//   NVIDIA: nvcc -arch=sm_80/90
//   PPU   : sailify → hgcc --gpu-architecture=ppu_10
//
// 设计约束（全部来自 PPU SDK 公开文档的限制）：
//   1. PPU 不产出 PTX；不要依赖 PTX 文本、不要 inline 整段 PTX
//   2. inline PTX 的 cache eviction policy / prefetch 提示会被忽略（可编译）
//   3. 128-bit atomic、multimem、griddepcontrol 不支持
//   4. PTX 8.7+ 新指令（tcgen05/TMA/wgmma）可能"编得过、跑时报错" → 用 KC_ARCH_SM80 走保守路径
//   5. Texture/Surface 扩展、Dynamic Parallelism 不支持
//
// 用法：所有 .cu 只 include 这个头，不要直接 include <cuda_runtime.h>。

#pragma once

// ---------------------------------------------------------------- 平台判定
#if defined(__PPU__) || defined(__HGGCC__) || defined(KC_TARGET_PPU)
#  define KC_TARGET_PPU 1
#else
#  define KC_TARGET_PPU 0
#endif

#if defined(KC_ARCH_SM80)
#  define KC_CONSERVATIVE 1     // 强制只使用 Ampere 级别特性
#else
#  define KC_CONSERVATIVE 0
#endif

#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cuda_bf16.h>
#include <cstdint>
#include <cstddef>

// ---------------------------------------------------------------- 基础宏
#define KC_HD            __host__ __device__
#define KC_INLINE        __device__ __forceinline__
#define KC_RESTRICT      __restrict__
#define KC_WARP          32
#define KC_PRAGMA_UNROLL _Pragma("unroll")

#if defined(__CUDACC__)
#  define KC_LIKELY(x)   __builtin_expect(!!(x), 1)
#  define KC_UNLIKELY(x) __builtin_expect(!!(x), 0)
#else
#  define KC_LIKELY(x)   (x)
#  define KC_UNLIKELY(x) (x)
#endif

// ---------------------------------------------------------------- 只读加载
// 原库大量使用 createpolicy.fractional.L2::evict_last + ld.global.L2::cache_hint
// （见 decomp/ptx 里每个 kernel 的 prologue）。PPU 会忽略该 hint，此处统一降级。
#if KC_TARGET_PPU
#  define KC_LDG_HINT(ptr) (*(ptr))
#else
#  define KC_LDG_HINT(ptr) __ldg(ptr)
#endif

// ---------------------------------------------------------------- 原子操作
// PPU 不支持 128-bit atomic；需要时退化成两次 64-bit 或 CAS。
KC_INLINE void kc_atomic_add_f32(float* addr, float v) { atomicAdd(addr, v); }

#if !KC_TARGET_PPU
KC_INLINE void kc_atomic_add_f64(double* addr, double v) { atomicAdd(addr, v); }
#else
KC_INLINE void kc_atomic_add_f64(double* addr, double v) {
  // CHECK-SDK: 若 SDK 已支持 double atomicAdd 可直接换成 atomicAdd
  unsigned long long* a = reinterpret_cast<unsigned long long*>(addr);
  unsigned long long old = *a, assumed;
  do { assumed = old; old = atomicCAS(a, assumed,
        __double_as_longlong(__longlong_as_double(assumed) + v)); } while (assumed != old);
}
#endif

// ---------------------------------------------------------------- 数学类型
// 原库模板参数 MathT 恒为 float 或 double（与 dtype 解耦），这里显式化。
template <typename T> struct kc_math_type { using type = float; };
template <> struct kc_math_type<double> { using type = double; };

template <typename T>
KC_INLINE typename kc_math_type<T>::type kc_to_math(T v) {
  return static_cast<typename kc_math_type<T>::type>(v);
}

// half/bf16 的显式转换：sailify 对 constructor-style cast 支持有限（见 SGLang PR 的
// "post-conversion patches"），所以统一走函数而不是 T(x)。
KC_INLINE float kc_to_float(__half v)        { return __half2float(v); }
KC_INLINE float kc_to_float(__nv_bfloat16 v) { return __bfloat162float(v); }
KC_INLINE float kc_to_float(float v)         { return v; }
KC_INLINE double kc_to_float(double v)       { return v; }

KC_INLINE void kc_from_float(__half* d, float v)        { *d = __float2half_rn(v); }
KC_INLINE void kc_from_float(__nv_bfloat16* d, float v) { *d = __float2bfloat16_rn(v); }
KC_INLINE void kc_from_float(float* d, float v)         { *d = v; }
KC_INLINE void kc_from_float(double* d, float v)        { *d = static_cast<double>(v); }

// ---------------------------------------------------------------- 向量化访存
// 原库用 float4 / int4 做 16B 事务（PTX 里能看到 ld.global.v4.u32）。
struct kc_f4 { float x, y, z, w; };

KC_INLINE kc_f4 kc_load_f4(const float* p) {
  kc_f4 r; const float4 v = *reinterpret_cast<const float4*>(p);
  r.x = v.x; r.y = v.y; r.z = v.z; r.w = v.w; return r;
}
KC_INLINE void kc_store_f4(float* p, kc_f4 v) {
  *reinterpret_cast<float4*>(p) = make_float4(v.x, v.y, v.z, v.w);
}

// ---------------------------------------------------------------- 启动配置
// 原库 host 侧统一走 cudaLaunchKernel，PPU 的 CUDA Wrapper 支持同名 API。
// 保留一层封装，便于以后换成 cudaLaunchKernelExC（PPU 明确支持）。
#define KC_LAUNCH(kernel, grid, block, smem, stream, ...) \
  do { kernel<<<(grid), (block), (smem), (stream)>>>(__VA_ARGS__); } while (0)

// ---------------------------------------------------------------- 编译期诊断
#if KC_TARGET_PPU && !KC_CONSERVATIVE
#  warning "PPU 目标建议定义 -DKC_ARCH_SM80=1，避免使用 tcgen05/TMA/wgmma 路径"
#endif
