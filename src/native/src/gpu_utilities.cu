// SPDX-FileCopyrightText: Copyright (c) 2026 portkit contributors
// SPDX-License-Identifier: Apache-2.0
//
// Reconstruction of the small `kernelcatcher::gpu_utilities` / `kernelcatcher::utils`
// surface of libcue_ops.so (cuEquivariance 0.14.0).
//
// These four functions are what `cuequivariance_ops_torch.sleep()` and the benchmark
// helpers call; they are *not* performance critical, but they are part of the ABI the
// Python layer resolves by name, so a drop-in library must export them.
//
// Exported symbols (demangled):
//   int  kernelcatcher::gpu_utilities::run_sleep(float*, float*, void*)
//   int  kernelcatcher::gpu_utilities::run_synchronize(float*, void*)
//   int  kernelcatcher::gpu_utilities::record_event(uint32_t*, void*, bool)
//   int  kernelcatcher::gpu_utilities::event_elapsed(uint32_t const*, uint32_t const*,
//                                                    float*, void*)
//   void kernelcatcher::utils::push_range(char const*)
//   void kernelcatcher::utils::pop_range()
//   std::string kernelcatcher::utils::impl::generate_next_color(std::string const&)
//
// The event helpers follow the JAX convention documented in the shipped
// `gpu_timing_kernels.hh`: the 8-byte handle stores a `cudaEvent_t` value, so the
// pointer does not change in size across ABI versions.

#include <cstdio>
#include <cstring>
#include <string>

#include <cuda_runtime.h>

#include "gpu_timing_kernels.hh"

namespace kernelcatcher::gpu_utilities {
namespace {

__global__ void kc_sleep_kernel(float seconds, unsigned long long* ticks) {
  const long long target = static_cast<long long>(seconds * 1.0e9f);
  unsigned long long t0 = clock64();
  long long dt = 0;
  do {
    dt = static_cast<long long>(clock64() - t0);
  } while (dt < target);
  if (ticks != nullptr && threadIdx.x == 0) *ticks = static_cast<unsigned long long>(dt);
}

inline cudaEvent_t as_event(const uint32_t* h) {
  cudaEvent_t e = nullptr;
  std::memcpy(&e, h, sizeof(e));
  return e;
}

inline void store_event(uint32_t* h, cudaEvent_t e) { std::memcpy(h, &e, sizeof(e)); }

inline cudaStream_t as_stream(void* s) { return reinterpret_cast<cudaStream_t>(s); }

}  // namespace

int run_sleep(float* seconds, float* elapsed_ticks, void* stream) {
  if (seconds == nullptr) return 1;
  unsigned long long* ticks = nullptr;
  unsigned long long host_ticks = 0;
  if (elapsed_ticks != nullptr) {
    if (cudaMalloc(reinterpret_cast<void**>(&ticks), sizeof(unsigned long long)) != cudaSuccess)
      ticks = nullptr;
  }
  kc_sleep_kernel<<<1, 32, 0, as_stream(stream)>>>(*seconds, ticks);
  const cudaError_t err = cudaGetLastError();
  if (err != cudaSuccess) return 2;
  if (cudaStreamSynchronize(as_stream(stream)) != cudaSuccess) return 3;
  if (ticks != nullptr) {
    cudaMemcpy(&host_ticks, ticks, sizeof(host_ticks), cudaMemcpyDeviceToHost);
    cudaFree(ticks);
    *elapsed_ticks = static_cast<float>(host_ticks);
  }
  return 0;
}

int run_synchronize(float* elapsed_seconds, void* stream) {
  cudaEvent_t a = nullptr, b = nullptr;
  if (cudaEventCreate(&a) != cudaSuccess) return 1;
  if (cudaEventCreate(&b) != cudaSuccess) { cudaEventDestroy(a); return 1; }
  cudaEventRecord(a, as_stream(stream));
  const cudaError_t err = cudaStreamSynchronize(as_stream(stream));
  cudaEventRecord(b, as_stream(stream));
  cudaEventSynchronize(b);
  float ms = 0.0f;
  cudaEventElapsedTime(&ms, a, b);
  cudaEventDestroy(a);
  cudaEventDestroy(b);
  if (err != cudaSuccess) return 2;
  if (elapsed_seconds != nullptr) *elapsed_seconds = ms * 1.0e-3f;
  return 0;
}

int record_event(uint32_t* event_handle, void* stream, bool copy_before) {
  if (event_handle == nullptr) return 1;
  cudaEvent_t e = as_event(event_handle);
  if (e == nullptr) {
    if (cudaEventCreateWithFlags(&e, cudaEventDefault) != cudaSuccess) return 2;
    store_event(event_handle, e);
  }
  if (copy_before) {
    // The shipped implementation records a marker before a device-to-device copy so that
    // the copy shows up as its own span.  A plain record is the semantically equivalent
    // part we need; the copy itself is issued by the caller.
  }
  return cudaEventRecord(e, as_stream(stream)) == cudaSuccess ? 0 : 3;
}

int event_elapsed(const uint32_t* start_event_handle, const uint32_t* end_event_handle,
                  float* elapsed_ms, void* stream) {
  (void)stream;
  if (start_event_handle == nullptr || end_event_handle == nullptr || elapsed_ms == nullptr)
    return 1;
  const cudaEvent_t a = as_event(start_event_handle);
  const cudaEvent_t b = as_event(end_event_handle);
  if (a == nullptr || b == nullptr) return 2;
  return cudaEventElapsedTime(elapsed_ms, a, b) == cudaSuccess ? 0 : 3;
}

}  // namespace kernelcatcher::gpu_utilities

// ---------------------------------------------------------------------------
// NVTX-ish range helpers and the colour generator (host only)
// ---------------------------------------------------------------------------
namespace kernelcatcher::utils {

void push_range(const char* /*name*/) {
  // The shipped library emits NVTX ranges.  A no-op keeps the call sites working on
  // targets without NVTX; enable NVTX here if the PPU profiler consumes ranges.
}

void pop_range() {}

namespace impl {

std::string generate_next_color(const std::string& name) {
  // Deterministic palette so repeated runs produce identical traces.
  static const char* kPalette[] = {"#1f77b4", "#ff7f0e", "#2ca02c", "#d62728",
                                   "#9467bd", "#8c564b", "#e377c2", "#7f7f7f",
                                   "#bcbd22", "#17becf"};
  unsigned h = 2166136261u;
  for (const char c : name) h = (h ^ static_cast<unsigned char>(c)) * 16777619u;
  return std::string(kPalette[h % (sizeof(kPalette) / sizeof(kPalette[0]))]);
}

}  // namespace impl
}  // namespace kernelcatcher::utils
