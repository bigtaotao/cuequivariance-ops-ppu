/*
 * Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.
 *
 * This source code and/or documentation ("Licensed Deliverables") are
 * subject to NVIDIA intellectual property rights under U.S. and
 * international Copyright laws.
 */

#pragma once

#include <cstdint>

#if defined(__GNUC__) || defined(__clang__)
#define KC_TRIMUL_MXFP8_CUTLASS_API __attribute__((visibility("default")))
#else
#define KC_TRIMUL_MXFP8_CUTLASS_API
#endif

namespace kernelcatcher::triangle_mxfp8_einsum_cutlass {

KC_TRIMUL_MXFP8_CUTLASS_API int run_forward(const void* payload_u8,
                                            const void* scale_u8,
                                            void* out_bf16,
                                            int64_t dim,
                                            int64_t batch,
                                            int64_t seq,
                                            void* stream);

}  // namespace kernelcatcher::triangle_mxfp8_einsum_cutlass
