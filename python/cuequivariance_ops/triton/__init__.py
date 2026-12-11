# SPDX-FileCopyrightText: Copyright (c) 2024 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: LicenseRef-NvidiaProprietary
#
# NVIDIA CORPORATION, its affiliates and licensors retain all intellectual
# property and proprietary rights in and to this material, related
# documentation and any modifications thereto. Any use, reproduction,
# disclosure or distribution of this material and related documentation
# without an express license agreement from NVIDIA CORPORATION or
# its affiliates is strictly prohibited.

from .cache_manager import get_cache_manager
from .fused_layer_norm_triton import (
    LAYER_NORM_TRANSPOSE_SINGLE_PASS_MASKS_LANES_PAST_D,
    Layout,
    layer_norm_transpose_backward_kernel,
    layer_norm_transpose_backward_single_pass_kernel,
    layer_norm_transpose_forward_kernel,
    layer_norm_transpose_forward_single_pass_kernel,
)
from .gated_gemm_triton import (
    fused_sigmoid_gated_dual_gemm_backward_pregemm_kernel,
    fused_sigmoid_gated_dual_gemm_forward_kernel,
    fused_sigmoid_gated_dual_gemm_forward_mxfp8_kernel,
)
from .pair_repr_to_attention_bias import (
    pair_repr_to_attention_bias_cached_forward_kernel,
    pair_repr_to_attention_bias_fused_forward_kernel,
    pair_repr_to_attention_bias_from_normalized_forward_kernel,
    pair_repr_to_attention_bias_general_forward_kernel,
)
from .tuning_decorator import autotune_aot
from .utils import Precision

cached_kernels = [
    "fused_sigmoid_gated_dual_gemm_backward_pregemm_kernel",
    "fused_sigmoid_gated_dual_gemm_forward_kernel",
]
cached_kernel_wrappers = [kernel + "_wrapper" for kernel in cached_kernels] + [
    "fused_sigmoid_gated_dual_gemm_dual_x_mxfp8"
]


def init_triton_cache():
    """Preload available kernels before entering a compiled region."""
    mgr = get_cache_manager()
    for wrapper in cached_kernel_wrappers:
        mgr.load_cache(wrapper)


__all__ = [
    "LAYER_NORM_TRANSPOSE_SINGLE_PASS_MASKS_LANES_PAST_D",
    "Layout",
    "Precision",
    "autotune_aot",
    "fused_sigmoid_gated_dual_gemm_backward_pregemm_kernel",
    "fused_sigmoid_gated_dual_gemm_forward_kernel",
    "fused_sigmoid_gated_dual_gemm_forward_mxfp8_kernel",
    "get_cache_manager",
    "init_triton_cache",
    "layer_norm_transpose_backward_kernel",
    "layer_norm_transpose_backward_single_pass_kernel",
    "layer_norm_transpose_forward_kernel",
    "layer_norm_transpose_forward_single_pass_kernel",
    "pair_repr_to_attention_bias_cached_forward_kernel",
    "pair_repr_to_attention_bias_fused_forward_kernel",
    "pair_repr_to_attention_bias_from_normalized_forward_kernel",
    "pair_repr_to_attention_bias_general_forward_kernel",
]
