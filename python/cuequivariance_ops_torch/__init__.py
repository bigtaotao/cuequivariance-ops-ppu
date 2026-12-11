# SPDX-FileCopyrightText: Copyright (c) 2024 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: LicenseRef-NvidiaProprietary
#
# NVIDIA CORPORATION, its affiliates and licensors retain all intellectual
# property and proprietary rights in and to this material, related
# documentation and any modifications thereto. Any use, reproduction,
# disclosure or distribution of this material and related documentation
# without an express license agreement from NVIDIA CORPORATION or
# its affiliates is strictly prohibited.

# Ensure PPU SDK helper directories (e.g. ppu-smi needed by Triton 3.7.1 PPU backend)
# stay on PATH even if a container caller passes a truncated `--env PATH=...`.
import os as _os

for _ppu_bin in ("/usr/local/PPU_SDK/ppu-smi/bin", "/usr/local/PPU_SDK/CUDA_SDK/bin", "/usr/local/PPU_SDK/bin"):
    if _os.path.isdir(_ppu_bin):
        _cur_path = _os.environ.get("PATH", "")
        if _ppu_bin not in _cur_path.split(_os.pathsep):
            _os.environ["PATH"] = f"{_cur_path}{_os.pathsep}{_ppu_bin}" if _cur_path else _ppu_bin

# This import is needed to get libcue_ops.so loaded!
import cuequivariance_ops  # noqa: F401
from cuequivariance_ops_torch._sleep import sleep
from cuequivariance_ops_torch._version import __git_commit__, __version__

PPU_TRITON_BACKEND = True
from cuequivariance_ops_torch.trimul_cutedsl_torch import (
    TriangleMultiplicativeUpdateInferenceRoute,
)
from cuequivariance_ops_torch.deprecated import (
    SymmetricTensorContraction,
    TensorProductUniform1d,
    TensorProductUniform3x1dIndexed,
    TensorProductUniform4x1d,
    TensorProductUniform4x1dIndexed,
)
from cuequivariance_ops_torch.fused_layer_norm_torch import layer_norm_transpose
from cuequivariance_ops_torch.fused_tensor_product import (
    FusedTensorProductOp3,
    FusedTensorProductOp4,
    fused_tensor_product,
    int_mappings_to_mode,
    tensor_product_info_as_ctype,
)
from cuequivariance_ops_torch.indexed_linear import indexed_linear
from cuequivariance_ops_torch.segmented_transpose import (
    segmented_transpose,
)
from cuequivariance_ops_torch.triangle_attention import (
    mask_to_kv_lengths,
    triangle_attention,
)

__all__ = [
    "__git_commit__",
    "__version__",
    "segmented_transpose",
    "fused_tensor_product",
    "FusedTensorProductOp3",
    "FusedTensorProductOp4",
    "tensor_product_info_as_ctype",
    "int_mappings_to_mode",
    "SymmetricTensorContraction",
    "TensorProductUniform4x1d",
    "TensorProductUniform1d",
    "TensorProductUniform4x1dIndexed",
    "TensorProductUniform3x1dIndexed",
    "triangle_attention",
    "mask_to_kv_lengths",
    "indexed_linear",
    "layer_norm_transpose",
    "sleep",
]

try:
    from cuequivariance_ops.triton import init_triton_cache
    from cuequivariance_ops.triton.utils import Precision as TriMulPrecision

    from cuequivariance_ops_torch.attention_pair_bias import (
        _attention_pair_bias_masked_cache,  # deprecated private alias, kept importable
        attention_pair_bias,
        attention_pair_bias_from_modules,
        attention_pair_bias_mask_from_normalized,
        attention_pair_bias_masked_cache,
        attention_pair_bias_shape_is_supported,
        pair_update_finalize_masked_attention_bias,
        pair_update_finalize_masked_attention_bias_from_modules,
    )
    from cuequivariance_ops_torch.pair_repr_to_attention_bias import (
        pair_repr_to_attention_bias,
    )
    from cuequivariance_ops_torch.triangle_multiplicative_update import (
        prepare_triangle_multiplicative_update_inference_projection,
        prepare_triangle_multiplicative_update_training,
        triangle_multiplicative_update,
        triangle_multiplicative_update_compiled_training_split_parameters,
        triangle_multiplicative_update_inference_route,
        triangle_multiplicative_update_inference_shape_is_supported,
        triangle_multiplicative_update_is_supported,
        triangle_multiplicative_update_split_parameters,
        triangle_multiplicative_update_training_shape_is_supported,
    )
    from cuequivariance_ops_torch.pairformer_triangle_multiplication import (
        pack_pairformer_grouped_projection,
        pairformer_combined_triangle_multiplication,
    )
    from cuequivariance_ops_torch.triangle_mxfp8_einsum_torch import (
        triangle_mxfp8_cutlass_supported,
        triangle_mxfp8_einsum,
        triangle_mxfp8_einsum_cutlass,
        triangle_mxfp8_select_backend,
    )
except Exception:
    import traceback

    IMPORT_EXCEPTION = traceback.format_exc()

    def _raise_triton_import_error(component):
        global IMPORT_EXCEPTION
        raise Exception(
            f"Failed to import Triton-based component: {component}:\n{IMPORT_EXCEPTION}\n"
            "Please make sure to install triton==3.3.0. Other versions may not work!"
        )

    def triangle_multiplicative_update(*args, **kwargs):
        _raise_triton_import_error("triangle_multiplicative_update")

    def triangle_multiplicative_update_compiled_training_split_parameters(
        *args, **kwargs
    ):
        _raise_triton_import_error(
            "triangle_multiplicative_update_compiled_training_split_parameters"
        )

    def triangle_multiplicative_update_split_parameters(*args, **kwargs):
        _raise_triton_import_error("triangle_multiplicative_update_split_parameters")

    def triangle_multiplicative_update_is_supported(
        x,
        direction="outgoing",
        mask=None,
        *,
        c_hidden,
        precision=None,
        has_bias=None,
    ):
        del x, direction, mask, c_hidden, precision, has_bias
        return False

    def triangle_multiplicative_update_inference_shape_is_supported(
        batch,
        sequence,
        pair_width,
        c_hidden,
        device,
        direction="outgoing",
        precision=None,
        has_bias=None,
        *,
        dtype=None,
    ):
        del batch, sequence, pair_width, c_hidden, device, direction, precision
        del has_bias, dtype
        return False

    def triangle_multiplicative_update_training_shape_is_supported(
        batch,
        sequence,
        pair_width,
        c_hidden,
        device,
        has_bias=None,
        *,
        precision=None,
        dtype=None,
    ):
        del batch, sequence, pair_width, c_hidden, device, has_bias, precision, dtype
        return False

    def prepare_triangle_multiplicative_update_training(
        batch,
        sequence,
        pair_width,
        c_hidden,
        device,
    ):
        del batch, sequence, pair_width, c_hidden, device
        raise RuntimeError(
            f"Failed to import training preparation dependencies:\n{IMPORT_EXCEPTION}"
        )

    def prepare_triangle_multiplicative_update_inference_projection(
        batch,
        sequence,
        pair_width,
        c_hidden,
        device,
    ):
        del batch, sequence, pair_width, c_hidden, device
        raise RuntimeError(
            f"Failed to import inference preparation dependencies:\n{IMPORT_EXCEPTION}"
        )

    def triangle_multiplicative_update_inference_route(*args, **kwargs):
        return TriangleMultiplicativeUpdateInferenceRoute(
            None, False, False, False, 0, 0
        )

    def attention_pair_bias(*args, **kwargs):
        _raise_triton_import_error("attention_pair_bias")

    def attention_pair_bias_masked_cache(*args, **kwargs):
        _raise_triton_import_error("attention_pair_bias_masked_cache")

    def _attention_pair_bias_masked_cache(*args, **kwargs):
        _raise_triton_import_error("_attention_pair_bias_masked_cache")

    def attention_pair_bias_from_modules(*args, **kwargs):
        _raise_triton_import_error("attention_pair_bias_from_modules")

    def attention_pair_bias_shape_is_supported(*args, **kwargs):
        return False

    def pair_update_finalize_masked_attention_bias(*args, **kwargs):
        _raise_triton_import_error("pair_update_finalize_masked_attention_bias")

    def pair_update_finalize_masked_attention_bias_from_modules(*args, **kwargs):
        _raise_triton_import_error(
            "pair_update_finalize_masked_attention_bias_from_modules"
        )

    def attention_pair_bias_mask_from_normalized(*args, **kwargs):
        _raise_triton_import_error("attention_pair_bias_mask_from_normalized")

    def pair_repr_to_attention_bias(*args, **kwargs):
        _raise_triton_import_error("pair_repr_to_attention_bias")

    def pack_pairformer_grouped_projection(*args, **kwargs):
        _raise_triton_import_error("pack_pairformer_grouped_projection")

    def pairformer_combined_triangle_multiplication(*args, **kwargs):
        _raise_triton_import_error("pairformer_combined_triangle_multiplication")

    def init_triton_cache():
        pass

    def triangle_mxfp8_einsum(*args, **kwargs):
        _raise_triton_import_error("triangle_mxfp8_einsum")

    def triangle_mxfp8_einsum_cutlass(*args, **kwargs):
        _raise_triton_import_error("triangle_mxfp8_einsum_cutlass")

    def triangle_mxfp8_cutlass_supported(*args, **kwargs):
        return False

    def triangle_mxfp8_select_backend(*args, **kwargs):
        return "bf16"

    TriMulPrecision = None


__all__ += [
    "prepare_triangle_multiplicative_update_inference_projection",
    "prepare_triangle_multiplicative_update_training",
    "triangle_multiplicative_update",
    "triangle_multiplicative_update_compiled_training_split_parameters",
    "TriangleMultiplicativeUpdateInferenceRoute",
    "triangle_multiplicative_update_inference_route",
    "triangle_multiplicative_update_inference_shape_is_supported",
    "triangle_multiplicative_update_is_supported",
    "triangle_multiplicative_update_split_parameters",
    "triangle_multiplicative_update_training_shape_is_supported",
    "triangle_mxfp8_cutlass_supported",
    "triangle_mxfp8_einsum",
    "triangle_mxfp8_einsum_cutlass",
    "triangle_mxfp8_select_backend",
    "init_triton_cache",
    "TriMulPrecision",
    "attention_pair_bias",
    "attention_pair_bias_mask_from_normalized",
    "attention_pair_bias_from_modules",
    "attention_pair_bias_masked_cache",
    "attention_pair_bias_shape_is_supported",
    "pair_update_finalize_masked_attention_bias_from_modules",
    "pair_update_finalize_masked_attention_bias",
    "pair_repr_to_attention_bias",
    "pack_pairformer_grouped_projection",
    "pairformer_combined_triangle_multiplication",
]
