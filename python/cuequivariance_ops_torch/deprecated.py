# SPDX-FileCopyrightText: Copyright (c) 2024-2025 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: LicenseRef-NvidiaProprietary
#
# NVIDIA CORPORATION, its affiliates and licensors retain all intellectual
# property and proprietary rights in and to this material, related
# documentation and any modifications thereto. Any use, reproduction,
# disclosure or distribution of this material and related documentation
# without an express license agreement from NVIDIA CORPORATION or
# its affiliates is strictly prohibited.

"""
Deprecated API stubs that provide helpful migration messages.
"""


class _DeprecatedClass:
    """Base class for deprecated API stubs."""

    def __init__(self, *args, **kwargs):
        raise ImportError(
            f"{self.__class__.__name__} has been removed.\n{self._migration_message}"
        )


class TensorProductUniform1d(_DeprecatedClass):
    _migration_message = (
        "TensorProductUniform1d has been removed and replaced by the unified Uniform 1D API.\n"
        "\n"
        "Migration path:\n"
        "  Instead of using TensorProductUniform1d directly, use the high-level API:\n"
        "  \n"
        "  OLD:\n"
        "    from cuequivariance_ops_torch import TensorProductUniform1d\n"
        "    tp = TensorProductUniform1d(...)\n"
        "  \n"
        "  NEW:\n"
        "    import cuequivariance_torch as cuet\n"
        "    # Use SegmentedPolynomial with method='uniform_1d'\n"
        "    poly = cuet.SegmentedPolynomial(descriptor, method='uniform_1d')\n"
        "  \n"
        "  Or use the high-level operations like ChannelWiseTensorProduct or FullyConnectedTensorProduct.\n"
        "  \n"
        "  For low-level access to the new API, see:\n"
        "    - cuequivariance_ops_torch.uniform_1d module\n"
        "    - torch.ops.cuequivariance.uniform_1d operation\n"
    )


class TensorProductUniform4x1d(_DeprecatedClass):
    _migration_message = TensorProductUniform1d._migration_message


class TensorProductUniform3x1dIndexed(_DeprecatedClass):
    _migration_message = (
        "TensorProductUniform3x1dIndexed has been removed and replaced by the unified Uniform 1D API.\n"
        "\n"
        "Migration path:\n"
        "  Instead of using TensorProductUniform3x1dIndexed directly, use the high-level API:\n"
        "  \n"
        "  OLD:\n"
        "    from cuequivariance_ops_torch import TensorProductUniform3x1dIndexed\n"
        "    tp = TensorProductUniform3x1dIndexed(...)\n"
        "  \n"
        "  NEW:\n"
        "    import cuequivariance_torch as cuet\n"
        "    # Use SegmentedPolynomial with method='indexed_linear' or 'uniform_1d'\n"
        "    poly = cuet.SegmentedPolynomial(descriptor, method='indexed_linear')\n"
        "    # For indexed operations, pass input_indices and output_indices:\n"
        "    result = poly(inputs, input_indices={...}, output_indices={...})\n"
        "  \n"
        "  Or use ChannelWiseTensorProduct with indices:\n"
        "    tp = cuet.ChannelWiseTensorProduct(...)\n"
        "    result = tp(x1, x2, indices_1=..., indices_2=..., indices_out=...)\n"
        "  \n"
        "  For low-level access to the new API, see:\n"
        "    - cuequivariance_ops_torch.uniform_1d module\n"
        "    - torch.ops.cuequivariance.uniform_1d operation (supports BATCH_DIM_INDEXED)\n"
    )


class TensorProductUniform4x1dIndexed(_DeprecatedClass):
    _migration_message = TensorProductUniform3x1dIndexed._migration_message


class SymmetricTensorContraction(_DeprecatedClass):
    _migration_message = (
        "SymmetricTensorContraction has been removed and replaced by the unified API.\n"
        "\n"
        "Migration path:\n"
        "  Instead of using SymmetricTensorContraction directly, use the high-level API:\n"
        "  \n"
        "  OLD:\n"
        "    from cuequivariance_ops_torch import SymmetricTensorContraction\n"
        "    stc = SymmetricTensorContraction(\n"
        "        path_segment_indices, path_coefficients,\n"
        "        num_in_segments, num_couplings, num_out_segments,\n"
        "        correlation, math_dtype\n"
        "    )\n"
        "  \n"
        "  NEW:\n"
        "    import cuequivariance as cue\n"
        "    import cuequivariance_torch as cuet\n"
        "    \n"
        "    # Create descriptors using the high-level API\n"
        "    e = cue.descriptors.symmetric_contraction(\n"
        "        irreps_in, irreps_out, correlations\n"
        "    )\n"
        "    \n"
        "    # Use SegmentedPolynomial with appropriate method\n"
        "    poly = cuet.SegmentedPolynomial(e.polynomial, method='uniform_1d')\n"
        "    \n"
        "    # Or use the SymmetricContraction operation from cuequivariance_torch\n"
        "    from cuequivariance_torch.operations.symmetric_contraction import SymmetricContraction\n"
        "    sc = SymmetricContraction(irreps_in, irreps_out, correlations)\n"
        "  \n"
        "  For low-level access to the new API, see:\n"
        "    - cuequivariance_ops_torch.uniform_1d module\n"
        "    - torch.ops.cuequivariance.uniform_1d operation\n"
    )


__all__ = [
    "TensorProductUniform1d",
    "TensorProductUniform4x1d",
    "TensorProductUniform3x1dIndexed",
    "TensorProductUniform4x1dIndexed",
    "SymmetricTensorContraction",
]
