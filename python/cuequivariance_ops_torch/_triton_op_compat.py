# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: LicenseRef-NvidiaProprietary
#
# NVIDIA CORPORATION, its affiliates and licensors retain all intellectual
# property and proprietary rights in and to this material, related
# documentation and any modifications thereto. Any use, reproduction,
# disclosure or distribution of this material and related documentation
# without an express license agreement from NVIDIA CORPORATION or
# its affiliates is strictly prohibited.

"""Compatibility helpers for compiler-visible private Triton operations."""

from functools import partial

import torch

# True when this build lacks ``torch.library.triton_op`` (PyTorch 2.4/2.5
# expose ``custom_op`` but not the Triton-specific wrapper) and the shim below
# routes private Triton operations through the generic custom-op boundary.
_USING_CUSTOM_OP_FALLBACK = False
try:
    from torch.library import triton_op, wrap_triton
except ImportError:
    _USING_CUSTOM_OP_FALLBACK = True
    triton_op = partial(torch.library.custom_op, device_types="cuda")

    def wrap_triton(kernel):
        """Return a kernel compatible with the custom-op fallback."""
        return kernel


def compat_fake(op):
    """Register fake metadata only for the custom-op compatibility shim.

    ``triton_op`` registers the decorated body itself as the FakeTensor
    implementation, so the explicit fake is needed only on the fallback.
    """
    return op.register_fake if _USING_CUSTOM_OP_FALLBACK else lambda fake: fake
