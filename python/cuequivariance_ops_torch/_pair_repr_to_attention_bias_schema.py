# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: LicenseRef-NvidiaProprietary
#
# NVIDIA CORPORATION, its affiliates and licensors retain all intellectual
# property and proprietary rights in and to this material, related
# documentation and any modifications thereto. Any use, reproduction,
# disclosure or distribution of this material and related documentation
# without an express license agreement from NVIDIA CORPORATION or
# its affiliates is strictly prohibited.

"""Torch-free bit layout shared by pair-projection runtime and export adapters."""

from typing import Optional, Tuple

_OPTIONAL_INPUT_FLAGS_MASK = (1 << 4) - 1
_SOFTMAX_SHIFT_INVARIANT_FLAG = 1 << 4
_CAPABILITY_FLAGS_SHIFT = 8


def _encode_capability_flags(capability: Optional[Tuple[int, int]]) -> int:
    """Encode a resolved CUDA capability in unused custom-op flag bits."""
    if capability is None:
        return 0
    major, minor = capability
    return (major * 10 + minor) << _CAPABILITY_FLAGS_SHIFT


def _decode_capability_flags(flags: int) -> Optional[Tuple[int, int]]:
    """Decode a capability propagated through the custom-op integer flags."""
    code = flags >> _CAPABILITY_FLAGS_SHIFT
    return divmod(code, 10) if code else None
