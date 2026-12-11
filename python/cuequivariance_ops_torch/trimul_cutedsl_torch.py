# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: LicenseRef-NvidiaProprietary
#
# NVIDIA CORPORATION, its affiliates and licensors retain all intellectual
# property and proprietary rights in and to this material, related
# documentation and any modifications thereto. Any use, reproduction,
# disclosure or distribution of this material and related documentation
# without an express license agreement from NVIDIA CORPORATION or
# its affiliates is strictly prohibited.

"""Helpers shared by the SM90 no-grad TriMul inference kernels."""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
from typing import Optional

import torch

from cuequivariance_ops_torch.utils import get_cuda_device_capability


@dataclass(frozen=True)
class TriangleMultiplicativeUpdateInferenceRoute:
    """What the SM90 no-grad inference route does with one cell, from metadata.

    ``projection_owner`` is the input-projection kernel (``"persistent"``) or
    ``None`` when no kernel owns the cell; ``projection_masks_fused`` whether
    that kernel applies the pair mask itself (no separate mask multiply);
    ``output_tail_fused`` whether the output gate runs on the fused dual GEMM
    (else the two-linear tail); ``complete_fast_path`` whether every stage is
    fused (owner present, mask fused, tail fused). ``rows`` is ``B*S*S`` and
    ``padded_rows`` the row count the kernels see (``rows`` rounded up to a
    128-row tile; equal to ``rows`` on an aligned cell).
    """

    projection_owner: Optional[str]
    projection_masks_fused: bool
    output_tail_fused: bool
    complete_fast_path: bool
    rows: int
    padded_rows: int


def _library():
    # Imported lazily so the pure-Triton TriMul path stays importable without
    # the compiled extension; the probes below then answer False.
    from cuequivariance_ops_torch._ext import cuequivariance_ops_torch_ext as ops

    return ops.trimul_cutedsl


@lru_cache(maxsize=None)
@torch.compiler.assume_constant_result
def extension_available(family: str) -> bool:
    """Whether the compiled extension carries ``trimul_cutedsl.<family>``."""
    try:
        return hasattr(_library(), family)
    except (AttributeError, ImportError, OSError, RuntimeError):
        return False


@lru_cache(maxsize=8)
@torch.compiler.assume_constant_result
def sm90_device(device: torch.device | int) -> bool:
    """Exact compute capability (9, 0): every kernel here is an sm_90a image."""
    return get_cuda_device_capability(device) == (9, 0)


def _aligned_operand(tensor: torch.Tensor) -> torch.Tensor:
    """The pointer-only C++ ABI needs 16-byte aligned data; clone if a view is not."""
    return tensor if tensor.data_ptr() % 16 == 0 else tensor.clone()


def _check_bf16(name: str, tensor: torch.Tensor) -> None:
    """Enforce the BF16 ABI shared by precompiled TriMul launchers."""
    if tensor.dtype != torch.bfloat16:
        raise TypeError(f"{name} must be bfloat16, got {tensor.dtype}")


def _tensor1(tensor: torch.Tensor):
    if tensor.ndim != 1 or tensor.stride(0) != 1:
        raise ValueError(
            f"expected a rank-1 tensor with unit stride, got {tuple(tensor.shape)} "
            f"with stride {tensor.stride()}"
        )
    return _library().Tensor1View(
        tensor.data_ptr(),
        (tensor.shape[0],),
        (),
        tensor.get_device(),
    )


def _tensor2(tensor: torch.Tensor, dynamic_stride_dim: int = 0):
    if tensor.ndim != 2:
        raise ValueError(f"expected a rank-2 tensor, got {tuple(tensor.shape)}")
    contiguous_stride_dim = 1 - dynamic_stride_dim
    if tensor.stride(contiguous_stride_dim) != 1:
        raise ValueError(
            f"dimension {contiguous_stride_dim} must have unit stride; "
            f"got {tensor.stride()}"
        )
    return _library().Tensor2View(
        tensor.data_ptr(),
        tuple(tensor.shape),
        (tensor.stride(dynamic_stride_dim),),
        tensor.get_device(),
    )


def _require_bfloat16(*tensors: torch.Tensor) -> None:
    """The one Python-side check the pointer-only ABI cannot make itself."""
    if any(tensor.dtype is not torch.bfloat16 for tensor in tensors):
        raise TypeError("SM90 TriMul kernel operands must all be bfloat16")


__all__ = ["extension_available", "sm90_device"]
