# SPDX-FileCopyrightText: Copyright (c) 2024 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: LicenseRef-NvidiaProprietary
#
# NVIDIA CORPORATION, its affiliates and licensors retain all intellectual
# property and proprietary rights in and to this material, related
# documentation and any modifications thereto. Any use, reproduction,
# disclosure or distribution of this material and related documentation
# without an express license agreement from NVIDIA CORPORATION or
# its affiliates is strictly prohibited.

import torch

import cuequivariance_ops_torch._ext.cuequivariance_ops_torch_ext as ops

_HAS_SM107: bool = ops.has_sm107_support()
_HAS_SM107F: bool = ops.has_sm107f_support()


def _get_device_cc(device) -> list[int]:
    return list(torch.cuda.get_device_capability(device))


def _is_cuda_device(device) -> bool:
    return torch.device(device).type == "cuda"


def _require_rubin_build(device) -> None:
    if not _is_cuda_device(device):
        return
    if _get_device_cc(device) == [10, 7] and not _HAS_SM107:
        raise RuntimeError(
            "Detected a Rubin (sm_107) GPU, but this build has no sm_107 kernels. General "
            "kernels would JIT-forward compute_100 PTX and produce INCORRECT results on Rubin. "
            "Use the Rubin build (CUDA >= 13.4 with sm_107 in the arch list)."
        )


def _require_rubin_sm100f_build(device) -> None:
    if not _is_cuda_device(device):
        return
    if _get_device_cc(device) == [10, 7] and not _HAS_SM107F:
        raise RuntimeError(
            "Detected a Rubin (sm_107) GPU, but this build has no sm_107f triangle-attention "
            "kernels (100f family SASS does not run on sm_107). The SM100f path would fail with "
            "CUDA_ERROR_NO_BINARY_FOR_GPU. Use the Rubin build (CUDA >= 13.4)."
        )
