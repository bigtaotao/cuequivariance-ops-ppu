# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: LicenseRef-NvidiaProprietary
#
# NVIDIA CORPORATION, its affiliates and licensors retain all intellectual
# property and proprietary rights in and to this material, related
# documentation and any modifications thereto. Any use, reproduction,
# disclosure or distribution of this material and related documentation
# without an express license agreement from NVIDIA CORPORATION or
# its affiliates is strictly prohibited.
"""The prebuilt (sm_90a) SM90 AVO TriMul kernel: inference sub-slot ``zhifan_c128``.

The CUDA code is the extension's ``trimul_cutedsl.zhifan_sm90`` submodule, compiled at
wheel build from cpp/trimul_cutedsl/zhifan_sm90/: no compiler, no Python / torch headers, no
first-call compile. The host logic (validation, weight packing, scratch, path selection)
is ``vendor/entry.py``, loaded as a PRIVATE module copy whose ``_LIB`` is the extension.
"""

from __future__ import annotations

import importlib.util
import sys
import threading
from pathlib import Path

import torch

CAPABILITIES = ((9, 0),)
_ENTRY_PATH = Path(__file__).resolve().parent / "vendor" / "entry.py"
_LOCK = threading.Lock()
_ENTRY = None
_INIT: set = set()
_ERRORS: dict = {}  # device index -> why ``available`` declined it
# cublasStatus_t names (cublasLtCreate's status, init_contract)
CUBLAS_STATUS = {
    1: "CUBLAS_STATUS_NOT_INITIALIZED",
    3: "CUBLAS_STATUS_ALLOC_FAILED",
    7: "CUBLAS_STATUS_INVALID_VALUE",
    8: "CUBLAS_STATUS_ARCH_MISMATCH",
    11: "CUBLAS_STATUS_MAPPING_ERROR",
    13: "CUBLAS_STATUS_EXECUTION_FAILED",
    14: "CUBLAS_STATUS_INTERNAL_ERROR",
    15: "CUBLAS_STATUS_NOT_SUPPORTED",
    16: "CUBLAS_STATUS_LICENSE_ERROR",
}


def _library():
    from cuequivariance_ops_torch._ext import cuequivariance_ops_torch_ext as ops

    return ops.trimul_cutedsl.zhifan_sm90


def _entry():
    global _ENTRY
    if _ENTRY is None:
        with _LOCK:
            if _ENTRY is None:
                name = __package__ + "._aot_entry"
                spec = importlib.util.spec_from_file_location(name, _ENTRY_PATH)
                module = importlib.util.module_from_spec(spec)
                sys.modules[name] = module
                spec.loader.exec_module(module)
                module._LIB = _library()
                _ENTRY = module
    return _ENTRY


def available(device=None) -> bool:
    """SM90 device, the extension carries the zhifan_sm90 submodule, and (for a device)
    its cuBLASLt contraction initialises there (once per device). Never raises: a
    failure declines the kernel instead of raising inside an admitted call."""
    try:
        if device is not None and (
            tuple(torch.cuda.get_device_capability(device)) not in CAPABILITIES
        ):
            return False
        if not hasattr(_library(), "launch_pipeline"):
            return False
        if device is not None:
            _init(torch.device(device))
        return True
    except Exception as error:  # noqa: BLE001 - declined, the reason kept for the log
        _ERRORS[_index(device)] = f"{type(error).__name__}: {error}"
        return False


def unavailable_reason(device) -> str | None:
    """Why ``available(device)`` declined (the cuBLASLt init status, ...), or None."""
    return _ERRORS.get(_index(device))


def _index(device) -> int | None:
    if device is None:
        return None
    device = torch.device(device)
    return device.index if device.index is not None else torch.cuda.current_device()


def _init(device):
    index = device.index if device.index is not None else torch.cuda.current_device()
    if index not in _INIT:
        with _LOCK, torch.cuda.device(index):
            if index not in _INIT:
                status = _library().init_contract()
                if status:
                    raise RuntimeError(
                        "cuBLASLt initialization failed: "
                        f"{CUBLAS_STATUS.get(status, 'cublasStatus')} ({status})"
                    )
                _INIT.add(index)


def release_workspace() -> None:
    if _ENTRY is not None:
        _ENTRY.release_workspace()


def run(
    x,
    mask,
    norm_in_weight,
    norm_in_bias,
    p_in_weight,
    g_in_weight,
    norm_out_weight,
    norm_out_bias,
    p_out_weight,
    g_out_weight,
    p_in_bias,
    g_in_bias,
    p_out_bias,
    g_out_bias,
    outgoing,
    has_bias,
    eps,
    output,
):
    entry = _entry()
    _init(x.device)
    arguments = (
        x,
        mask,
        norm_in_weight,
        norm_in_bias,
        p_in_weight,
        g_in_weight,
        norm_out_weight,
        norm_out_bias,
        p_out_weight,
        g_out_weight,
        p_in_bias,
        g_in_bias,
        p_out_bias,
        g_out_bias,
        outgoing,
        has_bias,
        eps,
        output,
    )
    # Its launches use the current device (B19): switch only when x lives elsewhere,
    # so the common call (x on the current device) costs one int compare.
    if x.get_device() == torch.cuda.current_device():
        return entry.run(*arguments)
    with torch.cuda.device(x.device):
        return entry.run(*arguments)
