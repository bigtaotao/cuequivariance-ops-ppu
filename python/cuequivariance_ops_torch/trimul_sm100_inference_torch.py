# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: LicenseRef-NvidiaProprietary
#
# NVIDIA CORPORATION, its affiliates and licensors retain all intellectual
# property and proprietary rights in and to this material, related
# documentation and any modifications thereto. Any use, reproduction,
# disclosure or distribution of this material and related documentation
# without an express license agreement from NVIDIA CORPORATION or
# its affiliates is strictly prohibited.

"""SM100-compatible no-grad TriMul input projection (Kernel Factory CUDA winner).

Same contract as the SM90 producer in ``trimul_kf_inference_torch``: from the BF16
LayerNorm-1 pair activation ``x[B, S, S, C]`` it returns the masked, gated
feature-major halves ``a, b`` of shape ``[256, B, S, S]`` in one fused tcgen05/TMA
launch (``cpp/trimul_cutedsl/sm100_inference_projection``). Device compatibility is
an exact compute capability, (10, 0) or (10, 3), whose SASS image THIS build carries
(``image_available``: the CMake architecture list of the object, which a CUDA 12.8
toolkit cuts to sm_100a alone, so a (10, 3) device on a cu12 wheel is declined here and
never reaches the launcher); admission is closed-form on
``(B, S, C, C_hidden)``: ``C_hidden == 256``, ``C in {256, 384, 512}``, ``B * S * S``
a positive multiple of 256 (the kernel walks whole 256-row tiles), at least ``2**17``
rows and below ``2**31`` rows (``int M``; the kernel forms its output offsets in
``size_t`` and its TMA extents in 64 bits, so no width-dependent ceiling exists). No
autograd formula is registered and the route refuses grad-enabled calls.
"""

from __future__ import annotations

from functools import lru_cache

import torch

from .trimul_cutedsl_torch import _aligned_operand, _library, _tensor1, _tensor2
from .trimul_cutedsl_torch import (
    extension_available as _common_extension_available,
)
from .utils import get_cuda_device_capability

_PROJECTION = 512
_HIDDEN = 256
# The producer flattens [B,S,S,C] to [M,C] and walks M in whole tiles of this many
# rows; a partial tile is never written, so the caller must fail closed on it.
_TILE_ROWS = 256
# Pair widths timed against compiled native on B200 (K in the shape/width families);
# the kernel also compiles K=128 but no cell was measured, so it stays closed.
_MEASURED_CHANNELS = frozenset({256, 384, 512})
_MEASURED_BATCH_MIN = 1
# S64 is inside the contract: with the owners forced below the former S >= 128 floor
# (B200 job 4178046, 1830 MHz, compiled public op vs the compiled reference, fresh process
# per arm, FP64 slice oracle 6.5e-3 vs native 5.9e-3 = the S128 owners' deviation) S64 won
# 1.83x at B64 (262 144 rows), 1.90x at B128, 1.77x at B256, 1.73x at B512, 1.68x at
# B1024 and 1.62x at B2048 with 28 % less peak memory; below 2**17 rows the floor decides.
_MEASURED_SEQUENCE_MIN = 64
# Complete-operator performance floor (B200 job 4158612, compiled public op vs
# compiled native, MIN of rounds at 1830 MHz): the composed graph runs 0.71-0.87x
# below 2**17 flattened rows and 1.24-3.59x from 131 072 rows (B2/S256, B8/S128).
# The stage alone wins from 16 384 rows (1.65x), so this is a graph-level floor.
_ROWS_FLOOR = 1 << 17
# The producer takes ``int rows`` and forms every output offset as ``(size_t)feature *
# (size_t)M`` with 64-bit TMA extents (``kernel.cu``), so the only index ceiling is the
# 32-bit row count. (The B8/S1024 fault of job 4158612 was the output tail's Int32
# element offsets, which the tail now chunks; the projection never had that limit.)
_ROWS_LIMIT = 2**31 - 1
# The capabilities the source is built for (CMake ``100a-real;103a-real`` with a CUDA 13
# toolkit): (10, 0) and (10, 3), each its own image inside one fatbin. Never widened to
# the major version: (10, 7) and other family members have no image here. Whether THIS
# build carries a member's image is a physical question answered by the extension
# (``image_available``; a CUDA 12.8 build has sm_100a only). The (10, 3) member (148
# SMs, 228 KiB smem/SM, the same TMEM) was measured with the same floors as (10, 0)
# (job 4171943, 1830 MHz, complete operator vs the compiled reference: 0.75x at
# 65 536 rows, 1.17-1.19x at 131 072, 1.43-1.52x above).
TARGET_CAPABILITIES = frozenset({(10, 0), (10, 3)})


def width_supported(channels: int, hidden: int) -> bool:
    """Whether this pair/hidden width pair is inside the measured SM100 contract."""
    if not isinstance(channels, int) or not isinstance(hidden, int):
        return False
    return hidden == _HIDDEN and channels in _MEASURED_CHANNELS


def cell_supported(batch: int, sequence: int, channels: int = 512) -> bool:
    """Closed-form admission of one square cell to the SM100 producer.

    ``B >= 1``, ``S >= 64`` and ``rows = B * S * S`` a multiple of the 256-row tile, at
    least ``2**17`` and below ``2**31`` (32-bit row count); ``channels`` is accepted for
    call-site symmetry and does not change the answer. NECESSARY, NOT SUFFICIENT:
    capability, no-grad, dtype, contiguity, mask and extension guards apply at the
    call sites.
    """
    if type(batch) is not int or type(sequence) is not int or type(channels) is not int:
        return False
    if batch < _MEASURED_BATCH_MIN or sequence < _MEASURED_SEQUENCE_MIN:
        return False
    rows = batch * sequence * sequence
    if rows > _ROWS_LIMIT:
        return False
    return rows % _TILE_ROWS == 0 and rows >= _ROWS_FLOOR


def _image_available(sm: int) -> bool:
    """Whether the installed extension carries a SASS image for the exact ``sm``.

    Read from the build (``compiled_sms`` / ``image_available`` report the CMake
    architecture list the object was compiled with), never assumed from the
    source's target set: a CUDA 12.8 toolkit builds sm_100a only.
    """
    try:
        return bool(_library().sm100_inference_projection.image_available(int(sm)))
    except (AttributeError, ImportError, OSError, RuntimeError, TypeError):
        return False


@lru_cache(maxsize=8)
@torch.compiler.assume_constant_result
def capability_owned(capability: tuple[int, int] | None) -> bool:
    """Exact ``(major, minor)`` in the target set AND its image in this build.

    A trace-time constant (like the other device/extension probes): the extension
    query is a nanobind call Dynamo cannot trace, and the public predicates reach
    this from compiled regions (B200 job 4177459).
    """
    return capability in TARGET_CAPABILITIES and _image_available(
        10 * capability[0] + capability[1]
    )


@lru_cache(maxsize=8)
@torch.compiler.assume_constant_result
def sm100_device_compatible(device: torch.device | int) -> bool:
    """Whether ``device`` is exactly a capability whose SASS image this build carries.

    Never a major-only test: (10, 0) and (10, 3) each carry their own image; other
    Blackwell parts (e.g. (10, 7), (12, 0)) have none and fail closed here, and so
    does a (10, 3) device under a build without the sm_103a image (CUDA 12.8).
    """
    return capability_owned(get_cuda_device_capability(device))


def _launcher_complete(launcher) -> bool:
    return hasattr(launcher, "launch_no_logits") and hasattr(
        launcher, "image_available"
    )


@lru_cache(maxsize=1)
@torch.compiler.assume_constant_result
def _extension_available() -> bool:
    if not _common_extension_available("sm100_inference_projection"):
        return False
    try:
        return _launcher_complete(_library().sm100_inference_projection) and any(
            _image_available(10 * major + minor) for major, minor in TARGET_CAPABILITIES
        )
    except (AttributeError, ImportError, RuntimeError):
        return False


def extension_available() -> bool:
    """Return whether the SM100 inference producer is installed (with >= 1 image)."""
    return _extension_available()


@torch.compiler.assume_constant_result
def extension_available_uncached() -> bool:
    """Probe the installed producer without populating selector caches."""
    try:
        return _launcher_complete(_library().sm100_inference_projection) and any(
            _image_available(10 * major + minor) for major, minor in TARGET_CAPABILITIES
        )
    except (AttributeError, ImportError, OSError, RuntimeError):
        return False


def route_supported(
    x: torch.Tensor,
    gate_weight: torch.Tensor,
    value_weight: torch.Tensor,
    gate_bias: torch.Tensor,
    value_bias: torch.Tensor,
    mask: torch.Tensor,
) -> bool:
    """Admit a qualified square BF16 cell for the SM100 producer (metadata only)."""
    return bool(
        _extension_available()
        and not torch.is_grad_enabled()
        and x.device.type == "cuda"
        and sm100_device_compatible(x.device)
        and x.ndim == 4
        and x.shape[1] == x.shape[2]
        and width_supported(int(x.shape[3]), _HIDDEN)
        and cell_supported(int(x.shape[0]), int(x.shape[1]), int(x.shape[3]))
        and x.dtype == torch.bfloat16
        and x.is_contiguous()
        and gate_weight.shape == (_PROJECTION, int(x.shape[3]))
        and value_weight.shape == (_PROJECTION, int(x.shape[3]))
        and gate_bias.shape == (_PROJECTION,)
        and value_bias.shape == (_PROJECTION,)
        and mask.shape == x.shape[:-1]
        and mask.device == x.device
        and mask.dtype == torch.bfloat16
        and mask.is_contiguous()
        and not mask.requires_grad
        and all(
            tensor.device == x.device
            and tensor.dtype == torch.bfloat16
            and tensor.is_contiguous()
            for tensor in (gate_weight, value_weight, gate_bias, value_bias)
        )
    )


def _validate_inputs(
    x: torch.Tensor,
    gate_weight: torch.Tensor,
    value_weight: torch.Tensor,
    gate_bias: torch.Tensor,
    value_bias: torch.Tensor,
    mask: torch.Tensor,
) -> None:
    if (
        x.ndim != 4
        or x.shape[1] != x.shape[2]
        or not width_supported(int(x.shape[3]), _HIDDEN)
        or not cell_supported(int(x.shape[0]), int(x.shape[1]), int(x.shape[3]))
    ):
        raise ValueError("SM100 inference projection requires a qualified square cell")
    channels = int(x.shape[3])
    if gate_weight.shape != (_PROJECTION, channels):
        raise ValueError(f"gate_weight must have shape [512, {channels}]")
    if value_weight.shape != (_PROJECTION, channels):
        raise ValueError(f"value_weight must have shape [512, {channels}]")
    if gate_bias.shape != (_PROJECTION,) or value_bias.shape != (_PROJECTION,):
        raise ValueError("projection biases must have shape [512]")
    if mask.shape != x.shape[:-1]:
        raise ValueError("mask must have shape [B, S, S] matching x")
    for name, tensor in (
        ("x", x),
        ("gate_weight", gate_weight),
        ("value_weight", value_weight),
        ("gate_bias", gate_bias),
        ("value_bias", value_bias),
        ("mask", mask),
    ):
        if tensor.dtype != torch.bfloat16:
            raise TypeError(f"{name} must be bfloat16")
        if tensor.device != x.device:
            raise ValueError(f"{name} must be on the same device as x")
        if not tensor.is_contiguous():
            raise ValueError(f"{name} must be contiguous")


@torch.library.custom_op(
    "cuequivariance::trimul_sm100_inference_projection",
    mutates_args=(),
    device_types="cuda",
)
def _projection(
    x: torch.Tensor,
    gate_weight: torch.Tensor,
    value_weight: torch.Tensor,
    gate_bias: torch.Tensor,
    value_bias: torch.Tensor,
    mask: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    if torch.is_grad_enabled():
        raise RuntimeError("SM100 inference projection is no-grad only")
    if x.device.type != "cuda" or not sm100_device_compatible(x.device):
        raise RuntimeError(
            "SM100 inference projection requires compute capability 10.0 or 10.3 "
            "with its SASS image in this build"
        )
    _validate_inputs(x, gate_weight, value_weight, gate_bias, value_bias, mask)
    if not _extension_available():
        raise RuntimeError("SM100 inference projection extension is unavailable")

    x, gate_weight, value_weight, gate_bias, value_bias, mask = (
        _aligned_operand(tensor)
        for tensor in (x, gate_weight, value_weight, gate_bias, value_bias, mask)
    )
    a = torch.empty((_HIDDEN, *x.shape[:-1]), dtype=x.dtype, device=x.device)
    b = torch.empty_like(a)
    launcher = _library().sm100_inference_projection
    with torch.cuda.device(x.device):
        launcher.launch_no_logits(
            _tensor2(x.view(-1, x.shape[-1])),
            _tensor2(gate_weight),
            _tensor2(value_weight),
            _tensor1(gate_bias),
            _tensor1(value_bias),
            _tensor1(mask.view(-1)),
            _tensor2(a.flatten(1)),
            _tensor2(b.flatten(1)),
            torch.cuda.current_stream(x.device).cuda_stream,
        )
    return a, b


@torch.library.register_fake("cuequivariance::trimul_sm100_inference_projection")
def _projection_fake(
    x: torch.Tensor,
    gate_weight: torch.Tensor,
    value_weight: torch.Tensor,
    gate_bias: torch.Tensor,
    value_bias: torch.Tensor,
    mask: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    _validate_inputs(x, gate_weight, value_weight, gate_bias, value_bias, mask)
    a = torch.empty((_HIDDEN, *x.shape[:-1]), dtype=x.dtype, device=x.device)
    return a, torch.empty_like(a)


_OP = (
    torch.ops.cuequivariance.trimul_sm100_inference_projection.default
)  # bound at import


def trimul_sm100_inference_projection(
    x: torch.Tensor,
    gate_weight: torch.Tensor,
    value_weight: torch.Tensor,
    gate_bias: torch.Tensor,
    value_bias: torch.Tensor,
    mask: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Project gate/value features with the no-grad SM100 producer.

    The returned tensors use feature-major layout ``[256, B, S, S]``. Direct callers
    must satisfy :func:`route_supported`; unsupported inputs fail closed instead of
    entering the physical kernel.
    """
    return _OP(x, gate_weight, value_weight, gate_bias, value_bias, mask)


__all__ = [
    "capability_owned",
    "cell_supported",
    "extension_available",
    "extension_available_uncached",
    "route_supported",
    "sm100_device_compatible",
    "trimul_sm100_inference_projection",
    "width_supported",
]
