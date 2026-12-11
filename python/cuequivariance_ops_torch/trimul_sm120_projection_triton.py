# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: LicenseRef-NvidiaProprietary
#
# NVIDIA CORPORATION, its affiliates and licensors retain all intellectual
# property and proprietary rights in and to this material, related
# documentation and any modifications thereto. Any use, reproduction,
# disclosure or distribution of this material and related documentation
# without an express license agreement from NVIDIA CORPORATION or
# its affiliates is strictly prohibited.

"""SM120-compatible no-grad TriMul input projection (fused Triton dual GEMM).

Same contract as the SM100 producer (``trimul_sm100_inference_torch``): from the BF16
LayerNorm-1 pair activation ``x[B, S, S, C]`` it returns the masked, gated feature-major
projection ``out[512, B, S, S]`` whose halves ``out[:256]`` / ``out[256:]`` are the ``a`` / ``b``
operands of the triangle contraction, in ONE launch: for every row tile the gate and value
GEMMs (``x @ Wg^T``, ``x @ Wv^T``, FP32 accumulate) share the ``x`` tile, the epilogue applies
``sigmoid(gate + bg) * (value + bv) * mask`` in FP32 and stores BF16 transposed (feature-major).
The compiled reference on (12, 0) materialises both GEMM outputs as BF16 ``[R, 512]`` tensors
and re-reads them in a pointwise kernel (6658 B/row); this kernel moves 1794 B/row.

Device compatibility is the exact compute capability (12, 0); admission is closed-form on
``(B, S, C, C_hidden)``: ``C_hidden == 256``, ``C`` a multiple of 64 in ``[128, 512]``, ``B * S * S``
a positive multiple of 64, at least ``2**15`` rows (the SM120 tail's graph-level floor) and
below ``2**31`` rows (the kernel's only 32-bit quantity is the row count ``R``; every element
offset is formed in 64-bit arithmetic), with ``B >= 1`` and ``S >= 64``.
The public route requires ``2**16`` rows when this projection runs without the
output tail. When both implementations are installed, every admitted pair-384
tail cell also has this projection owner. No autograd formula is registered and the route
refuses grad-enabled calls. The Blackwell route's single A/B switch
(``CUEQ_TRIMUL_BLACKWELL_INFERENCE``) governs this owner together with the others.
The Triton kernel autotunes per row-count/width pair on first use; warm every
intended shape eagerly before entering a user-managed CUDA graph capture.
"""

from __future__ import annotations

from functools import lru_cache

import torch

from .utils import get_cuda_device_capability

try:  # Triton is a dependency of the package's Triton routes; keep the import soft for CPU-only hosts.
    import triton
    import triton.language as tl

    _TRITON = True
except Exception:  # noqa: BLE001
    _TRITON = False

_PROJECTION = 512
_HIDDEN = 256
_ROWS_MULTIPLE = 64
_ROWS_FLOOR = 1 << 15
_MEASURED_BATCH_MIN = 1
# S64 is inside the contract: with the owners forced below the former S >= 128 floor
# (RTX PRO 6000 SE job 4178048, 2250 MHz, compiled public op vs the compiled reference,
# fresh process per arm, FP64 slice oracle 5.5e-3 vs native 5.9e-3) S64 won 1.80x at B64
# (262 144 rows), 1.81x at B128, 1.87x at B256, 1.88x at B512, B1024 and B2048 with 28 %
# less peak memory -- the S128 owners' band; the RFD4 inference trunk step (job 4170619)
# had shown 1.17-1.19x from B32/S64. Below 2**15 rows the floor decides.
_MEASURED_SEQUENCE_MIN = 64
_CHANNELS_MIN = 128
_CHANNELS_MAX = 512
# The kernel receives the flattened row count as a 32-bit ``R`` and indexes rows with
# 32-bit ``tl.arange`` offsets; every element offset (``row * C``, ``feature * R``) is
# widened to int64 before the pointer arithmetic, so rows -- not rows * width -- is
# the 32-bit bound. (An earlier ``rows * 512 < 2**31`` mirror of the SM100 CuTeDSL
# ceiling refused B4/S1024 by one element and left the output tail running behind
# the compiled-reference projection at B4/S1024, B8/S768 and B16/S512: 1.37x instead
# of 1.88x over native at B4/S1024, RTX PRO 6000 SE job 4170257.)
_ROWS_CEILING = 2**31 - 1
_TARGET_CAPABILITY = (12, 0)


def width_supported(channels: int, hidden: int) -> bool:
    """Whether this pair/hidden width pair is inside the kernel's contract."""
    if type(channels) is not int or type(hidden) is not int:
        return False
    return (
        hidden == _HIDDEN
        and _CHANNELS_MIN <= channels <= _CHANNELS_MAX
        and channels % 64 == 0
    )


def cell_supported(batch: int, sequence: int, channels: int = 512) -> bool:
    """Closed-form admission of one square cell (NECESSARY, NOT SUFFICIENT).

    ``B >= 1``, ``S >= 64`` and ``rows = B * S * S`` a multiple of 64 with
    ``2**15 <= rows <= 2**31 - 1``; ``channels`` is accepted for signature
    compatibility with the SM100 owner and does not enter the bound (see
    ``_ROWS_CEILING``).
    """
    if type(batch) is not int or type(sequence) is not int or type(channels) is not int:
        return False
    if batch < _MEASURED_BATCH_MIN or sequence < _MEASURED_SEQUENCE_MIN:
        return False
    rows = batch * sequence * sequence
    if rows > _ROWS_CEILING:
        return False
    return rows % _ROWS_MULTIPLE == 0 and rows >= _ROWS_FLOOR


@lru_cache(maxsize=8)
@torch.compiler.assume_constant_result
def sm120_device_compatible(device: torch.device | int) -> bool:
    """Whether ``device`` is exactly compute capability (12, 0). Never a major-only test.

    Fail-closed without CUDA (``None`` capability) instead of raising on a CPU-only host.
    """
    return get_cuda_device_capability(device) == _TARGET_CAPABILITY


@torch.compiler.assume_constant_result
def kernel_available() -> bool:
    """Return whether the Triton producer can be launched (Triton importable)."""
    return bool(_TRITON)


def route_supported(
    x: torch.Tensor,
    gate_weight: torch.Tensor,
    value_weight: torch.Tensor,
    gate_bias: torch.Tensor,
    value_bias: torch.Tensor,
    mask: torch.Tensor,
) -> bool:
    """Admit a qualified square BF16 cell for the SM120 producer (metadata only)."""
    return bool(
        kernel_available()
        and not torch.is_grad_enabled()
        and x.device.type == "cuda"
        and sm120_device_compatible(x.device)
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


def _validate_inputs(x, gate_weight, value_weight, gate_bias, value_bias, mask) -> None:
    if (
        x.ndim != 4
        or x.shape[1] != x.shape[2]
        or not width_supported(int(x.shape[3]), _HIDDEN)
        or not cell_supported(int(x.shape[0]), int(x.shape[1]), int(x.shape[3]))
    ):
        raise ValueError("SM120 inference projection requires a qualified square cell")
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


if _TRITON:

    def _configs():
        cfgs = []
        for bm, bn, bk, w, s in (
            (128, 64, 64, 4, 3),
            (128, 64, 64, 8, 3),
            (128, 128, 64, 8, 3),
            (64, 128, 64, 4, 3),
            (64, 64, 64, 4, 4),
            (128, 64, 32, 4, 4),
            (256, 64, 64, 8, 3),
        ):
            cfgs.append(
                triton.Config({"BM": bm, "BN": bn, "BK": bk}, num_warps=w, num_stages=s)
            )
        return cfgs

    @triton.autotune(configs=_configs(), key=["R", "C"])
    @triton.jit
    def _sm120_projection_kernel(
        x_ptr,
        wg_ptr,
        wv_ptr,
        bg_ptr,
        bv_ptr,
        mask_ptr,
        out_ptr,
        R,
        C,
        BM: tl.constexpr,
        BN: tl.constexpr,
        BK: tl.constexpr,
    ):
        # One program = BM rows x BN of the 512 projection features; consecutive programs share
        # the row tile (row tiles are the slow grid axis) so `x` is re-read from L2, not DRAM.
        pid = tl.program_id(0)
        num_n = 512 // BN
        pid_m = pid // num_n
        pid_n = pid % num_n
        rm = pid_m * BM + tl.arange(0, BM)
        rn = pid_n * BN + tl.arange(0, BN)
        rk = tl.arange(0, BK)
        row_ok = rm < R
        acc_g = tl.zeros((BM, BN), dtype=tl.float32)
        acc_v = tl.zeros((BM, BN), dtype=tl.float32)
        x_ptrs = x_ptr + rm[:, None].to(tl.int64) * C + rk[None, :]
        wg_ptrs = wg_ptr + rn[None, :] * C + rk[:, None]  # W[n, k] -> tile [BK, BN]
        wv_ptrs = wv_ptr + rn[None, :] * C + rk[:, None]
        for k in range(0, C, BK):
            xk = tl.load(x_ptrs, mask=row_ok[:, None], other=0.0)
            wg = tl.load(wg_ptrs)
            wv = tl.load(wv_ptrs)
            acc_g = tl.dot(xk, wg, acc_g)
            acc_v = tl.dot(xk, wv, acc_v)
            x_ptrs += BK
            wg_ptrs += BK
            wv_ptrs += BK
        bg = tl.load(bg_ptr + rn).to(tl.float32)
        bv = tl.load(bv_ptr + rn).to(tl.float32)
        m = tl.load(mask_ptr + rm, mask=row_ok, other=0.0).to(tl.float32)
        gate = tl.sigmoid(acc_g + bg[None, :])
        val = acc_v + bv[None, :]
        res = (val * gate * m[:, None]).to(tl.bfloat16)
        # feature-major store: out[n, r]
        out_ptrs = out_ptr + rn[:, None].to(tl.int64) * R + rm[None, :]
        tl.store(out_ptrs, tl.trans(res), mask=row_ok[None, :])


@torch.library.custom_op(
    "cuequivariance::trimul_sm120_inference_projection",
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
) -> torch.Tensor:
    if torch.is_grad_enabled():
        raise RuntimeError("SM120 inference projection is no-grad only")
    if x.device.type != "cuda" or not sm120_device_compatible(x.device):
        raise RuntimeError(
            "SM120 inference projection requires compute capability 12.0"
        )
    _validate_inputs(x, gate_weight, value_weight, gate_bias, value_bias, mask)
    if not kernel_available():
        raise RuntimeError("SM120 inference projection kernel is unavailable")
    rows = x.shape[0] * x.shape[1] * x.shape[2]
    channels = int(x.shape[3])
    out = torch.empty((_PROJECTION, *x.shape[:-1]), dtype=x.dtype, device=x.device)
    with torch.cuda.device(x.device):

        def grid(meta):
            return (triton.cdiv(rows, meta["BM"]) * (_PROJECTION // meta["BN"]),)

        _sm120_projection_kernel[grid](
            x.view(-1, channels),
            gate_weight,
            value_weight,
            gate_bias,
            value_bias,
            mask.view(-1),
            out.view(_PROJECTION, rows),
            rows,
            channels,
        )
    return out


@torch.library.register_fake("cuequivariance::trimul_sm120_inference_projection")
def _projection_fake(
    x, gate_weight, value_weight, gate_bias, value_bias, mask
) -> torch.Tensor:
    _validate_inputs(x, gate_weight, value_weight, gate_bias, value_bias, mask)
    return torch.empty((_PROJECTION, *x.shape[:-1]), dtype=x.dtype, device=x.device)


_OP = (
    torch.ops.cuequivariance.trimul_sm120_inference_projection.default
)  # bound at import


def trimul_sm120_inference_projection(
    x: torch.Tensor,
    gate_weight: torch.Tensor,
    value_weight: torch.Tensor,
    gate_bias: torch.Tensor,
    value_bias: torch.Tensor,
    mask: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Project gate/value features with the no-grad SM120 producer.

    Returns the feature-major halves ``a, b`` of shape ``[256, B, S, S]`` (two contiguous
    views of one ``[512, B, S, S]`` buffer). Direct callers must satisfy
    :func:`route_supported`; unsupported inputs fail closed.
    """
    out = _OP(x, gate_weight, value_weight, gate_bias, value_bias, mask)
    return out[:_HIDDEN], out[_HIDDEN:]


__all__ = [
    "cell_supported",
    "kernel_available",
    "route_supported",
    "sm120_device_compatible",
    "trimul_sm120_inference_projection",
    "width_supported",
]
