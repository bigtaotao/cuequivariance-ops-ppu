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
import triton

import cuequivariance_ops_torch._ext as ops


@torch.library.custom_op(
    "cuequivariance::tri_mul_mxfp8_einsum_cutlass",
    mutates_args=(),
    device_types="cuda",
)
def _tri_mul_mxfp8_einsum_cutlass(
    payload: torch.Tensor,
    scale: torch.Tensor,
    direction: str,
) -> torch.Tensor:
    if direction not in {"outgoing", "incoming"}:
        raise ValueError(f"direction must be outgoing or incoming, got {direction}")

    channels, batch, seq_i, seq_j = payload.shape
    out = torch.empty(
        (channels // 2, batch, seq_i, seq_j),
        dtype=torch.bfloat16,
        device=payload.device,
    )
    payload_u8 = payload.detach().contiguous().view(torch.uint8)
    scale = scale.detach().contiguous()
    stream_id = torch.cuda.current_stream(payload.device).cuda_stream
    ops.tri_mul_mxfp8_einsum_cutlass(out, payload_u8, scale, stream_id)
    return out


def _register_native_cutlass_fake() -> None:
    try:
        torch.ops.cuequivariance.tri_mul_mxfp8_einsum_cutlass
    except AttributeError:
        return

    @torch.library.register_fake(
        "cuequivariance::tri_mul_mxfp8_einsum_cutlass", allow_override=True
    )
    def _(
        payload: torch.Tensor,
        scale: torch.Tensor,
        direction: str,
    ) -> torch.Tensor:
        if direction not in {"outgoing", "incoming"}:
            raise ValueError(f"direction must be outgoing or incoming, got {direction}")
        if payload.dim() != 4:
            raise ValueError(
                f"payload must have shape [2*D, B, S, S], got {payload.shape}"
            )
        channels, batch, seq_i, seq_j = payload.shape
        if seq_i != seq_j:
            raise ValueError(
                f"payload spatial dims must be square, got {payload.shape}"
            )
        if channels % 2 != 0:
            raise ValueError(f"payload channel dim must be even, got {channels}")
        return payload.new_empty(
            (channels // 2, batch, seq_i, seq_j), dtype=torch.bfloat16
        )


_register_native_cutlass_fake()


def _has_cutlass_binding() -> bool:
    return hasattr(ops, "tri_mul_mxfp8_einsum_cutlass")


def _is_sm100_family_device(device: torch.device | int | str | None = None) -> bool:
    """Return whether ``device`` is a Blackwell sm_10.x-family device."""
    if not torch.cuda.is_available():
        return False
    if isinstance(device, str):
        device = torch.device(device)
    if isinstance(device, torch.device) and device.type != "cuda":
        return False
    try:
        major, _ = torch.cuda.get_device_capability(device)
    except (AssertionError, RuntimeError, ValueError):
        return False
    # NVIDIA cuBLAS documents 32-element FP8 block scaling with UE8M0 scales
    # for compute capability 10.0 and newer:
    # https://docs.nvidia.com/cuda/cublas/#narrow-precision-data-types
    # Blackwell (sm_10.x) family only; the MXFP8 CUTLASS kernel can't run on sm_120.
    return major == 10


def _cutlass_swizzled_scale_stride(batch: int, seq: int) -> int:
    scale_cols = seq // 32
    padded_rows = triton.cdiv(seq, 128) * 128
    padded_cols = triton.cdiv(scale_cols, 4) * 4
    return batch * padded_rows * padded_cols


def triangle_mxfp8_cutlass_supported(
    seq: int, direction: str, device: torch.device | int | str | None = None
) -> bool:
    """Return whether the CUTLASS MXFP8 consumer supports this shape."""
    return (
        _has_cutlass_binding()
        and direction in {"outgoing", "incoming"}
        and seq % 32 == 0
        and _is_sm100_family_device(device)
    )


def triangle_mxfp8_select_backend(
    seq: int,
    direction: str,
    backend: str = "auto",
    device: torch.device | int | str | None = None,
) -> str:
    """Select the production backend for the MXFP8 einsum slice.

    ``"bf16"`` means the caller should skip the MXFP8 producer and use the BF16
    fallback path for the full producer+einsum slice.
    """
    if backend == "auto":
        return (
            "cutlass"
            if triangle_mxfp8_cutlass_supported(seq, direction, device=device)
            else "bf16"
        )
    if backend not in {"cutlass", "bf16"}:
        raise ValueError(
            f"backend must be 'auto', 'cutlass', or 'bf16', got {backend!r}"
        )
    return backend


def triangle_mxfp8_einsum(
    payload: torch.Tensor,
    scale: torch.Tensor,
    *,
    direction: str = "outgoing",
    backend: str = "cutlass",
) -> torch.Tensor:
    """Compute triangular multiplication from an oriented MXFP8 carrier.

    Args:
        payload: E4M3 tensor with shape [2 * D, B, S, S].
        scale: uint8 UE8M0 tensor with shape [2 * D, ceil(B*S*S / 32)].
        direction: "outgoing" or "incoming". Incoming requires an incoming-oriented
            carrier, produced from transposed spatial input or an equivalent producer
            orientation.
        backend: "cutlass" calls the SM100 block-scaled CUTLASS consumer and
            requires swizzled scales from the producer. "auto" selects the
            production path, falling back to BF16 when CUTLASS is not available.

    Returns:
        BF16 tensor with shape [D, B, S, S].
    """
    if backend == "auto":
        backend = triangle_mxfp8_select_backend(
            payload.shape[2], direction, device=payload.device
        )
    if backend == "bf16":
        raise ValueError(
            "triangle_mxfp8_einsum received backend='bf16', but this function "
            "only consumes MXFP8 payloads. Route the full producer+einsum slice "
            "to the BF16 fallback instead."
        )
    if backend == "cutlass":
        return triangle_mxfp8_einsum_cutlass(
            payload,
            scale,
            direction=direction,
        )
    raise ValueError(f"backend must be 'cutlass' or 'auto', got {backend!r}")


def triangle_mxfp8_einsum_cutlass(
    payload: torch.Tensor,
    scale: torch.Tensor,
    *,
    direction: str = "outgoing",
) -> torch.Tensor:
    """CUTLASS SM100 MXFP8 triangular einsum consumer.

    ``scale`` must already be in the VEC32 swizzled layout emitted by
    ``fused_sigmoid_gated_dual_gemm_mxfp8(..., scale_layout="swizzled")``.
    ``direction`` validates that the carrier orientation matches the caller's
    intent; the native CUTLASS GEMM is direction-agnostic because the producer
    has already oriented the payload.
    """
    if direction not in {"outgoing", "incoming"}:
        raise ValueError(f"direction must be outgoing or incoming, got {direction}")
    if payload.dim() != 4:
        raise ValueError(f"payload must have shape [2*D, B, S, S], got {payload.shape}")
    if payload.dtype != torch.float8_e4m3fn:
        raise TypeError(f"payload must be torch.float8_e4m3fn, got {payload.dtype}")
    if scale.dtype != torch.uint8:
        raise TypeError(f"scale must be torch.uint8 UE8M0 bytes, got {scale.dtype}")
    if not payload.is_cuda or not scale.is_cuda:
        raise TypeError("payload and scale must be CUDA tensors")

    channels, batch, seq_i, seq_j = payload.shape
    if seq_i != seq_j:
        raise ValueError(f"payload spatial dims must be square, got {payload.shape}")
    if channels % 2 != 0:
        raise ValueError(f"payload channel dim must be even, got {channels}")
    if not triangle_mxfp8_cutlass_supported(seq_i, direction, device=payload.device):
        raise ValueError(
            "CUTLASS MXFP8 path requires an available extension binding, "
            "a Blackwell CUDA device, direction outgoing/incoming, "
            f"and S % 32 == 0; got S={seq_i}"
        )

    scale_stride = _cutlass_swizzled_scale_stride(batch, seq_i)
    expected_scale_shape = (channels, scale_stride)
    if tuple(scale.shape) != expected_scale_shape:
        raise ValueError(
            f"swizzled scale shape must be {expected_scale_shape}, got {tuple(scale.shape)}"
        )

    payload = payload.contiguous()
    scale = scale.contiguous()
    return torch.ops.cuequivariance.tri_mul_mxfp8_einsum_cutlass(
        payload, scale, direction
    )


__all__ = [
    "triangle_mxfp8_cutlass_supported",
    "triangle_mxfp8_select_backend",
    "triangle_mxfp8_einsum",
    "triangle_mxfp8_einsum_cutlass",
]
