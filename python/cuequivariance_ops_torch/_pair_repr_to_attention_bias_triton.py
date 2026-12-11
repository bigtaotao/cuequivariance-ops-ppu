# SPDX-FileCopyrightText: Copyright (c) 2024 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: LicenseRef-NvidiaProprietary
#
# NVIDIA CORPORATION, its affiliates and licensors retain all intellectual
# property and proprietary rights in and to this material, related
# documentation and any modifications thereto. Any use, reproduction,
# disclosure or distribution of this material and related documentation
# without an express license agreement from NVIDIA CORPORATION or
# its affiliates is strictly prohibited.

"""Private Triton implementation of pair-representation bias projection.

This module owns CUDA kernels, custom-op schemas, FakeTensor metadata, and
autograd registration. Public validation and route selection stay in
``pair_repr_to_attention_bias``; the native fallback stays in
``attention_pair_bias_torch``.
"""

import math
from typing import Optional, Tuple

import torch
import triton

from cuequivariance_ops.triton.pair_repr_to_attention_bias import (
    _pair_repr_to_attention_bias_prepare_affine_weights_kernel,
    pair_repr_to_attention_bias_cached_forward_kernel,
    pair_repr_to_attention_bias_from_normalized_forward_kernel,
    pair_repr_to_attention_bias_fused_forward_kernel,
    pair_repr_to_attention_bias_general_forward_kernel,
)
from cuequivariance_ops_torch._pair_repr_to_attention_bias_backward import (
    _pair_repr_to_attention_bias_fused_layer_norm_projection_backward,
    _pair_repr_to_attention_bias_general_backward,
    _pair_repr_to_attention_bias_recompute_backward,
)
from cuequivariance_ops_torch._pair_repr_to_attention_bias_schema import (
    _OPTIONAL_INPUT_FLAGS_MASK,
    _SOFTMAX_SHIFT_INVARIANT_FLAG,
    _decode_capability_flags,
)
from cuequivariance_ops_torch.utils import (
    get_cuda_device_capability,
    get_triton_float32_matmul_input_precision,
    nvtx_range_pop,
    nvtx_range_push,
)

_CAPABILITY_UNSET = object()
_DEVICE_CAPABILITY_CACHE: dict[torch.device, Tuple[int, int]] = {}
_FUSED_LAYER_NORM_BACKWARD_MIN_SEQUENCE = 512
_FUSED_PAIR_PROJECTION_MASK_DTYPES = (
    torch.bool,
    torch.uint8,
    torch.int8,
    torch.int16,
    torch.int32,
    torch.int64,
    torch.float16,
    torch.bfloat16,
    torch.float32,
)


def _attention_pair_bias_mask_from_normalized_triton_forward(
    normalized: torch.Tensor,
    weight: torch.Tensor,
    bias: torch.Tensor,
    pair_mask: torch.Tensor,
    mask_value: float,
) -> torch.Tensor:
    """Launch projection of a normalized pair representation with a pair mask."""
    if torch.is_grad_enabled():
        raise RuntimeError("attention_pair_bias_mask_from_normalized is inference-only")
    if normalized.device.type != "cuda":
        raise RuntimeError("normalized pair representation must be a CUDA tensor")
    if normalized.ndim != 4:
        raise RuntimeError("normalized pair representation must have shape [B,U,V,D]")
    batch, rows, columns, dim = normalized.shape
    if min(batch, rows, columns, dim) <= 0:
        raise RuntimeError("normalized pair representation dimensions must be positive")
    if weight.ndim != 2 or weight.shape[1] != dim or weight.shape[0] <= 0:
        raise RuntimeError("projection weight must have shape [H,D]")
    num_heads = weight.shape[0]
    if bias.shape != (num_heads,):
        raise RuntimeError("projection bias must have shape [H]")
    if pair_mask.shape != (batch, rows, columns) or pair_mask.dtype != torch.bool:
        raise RuntimeError("pair_mask must be Boolean with shape [B,U,V]")
    if any(tensor.device != normalized.device for tensor in (weight, bias, pair_mask)):
        raise RuntimeError(
            "normalized, projection parameters, and mask must be colocated"
        )
    if any(
        not tensor.is_contiguous() for tensor in (normalized, weight, bias, pair_mask)
    ):
        raise RuntimeError("attention pair-bias inputs must be contiguous")
    if normalized.dtype not in {
        torch.float16,
        torch.bfloat16,
        torch.float32,
    }:
        raise RuntimeError("normalized pair representation must be FP16, BF16, or FP32")
    if weight.dtype != normalized.dtype or bias.dtype != normalized.dtype:
        raise RuntimeError("projection parameters must match the normalized dtype")
    if not math.isfinite(mask_value):
        raise RuntimeError("mask_value must be finite")

    tile_v = 64
    tile_k = 32 if dim >= 32 else 16
    # tl.dot requires matrix dimensions of at least 16. Masked head lanes keep
    # arbitrary positive H shape-generic without changing the H=16 target tile.
    heads_per_block = 16
    head_blocks = triton.cdiv(num_heads, heads_per_block)
    output = torch.empty(
        (batch, num_heads, rows, columns),
        dtype=normalized.dtype,
        device=normalized.device,
    )
    needs_int64 = (batch * rows * columns * dim >= 2**31 - 1) or (
        batch * num_heads * rows * columns >= 2**31 - 1
    )
    grid = (triton.cdiv(columns, tile_v), rows, head_blocks * batch)
    pair_repr_to_attention_bias_from_normalized_forward_kernel[grid](
        normalized,
        pair_mask,
        weight,
        bias,
        rows,
        columns,
        output,
        TILE_V=tile_v,
        TILE_K=tile_k,
        NUM_HEADS=num_heads,
        NUM_HEADS_PER_BLK=heads_per_block,
        DIM_Z=dim,
        PAIRWISE_FILL_VALUE=float(mask_value),
        NATIVE_LOW_PRECISION_DOT=normalized.dtype in {torch.float16, torch.bfloat16},
        NEEDS_INT64=needs_int64,
        num_warps=4,
        num_stages=3,
    )
    return output


def _device_capability(
    device: torch.device | int | str | None = None,
) -> Optional[Tuple[int, int]]:
    # Thin wrapper over the generic util; kept as the mockable capability seam
    # that the APB fused pair-projection policy helpers below gate on.
    cache_key = None
    if isinstance(device, int):
        cache_key = torch.device("cuda", device)
    elif isinstance(device, str):
        parsed = torch.device(device)
        cache_key = parsed if parsed.index is not None else None
    elif isinstance(device, torch.device) and device.index is not None:
        cache_key = device
    if cache_key is not None and cache_key in _DEVICE_CAPABILITY_CACHE:
        return _DEVICE_CAPABILITY_CACHE[cache_key]
    capability = get_cuda_device_capability(device)
    # A None result can be a transient CUDA/runtime failure; retry it later.
    if cache_key is not None and capability is not None:
        _DEVICE_CAPABILITY_CACHE[cache_key] = capability
    return capability


def _clear_device_capability_cache() -> None:
    """Clear the successful-result cache for isolated tests."""
    _DEVICE_CAPABILITY_CACHE.clear()


def _fused_pair_projection_inputs_eligible(
    z: torch.Tensor,
    mask: Optional[torch.Tensor],
    w_proj_z: Optional[torch.Tensor],
    b_proj_z: Optional[torch.Tensor],
    w_ln: Optional[torch.Tensor],
    b_ln: Optional[torch.Tensor],
    num_heads: int,
    multiplicity: int,
    grad_enabled: bool = False,
) -> bool:
    """Require homogeneous CUDA inputs for a measured inference/training route."""
    route_dtype = torch.bfloat16 if grad_enabled else z.dtype
    mask_dtypes = (
        (torch.bfloat16,) if grad_enabled else _FUSED_PAIR_PROJECTION_MASK_DTYPES
    )
    if (
        z.device.type != "cuda"
        or z.dtype != route_dtype
        or route_dtype not in (torch.bfloat16, torch.float16, torch.float32)
        or z.ndim != 4
        or mask is None
        or mask.device != z.device
        or mask.dtype not in mask_dtypes
        or mask.ndim != 2
        or w_proj_z is None
        or w_proj_z.device != z.device
        or w_proj_z.dtype != route_dtype
        or w_proj_z.ndim != 2
        or multiplicity < 1
    ):
        return False

    batch, _, columns, pair_dim = z.shape
    if batch < 1 or pair_dim < 1:
        return False
    if w_proj_z.shape != (num_heads, pair_dim):
        return False
    if mask.shape[1] != columns or mask.shape[0] not in (
        batch,
        batch * multiplicity,
    ):
        return False

    optional_tensors = (
        (b_proj_z, (num_heads,)),
        (w_ln, (pair_dim,)),
        (b_ln, (pair_dim,)),
    )
    if (w_ln is None) != (b_ln is None):
        return False
    return all(
        tensor is None
        or (
            tensor.device == z.device
            and tensor.dtype == route_dtype
            and tensor.shape == shape
        )
        for tensor, shape in optional_tensors
    )


def _fused_pair_projection_cheap_eligible(
    z: torch.Tensor,
    mask: Optional[torch.Tensor],
    grad_enabled: bool,
    is_cached_z_proj: bool,
    return_z_proj: bool = False,
    *,
    num_heads: Optional[int] = None,
) -> bool:
    """Reject non-candidates before any CUDA capability lookup."""
    if (
        is_cached_z_proj
        or z.ndim != 4
        or mask is None
        or mask.ndim != 2
        or num_heads is None
        or not 1 <= num_heads <= 32
        or not 1 <= z.shape[-1] <= 512
    ):
        return False
    if grad_enabled:
        return z.dtype == torch.bfloat16 and not return_z_proj
    if z.dtype == torch.bfloat16:
        return True
    if z.dtype == torch.float16:
        return max(z.shape[1], z.shape[2]) >= 384
    return z.shape[-1] >= 320 and torch.backends.cuda.matmul.allow_tf32


def _recompute_backward_profitable(
    z: torch.Tensor,
    compute_capability: Optional[Tuple[int, int]],
    w_ln: Optional[torch.Tensor],
    b_ln: Optional[torch.Tensor],
    num_heads: Optional[int],
) -> bool:
    """Admit the generic recompute algorithm only on its measured H100 gate."""
    return (
        compute_capability == (9, 0)
        and w_ln is not None
        and b_ln is not None
        and num_heads is not None
        and num_heads <= 16
        and 16 <= z.shape[-1] <= 256
    )


def _fused_layer_norm_backward_device_supported(
    compute_capability: Optional[Tuple[int, int]],
) -> bool:
    """Return whether fused pair-LayerNorm backward is available on Blackwell."""
    return compute_capability in ((10, 0), (10, 3))


def _fused_layer_norm_backward_supported(
    z: torch.Tensor,
    w_ln: Optional[torch.Tensor],
    b_ln: Optional[torch.Tensor],
    num_heads: int,
    is_cached_z_proj: bool,
    compute_capability: Optional[Tuple[int, int]],
) -> bool:
    """Check the Blackwell fused LayerNorm-plus-projection envelope."""
    if not _fused_layer_norm_backward_device_supported(compute_capability):
        return False
    if is_cached_z_proj or z.dtype != torch.bfloat16 or z.ndim != 4:
        return False
    if w_ln is None or b_ln is None:
        return False
    _, rows, columns, input_pair_dim = z.shape
    return (
        num_heads <= 16
        # This is z's feature width before projection to ``num_heads`` outputs.
        and input_pair_dim in (128, 256)
        and (compute_capability != (10, 3) or input_pair_dim == 256)
        and max(rows, columns) >= _FUSED_LAYER_NORM_BACKWARD_MIN_SEQUENCE
    )


def _fused_pair_projection_supported(
    z: torch.Tensor,
    mask: Optional[torch.Tensor],
    grad_enabled: bool,
    is_cached_z_proj: bool,
    compute_capability=_CAPABILITY_UNSET,
    *,
    w_ln: Optional[torch.Tensor] = None,
    b_ln: Optional[torch.Tensor] = None,
    num_heads: Optional[int] = None,
    return_z_proj: bool = False,
    cheap_eligible: Optional[bool] = None,
) -> bool:
    """Apply the complete authoritative fused pair-projection route policy."""
    if cheap_eligible is None:
        cheap_eligible = _fused_pair_projection_cheap_eligible(
            z,
            mask,
            grad_enabled,
            is_cached_z_proj,
            return_z_proj,
            num_heads=num_heads,
        )
    if not cheap_eligible:
        return False
    capability = (
        _device_capability(z.device)
        if compute_capability is _CAPABILITY_UNSET
        else compute_capability
    )
    if grad_enabled:
        # Returned-projection gradients are validated on the general backward;
        # specialized training routes do not include this output in their
        # measured performance envelope.
        if return_z_proj:
            return False
        return z.dtype == torch.bfloat16 and _recompute_backward_profitable(
            z,
            capability,
            w_ln,
            b_ln,
            num_heads,
        )
    # H100 is admitted only by its independently validated training route.
    # SM100 and SM103 share the same algorithmic inference envelope; their
    # architecture-sensitive launch schedules remain independently tunable.
    return capability in ((10, 0), (10, 3))


def _fused_pair_projection_config(
    num_heads: int,
    dim_z: int,
    compute_capability: Optional[Tuple[int, int]] = None,
) -> tuple[int, int, int, int]:
    """Choose the measured fused pair-projection schedule."""
    if compute_capability == (10, 3):
        # SM103 favors different row/K ownership on the customer profiles.
        # Keep these measured schedules separate rather than assuming
        # SM100-family tuning transfers.
        if dim_z <= 128:
            if num_heads <= 2:
                return 64, 16, 4, 1
            if num_heads == 8:
                return 256, 16, 4, 2
            if num_heads >= 16:
                return 128, 32, 4, 3
            return 128, 16, 4, 2
        if dim_z <= 256:
            if num_heads <= 4:
                return 256, 16, 4, 2
            return 128, 32, 4, 3
    if dim_z > 256 and (compute_capability == (9, 0) or dim_z % 32):
        return 64, 32, 4, 1
    if dim_z <= 128:
        return 128, 16, 4, 2
    if num_heads <= 4:
        return 128, 32, 4, 3
    return 128, 32, 4, 2


def _prepared_affine_weights_profitable(
    allow_prepared_weights: bool,
    pair_rows: int,
    num_heads: int,
    dim_z: int,
    compute_capability: Optional[Tuple[int, int]],
    w_ln: Optional[torch.Tensor],
    b_ln: Optional[torch.Tensor],
) -> bool:
    """Use the Blackwell H=4, D_z=256 prepack only when reuse pays for setup."""
    return (
        allow_prepared_weights
        and compute_capability in ((10, 0), (10, 3))
        and num_heads == 4
        and dim_z == 256
        and pair_rows >= 384 * 384
        and w_ln is not None
        and b_ln is not None
    )


def _pair_repr_to_attention_bias_triton_forward(
    z: torch.Tensor,
    w_proj_z: Optional[torch.Tensor],
    b_proj_z: Optional[torch.Tensor],
    w_ln: Optional[torch.Tensor],
    b_ln: Optional[torch.Tensor],
    mask: Optional[torch.Tensor],
    num_heads: int,
    multiplicity: int,
    eps: float,
    inf: float,
    grad_enabled: bool,
    return_z_proj: bool,
    is_cached_z_proj: bool,
    use_fused_pair_projection: bool,
    allow_prepared_weights: bool = False,
    compute_capability=_CAPABILITY_UNSET,
):
    """Prepare pair bias and the tensors required by its backward pass."""
    nvtx_range_push("_pair_repr_to_attention_bias_triton_forward")
    z = z.contiguous()
    if mask is not None:
        mask = mask.contiguous()
    if w_proj_z is not None:
        w_proj_z = w_proj_z.contiguous()
    if b_proj_z is not None:
        b_proj_z = b_proj_z.contiguous()
    if w_ln is not None:
        w_ln = w_ln.contiguous()
    if b_ln is not None:
        b_ln = b_ln.contiguous()
    has_bias = b_proj_z is not None
    elementwise_affine = w_ln is not None or b_ln is not None

    if is_cached_z_proj:
        assert z.shape[1] == num_heads
        B, _, U, V = z.shape
        DIM_Z = None
    else:
        B, U, V, DIM_Z = z.shape

    # The registered schema uses a tensor placeholder plus a presence bit for
    # export portability. Materialize the public all-valid shorthand if a
    # decoded call reaches this internal boundary without a mask tensor.
    if mask is None:
        mask = z.new_ones((B * multiplicity, V))

    if multiplicity > 1 and B * multiplicity == mask.shape[0]:
        mask_with_multiplicity = True
    else:
        mask_with_multiplicity = False

    z_norm, mean, rstd = None, None, None

    out_mask = torch.empty(
        (B * multiplicity, num_heads, U, V), dtype=z.dtype, device=z.device
    )

    if return_z_proj and not is_cached_z_proj:
        z_proj = torch.empty(
            (B, num_heads, U, V),
            dtype=z.dtype,
            device=z.device,
        )
    elif return_z_proj:
        z_proj = z.clone().contiguous()
    else:
        z_proj = None

    if use_fused_pair_projection and compute_capability is _CAPABILITY_UNSET:
        compute_capability = _device_capability(z.device)

    if U == 0 or V == 0:
        # Public static-shape calls select native execution before this boundary.
        # Keep the portable custom-op implementation safe for genuinely symbolic
        # export/compile graphs that are later executed with an empty pair plane.
        if grad_enabled and not is_cached_z_proj:
            z_norm = torch.empty_like(z)
            mean = torch.empty((B, U, V), dtype=torch.float32, device=z.device)
            rstd = torch.empty_like(mean)
        nvtx_range_pop()
        return out_mask, z_proj, z_norm, mean, rstd

    if is_cached_z_proj:
        # Cached projections use the validated fixed V tile and masked head tile.
        TILE_V = 128
        NUM_HEADS_PER_BLK = min(16, triton.next_power_of_2(num_heads))
        num_warps = 8
        num_stages = 2

        grid = (
            triton.cdiv(V, TILE_V),
            U,
            triton.cdiv(num_heads, NUM_HEADS_PER_BLK) * B,
        )

        pair_repr_to_attention_bias_cached_forward_kernel[grid](
            z,
            mask,
            U,
            V,
            multiplicity,
            out_mask,
            TILE_V=TILE_V,
            NUM_HEADS=num_heads,
            NUM_HEADS_PER_BLK=NUM_HEADS_PER_BLK,
            INF=inf,
            MASK_WITH_MULTIPLICITY=mask_with_multiplicity,
            num_warps=num_warps,
            num_stages=num_stages,
        )

    elif use_fused_pair_projection:
        # Inference keeps H32 in one block so pair loads and LayerNorm are not
        # repeated. Training keeps the measured H16 tile.
        max_heads_per_block = 16 if grad_enabled else 32
        NUM_HEADS_PER_BLK = min(max_heads_per_block, triton.next_power_of_2(num_heads))
        HEAD_BLKS = triton.cdiv(num_heads, NUM_HEADS_PER_BLK)
        compute_capability = (
            _device_capability(z.device)
            if compute_capability is _CAPABILITY_UNSET
            else compute_capability
        )
        TILE_V, TILE_K, num_warps, num_stages = _fused_pair_projection_config(
            num_heads,
            DIM_Z,
            compute_capability,
        )
        input_precision = get_triton_float32_matmul_input_precision()
        PREPARED_HEADS = HEAD_BLKS * NUM_HEADS_PER_BLK
        use_prepared_weights = _prepared_affine_weights_profitable(
            allow_prepared_weights,
            B * U * V,
            num_heads,
            DIM_Z,
            compute_capability,
            w_ln,
            b_ln,
        )
        if use_prepared_weights:
            kernel_weight = torch.empty(
                (DIM_Z, PREPARED_HEADS), dtype=torch.float32, device=z.device
            )
            gamma_weight_sum = torch.empty(
                (PREPARED_HEADS,), dtype=torch.float32, device=z.device
            )
            beta_weight_sum = torch.empty_like(gamma_weight_sum)
            _pair_repr_to_attention_bias_prepare_affine_weights_kernel[(1,)](
                w_proj_z,
                w_ln,
                b_ln,
                kernel_weight,
                gamma_weight_sum,
                beta_weight_sum,
                NUM_HEADS=num_heads,
                PREPARED_HEADS=PREPARED_HEADS,
                DIM_Z=DIM_Z,
                BLOCK_Z=triton.next_power_of_2(DIM_Z),
                num_warps=4,
                num_stages=1,
            )
        else:
            kernel_weight = w_proj_z
            gamma_weight_sum = w_proj_z
            beta_weight_sum = w_proj_z

        NEEDS_INT64 = (B * U * V * DIM_Z >= 2**31 - 1) or (
            B * multiplicity * num_heads * U * V >= 2**31 - 1
        )
        grid = (triton.cdiv(V, TILE_V), U, HEAD_BLKS * B)
        pair_repr_to_attention_bias_fused_forward_kernel[grid](
            z,
            mask,
            kernel_weight,
            b_proj_z if b_proj_z is not None else w_proj_z,
            w_ln if w_ln is not None else w_proj_z,
            b_ln if b_ln is not None else w_proj_z,
            gamma_weight_sum,
            beta_weight_sum,
            U,
            V,
            multiplicity,
            out_mask,
            z_proj if z_proj is not None else out_mask,
            TILE_V=TILE_V,
            TILE_K=TILE_K,
            NUM_HEADS=num_heads,
            NUM_HEADS_PER_BLK=NUM_HEADS_PER_BLK,
            PREPARED_HEADS=PREPARED_HEADS,
            DIM_Z=DIM_Z,
            INF=inf,
            EPS=eps,
            HAS_LN_WEIGHT=w_ln is not None,
            HAS_LN_BIAS=b_ln is not None,
            HAS_PROJ_BIAS=b_proj_z is not None,
            MASK_WITH_MULTIPLICITY=mask_with_multiplicity,
            CACHE_Z_PROJ=return_z_proj,
            INPUT_PRECISION=input_precision,
            USE_PREPARED_WEIGHTS=use_prepared_weights,
            NEEDS_INT64=NEEDS_INT64,
            num_warps=num_warps,
            num_stages=num_stages,
        )

    else:
        # The generic multi-pass route retains its validated default tile policy.
        input_precision = get_triton_float32_matmul_input_precision()
        TILE_V = 64
        NUM_HEADS_PER_BLK = min(16, triton.next_power_of_2(num_heads))
        HEAD_BLKS = triton.cdiv(num_heads, NUM_HEADS_PER_BLK)
        TILE_K = 32 if DIM_Z >= 32 else 16
        num_warps = 4
        num_stages = 3

        grid = (triton.cdiv(V, TILE_V), U, HEAD_BLKS * B)

        if grad_enabled:
            z_norm = torch.empty((B, U, V, DIM_Z), dtype=z.dtype, device=z.device)
            mean = torch.empty((B, U, V), dtype=torch.float32, device=z.device)
            rstd = torch.empty((B, U, V), dtype=torch.float32, device=z.device)

        NEEDS_INT64 = (B * U * V * DIM_Z >= 2**31 - 1) or (
            B * multiplicity * num_heads * U * V >= 2**31 - 1
        )

        pair_repr_to_attention_bias_general_forward_kernel[grid](
            z,
            mask,
            w_proj_z,
            b_proj_z,
            w_ln if w_ln is not None else w_proj_z,
            b_ln if b_ln is not None else w_proj_z,
            U,
            V,
            multiplicity,
            out_mask,
            z_norm,
            z_proj,
            mean,
            rstd,
            TILE_V=TILE_V,
            TILE_K=TILE_K,
            NUM_HEADS=num_heads,
            NUM_HEADS_PER_BLK=NUM_HEADS_PER_BLK,
            DIM_Z=DIM_Z,
            INF=inf,
            EPS=eps,
            ELEMENTWISE_AFFINE=elementwise_affine,
            IS_TRAINING=grad_enabled,
            HAS_BIAS=has_bias,
            MASK_WITH_MULTIPLICITY=mask_with_multiplicity,
            INPUT_PRECISION=input_precision,
            CACHE_Z_PROJ=return_z_proj,
            NEEDS_INT64=NEEDS_INT64,
            num_warps=num_warps,
            num_stages=num_stages,
        )

    nvtx_range_pop()
    return out_mask, z_proj, z_norm, mean, rstd


@torch.library.custom_op(
    "cuequivariance::attention_pair_bias_mask_from_normalized",
    mutates_args=(),
    device_types="cuda",
)
def _attention_pair_bias_mask_from_normalized_op(
    normalized: torch.Tensor,
    weight: torch.Tensor,
    bias: torch.Tensor,
    pair_mask: torch.Tensor,
    mask_value: float,
) -> torch.Tensor:
    return _attention_pair_bias_mask_from_normalized_triton_forward(
        normalized,
        weight,
        bias,
        pair_mask,
        mask_value,
    )


@torch.library.register_fake(
    "cuequivariance::attention_pair_bias_mask_from_normalized",
)
def _attention_pair_bias_mask_from_normalized_fake(
    normalized: torch.Tensor,
    weight: torch.Tensor,
    bias: torch.Tensor,
    pair_mask: torch.Tensor,
    mask_value: float,
) -> torch.Tensor:
    del bias, pair_mask, mask_value
    return normalized.new_empty(
        (normalized.shape[0], weight.shape[0], normalized.shape[1], normalized.shape[2])
    )


@torch.library.custom_op(
    "cuequivariance::pair_repr_to_attention_bias_triton",
    mutates_args=(),
    device_types="cuda",
)
def _pair_repr_to_attention_bias_triton_op(
    z: torch.Tensor,
    w_proj_z: torch.Tensor,
    b_proj_z: Optional[torch.Tensor],
    w_ln: Optional[torch.Tensor],
    b_ln: Optional[torch.Tensor],
    mask: torch.Tensor,
    num_heads: int,
    multiplicity: int,
    eps: float,
    inf: float,
    grad_enabled: bool,
    return_z_proj: bool,
    is_cached_z_proj: bool,
    valid_optional_inputs: int,
    use_fused_pair_projection: bool,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    optional_inputs = valid_optional_inputs & _OPTIONAL_INPUT_FLAGS_MASK
    compute_capability = _decode_capability_flags(valid_optional_inputs)
    return _pair_repr_to_attention_bias_triton_forward(
        z,
        w_proj_z,
        b_proj_z if optional_inputs & 0x1 else None,
        w_ln if optional_inputs & 0x2 else None,
        b_ln if optional_inputs & 0x4 else None,
        mask if optional_inputs & 0x8 else None,
        num_heads,
        multiplicity,
        eps,
        inf,
        grad_enabled,
        return_z_proj,
        is_cached_z_proj,
        use_fused_pair_projection,
        compute_capability=compute_capability,
    )


@torch.library.register_fake(
    "cuequivariance::pair_repr_to_attention_bias_triton",
)
def _pair_repr_to_attention_bias_triton_fake(
    z: torch.Tensor,
    w_proj_z: torch.Tensor,
    b_proj_z: Optional[torch.Tensor],
    w_ln: Optional[torch.Tensor],
    b_ln: Optional[torch.Tensor],
    mask: torch.Tensor,
    num_heads: int,
    multiplicity: int,
    eps: float,
    inf: float,
    grad_enabled: bool,
    return_z_proj: bool,
    is_cached_z_proj: bool,
    valid_optional_inputs: int,
    use_fused_pair_projection: bool,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Return FakeTensor metadata for attention-pair-bias forward."""
    if is_cached_z_proj:
        assert z.shape[1] == num_heads
        B, _, U, V = z.shape
        DIM_Z = None
    else:
        B, U, V, DIM_Z = z.shape

    out_mask = torch.empty(
        (B * multiplicity, num_heads, U, V), device=z.device, dtype=z.dtype
    )
    if return_z_proj:
        if is_cached_z_proj:
            z_proj = torch.empty_like(z).contiguous()
        else:
            z_proj = torch.empty((B, num_heads, U, V), device=z.device, dtype=z.dtype)
    else:
        z_proj = None

    if grad_enabled and not is_cached_z_proj and not use_fused_pair_projection:
        z_norm = torch.empty((B, U, V, DIM_Z), device=z.device, dtype=z.dtype)
        mean = torch.empty((B, U, V), dtype=torch.float32, device=z.device)
        rstd = torch.empty((B, U, V), dtype=torch.float32, device=z.device)
    else:
        z_norm, mean, rstd = None, None, None
    return (out_mask, z_proj, z_norm, mean, rstd)


def _pair_repr_to_attention_bias_setup_context(ctx, inputs, output):
    (
        z,
        w_proj_z,
        b_proj_z,
        w_ln,
        b_ln,
        mask,
        num_heads,
        multiplicity,
        eps,
        inf,
        grad_enabled,
        return_z_proj,
        is_cached_z_proj,
        valid_optional_inputs,
        use_fused_pair_projection,
    ) = inputs
    _, _, z_norm, mean, rstd = output
    ctx.save_for_backward(z, w_proj_z, b_proj_z, w_ln, b_ln, z_norm, mean, rstd)

    ctx.multiplicity = multiplicity
    ctx.return_z_proj = return_z_proj
    ctx.is_cached_z_proj = is_cached_z_proj
    ctx.num_heads = num_heads
    ctx.use_fused_pair_projection = use_fused_pair_projection
    ctx.compute_capability = _decode_capability_flags(valid_optional_inputs)
    ctx.softmax_shift_invariant = bool(
        valid_optional_inputs & _SOFTMAX_SHIFT_INVARIANT_FLAG
    )
    ctx.eps = eps


def _pair_repr_to_attention_bias_autograd_backward(
    ctx, grad_out_mask, grad_out_z_proj, *args
):
    """Dispatch the pair-projection backward and return custom-op gradients."""
    nvtx_range_push("pair_repr_to_attention_bias_backward")
    z, w_proj_z, b_proj_z, w_ln, b_ln, z_norm, mean, rstd = ctx.saved_tensors

    if ctx.use_fused_pair_projection:
        grads = _pair_repr_to_attention_bias_recompute_backward(
            grad_out_mask,
            grad_out_z_proj,
            z,
            w_proj_z,
            b_proj_z,
            w_ln,
            b_ln,
            ctx.num_heads,
            ctx.multiplicity,
            ctx.eps,
            ctx.compute_capability,
            ctx.softmax_shift_invariant,
        )
    elif (
        grad_out_mask is not None
        and grad_out_z_proj is None
        and mean is not None
        and rstd is not None
        and _fused_layer_norm_backward_supported(
            z,
            w_ln,
            b_ln,
            ctx.num_heads,
            ctx.is_cached_z_proj,
            ctx.compute_capability,
        )
    ):
        grads = _pair_repr_to_attention_bias_fused_layer_norm_projection_backward(
            grad_out_mask,
            z,
            w_proj_z,
            b_proj_z,
            w_ln,
            b_ln,
            mean,
            rstd,
            ctx.num_heads,
            ctx.multiplicity,
            ctx.softmax_shift_invariant,
        )
    else:
        grads = _pair_repr_to_attention_bias_general_backward(
            grad_out_mask,
            grad_out_z_proj,
            z_norm,
            mean,
            rstd,
            z,
            w_proj_z,
            b_proj_z,
            w_ln,
            b_ln,
            ctx.num_heads,
            ctx.multiplicity,
            ctx.is_cached_z_proj,
            ctx.softmax_shift_invariant,
        )
    nvtx_range_pop()
    return grads + (None,) * 10


torch.library.register_autograd(
    "cuequivariance::pair_repr_to_attention_bias_triton",
    _pair_repr_to_attention_bias_autograd_backward,
    setup_context=_pair_repr_to_attention_bias_setup_context,
)
