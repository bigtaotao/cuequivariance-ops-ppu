# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: LicenseRef-NvidiaProprietary
#
# NVIDIA CORPORATION, its affiliates and licensors retain all intellectual
# property and proprietary rights in and to this material, related
# documentation and any modifications thereto. Any use, reproduction,
# disclosure or distribution of this material and related documentation
# without an express license agreement from NVIDIA CORPORATION or
# its affiliates is strictly prohibited.

"""Autograd kernels and helpers for optimized pair-projection backward routes."""

from typing import List, Optional, Tuple

import torch
import triton

from cuequivariance_ops.triton.pair_repr_to_attention_bias_backward import (
    pair_repr_to_attention_bias_layer_norm_projection_backward_fused_kernel,
    pair_repr_to_attention_bias_recompute_backward_partial_kernel,
    pair_repr_to_attention_bias_recompute_backward_reduce_kernel,
)
from cuequivariance_ops_torch._triton_op_compat import (
    compat_fake,
    triton_op,
    wrap_triton,
)
from cuequivariance_ops_torch.fused_layer_norm_torch import Layout
from cuequivariance_ops_torch.utils import (
    get_triton_float32_matmul_input_precision,
    nvtx_range_pop,
    nvtx_range_push,
)


def _fold_pair_projection_grad(
    grad_out_mask: Optional[torch.Tensor],
    grad_out_z_proj: Optional[torch.Tensor],
    z: torch.Tensor,
    shape: Tuple[int, int, int, int],
    multiplicity: int,
) -> torch.Tensor:
    """Fold both public-output gradients into the pair-projection layout."""
    batch, num_heads, row_count, column_count = shape
    if grad_out_mask is None:
        grad_projection = z.new_zeros((batch, num_heads, row_count, column_count))
    elif multiplicity > 1:
        grad_projection = (
            grad_out_mask.contiguous()
            .view(batch, multiplicity, num_heads, row_count, column_count)
            .sum(dim=1)
        )
    else:
        grad_projection = grad_out_mask.contiguous().view(
            batch, num_heads, row_count, column_count
        )
    if grad_out_z_proj is not None:
        grad_projection = grad_projection + grad_out_z_proj
    return grad_projection


def _pair_repr_to_attention_bias_general_backward(
    grad_out_mask: Optional[torch.Tensor],
    grad_out_z_proj: Optional[torch.Tensor],
    z_norm: torch.Tensor,
    mean: torch.Tensor,
    rstd: torch.Tensor,
    z: torch.Tensor,
    w_proj_z: torch.Tensor,
    b_proj_z: Optional[torch.Tensor],
    w_ln: Optional[torch.Tensor],
    b_ln: Optional[torch.Tensor],
    num_heads: int,
    multiplicity: int,
    is_cached_z_proj: bool,
    softmax_shift_invariant: bool,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Compute the general pair-projection backward."""
    nvtx_range_push("pair_repr_to_attention_bias_general_backward")
    if is_cached_z_proj:
        assert z.shape[1] == num_heads
        B, _, U, V = z.shape
        DIM_Z = None
    else:
        B, U, V, DIM_Z = z.shape

    if U == 0 or V == 0:
        # No pair position contributes to any output. This is primarily a
        # defense for symbolic/dynamic custom-op graphs; statically empty public
        # calls take the native route before the custom-op boundary.
        grad_z = torch.zeros_like(z)
        if is_cached_z_proj:
            grad_w_proj_z = None
            grad_b_proj_z = None
            grad_w_ln = None
            grad_b_ln = None
        else:
            grad_w_proj_z = torch.zeros_like(w_proj_z)
            grad_b_proj_z = torch.zeros_like(b_proj_z) if b_proj_z is not None else None
            grad_w_ln = torch.zeros_like(w_ln) if w_ln is not None else None
            grad_b_ln = torch.zeros_like(b_ln) if b_ln is not None else None
        nvtx_range_pop()
        return grad_z, grad_w_proj_z, grad_b_proj_z, grad_w_ln, grad_b_ln

    grad_projection = _fold_pair_projection_grad(
        grad_out_mask,
        grad_out_z_proj,
        z,
        (B, num_heads, U, V),
        multiplicity,
    )
    grad_projection_flat = grad_projection.view(B, num_heads, -1)

    if is_cached_z_proj:
        grad_z = grad_projection_flat.clone().view(B, num_heads, U, V).contiguous()
        grad_w_proj_z = None
        grad_b_proj_z = None
        grad_w_ln = None
        grad_b_ln = None

    else:
        B, U, V, DIM_Z = z.shape
        grad_w_proj_z = grad_projection_flat @ z_norm.view(B, -1, DIM_Z)
        grad_w_proj_z = grad_w_proj_z.sum(dim=0).contiguous()
        if b_proj_z is not None:
            # Softmax makes a head-wise constant logit shift gradient-free.
            grad_b_proj_z = (
                torch.zeros_like(b_proj_z)
                if softmax_shift_invariant
                else grad_projection_flat.sum(dim=-1).sum(dim=0).contiguous()
            )
        else:
            grad_b_proj_z = None

        # gradient through layernorm in unfused fashion
        grad_z_norm = grad_projection_flat.transpose(1, 2) @ w_proj_z
        elementwise_affine = w_ln is not None or b_ln is not None

        mean = mean.view(B, -1)
        rstd = rstd.view(B, -1)

        # layer_norm_transpose_bwd has a Tensor-only weight argument even when
        # ELEMENTWISE_AFFINE=False. In that mode the kernel does not read the
        # weight, so reuse a correctly shaped projection row.
        layer_norm_weight = w_ln if elementwise_affine else w_proj_z[0]

        grad_z, grad_w_ln, grad_b_ln = (
            torch.ops.cuequivariance.layer_norm_transpose_bwd(
                grad_z_norm,
                z.view(B, -1, DIM_Z),
                layer_norm_weight,
                mean,
                rstd,
                elementwise_affine,
                Layout.BND_BND,
            )
        )
        grad_z = grad_z.view(z.shape).contiguous()  # B, U, V, DIM_Z

        if grad_w_ln is not None:
            grad_w_ln = (
                grad_w_ln.view(-1, grad_w_ln.shape[-1])
                .sum(dim=0)
                .to(w_ln.dtype)
                .contiguous()
            )
        if grad_b_ln is not None:
            # LayerNorm beta projects to the same head-wise constant shift.
            grad_b_ln = (
                torch.zeros_like(b_ln)
                if softmax_shift_invariant
                else grad_b_ln.view(-1, grad_b_ln.shape[-1])
                .sum(dim=0)
                .to(b_ln.dtype)
                .contiguous()
            )

    nvtx_range_pop()
    return grad_z, grad_w_proj_z, grad_b_proj_z, grad_w_ln, grad_b_ln


@torch.library.custom_op(
    "cuequivariance::pair_repr_to_attention_bias_triton_backward_recompute",
    mutates_args=(),
    device_types="cuda",
)
def _pair_repr_to_attention_bias_triton_backward_recompute(
    grad_projection: torch.Tensor,
    z: torch.Tensor,
    w_proj_z: torch.Tensor,
    w_ln: torch.Tensor,
    b_ln: torch.Tensor,
    num_heads: int,
    eps: float,
    has_proj_bias: bool,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Run the recompute pair-projection backward kernels."""
    # The Triton kernel uses contiguous B/H/U/V pointer arithmetic.
    grad_projection = grad_projection.contiguous()
    batch, row_count, column_count, pair_dim = z.shape
    pair_rows = batch * row_count * column_count
    if pair_rows == 0:
        # Statically empty public calls stay on the native path, but a symbolic
        # custom-op graph can be executed later with an empty pair plane.
        return (
            torch.zeros_like(z),
            torch.zeros_like(w_proj_z),
            torch.zeros(
                (num_heads,) if has_proj_bias else (0,),
                dtype=w_proj_z.dtype,
                device=z.device,
            ),
            torch.zeros_like(w_ln),
            torch.zeros_like(b_ln),
        )
    block_rows = 16
    sm_count = torch.cuda.get_device_properties(z.device).multi_processor_count
    # H100 has 132 SMs, so 264 programs provide two full waves for these heads.
    target_program_limit = 264 if sm_count == 132 and num_heads in (4, 16) else 256
    target_programs = min(target_program_limit, triton.cdiv(pair_rows, block_rows))
    rows_per_program = triton.cdiv(pair_rows, target_programs * block_rows) * block_rows
    num_programs = triton.cdiv(pair_rows, rows_per_program)
    block_z = triton.next_power_of_2(pair_dim)
    block_heads = max(16, triton.next_power_of_2(num_heads))
    # Selected launch heuristics for the validated H100 envelope: wider pair
    # tiles use eight warps, and the measured 4/16-head cases use one stage.
    # These choices are not claimed to be globally optimal outside that gate.
    grad_z = torch.empty_like(z)
    partial_weight = torch.empty(
        (num_programs, num_heads, pair_dim),
        dtype=torch.float32,
        device=z.device,
    )
    partial_ln_weight = torch.empty(
        (num_programs, pair_dim), dtype=torch.float32, device=z.device
    )
    partial_ln_bias = torch.empty_like(partial_ln_weight)
    partial_proj_bias = torch.empty(
        (num_programs, num_heads) if has_proj_bias else (0,),
        dtype=torch.float32,
        device=z.device,
    )
    grad_w_proj_z = torch.empty_like(w_proj_z)
    grad_w_ln = torch.empty_like(w_ln)
    grad_b_ln = torch.empty_like(b_ln)
    grad_b_storage = torch.empty(
        (num_heads,) if has_proj_bias else (0,),
        dtype=w_proj_z.dtype,
        device=z.device,
    )
    pair_repr_to_attention_bias_recompute_backward_partial_kernel[(num_programs,)](
        grad_projection,
        z,
        w_proj_z,
        w_ln,
        b_ln,
        grad_z,
        partial_weight,
        partial_ln_weight,
        partial_ln_bias,
        partial_proj_bias,
        TOTAL_ROWS=pair_rows,
        ROW_PLANE=row_count * column_count,
        NUM_HEADS=num_heads,
        BLOCK_HEADS=block_heads,
        DIM_Z=pair_dim,
        BLOCK_Z=block_z,
        ROWS_PER_PROGRAM=rows_per_program,
        BLOCK_ROWS=block_rows,
        EPS=eps,
        HAS_PROJ_BIAS=has_proj_bias,
        INPUT_PRECISION=get_triton_float32_matmul_input_precision(),
        num_warps=8 if pair_dim >= 128 else 4,
        num_stages=1 if num_heads in (4, 16) else 2,
    )
    pair_repr_to_attention_bias_recompute_backward_reduce_kernel[(num_heads,)](
        partial_weight,
        partial_ln_weight,
        partial_ln_bias,
        partial_proj_bias,
        grad_w_proj_z,
        grad_w_ln,
        grad_b_ln,
        grad_b_storage,
        NUM_PROGRAMS=num_programs,
        NUM_HEADS=num_heads,
        DIM_Z=pair_dim,
        BLOCK_Z=block_z,
        HAS_PROJ_BIAS=has_proj_bias,
        num_warps=8 if pair_dim >= 128 else 4,
        num_stages=1,
    )
    return grad_z, grad_w_proj_z, grad_b_storage, grad_w_ln, grad_b_ln


@torch.library.register_fake(
    "cuequivariance::pair_repr_to_attention_bias_triton_backward_recompute",
)
def _pair_repr_to_attention_bias_triton_backward_recompute_fake(
    grad_projection: torch.Tensor,
    z: torch.Tensor,
    w_proj_z: torch.Tensor,
    w_ln: torch.Tensor,
    b_ln: torch.Tensor,
    num_heads: int,
    eps: float,
    has_proj_bias: bool,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    return (
        torch.empty_like(z),
        torch.empty_like(w_proj_z),
        torch.empty(
            (num_heads,) if has_proj_bias else (0,),
            dtype=w_proj_z.dtype,
            device=z.device,
        ),
        torch.empty_like(w_ln),
        torch.empty_like(b_ln),
    )


def _pair_repr_to_attention_bias_recompute_backward(
    grad_out_mask: Optional[torch.Tensor],
    grad_out_z_proj: Optional[torch.Tensor],
    z: torch.Tensor,
    w_proj_z: torch.Tensor,
    b_proj_z: Optional[torch.Tensor],
    w_ln: Optional[torch.Tensor],
    b_ln: Optional[torch.Tensor],
    num_heads: int,
    multiplicity: int,
    eps: float,
    compute_capability: Optional[Tuple[int, int]],
    softmax_shift_invariant: bool,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Run the measured H100 Triton recompute/reduce backward.

    The implementation recomputes pair LayerNorm, forms ``dZ``, accumulates
    projection and LayerNorm parameter-gradient partials in FP32, and reduces
    those partials deterministically. The current route policy is validated on
    SM90 for affine BF16 inputs with at most 16 heads and pre-projection pair
    width ``16 <= z.shape[-1] <= 256``; the algorithm is not intrinsically
    H100-only, but other devices use the general backward until validated.
    Every FP32 dot follows the caller's matmul policy: ``highest`` selects
    IEEE, ``high`` selects TF32x3, and ``medium`` selects TF32.
    """
    batch, row_count, column_count, pair_dim = z.shape
    if row_count == 0 or column_count == 0:
        # No pair position contributes to an output. Guard before the Triton
        # reduction so dynamic graphs keep the public zero-gradient contract.
        return (
            torch.zeros_like(z),
            torch.zeros_like(w_proj_z),
            torch.zeros_like(b_proj_z) if b_proj_z is not None else None,
            torch.zeros_like(w_ln) if w_ln is not None else None,
            torch.zeros_like(b_ln) if b_ln is not None else None,
        )
    projection_shape = (batch, num_heads, row_count, column_count)
    grad_projection = _fold_pair_projection_grad(
        grad_out_mask, grad_out_z_proj, z, projection_shape, multiplicity
    )

    if (
        compute_capability != (9, 0)
        or num_heads > 16
        or not 16 <= pair_dim <= 256
        or w_ln is None
        or b_ln is None
    ):
        raise RuntimeError(
            "the recompute backward requires the measured H100 affine envelope"
        )

    # setup_context saves public-op inputs, so restore the kernel layout contract.
    z = z.contiguous()
    w_proj_z = w_proj_z.contiguous()
    w_ln = w_ln.contiguous()
    b_ln = b_ln.contiguous()
    grad_z, grad_w_proj_z, grad_b_storage, grad_w_ln, grad_b_ln = (
        torch.ops.cuequivariance.pair_repr_to_attention_bias_triton_backward_recompute(
            grad_projection,
            z,
            w_proj_z,
            w_ln,
            b_ln,
            num_heads,
            eps,
            b_proj_z is not None,
        )
    )
    grad_b_proj_z = grad_b_storage if b_proj_z is not None else None
    if softmax_shift_invariant:
        grad_b_proj_z = torch.zeros_like(b_proj_z) if b_proj_z is not None else None
        grad_b_ln = torch.zeros_like(b_ln)
    return grad_z, grad_w_proj_z, grad_b_proj_z, grad_w_ln, grad_b_ln


@triton_op(
    "cuequivariance::pair_repr_to_attention_bias_layer_norm_projection_backward_fused",
    mutates_args={},
)
def _pair_repr_to_attention_bias_layer_norm_projection_backward_fused_op(
    grad_2d: torch.Tensor,
    z_2d: torch.Tensor,
    mean: torch.Tensor,
    rstd: torch.Tensor,
    w_ln: torch.Tensor,
    b_ln: torch.Tensor,
    w_proj_z: torch.Tensor,
    has_projection_bias: bool,
) -> List[torch.Tensor]:
    """Run fused pair-LayerNorm and projection backward."""
    nvtx_range_push("pair_repr_to_attention_bias_layer_norm_projection_backward")
    rows, pair_dim = z_2d.shape
    num_heads = grad_2d.shape[1]
    block_rows = 16 if pair_dim >= 256 else 32
    capability = torch.cuda.get_device_capability(z_2d.device)
    if capability == (10, 3):
        # Bounded SM103 tuning selected this wider warp group and shallower
        # pipeline for the admitted pair-width envelope.
        programs_per_sm, num_warps, num_stages = 4, 8, 2
    else:
        programs_per_sm, num_warps, num_stages = 8, 4, 3
    block_pair_dim = triton.next_power_of_2(pair_dim)
    block_heads = max(16, triton.next_power_of_2(num_heads))
    row_tile_count = triton.cdiv(rows, block_rows)
    sm_count = torch.cuda.get_device_properties(z_2d.device).multi_processor_count
    num_programs = min(row_tile_count, sm_count * programs_per_sm)

    grad_z = torch.empty_like(z_2d)
    partial_w_proj = torch.empty(
        (num_programs, num_heads * pair_dim),
        device=z_2d.device,
        dtype=torch.float32,
    )
    partial_b_proj = torch.empty(
        (num_programs, num_heads), device=z_2d.device, dtype=torch.float32
    )
    partial_w_ln = torch.empty(
        (num_programs, pair_dim), device=z_2d.device, dtype=torch.float32
    )
    partial_b_ln = torch.empty_like(partial_w_ln)

    wrap_triton(
        pair_repr_to_attention_bias_layer_norm_projection_backward_fused_kernel
    )[(num_programs,)](
        z_2d,
        grad_2d,
        mean,
        rstd,
        w_ln,
        b_ln,
        w_proj_z,
        grad_z,
        partial_w_proj,
        partial_b_proj,
        partial_w_ln,
        partial_b_ln,
        rows,
        num_heads,
        pair_dim,
        HAS_PROJECTION_BIAS=has_projection_bias,
        BLOCK_ROWS=block_rows,
        BLOCK_PAIR_DIM=block_pair_dim,
        BLOCK_HEADS=block_heads,
        INPUT_PRECISION=get_triton_float32_matmul_input_precision(),
        num_warps=num_warps,
        num_stages=num_stages,
    )
    grad_w_proj_z = partial_w_proj.sum(0).view(num_heads, pair_dim).to(w_proj_z.dtype)
    grad_w_ln = partial_w_ln.sum(0).to(w_ln.dtype)
    grad_b_ln = partial_b_ln.sum(0).to(b_ln.dtype)
    if has_projection_bias:
        grad_b_proj_z = partial_b_proj.sum(0)
    else:
        grad_b_proj_z = torch.zeros(0, device=z_2d.device, dtype=torch.float32)
    nvtx_range_pop()
    return [grad_z, grad_w_proj_z, grad_b_proj_z, grad_w_ln, grad_b_ln]


@compat_fake(_pair_repr_to_attention_bias_layer_norm_projection_backward_fused_op)
def _pair_repr_to_attention_bias_layer_norm_projection_backward_fused_fake(
    grad_2d: torch.Tensor,
    z_2d: torch.Tensor,
    mean: torch.Tensor,
    rstd: torch.Tensor,
    w_ln: torch.Tensor,
    b_ln: torch.Tensor,
    w_proj_z: torch.Tensor,
    has_projection_bias: bool,
) -> List[torch.Tensor]:
    del mean, rstd, grad_2d
    num_heads = w_proj_z.shape[0]
    grad_b_proj_z = (
        torch.empty((num_heads,), device=z_2d.device, dtype=torch.float32)
        if has_projection_bias
        else torch.empty((0,), device=z_2d.device, dtype=torch.float32)
    )
    return [
        torch.empty_like(z_2d),
        torch.empty_like(w_proj_z),
        grad_b_proj_z,
        torch.empty_like(w_ln),
        torch.empty_like(b_ln),
    ]


def _pair_repr_to_attention_bias_fused_layer_norm_projection_backward(
    grad_out_mask: torch.Tensor,
    z: torch.Tensor,
    w_proj_z: torch.Tensor,
    b_proj_z: Optional[torch.Tensor],
    w_ln: torch.Tensor,
    b_ln: torch.Tensor,
    mean: torch.Tensor,
    rstd: torch.Tensor,
    num_heads: int,
    multiplicity: int,
    softmax_shift_invariant: bool,
) -> Tuple[
    torch.Tensor,
    torch.Tensor,
    Optional[torch.Tensor],
    torch.Tensor,
    torch.Tensor,
]:
    """Dispatch fused pair-LayerNorm backward for large Blackwell inputs."""
    w_proj_z = w_proj_z.contiguous()
    w_ln = w_ln.contiguous()
    b_ln = b_ln.contiguous()
    batch, row_count, column_count, pair_dim = z.shape
    pair_rows = batch * row_count * column_count
    projection_shape = (batch, num_heads, row_count, column_count)
    grad_projection = _fold_pair_projection_grad(
        grad_out_mask, None, z, projection_shape, multiplicity
    )
    grad_2d = (
        grad_projection.permute(0, 2, 3, 1).contiguous().view(pair_rows, num_heads)
    )
    z_2d = z.reshape(pair_rows, pair_dim).contiguous()

    grad_z, grad_w_proj_z, grad_b_proj_z, grad_w_ln, grad_b_ln = (
        torch.ops.cuequivariance.pair_repr_to_attention_bias_layer_norm_projection_backward_fused(
            grad_2d,
            z_2d,
            mean.reshape(pair_rows),
            rstd.reshape(pair_rows),
            w_ln,
            b_ln,
            w_proj_z,
            b_proj_z is not None,
        )
    )
    grad_z = grad_z.view(z.shape).contiguous()
    grad_b = (
        grad_b_proj_z.to(b_proj_z.dtype).contiguous() if b_proj_z is not None else None
    )
    if softmax_shift_invariant:
        grad_b = torch.zeros_like(b_proj_z) if b_proj_z is not None else None
        grad_b_ln = torch.zeros_like(b_ln)
    return (
        grad_z,
        grad_w_proj_z.contiguous(),
        grad_b,
        grad_w_ln.contiguous(),
        grad_b_ln.contiguous(),
    )
