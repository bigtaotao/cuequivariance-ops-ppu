# SPDX-FileCopyrightText: Copyright (c) 2024 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: LicenseRef-NvidiaProprietary
#
# NVIDIA CORPORATION, its affiliates and licensors retain all intellectual
# property and proprietary rights in and to this material, related
# documentation and any modifications thereto. Any use, reproduction,
# disclosure or distribution of this material and related documentation
# without an express license agreement from NVIDIA CORPORATION or
# its affiliates is strictly prohibited.

"""Targeted combined-direction Pairformer triangle multiplication.

The operation consumes the complete BF16 outputs of a caller-owned non-affine
input LayerNorm (epsilon 1e-5): a primary pair state and its separately
materialized spatial transpose. The fused direction join applies the model's
affine middle LayerNorm with epsilon 0.03. The operation is deliberately
restricted to the measured SM100 BF16 inference shapes and fails closed for
every other device, dtype, shape, or execution context.
"""

import torch
import triton

from cuequivariance_ops.triton.gated_gemm_triton import (
    fused_sigmoid_gated_dual_gemm_forward_kernel,
)
from cuequivariance_ops.triton.pairformer_triangle_multiplication import (
    pairformer_join_norm_gate_kernel,
)
from cuequivariance_ops.triton.utils import Precision

_PAIR_WIDTH = 256
_MIDDLE_EPS = 0.03
_SUPPORTED_TOKENS = (384, 512)

_PROJECTION_CONFIGS = {
    384: {
        "M": 147456,
        "N": 512,
        "K": 256,
        "TILE_M": 128,
        "TILE_N": 64,
        "TILE_K": 32,
        "num_stages": 4,
        "num_warps": 4,
    },
    512: {
        "M": 262144,
        "N": 512,
        "K": 256,
        "TILE_M": 128,
        "TILE_N": 128,
        "TILE_K": 32,
        "num_stages": 4,
        "num_warps": 4,
    },
}

_JOIN_CONFIGS = {
    384: {
        "BLOCK_ROWS": 32,
        "TILE_D": 64,
        "num_warps": 8,
        "num_stages": 2,
    },
    512: {
        "BLOCK_ROWS": 32,
        "TILE_D": 64,
        "num_warps": 4,
        "num_stages": 2,
    },
}


def pack_pairformer_grouped_projection(
    weight: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Pack ``[a_value,a_gate,b_value,b_gate]`` rows for the fused projection.

    The input must have shape ``[1024, 256]``.  The returned pair is
    ``(payload, gate)``, each contiguous with shape ``[512, 256]``.
    """

    if tuple(weight.shape) != (4 * _PAIR_WIDTH, _PAIR_WIDTH):
        raise ValueError(
            "grouped projection weight must have shape [1024,256]; "
            f"got {tuple(weight.shape)}"
        )
    payload = torch.cat(
        (weight[0:_PAIR_WIDTH], weight[2 * _PAIR_WIDTH : 3 * _PAIR_WIDTH]),
        dim=0,
    ).contiguous()
    gate = torch.cat(
        (weight[_PAIR_WIDTH : 2 * _PAIR_WIDTH], weight[3 * _PAIR_WIDTH :]),
        dim=0,
    ).contiguous()
    return payload, gate


def _validate_tensor(
    name: str,
    tensor: torch.Tensor,
    shape: tuple[int, ...],
    device: torch.device,
    dtype: torch.dtype,
) -> None:
    if tuple(tensor.shape) != shape:
        raise RuntimeError(f"{name} must have shape {list(shape)}")
    if tensor.device != device:
        raise RuntimeError(f"{name} must be on {device}")
    if tensor.dtype != dtype:
        raise RuntimeError(f"{name} must have dtype {dtype}")
    if not tensor.is_contiguous():
        raise RuntimeError(f"{name} must be contiguous")


def _validate_metadata(
    normalized: torch.Tensor,
    normalized_t: torch.Tensor,
    mask: torch.Tensor,
    incoming_payload_weight: torch.Tensor,
    incoming_gate_weight: torch.Tensor,
    outgoing_payload_weight: torch.Tensor,
    outgoing_gate_weight: torch.Tensor,
    middle_gate_weight: torch.Tensor,
    middle_norm_weight: torch.Tensor,
    middle_norm_bias: torch.Tensor,
    output_weight: torch.Tensor,
    output_bias: torch.Tensor,
) -> int:
    if normalized.ndim != 4:
        raise RuntimeError("normalized must have shape [1,N,N,256]")
    tokens = int(normalized.shape[1])
    expected_state_shape = (1, tokens, tokens, _PAIR_WIDTH)
    if (
        tokens not in _SUPPORTED_TOKENS
        or tuple(normalized.shape) != expected_state_shape
    ):
        raise RuntimeError("normalized must have shape [1,N,N,256] with N in {384,512}")

    device = normalized.device
    _validate_tensor(
        "normalized",
        normalized,
        expected_state_shape,
        device,
        torch.bfloat16,
    )
    _validate_tensor(
        "normalized_t",
        normalized_t,
        expected_state_shape,
        device,
        torch.bfloat16,
    )
    _validate_tensor(
        "mask",
        mask,
        expected_state_shape[:-1],
        device,
        torch.bool,
    )

    projection_shape = (2 * _PAIR_WIDTH, _PAIR_WIDTH)
    for name, tensor in (
        ("incoming_payload_weight", incoming_payload_weight),
        ("incoming_gate_weight", incoming_gate_weight),
        ("outgoing_payload_weight", outgoing_payload_weight),
        ("outgoing_gate_weight", outgoing_gate_weight),
    ):
        _validate_tensor(name, tensor, projection_shape, device, torch.bfloat16)

    _validate_tensor(
        "middle_gate_weight",
        middle_gate_weight,
        (_PAIR_WIDTH, _PAIR_WIDTH),
        device,
        torch.bfloat16,
    )
    _validate_tensor(
        "middle_norm_weight",
        middle_norm_weight,
        (_PAIR_WIDTH,),
        device,
        torch.bfloat16,
    )
    _validate_tensor(
        "middle_norm_bias",
        middle_norm_bias,
        (_PAIR_WIDTH,),
        device,
        torch.bfloat16,
    )
    _validate_tensor(
        "output_weight",
        output_weight,
        (_PAIR_WIDTH, _PAIR_WIDTH),
        device,
        torch.bfloat16,
    )
    _validate_tensor(
        "output_bias",
        output_bias,
        (_PAIR_WIDTH,),
        device,
        torch.bfloat16,
    )
    return tokens


def _validate_inputs(
    normalized: torch.Tensor,
    normalized_t: torch.Tensor,
    mask: torch.Tensor,
    incoming_payload_weight: torch.Tensor,
    incoming_gate_weight: torch.Tensor,
    outgoing_payload_weight: torch.Tensor,
    outgoing_gate_weight: torch.Tensor,
    middle_gate_weight: torch.Tensor,
    middle_norm_weight: torch.Tensor,
    middle_norm_bias: torch.Tensor,
    output_weight: torch.Tensor,
    output_bias: torch.Tensor,
) -> int:
    if torch.is_grad_enabled():
        raise RuntimeError(
            "combined Pairformer triangle multiplication is inference-only and "
            "requires torch.no_grad()"
        )
    tokens = _validate_metadata(
        normalized,
        normalized_t,
        mask,
        incoming_payload_weight,
        incoming_gate_weight,
        outgoing_payload_weight,
        outgoing_gate_weight,
        middle_gate_weight,
        middle_norm_weight,
        middle_norm_bias,
        output_weight,
        output_bias,
    )
    if normalized.data_ptr() == normalized_t.data_ptr():
        raise RuntimeError("normalized and normalized_t must use distinct storage")
    if normalized.device.type != "cuda":
        raise RuntimeError(
            "combined Pairformer triangle multiplication requires CUDA SM100"
        )
    capability = torch.cuda.get_device_capability(normalized.device)
    if capability != (10, 0):
        raise RuntimeError(
            "combined Pairformer triangle multiplication requires exact SM100; "
            f"found sm{capability[0]}{capability[1]}"
        )
    return tokens


def _project(
    normalized: torch.Tensor,
    gate_weight: torch.Tensor,
    payload_weight: torch.Tensor,
    mask: torch.Tensor,
    tokens: int,
) -> torch.Tensor:
    config = _PROJECTION_CONFIGS[tokens]
    flat_normalized = normalized.view(config["M"], config["K"])
    flat_mask = mask.view(config["M"])
    output = normalized.new_empty((config["N"], config["M"]))
    grid = (
        config["M"] // config["TILE_M"],
        config["N"] // config["TILE_N"],
        1,
    )
    needs_int64 = (
        config["M"] * config["K"] >= 2**31 - 1 or config["M"] * config["N"] >= 2**31 - 1
    )
    fused_sigmoid_gated_dual_gemm_forward_kernel[grid](
        flat_normalized,
        None,
        gate_weight,
        payload_weight,
        None,
        None,
        flat_mask,
        config["M"],
        config["N"],
        config["K"],
        output,
        TILE_M=config["TILE_M"],
        TILE_N=config["TILE_N"],
        TILE_K=config["TILE_K"],
        PRECISION=Precision.DEFAULT.value,
        APPLY_MASK=True,
        TRANSPOSE_OUT=True,
        TWO_INPUTS=False,
        HAS_B1=False,
        HAS_B2=False,
        NEEDS_INT64=needs_int64,
        num_stages=config["num_stages"],
        num_warps=config["num_warps"],
    )
    return output.view(config["N"], 1, tokens, tokens)


def _join_norm_gate(
    incoming: torch.Tensor,
    outgoing: torch.Tensor,
    gate_logits: torch.Tensor,
    weight: torch.Tensor,
    bias: torch.Tensor,
    tokens: int,
) -> torch.Tensor:
    config = _JOIN_CONFIGS[tokens]
    rows = tokens * tokens
    # The Triton kernel uses packed pointer arithmetic rather than tensor
    # strides. Keep that layout dependency explicit at the launch boundary.
    incoming = incoming.contiguous()
    outgoing = outgoing.contiguous()
    gate_logits = gate_logits.contiguous()
    output = torch.empty_like(gate_logits)
    grid = (triton.cdiv(rows, config["BLOCK_ROWS"]),)
    pairformer_join_norm_gate_kernel[grid](
        incoming,
        outgoing,
        gate_logits,
        weight,
        bias,
        output,
        rows,
        D=_PAIR_WIDTH,
        EPS=_MIDDLE_EPS,
        BLOCK_ROWS=config["BLOCK_ROWS"],
        TILE_D=config["TILE_D"],
        num_warps=config["num_warps"],
        num_stages=config["num_stages"],
    )
    return output


def _implementation(
    normalized: torch.Tensor,
    normalized_t: torch.Tensor,
    mask: torch.Tensor,
    incoming_payload_weight: torch.Tensor,
    incoming_gate_weight: torch.Tensor,
    outgoing_payload_weight: torch.Tensor,
    outgoing_gate_weight: torch.Tensor,
    middle_gate_weight: torch.Tensor,
    middle_norm_weight: torch.Tensor,
    middle_norm_bias: torch.Tensor,
    output_weight: torch.Tensor,
    output_bias: torch.Tensor,
) -> torch.Tensor:
    tokens = _validate_inputs(
        normalized,
        normalized_t,
        mask,
        incoming_payload_weight,
        incoming_gate_weight,
        outgoing_payload_weight,
        outgoing_gate_weight,
        middle_gate_weight,
        middle_norm_weight,
        middle_norm_bias,
        output_weight,
        output_bias,
    )

    incoming_ab = _project(
        normalized,
        incoming_gate_weight,
        incoming_payload_weight,
        mask,
        tokens,
    )
    incoming_a, incoming_b = torch.chunk(incoming_ab, 2, dim=0)
    incoming = torch.einsum("dbki,dbkj->dbij", incoming_a, incoming_b)
    del incoming_ab, incoming_a, incoming_b

    outgoing_ab = _project(
        normalized_t,
        outgoing_gate_weight,
        outgoing_payload_weight,
        mask,
        tokens,
    )
    outgoing_a, outgoing_b = torch.chunk(outgoing_ab, 2, dim=0)
    # Commuting the operands emits the caller's final outgoing orientation
    # directly; this is intentionally not the symmetric-looking A,B order.
    outgoing = torch.einsum("dbki,dbkj->dbij", outgoing_b, outgoing_a)
    del outgoing_ab, outgoing_a, outgoing_b

    gate_logits = torch.nn.functional.linear(normalized, middle_gate_weight, bias=None)
    hidden = _join_norm_gate(
        incoming,
        outgoing,
        gate_logits,
        middle_norm_weight,
        middle_norm_bias,
        tokens,
    )
    del incoming, outgoing, gate_logits
    return torch.nn.functional.linear(hidden, output_weight, output_bias)


@torch.library.custom_op(
    "cuequivariance::pairformer_combined_triangle_multiplication",
    mutates_args=(),
    device_types="cuda",
)
def _pairformer_combined_triangle_multiplication(
    normalized: torch.Tensor,
    normalized_t: torch.Tensor,
    mask: torch.Tensor,
    incoming_payload_weight: torch.Tensor,
    incoming_gate_weight: torch.Tensor,
    outgoing_payload_weight: torch.Tensor,
    outgoing_gate_weight: torch.Tensor,
    middle_gate_weight: torch.Tensor,
    middle_norm_weight: torch.Tensor,
    middle_norm_bias: torch.Tensor,
    output_weight: torch.Tensor,
    output_bias: torch.Tensor,
) -> torch.Tensor:
    return _implementation(
        normalized,
        normalized_t,
        mask,
        incoming_payload_weight,
        incoming_gate_weight,
        outgoing_payload_weight,
        outgoing_gate_weight,
        middle_gate_weight,
        middle_norm_weight,
        middle_norm_bias,
        output_weight,
        output_bias,
    )


@torch.library.register_fake(
    "cuequivariance::pairformer_combined_triangle_multiplication"
)
def _pairformer_combined_triangle_multiplication_fake(
    normalized: torch.Tensor,
    normalized_t: torch.Tensor,
    mask: torch.Tensor,
    incoming_payload_weight: torch.Tensor,
    incoming_gate_weight: torch.Tensor,
    outgoing_payload_weight: torch.Tensor,
    outgoing_gate_weight: torch.Tensor,
    middle_gate_weight: torch.Tensor,
    middle_norm_weight: torch.Tensor,
    middle_norm_bias: torch.Tensor,
    output_weight: torch.Tensor,
    output_bias: torch.Tensor,
) -> torch.Tensor:
    del (
        normalized_t,
        mask,
        incoming_payload_weight,
        incoming_gate_weight,
        outgoing_payload_weight,
        outgoing_gate_weight,
        middle_gate_weight,
        middle_norm_weight,
        middle_norm_bias,
        output_weight,
        output_bias,
    )
    return torch.empty_like(normalized)


def pairformer_combined_triangle_multiplication(
    normalized: torch.Tensor,
    normalized_t: torch.Tensor,
    mask: torch.Tensor,
    incoming_payload_weight: torch.Tensor,
    incoming_gate_weight: torch.Tensor,
    outgoing_payload_weight: torch.Tensor,
    outgoing_gate_weight: torch.Tensor,
    middle_gate_weight: torch.Tensor,
    middle_norm_weight: torch.Tensor,
    middle_norm_bias: torch.Tensor,
    output_weight: torch.Tensor,
    output_bias: torch.Tensor,
) -> torch.Tensor:
    """Apply the supported combined-direction inference graph.

    ``normalized`` must be the complete BF16 output of non-affine LayerNorm
    over the 256-channel pair dimension with epsilon 1e-5. ``normalized_t``
    must be its separately materialized, contiguous spatial transpose produced
    by the same normalization step. This is a trusted precomputed-input
    contract: shape, dtype, layout, and distinct storage are checked, but the
    transpose relationship is not recomputed or content-validated in the hot
    path. The Boolean ``mask`` uses the same ``[B,I,J]`` orientation for both
    inputs. Projection weights use the ``(payload, gate)`` order returned by
    :func:`pack_pairformer_grouped_projection`.

    Inside the operation, the incoming and outgoing directions are joined and
    normalized with the model's affine middle LayerNorm using epsilon 0.03;
    this is distinct from the caller-owned input normalization epsilon 1e-5.

    The result is the base triangle-multiplication update immediately after the
    output projection. Any caller-owned peri-LayerNorm, output mask, or residual
    addition must be applied after this operation. The inference-only contract
    assumes any model-level dropout is disabled.
    """

    return torch.ops.cuequivariance.pairformer_combined_triangle_multiplication(
        normalized.contiguous(),
        normalized_t.contiguous(),
        mask.contiguous(),
        incoming_payload_weight.contiguous(),
        incoming_gate_weight.contiguous(),
        outgoing_payload_weight.contiguous(),
        outgoing_gate_weight.contiguous(),
        middle_gate_weight.contiguous(),
        middle_norm_weight.contiguous(),
        middle_norm_bias.contiguous(),
        output_weight.contiguous(),
        output_bias.contiguous(),
    )


__all__ = [
    "pack_pairformer_grouped_projection",
    "pairformer_combined_triangle_multiplication",
]
