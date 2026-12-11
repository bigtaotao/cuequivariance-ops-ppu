# SPDX-FileCopyrightText: Copyright (c) 2024 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: LicenseRef-NvidiaProprietary
#
# NVIDIA CORPORATION, its affiliates and licensors retain all intellectual
# property and proprietary rights in and to this material, related
# documentation and any modifications thereto. Any use, reproduction,
# disclosure or distribution of this material and related documentation
# without an express license agreement from NVIDIA CORPORATION or
# its affiliates is strictly prohibited.

"""Native (eager) PyTorch reference for attention with a pair bias.

This module owns only fallback/reference implementations. The full public
operation lives in ``attention_pair_bias`` and the direct pair primitive lives
in ``pair_repr_to_attention_bias``; both call these helpers when an optimized
route is disabled or unsupported.
"""

from typing import Optional

import torch

from cuequivariance_ops_torch.utils import maybe_to


def _apply_norm(
    tensor: torch.Tensor,
    weight: Optional[torch.Tensor],
    bias: Optional[torch.Tensor],
    eps: Optional[float],
    norm_kind: str,
    dtype: torch.dtype,
) -> torch.Tensor:
    """Apply LayerNorm or weight-only RMSNorm over the trailing dimension.

    ``rms_norm`` matches ``torch.nn.RMSNorm(dim, eps)``: ``x * rsqrt(mean(x^2)
    + eps) * weight`` with no bias term.
    """
    normalized_shape = (tensor.shape[-1],)
    if norm_kind == "rms_norm":
        if bias is not None:
            raise ValueError("rms_norm is weight-only; the norm bias must be None")
        return torch.nn.functional.rms_norm(
            tensor, normalized_shape, weight=maybe_to(weight, dtype), eps=eps
        )
    return torch.nn.functional.layer_norm(
        tensor,
        normalized_shape,
        weight=maybe_to(weight, dtype),
        bias=maybe_to(bias, dtype),
        eps=eps,
    )


def _pair_repr_to_attention_bias_torch(
    z: torch.Tensor,
    mask: torch.Tensor,
    w_proj_z: Optional[torch.Tensor],
    b_proj_z: Optional[torch.Tensor],
    w_ln: Optional[torch.Tensor],
    b_ln: Optional[torch.Tensor],
    num_heads: int,
    multiplicity: int,
    eps: Optional[float],
    inf: float,
    return_z_proj: bool,
    is_cached_z_proj: bool,
    norm_kind: str = "layer_norm",
) -> tuple[torch.Tensor, Optional[torch.Tensor]]:
    """Eager PyTorch reference for :func:`pair_repr_to_attention_bias`.

    Computes ``Linear(Norm(z))`` per pair position/head and adds the
    ``(1 - mask) * -inf`` padding penalty, returning ``(bias, z_proj)``.
    """
    z_dtype = z.dtype
    B_mask = mask.shape[0]
    B_z = z.shape[0]
    mask_with_multiplicity = B_mask == B_z * multiplicity and multiplicity > 1

    if is_cached_z_proj:
        z_proj = z
        w_proj_z = None
        b_proj_z = None
        w_ln = None
        b_ln = None
    else:
        if w_proj_z is None:
            raise ValueError("w_proj_z is required when is_cached_z_proj is False")
        z_norm = _apply_norm(z, w_ln, b_ln, eps, norm_kind, z_dtype)

        z_proj = torch.nn.functional.linear(
            z_norm, maybe_to(w_proj_z, z_dtype), bias=maybe_to(b_proj_z, z_dtype)
        )
        z_proj = torch.einsum("bijh->bhij", z_proj).contiguous()

    if mask_with_multiplicity:
        z_proj_expanded = z_proj.repeat_interleave(multiplicity, dim=0).contiguous()
    else:
        z_proj_expanded = z_proj

    out = z_proj_expanded + (1.0 - mask[:, None, None].float()) * (-inf)
    out = out.to(z_dtype)

    if not mask_with_multiplicity:
        out = out.repeat_interleave(multiplicity, dim=0).contiguous()

    if return_z_proj:
        z_proj = z_proj.to(z_dtype)
    else:
        z_proj = None

    return out, z_proj


def _prepare_attention_inputs(
    single_repr: torch.Tensor,
    num_heads: int,
    w_ln_a: torch.Tensor,
    b_ln_a: Optional[torch.Tensor],
    w_proj_q: torch.Tensor,
    b_proj_q: Optional[torch.Tensor],
    w_proj_k: torch.Tensor,
    w_proj_v: torch.Tensor,
    eps: Optional[float],
    *,
    b_proj_k: Optional[torch.Tensor] = None,
    b_proj_v: Optional[torch.Tensor] = None,
    w_ln_q: Optional[torch.Tensor] = None,
    b_ln_q: Optional[torch.Tensor] = None,
    w_ln_k: Optional[torch.Tensor] = None,
    b_ln_k: Optional[torch.Tensor] = None,
    w_proj_qkv: Optional[torch.Tensor] = None,
    b_proj_qkv: Optional[torch.Tensor] = None,
    norm_kind: str = "layer_norm",
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Normalize and project inputs, optionally normalize Q/K, and split heads.

    The optional Q/K norms (``norm_kind``: LayerNorm or weight-only RMSNorm)
    operate over the full projected ``H * DH`` dimension before the tensors are
    split into attention heads. The returned Q/K/V tensors preserve the
    reshape-and-transpose views of their projection outputs; consumers that
    require contiguous storage materialize it at their own boundary.
    """
    dtype = single_repr.dtype
    batch, sequence, channels_a = single_repr.shape
    normalized_single_repr = _apply_norm(
        single_repr, w_ln_a, b_ln_a, eps, norm_kind, dtype
    )
    if w_proj_qkv is not None:
        if b_proj_qkv is None and any(
            bias is not None for bias in (b_proj_q, b_proj_k, b_proj_v)
        ):
            raise ValueError(
                "w_proj_qkv packs the Q/K/V weights, so their biases must be "
                "packed as b_proj_qkv too; separate Q/K/V biases are ignored "
                "on the packed path"
            )
        q, k, v = torch.nn.functional.linear(
            normalized_single_repr,
            maybe_to(w_proj_qkv, dtype),
            bias=maybe_to(b_proj_qkv, dtype),
        ).chunk(3, dim=-1)
    else:
        q = torch.nn.functional.linear(
            normalized_single_repr,
            maybe_to(w_proj_q, dtype),
            bias=maybe_to(b_proj_q, dtype),
        )
        k = torch.nn.functional.linear(
            normalized_single_repr,
            maybe_to(w_proj_k, dtype),
            bias=maybe_to(b_proj_k, dtype),
        )
        v = torch.nn.functional.linear(
            normalized_single_repr,
            maybe_to(w_proj_v, dtype),
            bias=maybe_to(b_proj_v, dtype),
        )
    if w_ln_q is not None or b_ln_q is not None:
        q = _apply_norm(q, w_ln_q, b_ln_q, eps, norm_kind, dtype)
    if w_ln_k is not None or b_ln_k is not None:
        k = _apply_norm(k, w_ln_k, b_ln_k, eps, norm_kind, dtype)
    # CUDA autocast keeps LayerNorm in FP32; restore the active dtype for attention.
    if torch.is_autocast_enabled("cuda") and dtype != torch.float64:
        autocast_dtype = torch.get_autocast_dtype("cuda")
        q, k, v = (maybe_to(tensor, autocast_dtype) for tensor in (q, k, v))
    head_dim = q.shape[-1] // num_heads

    # [B * M, N, H * DH] -> [B * M, H, N, DH]
    q, k, v = (
        tensor.reshape(batch, sequence, num_heads, head_dim).transpose(1, 2)
        for tensor in (q, k, v)
    )
    return normalized_single_repr, q, k, v


def _explicit_attention_with_bias(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    bias: torch.Tensor,
    attn_scale: Optional[float] = None,
) -> torch.Tensor:
    """Compute differentiable attention from projected heads and an already-masked bias."""
    scores = torch.einsum("bhid,bhjd->bhij", q, k)
    scores = scores * (q.shape[-1] ** -0.5 if attn_scale is None else attn_scale)
    attention = (scores + bias).softmax(dim=-1)
    return torch.einsum("bhij,bhjd->bhid", attention, v)


def _attention_pair_bias_torch(
    single_repr: torch.Tensor,
    pair_repr: torch.Tensor,
    mask: Optional[torch.Tensor],
    num_heads: int,
    w_ln_a: torch.Tensor,
    b_ln_a: Optional[torch.Tensor],
    w_proj_q: torch.Tensor,
    b_proj_q: Optional[torch.Tensor],
    w_proj_k: torch.Tensor,
    w_proj_v: torch.Tensor,
    w_proj_g: torch.Tensor,
    w_proj_o: torch.Tensor,
    b_proj_o: Optional[torch.Tensor],
    w_proj_z: Optional[torch.Tensor],
    b_proj_z: Optional[torch.Tensor],
    w_ln_z: Optional[torch.Tensor],
    b_ln_z: Optional[torch.Tensor],
    inf: float = 1e6,
    eps: Optional[float] = 1e-5,
    attn_scale: Optional[float] = None,
    return_z_proj: bool = False,
    is_cached_z_proj: bool = False,
    multiplicity: int = 1,
    *,
    b_proj_k: Optional[torch.Tensor] = None,
    b_proj_v: Optional[torch.Tensor] = None,
    w_ln_q: Optional[torch.Tensor] = None,
    b_ln_q: Optional[torch.Tensor] = None,
    w_ln_k: Optional[torch.Tensor] = None,
    b_ln_k: Optional[torch.Tensor] = None,
    b_proj_g: Optional[torch.Tensor] = None,
    w_proj_qkv: Optional[torch.Tensor] = None,
    b_proj_qkv: Optional[torch.Tensor] = None,
    norm_kind: str = "layer_norm",
) -> tuple[torch.Tensor, Optional[torch.Tensor]]:
    """Eager PyTorch reference taking the ``single_repr``.

    Normalization -> q/k/v projections -> pair bias -> attention -> gate -> out proj.
    q, k, v are all projected from the same normalized single representation; the
    gate is computed from that same normalized representation (not a separate ``s``).
    """
    input_dtype = single_repr.dtype
    BM, N, single_dim = single_repr.shape

    # a missing mask means all positions are valid
    if mask is None:
        mask = single_repr.new_ones((BM, N))

    normalized_single_repr, q, k, v = _prepare_attention_inputs(
        single_repr,
        num_heads,
        w_ln_a,
        b_ln_a,
        w_proj_q,
        b_proj_q,
        w_proj_k,
        w_proj_v,
        eps,
        b_proj_k=b_proj_k,
        b_proj_v=b_proj_v,
        w_ln_q=w_ln_q,
        b_ln_q=b_ln_q,
        w_ln_k=w_ln_k,
        b_ln_k=b_ln_k,
        w_proj_qkv=w_proj_qkv,
        b_proj_qkv=b_proj_qkv,
        norm_kind=norm_kind,
    )
    head_dim = q.shape[-1]

    bias, z_proj = _pair_repr_to_attention_bias_torch(
        pair_repr,
        mask,
        w_proj_z,
        b_proj_z,
        w_ln_z,
        b_ln_z,
        num_heads=num_heads,
        multiplicity=multiplicity,
        eps=eps,
        inf=inf,
        return_z_proj=return_z_proj,
        is_cached_z_proj=is_cached_z_proj,
        norm_kind=norm_kind,
    )

    # Explicit attention preserves all gradient paths; inference keeps fused SDPA.
    needs_gradient = torch.is_grad_enabled() and any(
        tensor.requires_grad for tensor in (q, k, v, bias)
    )
    if needs_gradient:
        out = _explicit_attention_with_bias(q, k, v, bias, attn_scale)
    else:
        out = torch.nn.functional.scaled_dot_product_attention(
            q.contiguous(),
            k.contiguous(),
            v.contiguous(),
            attn_mask=maybe_to(bias, q.dtype).contiguous(),
            scale=attn_scale,
        )
    # [B*M, H, N, DH] -> [B*M, N, H*DH]: heads merge into one channel axis per
    # token for the output projection.
    out = out.transpose(1, 2).reshape(BM, N, num_heads * head_dim)

    # gate with sigmoid(Linear(normalized_single_repr)), then output projection
    g = torch.sigmoid(
        torch.nn.functional.linear(
            normalized_single_repr,
            maybe_to(w_proj_g, input_dtype),
            bias=maybe_to(b_proj_g, input_dtype),
        )
    )
    out = g * out
    o = torch.nn.functional.linear(
        out, maybe_to(w_proj_o, input_dtype), bias=maybe_to(b_proj_o, input_dtype)
    )
    o = o.to(input_dtype)
    z_proj = z_proj.to(input_dtype) if z_proj is not None else None
    # CUDA autocast keeps some native operations in FP32. Preserve the public
    # fallback contract by returning the active autocast dtype directly here.
    if torch.is_autocast_enabled("cuda") and input_dtype != torch.float64:
        autocast_dtype = torch.get_autocast_dtype("cuda")
        o = maybe_to(o, autocast_dtype)
        z_proj = maybe_to(z_proj, autocast_dtype)
    return o, z_proj
