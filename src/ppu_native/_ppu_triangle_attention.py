# SPDX-License-Identifier: Apache-2.0
"""PPU-ZW810E Triangle Attention forward/backward implementation for cuequivariance_ops_torch._ext.

Dispatches forward to PPU-ZW810E TensorCore Triton Flash Triangle Attention when
available (either via `c3d_ppu_ops` or bundled Triton), with an exact chunked
PyTorch TensorCore fallback for all dtypes (bf16/fp16/fp32/fp64) and backward.
"""
from __future__ import annotations

import math
from typing import Optional

import torch

try:
    from ._ppu_tri_attn_triton import triangle_attention as _ppu_triton_tri_attn
except Exception:
    try:
        from c3d_ppu_ops import triangle_attention as _ppu_triton_tri_attn
    except Exception:
        _ppu_triton_tri_attn = None


def _build_mask_term(
    mask: Optional[torch.Tensor],
    actual_s_kv: Optional[torch.Tensor],
    B: int,
    N: int,
    S_kv: int,
    dtype: torch.dtype,
    device: torch.device,
) -> Optional[torch.Tensor]:
    if mask is None and actual_s_kv is not None:
        k_idx = torch.arange(S_kv, device=device, dtype=actual_s_kv.dtype)
        lens = actual_s_kv.to(device=device).reshape(B, N)
        mask = (k_idx[None, None, :] < lens[..., None]).reshape(B, N, 1, 1, S_kv)
    if mask is None:
        return None
    m_bool = mask.to(dtype=torch.bool, device=device)
    if m_bool.ndim == 3:
        m_bool = m_bool.reshape(B, N, 1, 1, S_kv)
    mask_inf = 6e4 if dtype == torch.float16 else 1e9
    return (-mask_inf) * (~m_bool).to(dtype=torch.float32)


def _chunk_n(B: int, N: int, H: int, S_qo: int, S_kv: int) -> int:
    # Keep per-chunk attention score tensor <= ~128 MiB in fp32
    per_n = max(1, B * H * S_qo * S_kv * 4)
    budget = 128 * 1024 * 1024
    return max(1, min(N, budget // per_n))


def triangle_attention(
    o: torch.Tensor,
    softmax_lse: torch.Tensor,
    softmax_max: torch.Tensor,
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    mask: Optional[torch.Tensor],
    actual_s_kv: Optional[torch.Tensor],
    bias: torch.Tensor,
    scale: Optional[float],
    use_tf32: bool,
    device_cc,
    stream_id: int,
    fast: bool = False,
) -> None:
    del device_cc, stream_id, fast
    B, N, H, S_qo, D = q.shape
    S_kv = k.shape[3]
    if scale is None:
        scale = 1.0 / math.sqrt(D)

    if S_kv == 0:
        o.zero_()
        softmax_lse.zero_()
        softmax_max.zero_()
        return

    # Fast path: bundled PPU-ZW810E TensorCore Triton Flash Triangle Attention
    if (
        _ppu_triton_tri_attn is not None
        and q.is_cuda
        and q.dtype in (torch.bfloat16, torch.float16, torch.float32)
        and D <= 128
        and S_qo >= 16
        and S_kv >= 16
    ):
        triton_mask = mask
        if triton_mask is None and actual_s_kv is not None:
            k_idx = torch.arange(S_kv, device=q.device, dtype=actual_s_kv.dtype)
            lens = actual_s_kv.to(device=q.device).reshape(B, N)
            triton_mask = (k_idx[None, None, :] < lens[..., None]).reshape(B, N, 1, 1, S_kv)
        prec = None
        if q.dtype == torch.float32:
            prec = None if use_tf32 else "ieee"
        try:
            out_t, lse_t, max_t = _ppu_triton_tri_attn(
                q,
                k,
                v,
                bias,
                mask=triton_mask,
                scale=float(scale),
                return_aux=True,
                precision=prec,
            )
            o.copy_(out_t)
            softmax_lse.copy_(lse_t)
            softmax_max.copy_(max_t)
            if actual_s_kv is not None:
                zero_invalid_triangle_attention_rows(
                    o, softmax_lse, softmax_max, actual_s_kv, 0
                )
            return
        except Exception:
            pass

    # Exact chunked PyTorch TensorCore path (works for all shapes/dtypes/masks on PPU)
    math_dtype = torch.float64 if q.dtype == torch.float64 else torch.float32
    mask_term = _build_mask_term(mask, actual_s_kv, B, N, S_kv, q.dtype, q.device)
    if mask_term is not None and math_dtype == torch.float64:
        mask_term = mask_term.to(torch.float64)
    bias_m = bias.to(dtype=math_dtype)

    step = _chunk_n(B, N, H, S_qo, S_kv)
    for n0 in range(0, N, step):
        n1 = min(N, n0 + step)
        qc = q[:, n0:n1].to(dtype=math_dtype) * float(scale)
        kc = k[:, n0:n1].to(dtype=math_dtype)
        vc = v[:, n0:n1].to(dtype=math_dtype)
        scores = torch.matmul(qc, kc.transpose(-2, -1)) + bias_m
        if mask_term is not None:
            scores = scores + mask_term[:, n0:n1]
        m_val = scores.max(dim=-1).values
        lse_val = torch.logsumexp(scores, dim=-1)
        probs = torch.softmax(scores, dim=-1)
        out_c = torch.matmul(probs, vc)
        o[:, n0:n1].copy_(out_c.to(dtype=o.dtype))
        softmax_max[:, n0:n1].copy_(m_val.to(dtype=softmax_max.dtype))
        softmax_lse[:, n0:n1].copy_(lse_val.to(dtype=softmax_lse.dtype))

    if actual_s_kv is not None:
        zero_invalid_triangle_attention_rows(o, softmax_lse, softmax_max, actual_s_kv, 0)


def triangle_attention_bwd(
    d_q: torch.Tensor,
    d_k: torch.Tensor,
    d_v: torch.Tensor,
    d_tb: torch.Tensor,
    d_o_dot: torch.Tensor,
    dq_fp32_buf: Optional[torch.Tensor],
    d_tb_fp32_buf: Optional[torch.Tensor],
    d_o: torch.Tensor,
    o: torch.Tensor,
    lse: torch.Tensor,
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    mask: Optional[torch.Tensor],
    actual_s_kv: Optional[torch.Tensor],
    bias: torch.Tensor,
    scale: Optional[float],
    use_tf32: bool,
    device_cc,
    stream_id: int,
) -> None:
    del dq_fp32_buf, d_tb_fp32_buf, lse, use_tf32, device_cc, stream_id
    B, N, H, S_qo, D = q.shape
    S_kv = k.shape[3]
    if scale is None:
        scale = 1.0 / math.sqrt(D)

    if S_kv == 0:
        d_q.zero_()
        d_k.zero_()
        d_v.zero_()
        d_tb.zero_()
        d_o_dot.zero_()
        return

    math_dtype = torch.float64 if q.dtype == torch.float64 else torch.float32
    mask_term = _build_mask_term(mask, actual_s_kv, B, N, S_kv, q.dtype, q.device)
    if mask_term is not None and math_dtype == torch.float64:
        mask_term = mask_term.to(torch.float64)
    bias_m = bias.to(dtype=math_dtype)
    d_tb_acc = torch.zeros_like(bias_m)

    valid_rows = None
    if actual_s_kv is not None:
        valid_rows = (actual_s_kv.to(device=q.device) > 0).reshape(B, N, 1, 1, 1)

    step = _chunk_n(B, N, H, S_qo, S_kv)
    for n0 in range(0, N, step):
        n1 = min(N, n0 + step)
        qc = q[:, n0:n1].to(dtype=math_dtype)
        kc = k[:, n0:n1].to(dtype=math_dtype)
        vc = v[:, n0:n1].to(dtype=math_dtype)
        doc = d_o[:, n0:n1].to(dtype=math_dtype)
        oc = o[:, n0:n1].to(dtype=math_dtype)

        if valid_rows is not None:
            doc = doc * valid_rows[:, n0:n1].to(dtype=math_dtype)

        scores = torch.matmul(qc * float(scale), kc.transpose(-2, -1)) + bias_m
        if mask_term is not None:
            scores = scores + mask_term[:, n0:n1]
        probs = torch.softmax(scores, dim=-1)

        dv_c = torch.matmul(probs.transpose(-2, -1), doc)
        dp = torch.matmul(doc, vc.transpose(-2, -1))
        delta = (doc * oc).sum(dim=-1, keepdim=True)
        d_o_dot[:, n0:n1].copy_(delta.squeeze(-1).to(dtype=d_o_dot.dtype))

        ds = probs * (dp - delta)
        d_tb_acc.add_(ds.sum(dim=1, keepdim=True))
        dq_c = torch.matmul(ds, kc) * float(scale)
        dk_c = torch.matmul(ds.transpose(-2, -1), qc) * float(scale)

        d_q[:, n0:n1].copy_(dq_c.to(dtype=d_q.dtype))
        d_k[:, n0:n1].copy_(dk_c.to(dtype=d_k.dtype))
        d_v[:, n0:n1].copy_(dv_c.to(dtype=d_v.dtype))

    d_tb.copy_(d_tb_acc.to(dtype=d_tb.dtype))


def zero_invalid_triangle_attention_rows(
    o: torch.Tensor,
    softmax_lse: torch.Tensor,
    softmax_max: torch.Tensor,
    actual_s_kv: torch.Tensor,
    stream_id: int = 0,
) -> None:
    del stream_id
    B, N = o.shape[0], o.shape[1]
    valid = (actual_s_kv.to(device=o.device) > 0).reshape(B, N, 1, 1, 1)
    o.mul_(valid.to(dtype=o.dtype))
    valid_aux = valid.reshape(B, N, 1, 1)
    softmax_lse.mul_(valid_aux.to(dtype=softmax_lse.dtype))
    softmax_max.mul_(valid_aux.to(dtype=softmax_max.dtype))
