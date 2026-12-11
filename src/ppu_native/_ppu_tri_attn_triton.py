"""High-throughput BF16/FP16/TF32 TensorCore Autotuned Triton Flash Triangle Attention for PPU-ZW810E.

Key PPU-ZW810E hardware optimizations (64 SMs, 256 KB smem/SM, 132 TFLOPS BF16 TC):
1. Shared pair-bias reuse via ROW_GROUP (1/2/4 N-rows per CTA) + N-fastest grid swizzle
   `(cdiv(N, ROW_GROUP), cdiv(Q, BLOCK_Q), B*H)` so all active SMs broadcast the same
   `(b, h, q_tile)` pair-bias strip from L2 and each CTA loads `B_qk` ONCE across multiple N-rows.
2. Coalesced `[BLOCK_K, BLOCK_D]` K loads + `tl.trans(k)` for 128-bit vectorized HBM reads.
3. BF16/FP16 TensorCore `tl.dot(..., out_dtype=tl.float32)` + `tl.math.exp2` (pre-scaled by
   `scale * log2(e)`) + online FP32 softmax accumulation.
4. Zero unnecessary `.contiguous()` copies — reads arbitrary Q/K/V/B/M strides directly,
   copying only if the innermost stride != 1 where 128-bit vector loads stall.
5. Power-of-2 bucketed `@triton.autotune` keys so arbitrary protein lengths share tuned configs
   without re-tuning every residue length.
6. `precision="ieee"` exact FP32 non-TF32 fallback preserved for numerical parity validation.
"""
from __future__ import annotations

import math
from typing import Optional, Tuple

import torch
import torch.nn.functional as F
import triton
import triton.language as tl

import contextlib

_DUMMY_TENSOR_CACHE: dict[int, tuple[torch.Tensor, torch.Tensor]] = {}


def get_dummy_tensors(device: torch.device) -> tuple[torch.Tensor, torch.Tensor]:
    idx = device.index if device.index is not None else torch.cuda.current_device()
    pair = _DUMMY_TENSOR_CACHE.get(idx)
    if pair is None:
        pair = (
            torch.empty(1, dtype=torch.int8, device=device),
            torch.empty(1, dtype=torch.float32, device=device),
        )
        _DUMMY_TENSOR_CACHE[idx] = pair
    return pair


def sdpa_flash_context():
    try:
        from torch.nn.attention import SDPBackend, sdpa_kernel
        return sdpa_kernel(
            [SDPBackend.FLASH_ATTENTION, SDPBackend.EFFICIENT_ATTENTION, SDPBackend.MATH]
        )
    except Exception:
        return contextlib.nullcontext()

_LOG2E = 1.4426950408889634
_LN2 = 0.6931471805599453
# Fast-path config cache populated on first autotune call per shape bucket so hot calls
# invoke `kernel.fn[grid](...)` directly without Triton's 45-arg autotune Python wrapper overhead.
_AUTOTUNE_FAST_CACHE: dict[tuple, tuple[int, int, int, int]] = {}


def _get_autotune_configs_g1():
    return [
        triton.Config({"BLOCK_Q": 32, "BLOCK_K": 32}, num_warps=2, num_stages=2),
        triton.Config({"BLOCK_Q": 64, "BLOCK_K": 32}, num_warps=2, num_stages=3),
        triton.Config({"BLOCK_Q": 64, "BLOCK_K": 32}, num_warps=2, num_stages=4),
        triton.Config({"BLOCK_Q": 64, "BLOCK_K": 32}, num_warps=4, num_stages=3),
        triton.Config({"BLOCK_Q": 64, "BLOCK_K": 64}, num_warps=4, num_stages=2),
        triton.Config({"BLOCK_Q": 128, "BLOCK_K": 32}, num_warps=4, num_stages=3),
        triton.Config({"BLOCK_Q": 128, "BLOCK_K": 64}, num_warps=4, num_stages=2),
        triton.Config({"BLOCK_Q": 128, "BLOCK_K": 64}, num_warps=4, num_stages=3),
    ]


def _get_autotune_configs_g2():
    return [
        triton.Config({"BLOCK_Q": 32, "BLOCK_K": 32}, num_warps=2, num_stages=2),
        triton.Config({"BLOCK_Q": 64, "BLOCK_K": 32}, num_warps=2, num_stages=2),
        triton.Config({"BLOCK_Q": 64, "BLOCK_K": 32}, num_warps=2, num_stages=3),
        triton.Config({"BLOCK_Q": 64, "BLOCK_K": 32}, num_warps=4, num_stages=3),
        triton.Config({"BLOCK_Q": 64, "BLOCK_K": 64}, num_warps=4, num_stages=2),
        triton.Config({"BLOCK_Q": 128, "BLOCK_K": 32}, num_warps=4, num_stages=3),
        triton.Config({"BLOCK_Q": 128, "BLOCK_K": 64}, num_warps=4, num_stages=3),
    ]


def _get_autotune_configs_g4():
    return [
        triton.Config({"BLOCK_Q": 32, "BLOCK_K": 32}, num_warps=4, num_stages=2),
        triton.Config({"BLOCK_Q": 32, "BLOCK_K": 64}, num_warps=4, num_stages=2),
        triton.Config({"BLOCK_Q": 32, "BLOCK_K": 64}, num_warps=8, num_stages=2),
        triton.Config({"BLOCK_Q": 64, "BLOCK_K": 32}, num_warps=4, num_stages=2),
        triton.Config({"BLOCK_Q": 64, "BLOCK_K": 32}, num_warps=8, num_stages=2),
        triton.Config({"BLOCK_Q": 64, "BLOCK_K": 64}, num_warps=8, num_stages=2),
        triton.Config({"BLOCK_Q": 32, "BLOCK_K": 32}, num_warps=4, num_stages=3),
    ]


@triton.autotune(
    configs=_get_autotune_configs_g1(),
    key=["Q_bucket", "K_bucket", "BLOCK_D", "HAS_MASK", "COMPUTE_KIND"],
)
@triton.jit
def _tri_attn_fwd_g1_kernel(
    Q_ptr,
    K_ptr,
    V_ptr,
    B_ptr,
    M_ptr,
    Out_ptr,
    Lse_ptr,
    Max_ptr,
    stride_qb,
    stride_qn,
    stride_qh,
    stride_qq,
    stride_qd,
    stride_kb,
    stride_kn,
    stride_kh,
    stride_kk,
    stride_kd,
    stride_vb,
    stride_vn,
    stride_vh,
    stride_vk,
    stride_vd,
    stride_bb,
    stride_bh,
    stride_bq,
    stride_bk,
    stride_mb,
    stride_mn,
    stride_mk,
    stride_ob,
    stride_on,
    stride_oh,
    stride_oq,
    stride_od,
    stride_ab,
    stride_an,
    stride_ah,
    stride_aq,
    N_rows,
    H_heads,
    Q_len,
    K_len,
    D_head,
    Q_bucket,
    K_bucket,
    scale_log2,
    HAS_MASK: tl.constexpr,
    RETURN_AUX: tl.constexpr,
    EVEN_D: tl.constexpr,
    COMPUTE_KIND: tl.constexpr,  # 0=bf16, 1=fp16, 2=tf32
    BLOCK_Q: tl.constexpr,
    BLOCK_K: tl.constexpr,
    BLOCK_D: tl.constexpr,
):
    # Grid: (N_rows, cdiv(Q_len, BLOCK_Q), B * H) -> N varies fastest for L2 bias broadcast
    n = tl.program_id(0)
    pid_q = tl.program_id(1)
    pid_bh = tl.program_id(2)

    h = pid_bh % H_heads
    b = pid_bh // H_heads

    offs_q = pid_q * BLOCK_Q + tl.arange(0, BLOCK_Q)
    offs_d = tl.arange(0, BLOCK_D)
    q_mask = offs_q < Q_len
    if not EVEN_D:
        d_mask = offs_d < D_head

    q_base = Q_ptr + b * stride_qb + n * stride_qn + h * stride_qh
    k_base = K_ptr + b * stride_kb + n * stride_kn + h * stride_kh
    v_base = V_ptr + b * stride_vb + n * stride_vn + h * stride_vh
    b_base = B_ptr + b * stride_bb + h * stride_bh

    q_ptrs = q_base + offs_q[:, None] * stride_qq + offs_d[None, :] * stride_qd
    if EVEN_D:
        q = tl.load(q_ptrs, mask=q_mask[:, None], other=0.0)
    else:
        q = tl.load(q_ptrs, mask=q_mask[:, None] & d_mask[None, :], other=0.0)

    q_scaled = q.to(tl.float32) * scale_log2
    if COMPUTE_KIND == 0:
        q_dot = q_scaled.to(tl.bfloat16)
    elif COMPUTE_KIND == 1:
        q_dot = q_scaled.to(tl.float16)
    else:
        q_dot = q_scaled

    m_i = tl.full([BLOCK_Q], -1.0e30, dtype=tl.float32)
    l_i = tl.zeros([BLOCK_Q], dtype=tl.float32)
    acc = tl.zeros([BLOCK_Q, BLOCK_D], dtype=tl.float32)

    LOG2E: tl.constexpr = 1.4426950408889634
    LN2: tl.constexpr = 0.6931471805599453
    offs_k_init = tl.arange(0, BLOCK_K)
    k_full = (K_len // BLOCK_K) * BLOCK_K

    for k_start in range(0, K_len, BLOCK_K):
        offs_k = k_start + offs_k_init
        is_tail = k_start >= k_full
        k_mask = offs_k < K_len

        # Coalesced [BLOCK_K, BLOCK_D] load + in-register transpose
        k_ptrs = k_base + offs_k[:, None] * stride_kk + offs_d[None, :] * stride_kd
        if EVEN_D:
            k_tile = tl.load(k_ptrs, mask=k_mask[:, None], other=0.0)
        else:
            k_tile = tl.load(k_ptrs, mask=k_mask[:, None] & d_mask[None, :], other=0.0)

        if COMPUTE_KIND == 0:
            k_dot = k_tile.to(tl.bfloat16)
        elif COMPUTE_KIND == 1:
            k_dot = k_tile.to(tl.float16)
        else:
            k_dot = k_tile.to(tl.float32)

        b_ptrs = b_base + offs_q[:, None] * stride_bq + offs_k[None, :] * stride_bk
        bias = tl.load(b_ptrs, mask=q_mask[:, None] & k_mask[None, :], other=0.0).to(tl.float32)
        bias_log2 = bias * LOG2E

        if COMPUTE_KIND == 2:
            qk = tl.dot(q_dot, tl.trans(k_dot), allow_tf32=True) + bias_log2
        else:
            qk = tl.dot(q_dot, tl.trans(k_dot), out_dtype=tl.float32) + bias_log2

        if HAS_MASK:
            m_ptrs = M_ptr + b * stride_mb + n * stride_mn + offs_k * stride_mk
            keep = tl.load(m_ptrs, mask=k_mask, other=0)
            qk = tl.where(keep[None, :] != 0, qk, -1.0e9 * LOG2E)

        if is_tail:
            qk = tl.where(k_mask[None, :], qk, -float("inf"))

        m_ij = tl.max(qk, axis=1)
        m_new = tl.maximum(m_i, m_ij)
        alpha = tl.math.exp2(m_i - m_new)
        p = tl.math.exp2(qk - m_new[:, None])
        l_i = l_i * alpha + tl.sum(p, axis=1)

        v_ptrs = v_base + offs_k[:, None] * stride_vk + offs_d[None, :] * stride_vd
        if EVEN_D:
            v_tile = tl.load(v_ptrs, mask=k_mask[:, None], other=0.0)
        else:
            v_tile = tl.load(v_ptrs, mask=k_mask[:, None] & d_mask[None, :], other=0.0)

        acc = acc * alpha[:, None]
        if COMPUTE_KIND == 0:
            acc = tl.dot(p.to(tl.bfloat16), v_tile.to(tl.bfloat16), acc=acc, out_dtype=tl.float32)
        elif COMPUTE_KIND == 1:
            acc = tl.dot(p.to(tl.float16), v_tile.to(tl.float16), acc=acc, out_dtype=tl.float32)
        else:
            acc = acc + tl.dot(p, v_tile.to(tl.float32), allow_tf32=True)
        m_i = m_new

    inv_l = 1.0 / tl.where(l_i > 0.0, l_i, 1.0)
    out = acc * inv_l[:, None]
    o_ptrs = (
        Out_ptr
        + b * stride_ob
        + n * stride_on
        + h * stride_oh
        + offs_q[:, None] * stride_oq
        + offs_d[None, :] * stride_od
    )
    if EVEN_D:
        tl.store(o_ptrs, out.to(Out_ptr.dtype.element_ty), mask=q_mask[:, None])
    else:
        tl.store(o_ptrs, out.to(Out_ptr.dtype.element_ty), mask=q_mask[:, None] & d_mask[None, :])

    if RETURN_AUX:
        m_nat = m_i * LN2
        lse = m_nat + tl.log(tl.where(l_i > 0.0, l_i, 1.0))
        aux_base = b * stride_ab + n * stride_an + h * stride_ah
        tl.store(Lse_ptr + aux_base + offs_q * stride_aq, lse, mask=q_mask)
        tl.store(Max_ptr + aux_base + offs_q * stride_aq, m_nat, mask=q_mask)


@triton.autotune(
    configs=_get_autotune_configs_g2(),
    key=["Q_bucket", "K_bucket", "BLOCK_D", "HAS_MASK", "COMPUTE_KIND"],
)
@triton.jit
def _tri_attn_fwd_g2_kernel(
    Q_ptr,
    K_ptr,
    V_ptr,
    B_ptr,
    M_ptr,
    Out_ptr,
    Lse_ptr,
    Max_ptr,
    stride_qb,
    stride_qn,
    stride_qh,
    stride_qq,
    stride_qd,
    stride_kb,
    stride_kn,
    stride_kh,
    stride_kk,
    stride_kd,
    stride_vb,
    stride_vn,
    stride_vh,
    stride_vk,
    stride_vd,
    stride_bb,
    stride_bh,
    stride_bq,
    stride_bk,
    stride_mb,
    stride_mn,
    stride_mk,
    stride_ob,
    stride_on,
    stride_oh,
    stride_oq,
    stride_od,
    stride_ab,
    stride_an,
    stride_ah,
    stride_aq,
    N_rows,
    H_heads,
    Q_len,
    K_len,
    D_head,
    Q_bucket,
    K_bucket,
    scale_log2,
    HAS_MASK: tl.constexpr,
    RETURN_AUX: tl.constexpr,
    EVEN_D: tl.constexpr,
    COMPUTE_KIND: tl.constexpr,  # 0=bf16, 1=fp16, 2=tf32
    BLOCK_Q: tl.constexpr,
    BLOCK_K: tl.constexpr,
    BLOCK_D: tl.constexpr,
):
    """2 N-rows per CTA sharing 1 pair-bias tile load from HBM/L2."""
    pid_ng = tl.program_id(0)
    pid_q = tl.program_id(1)
    pid_bh = tl.program_id(2)

    h = pid_bh % H_heads
    b = pid_bh // H_heads

    n0 = pid_ng * 2
    n1_raw = n0 + 1
    valid1 = n1_raw < N_rows
    n1 = tl.minimum(n1_raw, N_rows - 1)

    offs_q = pid_q * BLOCK_Q + tl.arange(0, BLOCK_Q)
    offs_d = tl.arange(0, BLOCK_D)
    q_mask = offs_q < Q_len
    if not EVEN_D:
        d_mask = offs_d < D_head

    q_bh = Q_ptr + b * stride_qb + h * stride_qh
    k_bh = K_ptr + b * stride_kb + h * stride_kh
    v_bh = V_ptr + b * stride_vb + h * stride_vh
    b_base = B_ptr + b * stride_bb + h * stride_bh

    q_off = offs_q[:, None] * stride_qq + offs_d[None, :] * stride_qd
    if EVEN_D:
        q0 = tl.load(q_bh + n0 * stride_qn + q_off, mask=q_mask[:, None], other=0.0)
        q1 = tl.load(q_bh + n1 * stride_qn + q_off, mask=q_mask[:, None], other=0.0)
    else:
        qd_mask = q_mask[:, None] & d_mask[None, :]
        q0 = tl.load(q_bh + n0 * stride_qn + q_off, mask=qd_mask, other=0.0)
        q1 = tl.load(q_bh + n1 * stride_qn + q_off, mask=qd_mask, other=0.0)

    q0_s = q0.to(tl.float32) * scale_log2
    q1_s = q1.to(tl.float32) * scale_log2
    if COMPUTE_KIND == 0:
        q0_d = q0_s.to(tl.bfloat16)
        q1_d = q1_s.to(tl.bfloat16)
    elif COMPUTE_KIND == 1:
        q0_d = q0_s.to(tl.float16)
        q1_d = q1_s.to(tl.float16)
    else:
        q0_d = q0_s
        q1_d = q1_s

    m0 = tl.full([BLOCK_Q], -1.0e30, dtype=tl.float32)
    l0 = tl.zeros([BLOCK_Q], dtype=tl.float32)
    acc0 = tl.zeros([BLOCK_Q, BLOCK_D], dtype=tl.float32)

    m1 = tl.full([BLOCK_Q], -1.0e30, dtype=tl.float32)
    l1 = tl.zeros([BLOCK_Q], dtype=tl.float32)
    acc1 = tl.zeros([BLOCK_Q, BLOCK_D], dtype=tl.float32)

    LOG2E: tl.constexpr = 1.4426950408889634
    LN2: tl.constexpr = 0.6931471805599453
    MASK_NEG: tl.constexpr = -1.0e9 * 1.4426950408889634
    offs_k_init = tl.arange(0, BLOCK_K)
    k_full = (K_len // BLOCK_K) * BLOCK_K

    for k_start in range(0, K_len, BLOCK_K):
        offs_k = k_start + offs_k_init
        is_tail = k_start >= k_full
        k_mask = offs_k < K_len

        # Load shared pair bias ONCE for both rows n0 and n1
        b_ptrs = b_base + offs_q[:, None] * stride_bq + offs_k[None, :] * stride_bk
        bias_log2 = (
            tl.load(b_ptrs, mask=q_mask[:, None] & k_mask[None, :], other=0.0).to(tl.float32)
            * LOG2E
        )

        k_off = offs_k[:, None] * stride_kk + offs_d[None, :] * stride_kd
        v_off = offs_k[:, None] * stride_vk + offs_d[None, :] * stride_vd

        # --- Row 0 ---
        if EVEN_D:
            k0 = tl.load(k_bh + n0 * stride_kn + k_off, mask=k_mask[:, None], other=0.0)
        else:
            k0 = tl.load(k_bh + n0 * stride_kn + k_off, mask=k_mask[:, None] & d_mask[None, :], other=0.0)
        if COMPUTE_KIND == 0:
            qk0 = tl.dot(q0_d, tl.trans(k0.to(tl.bfloat16)), out_dtype=tl.float32) + bias_log2
        elif COMPUTE_KIND == 1:
            qk0 = tl.dot(q0_d, tl.trans(k0.to(tl.float16)), out_dtype=tl.float32) + bias_log2
        else:
            qk0 = tl.dot(q0_d, tl.trans(k0.to(tl.float32)), allow_tf32=True) + bias_log2

        if HAS_MASK:
            keep0 = tl.load(M_ptr + b * stride_mb + n0 * stride_mn + offs_k * stride_mk, mask=k_mask, other=0)
            qk0 = tl.where(keep0[None, :] != 0, qk0, MASK_NEG)
        if is_tail:
            qk0 = tl.where(k_mask[None, :], qk0, -float("inf"))

        m0_new = tl.maximum(m0, tl.max(qk0, axis=1))
        a0 = tl.math.exp2(m0 - m0_new)
        p0 = tl.math.exp2(qk0 - m0_new[:, None])
        l0 = l0 * a0 + tl.sum(p0, axis=1)
        if EVEN_D:
            v0 = tl.load(v_bh + n0 * stride_vn + v_off, mask=k_mask[:, None], other=0.0)
        else:
            v0 = tl.load(v_bh + n0 * stride_vn + v_off, mask=k_mask[:, None] & d_mask[None, :], other=0.0)
        acc0 = acc0 * a0[:, None]
        if COMPUTE_KIND == 0:
            acc0 = tl.dot(p0.to(tl.bfloat16), v0.to(tl.bfloat16), acc=acc0, out_dtype=tl.float32)
        elif COMPUTE_KIND == 1:
            acc0 = tl.dot(p0.to(tl.float16), v0.to(tl.float16), acc=acc0, out_dtype=tl.float32)
        else:
            acc0 = acc0 + tl.dot(p0, v0.to(tl.float32), allow_tf32=True)
        m0 = m0_new

        # --- Row 1 ---
        if EVEN_D:
            k1 = tl.load(k_bh + n1 * stride_kn + k_off, mask=k_mask[:, None], other=0.0)
        else:
            k1 = tl.load(k_bh + n1 * stride_kn + k_off, mask=k_mask[:, None] & d_mask[None, :], other=0.0)
        if COMPUTE_KIND == 0:
            qk1 = tl.dot(q1_d, tl.trans(k1.to(tl.bfloat16)), out_dtype=tl.float32) + bias_log2
        elif COMPUTE_KIND == 1:
            qk1 = tl.dot(q1_d, tl.trans(k1.to(tl.float16)), out_dtype=tl.float32) + bias_log2
        else:
            qk1 = tl.dot(q1_d, tl.trans(k1.to(tl.float32)), allow_tf32=True) + bias_log2

        if HAS_MASK:
            keep1 = tl.load(M_ptr + b * stride_mb + n1 * stride_mn + offs_k * stride_mk, mask=k_mask, other=0)
            qk1 = tl.where(keep1[None, :] != 0, qk1, MASK_NEG)
        if is_tail:
            qk1 = tl.where(k_mask[None, :], qk1, -float("inf"))

        m1_new = tl.maximum(m1, tl.max(qk1, axis=1))
        a1 = tl.math.exp2(m1 - m1_new)
        p1 = tl.math.exp2(qk1 - m1_new[:, None])
        l1 = l1 * a1 + tl.sum(p1, axis=1)
        if EVEN_D:
            v1 = tl.load(v_bh + n1 * stride_vn + v_off, mask=k_mask[:, None], other=0.0)
        else:
            v1 = tl.load(v_bh + n1 * stride_vn + v_off, mask=k_mask[:, None] & d_mask[None, :], other=0.0)
        acc1 = acc1 * a1[:, None]
        if COMPUTE_KIND == 0:
            acc1 = tl.dot(p1.to(tl.bfloat16), v1.to(tl.bfloat16), acc=acc1, out_dtype=tl.float32)
        elif COMPUTE_KIND == 1:
            acc1 = tl.dot(p1.to(tl.float16), v1.to(tl.float16), acc=acc1, out_dtype=tl.float32)
        else:
            acc1 = acc1 + tl.dot(p1, v1.to(tl.float32), allow_tf32=True)
        m1 = m1_new

    o_bh = Out_ptr + b * stride_ob + h * stride_oh
    o_off = offs_q[:, None] * stride_oq + offs_d[None, :] * stride_od
    out0 = acc0 * (1.0 / tl.where(l0 > 0.0, l0, 1.0))[:, None]
    if EVEN_D:
        tl.store(o_bh + n0 * stride_on + o_off, out0.to(Out_ptr.dtype.element_ty), mask=q_mask[:, None])
    else:
        tl.store(o_bh + n0 * stride_on + o_off, out0.to(Out_ptr.dtype.element_ty), mask=q_mask[:, None] & d_mask[None, :])

    if valid1:
        out1 = acc1 * (1.0 / tl.where(l1 > 0.0, l1, 1.0))[:, None]
        if EVEN_D:
            tl.store(o_bh + n1 * stride_on + o_off, out1.to(Out_ptr.dtype.element_ty), mask=q_mask[:, None])
        else:
            tl.store(o_bh + n1 * stride_on + o_off, out1.to(Out_ptr.dtype.element_ty), mask=q_mask[:, None] & d_mask[None, :])

    if RETURN_AUX:
        aux_bh = b * stride_ab + h * stride_ah
        m0_nat = m0 * LN2
        tl.store(Lse_ptr + aux_bh + n0 * stride_an + offs_q * stride_aq, m0_nat + tl.log(tl.where(l0 > 0.0, l0, 1.0)), mask=q_mask)
        tl.store(Max_ptr + aux_bh + n0 * stride_an + offs_q * stride_aq, m0_nat, mask=q_mask)
        if valid1:
            m1_nat = m1 * LN2
            tl.store(Lse_ptr + aux_bh + n1 * stride_an + offs_q * stride_aq, m1_nat + tl.log(tl.where(l1 > 0.0, l1, 1.0)), mask=q_mask)
            tl.store(Max_ptr + aux_bh + n1 * stride_an + offs_q * stride_aq, m1_nat, mask=q_mask)


@triton.autotune(
    configs=_get_autotune_configs_g4(),
    key=["Q_bucket", "K_bucket", "BLOCK_D", "HAS_MASK", "COMPUTE_KIND"],
)
@triton.jit
def _tri_attn_fwd_g4_kernel(
    Q_ptr,
    K_ptr,
    V_ptr,
    B_ptr,
    M_ptr,
    Out_ptr,
    Lse_ptr,
    Max_ptr,
    stride_qb,
    stride_qn,
    stride_qh,
    stride_qq,
    stride_qd,
    stride_kb,
    stride_kn,
    stride_kh,
    stride_kk,
    stride_kd,
    stride_vb,
    stride_vn,
    stride_vh,
    stride_vk,
    stride_vd,
    stride_bb,
    stride_bh,
    stride_bq,
    stride_bk,
    stride_mb,
    stride_mn,
    stride_mk,
    stride_ob,
    stride_on,
    stride_oh,
    stride_oq,
    stride_od,
    stride_ab,
    stride_an,
    stride_ah,
    stride_aq,
    N_rows,
    H_heads,
    Q_len,
    K_len,
    D_head,
    Q_bucket,
    K_bucket,
    scale_log2,
    HAS_MASK: tl.constexpr,
    RETURN_AUX: tl.constexpr,
    EVEN_D: tl.constexpr,
    COMPUTE_KIND: tl.constexpr,  # 0=bf16, 1=fp16, 2=tf32
    BLOCK_Q: tl.constexpr,
    BLOCK_K: tl.constexpr,
    BLOCK_D: tl.constexpr,
):
    """4 N-rows per CTA sharing 1 pair-bias tile load from HBM/L2 (4x bias BW reduction)."""
    pid_ng = tl.program_id(0)
    pid_q = tl.program_id(1)
    pid_bh = tl.program_id(2)

    h = pid_bh % H_heads
    b = pid_bh // H_heads

    n0 = pid_ng * 4
    n1_raw = n0 + 1
    n2_raw = n0 + 2
    n3_raw = n0 + 3
    valid1 = n1_raw < N_rows
    valid2 = n2_raw < N_rows
    valid3 = n3_raw < N_rows
    n1 = tl.minimum(n1_raw, N_rows - 1)
    n2 = tl.minimum(n2_raw, N_rows - 1)
    n3 = tl.minimum(n3_raw, N_rows - 1)

    offs_q = pid_q * BLOCK_Q + tl.arange(0, BLOCK_Q)
    offs_d = tl.arange(0, BLOCK_D)
    q_mask = offs_q < Q_len
    if not EVEN_D:
        d_mask = offs_d < D_head

    q_bh = Q_ptr + b * stride_qb + h * stride_qh
    k_bh = K_ptr + b * stride_kb + h * stride_kh
    v_bh = V_ptr + b * stride_vb + h * stride_vh
    b_base = B_ptr + b * stride_bb + h * stride_bh

    q_off = offs_q[:, None] * stride_qq + offs_d[None, :] * stride_qd
    if EVEN_D:
        qm = q_mask[:, None]
    else:
        qm = q_mask[:, None] & d_mask[None, :]

    q0_s = tl.load(q_bh + n0 * stride_qn + q_off, mask=qm, other=0.0).to(tl.float32) * scale_log2
    q1_s = tl.load(q_bh + n1 * stride_qn + q_off, mask=qm, other=0.0).to(tl.float32) * scale_log2
    q2_s = tl.load(q_bh + n2 * stride_qn + q_off, mask=qm, other=0.0).to(tl.float32) * scale_log2
    q3_s = tl.load(q_bh + n3 * stride_qn + q_off, mask=qm, other=0.0).to(tl.float32) * scale_log2
    if COMPUTE_KIND == 0:
        q0_d, q1_d, q2_d, q3_d = q0_s.to(tl.bfloat16), q1_s.to(tl.bfloat16), q2_s.to(tl.bfloat16), q3_s.to(tl.bfloat16)
    elif COMPUTE_KIND == 1:
        q0_d, q1_d, q2_d, q3_d = q0_s.to(tl.float16), q1_s.to(tl.float16), q2_s.to(tl.float16), q3_s.to(tl.float16)
    else:
        q0_d, q1_d, q2_d, q3_d = q0_s, q1_s, q2_s, q3_s

    m0 = tl.full([BLOCK_Q], -1.0e30, dtype=tl.float32)
    l0 = tl.zeros([BLOCK_Q], dtype=tl.float32)
    acc0 = tl.zeros([BLOCK_Q, BLOCK_D], dtype=tl.float32)

    m1 = tl.full([BLOCK_Q], -1.0e30, dtype=tl.float32)
    l1 = tl.zeros([BLOCK_Q], dtype=tl.float32)
    acc1 = tl.zeros([BLOCK_Q, BLOCK_D], dtype=tl.float32)

    m2 = tl.full([BLOCK_Q], -1.0e30, dtype=tl.float32)
    l2 = tl.zeros([BLOCK_Q], dtype=tl.float32)
    acc2 = tl.zeros([BLOCK_Q, BLOCK_D], dtype=tl.float32)

    m3 = tl.full([BLOCK_Q], -1.0e30, dtype=tl.float32)
    l3 = tl.zeros([BLOCK_Q], dtype=tl.float32)
    acc3 = tl.zeros([BLOCK_Q, BLOCK_D], dtype=tl.float32)

    LOG2E: tl.constexpr = 1.4426950408889634
    LN2: tl.constexpr = 0.6931471805599453
    MASK_NEG: tl.constexpr = -1.0e9 * 1.4426950408889634
    offs_k_init = tl.arange(0, BLOCK_K)
    k_full = (K_len // BLOCK_K) * BLOCK_K

    for k_start in range(0, K_len, BLOCK_K):
        offs_k = k_start + offs_k_init
        is_tail = k_start >= k_full
        k_mask = offs_k < K_len
        if EVEN_D:
            km = k_mask[:, None]
        else:
            km = k_mask[:, None] & d_mask[None, :]

        # Load shared pair bias ONCE for all 4 rows
        b_ptrs = b_base + offs_q[:, None] * stride_bq + offs_k[None, :] * stride_bk
        bias_log2 = (
            tl.load(b_ptrs, mask=q_mask[:, None] & k_mask[None, :], other=0.0).to(tl.float32)
            * LOG2E
        )

        k_off = offs_k[:, None] * stride_kk + offs_d[None, :] * stride_kd
        v_off = offs_k[:, None] * stride_vk + offs_d[None, :] * stride_vd

        # --- Row 0 ---
        k0 = tl.load(k_bh + n0 * stride_kn + k_off, mask=km, other=0.0)
        if COMPUTE_KIND == 0:
            qk0 = tl.dot(q0_d, tl.trans(k0.to(tl.bfloat16)), out_dtype=tl.float32) + bias_log2
        elif COMPUTE_KIND == 1:
            qk0 = tl.dot(q0_d, tl.trans(k0.to(tl.float16)), out_dtype=tl.float32) + bias_log2
        else:
            qk0 = tl.dot(q0_d, tl.trans(k0.to(tl.float32)), allow_tf32=True) + bias_log2
        if HAS_MASK:
            keep0 = tl.load(M_ptr + b * stride_mb + n0 * stride_mn + offs_k * stride_mk, mask=k_mask, other=0)
            qk0 = tl.where(keep0[None, :] != 0, qk0, MASK_NEG)
        if is_tail:
            qk0 = tl.where(k_mask[None, :], qk0, -float("inf"))
        m0_new = tl.maximum(m0, tl.max(qk0, axis=1))
        a0 = tl.math.exp2(m0 - m0_new)
        p0 = tl.math.exp2(qk0 - m0_new[:, None])
        l0 = l0 * a0 + tl.sum(p0, axis=1)
        v0 = tl.load(v_bh + n0 * stride_vn + v_off, mask=km, other=0.0)
        acc0 = acc0 * a0[:, None]
        if COMPUTE_KIND == 0:
            acc0 = tl.dot(p0.to(tl.bfloat16), v0.to(tl.bfloat16), acc=acc0, out_dtype=tl.float32)
        elif COMPUTE_KIND == 1:
            acc0 = tl.dot(p0.to(tl.float16), v0.to(tl.float16), acc=acc0, out_dtype=tl.float32)
        else:
            acc0 = acc0 + tl.dot(p0, v0.to(tl.float32), allow_tf32=True)
        m0 = m0_new

        # --- Row 1 ---
        k1 = tl.load(k_bh + n1 * stride_kn + k_off, mask=km, other=0.0)
        if COMPUTE_KIND == 0:
            qk1 = tl.dot(q1_d, tl.trans(k1.to(tl.bfloat16)), out_dtype=tl.float32) + bias_log2
        elif COMPUTE_KIND == 1:
            qk1 = tl.dot(q1_d, tl.trans(k1.to(tl.float16)), out_dtype=tl.float32) + bias_log2
        else:
            qk1 = tl.dot(q1_d, tl.trans(k1.to(tl.float32)), allow_tf32=True) + bias_log2
        if HAS_MASK:
            keep1 = tl.load(M_ptr + b * stride_mb + n1 * stride_mn + offs_k * stride_mk, mask=k_mask, other=0)
            qk1 = tl.where(keep1[None, :] != 0, qk1, MASK_NEG)
        if is_tail:
            qk1 = tl.where(k_mask[None, :], qk1, -float("inf"))
        m1_new = tl.maximum(m1, tl.max(qk1, axis=1))
        a1 = tl.math.exp2(m1 - m1_new)
        p1 = tl.math.exp2(qk1 - m1_new[:, None])
        l1 = l1 * a1 + tl.sum(p1, axis=1)
        v1 = tl.load(v_bh + n1 * stride_vn + v_off, mask=km, other=0.0)
        acc1 = acc1 * a1[:, None]
        if COMPUTE_KIND == 0:
            acc1 = tl.dot(p1.to(tl.bfloat16), v1.to(tl.bfloat16), acc=acc1, out_dtype=tl.float32)
        elif COMPUTE_KIND == 1:
            acc1 = tl.dot(p1.to(tl.float16), v1.to(tl.float16), acc=acc1, out_dtype=tl.float32)
        else:
            acc1 = acc1 + tl.dot(p1, v1.to(tl.float32), allow_tf32=True)
        m1 = m1_new

        # --- Row 2 ---
        k2 = tl.load(k_bh + n2 * stride_kn + k_off, mask=km, other=0.0)
        if COMPUTE_KIND == 0:
            qk2 = tl.dot(q2_d, tl.trans(k2.to(tl.bfloat16)), out_dtype=tl.float32) + bias_log2
        elif COMPUTE_KIND == 1:
            qk2 = tl.dot(q2_d, tl.trans(k2.to(tl.float16)), out_dtype=tl.float32) + bias_log2
        else:
            qk2 = tl.dot(q2_d, tl.trans(k2.to(tl.float32)), allow_tf32=True) + bias_log2
        if HAS_MASK:
            keep2 = tl.load(M_ptr + b * stride_mb + n2 * stride_mn + offs_k * stride_mk, mask=k_mask, other=0)
            qk2 = tl.where(keep2[None, :] != 0, qk2, MASK_NEG)
        if is_tail:
            qk2 = tl.where(k_mask[None, :], qk2, -float("inf"))
        m2_new = tl.maximum(m2, tl.max(qk2, axis=1))
        a2 = tl.math.exp2(m2 - m2_new)
        p2 = tl.math.exp2(qk2 - m2_new[:, None])
        l2 = l2 * a2 + tl.sum(p2, axis=1)
        v2 = tl.load(v_bh + n2 * stride_vn + v_off, mask=km, other=0.0)
        acc2 = acc2 * a2[:, None]
        if COMPUTE_KIND == 0:
            acc2 = tl.dot(p2.to(tl.bfloat16), v2.to(tl.bfloat16), acc=acc2, out_dtype=tl.float32)
        elif COMPUTE_KIND == 1:
            acc2 = tl.dot(p2.to(tl.float16), v2.to(tl.float16), acc=acc2, out_dtype=tl.float32)
        else:
            acc2 = acc2 + tl.dot(p2, v2.to(tl.float32), allow_tf32=True)
        m2 = m2_new

        # --- Row 3 ---
        k3 = tl.load(k_bh + n3 * stride_kn + k_off, mask=km, other=0.0)
        if COMPUTE_KIND == 0:
            qk3 = tl.dot(q3_d, tl.trans(k3.to(tl.bfloat16)), out_dtype=tl.float32) + bias_log2
        elif COMPUTE_KIND == 1:
            qk3 = tl.dot(q3_d, tl.trans(k3.to(tl.float16)), out_dtype=tl.float32) + bias_log2
        else:
            qk3 = tl.dot(q3_d, tl.trans(k3.to(tl.float32)), allow_tf32=True) + bias_log2
        if HAS_MASK:
            keep3 = tl.load(M_ptr + b * stride_mb + n3 * stride_mn + offs_k * stride_mk, mask=k_mask, other=0)
            qk3 = tl.where(keep3[None, :] != 0, qk3, MASK_NEG)
        if is_tail:
            qk3 = tl.where(k_mask[None, :], qk3, -float("inf"))
        m3_new = tl.maximum(m3, tl.max(qk3, axis=1))
        a3 = tl.math.exp2(m3 - m3_new)
        p3 = tl.math.exp2(qk3 - m3_new[:, None])
        l3 = l3 * a3 + tl.sum(p3, axis=1)
        v3 = tl.load(v_bh + n3 * stride_vn + v_off, mask=km, other=0.0)
        acc3 = acc3 * a3[:, None]
        if COMPUTE_KIND == 0:
            acc3 = tl.dot(p3.to(tl.bfloat16), v3.to(tl.bfloat16), acc=acc3, out_dtype=tl.float32)
        elif COMPUTE_KIND == 1:
            acc3 = tl.dot(p3.to(tl.float16), v3.to(tl.float16), acc=acc3, out_dtype=tl.float32)
        else:
            acc3 = acc3 + tl.dot(p3, v3.to(tl.float32), allow_tf32=True)
        m3 = m3_new

    o_bh = Out_ptr + b * stride_ob + h * stride_oh
    o_off = offs_q[:, None] * stride_oq + offs_d[None, :] * stride_od

    out0 = acc0 * (1.0 / tl.where(l0 > 0.0, l0, 1.0))[:, None]
    tl.store(o_bh + n0 * stride_on + o_off, out0.to(Out_ptr.dtype.element_ty), mask=qm)
    if valid1:
        out1 = acc1 * (1.0 / tl.where(l1 > 0.0, l1, 1.0))[:, None]
        tl.store(o_bh + n1 * stride_on + o_off, out1.to(Out_ptr.dtype.element_ty), mask=qm)
    if valid2:
        out2 = acc2 * (1.0 / tl.where(l2 > 0.0, l2, 1.0))[:, None]
        tl.store(o_bh + n2 * stride_on + o_off, out2.to(Out_ptr.dtype.element_ty), mask=qm)
    if valid3:
        out3 = acc3 * (1.0 / tl.where(l3 > 0.0, l3, 1.0))[:, None]
        tl.store(o_bh + n3 * stride_on + o_off, out3.to(Out_ptr.dtype.element_ty), mask=qm)

    if RETURN_AUX:
        aux_bh = b * stride_ab + h * stride_ah
        m0_nat = m0 * LN2
        tl.store(Lse_ptr + aux_bh + n0 * stride_an + offs_q * stride_aq, m0_nat + tl.log(tl.where(l0 > 0.0, l0, 1.0)), mask=q_mask)
        tl.store(Max_ptr + aux_bh + n0 * stride_an + offs_q * stride_aq, m0_nat, mask=q_mask)
        if valid1:
            m1_nat = m1 * LN2
            tl.store(Lse_ptr + aux_bh + n1 * stride_an + offs_q * stride_aq, m1_nat + tl.log(tl.where(l1 > 0.0, l1, 1.0)), mask=q_mask)
            tl.store(Max_ptr + aux_bh + n1 * stride_an + offs_q * stride_aq, m1_nat, mask=q_mask)
        if valid2:
            m2_nat = m2 * LN2
            tl.store(Lse_ptr + aux_bh + n2 * stride_an + offs_q * stride_aq, m2_nat + tl.log(tl.where(l2 > 0.0, l2, 1.0)), mask=q_mask)
            tl.store(Max_ptr + aux_bh + n2 * stride_an + offs_q * stride_aq, m2_nat, mask=q_mask)
        if valid3:
            m3_nat = m3 * LN2
            tl.store(Lse_ptr + aux_bh + n3 * stride_an + offs_q * stride_aq, m3_nat + tl.log(tl.where(l3 > 0.0, l3, 1.0)), mask=q_mask)
            tl.store(Max_ptr + aux_bh + n3 * stride_an + offs_q * stride_aq, m3_nat, mask=q_mask)


@triton.jit
def _tri_attn_fwd_ieee_kernel(
    Q_ptr,
    K_ptr,
    V_ptr,
    B_ptr,
    M_ptr,
    Out_ptr,
    Lse_ptr,
    Max_ptr,
    stride_qb,
    stride_qn,
    stride_qh,
    stride_qq,
    stride_qd,
    stride_kb,
    stride_kn,
    stride_kh,
    stride_kk,
    stride_kd,
    stride_vb,
    stride_vn,
    stride_vh,
    stride_vk,
    stride_vd,
    stride_bb,
    stride_bh,
    stride_bq,
    stride_bk,
    stride_mb,
    stride_mn,
    stride_mk,
    stride_ob,
    stride_on,
    stride_oh,
    stride_oq,
    stride_od,
    stride_ab,
    stride_an,
    stride_ah,
    stride_aq,
    N_rows,
    H_heads,
    Q_len,
    K_len,
    D_head,
    scale,
    HAS_MASK: tl.constexpr,
    RETURN_AUX: tl.constexpr,
    BLOCK_Q: tl.constexpr,
    BLOCK_K: tl.constexpr,
    BLOCK_D: tl.constexpr,
):
    """Exact IEEE-754 FP32 reference fallback (`allow_tf32=False`)."""
    n = tl.program_id(0)
    pid_q = tl.program_id(1)
    pid_bh = tl.program_id(2)

    h = pid_bh % H_heads
    b = pid_bh // H_heads

    offs_q = pid_q * BLOCK_Q + tl.arange(0, BLOCK_Q)
    offs_d = tl.arange(0, BLOCK_D)
    q_mask = offs_q < Q_len
    d_mask = offs_d < D_head

    q_base = Q_ptr + b * stride_qb + n * stride_qn + h * stride_qh
    k_base = K_ptr + b * stride_kb + n * stride_kn + h * stride_kh
    v_base = V_ptr + b * stride_vb + n * stride_vn + h * stride_vh
    b_base = B_ptr + b * stride_bb + h * stride_bh

    q_ptrs = q_base + offs_q[:, None] * stride_qq + offs_d[None, :] * stride_qd
    q_f32 = tl.load(q_ptrs, mask=q_mask[:, None] & d_mask[None, :], other=0.0).to(tl.float32) * scale

    m_i = tl.full([BLOCK_Q], -1.0e30, dtype=tl.float32)
    l_i = tl.zeros([BLOCK_Q], dtype=tl.float32)
    acc = tl.zeros([BLOCK_Q, BLOCK_D], dtype=tl.float32)

    offs_k_init = tl.arange(0, BLOCK_K)
    for k_start in range(0, K_len, BLOCK_K):
        offs_k = k_start + offs_k_init
        k_mask = offs_k < K_len

        k_ptrs = k_base + offs_k[:, None] * stride_kk + offs_d[None, :] * stride_kd
        k_tile = tl.load(k_ptrs, mask=k_mask[:, None] & d_mask[None, :], other=0.0).to(tl.float32)
        qk = tl.dot(q_f32, tl.trans(k_tile), allow_tf32=False)

        b_ptrs = b_base + offs_q[:, None] * stride_bq + offs_k[None, :] * stride_bk
        bias = tl.load(b_ptrs, mask=q_mask[:, None] & k_mask[None, :], other=0.0).to(tl.float32)
        qk = qk + bias

        if HAS_MASK:
            m_ptrs = M_ptr + b * stride_mb + n * stride_mn + offs_k * stride_mk
            keep = tl.load(m_ptrs, mask=k_mask, other=0)
            qk = tl.where(keep[None, :] != 0, qk, -1.0e9)

        qk = tl.where(k_mask[None, :], qk, -float("inf"))

        m_ij = tl.max(qk, axis=1)
        m_new = tl.maximum(m_i, m_ij)
        alpha = tl.exp(m_i - m_new)
        p = tl.exp(qk - m_new[:, None])
        l_i = l_i * alpha + tl.sum(p, axis=1)

        v_ptrs = v_base + offs_k[:, None] * stride_vk + offs_d[None, :] * stride_vd
        v_tile = tl.load(v_ptrs, mask=k_mask[:, None] & d_mask[None, :], other=0.0).to(tl.float32)
        acc = acc * alpha[:, None] + tl.dot(p, v_tile, allow_tf32=False)
        m_i = m_new

    out = acc / tl.where(l_i > 0.0, l_i, 1.0)[:, None]
    o_ptrs = (
        Out_ptr
        + b * stride_ob
        + n * stride_on
        + h * stride_oh
        + offs_q[:, None] * stride_oq
        + offs_d[None, :] * stride_od
    )
    tl.store(o_ptrs, out.to(Out_ptr.dtype.element_ty), mask=q_mask[:, None] & d_mask[None, :])

    if RETURN_AUX:
        lse = m_i + tl.log(tl.where(l_i > 0.0, l_i, 1.0))
        aux_base = b * stride_ab + n * stride_an + h * stride_ah
        tl.store(Lse_ptr + aux_base + offs_q * stride_aq, lse, mask=q_mask)
        tl.store(Max_ptr + aux_base + offs_q * stride_aq, m_i, mask=q_mask)


def _ensure_unit_last_stride(t: torch.Tensor) -> torch.Tensor:
    """Only copy when innermost stride != 1 (where 128-bit vector loads stall)."""
    return t if t.stride(-1) == 1 else t.contiguous()


def _select_row_group(N: int, D: int, row_group: Optional[int]) -> int:
    """Select empirically optimal PPU-ZW810E row_group (1 vs 2).

    Hardware measurements on PPU-ZW810E (64 SMs, 256 KB smem/SM):
    - D <= 32, N >= 16: rg=2 (`BQ=64, BK=32, W=2, S=3`, 246 regs, 0 spills) hits 5.4x-5.6x
      by sharing 1 bias tile load across 2 rows while keeping 4 CTAs/SM occupancy.
    - D > 32 (e.g. D=64): rg=1 (`BQ=128, BK=64, W=4, S=3`) hits 8.0x-8.6x (42-49 TFLOPS)
      without register pressure from dual D=64 accumulators.
    - N < 16 (e.g. attention_pair_bias M=1..8): rg=1 keeps >= 64 CTAs to saturate all 64 SMs.
    """
    if row_group is not None:
        if row_group not in (1, 2, 4):
            raise ValueError(f"row_group must be 1, 2, or 4, got {row_group}")
        return row_group
    if D <= 32 and N >= 16:
        return 2
    return 1


def triangle_attention(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    bias: Optional[torch.Tensor],
    mask: Optional[torch.Tensor] = None,
    scale: Optional[float] = None,
    return_aux: bool = False,
    *,
    kv_lengths: Optional[torch.Tensor] = None,
    precision: Optional[str] = None,
    row_group: Optional[int] = None,
) -> torch.Tensor | Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Autotuned BF16/FP16/TF32 TensorCore Triton Flash Triangle Attention for PPU-ZW810E.

    Matches `cuequivariance_torch` 0.9-0.11 API while adding optional `precision="ieee"`
    fallback, `bias=None` SDPA Flash fast path, and `row_group` control.
    """
    if not q.is_cuda:
        raise RuntimeError(
            "c3d_ppu_ops.triangle_attention requires CUDA/PPU tensors; CPU fallback is disabled."
        )
    if mask is not None and kv_lengths is not None:
        raise ValueError("Pass either `mask` or `kv_lengths`, not both.")

    squeezed = q.ndim == 4
    if squeezed:
        q = q.unsqueeze(0)
        k = k.unsqueeze(0)
        v = v.unsqueeze(0)
        if bias is not None and bias.ndim == 4:
            bias = bias.unsqueeze(0)
        if mask is not None and mask.ndim == 4:
            mask = mask.unsqueeze(0)

    if q.ndim != 5:
        raise ValueError(f"Expected 4D or 5D q tensor, got shape {tuple(q.shape)}")

    B, N, H, Q_len, D = q.shape
    _, _, _, K_len, _ = k.shape
    if scale is None:
        scale = 1.0 / math.sqrt(D)

    if kv_lengths is not None:
        k_idx = torch.arange(K_len, device=q.device, dtype=kv_lengths.dtype)
        lens = kv_lengths.to(device=q.device)
        if lens.ndim == 1 and lens.shape[0] == B:
            lens = lens[:, None].expand(B, N)
        elif lens.ndim == 1 and lens.shape[0] == N and B == 1:
            lens = lens[None, :]
        else:
            lens = lens.reshape(B, N)
        mask = (k_idx[None, None, :] < lens[..., None]).reshape(B, N, 1, 1, K_len)

    # Fast path when no pair bias is present and no aux outputs needed -> native PPU SDPA Flash
    if bias is None and not return_aux:
        q_sdpa = q.reshape(B * N, H, Q_len, D)
        k_sdpa = k.reshape(B * N, H, K_len, D)
        v_sdpa = v.reshape(B * N, H, K_len, D)
        attn_mask = None
        if mask is not None:
            attn_mask = mask.reshape(B * N, 1, 1, K_len).to(dtype=torch.bool, device=q.device)
        with sdpa_flash_context():
            out = F.scaled_dot_product_attention(
                q_sdpa, k_sdpa, v_sdpa, attn_mask=attn_mask, scale=float(scale)
            ).reshape(B, N, H, Q_len, D)
        return out.squeeze(0) if squeezed else out

    if bias is None:
        bias_4d = torch.zeros((B, H, Q_len, K_len), device=q.device, dtype=q.dtype)
    elif bias.ndim == 5 and bias.shape[1] == 1:
        bias_4d = bias.squeeze(1)
    elif bias.ndim == 4:
        bias_4d = bias
    else:
        raise ValueError(f"Unexpected bias shape: {tuple(bias.shape)}")

    # Zero-copy when innermost stride == 1; only materialize when stride(-1) != 1
    q_v = _ensure_unit_last_stride(q)
    k_v = _ensure_unit_last_stride(k)
    v_v = _ensure_unit_last_stride(v)
    b_v = _ensure_unit_last_stride(bias_4d)

    dum_i8, dum_f32 = get_dummy_tensors(q.device)
    has_mask = mask is not None
    if has_mask:
        m_raw = mask.reshape(B, N, K_len)
        if m_raw.device != q.device:
            m_raw = m_raw.to(device=q.device)
        if m_raw.dtype not in (torch.bool, torch.int8, torch.uint8):
            m_v = _ensure_unit_last_stride((m_raw != 0).to(torch.int8))
        else:
            m_v = _ensure_unit_last_stride(m_raw)
            if m_v.dtype == torch.bool:
                m_v = m_v.view(torch.int8)
        stride_mb, stride_mn, stride_mk = m_v.stride()
    else:
        m_v = dum_i8
        stride_mb = stride_mn = stride_mk = 0

    out = torch.empty((B, N, H, Q_len, D), dtype=q.dtype, device=q.device)
    if return_aux:
        lse = torch.empty((B, N, H, Q_len), dtype=torch.float32, device=q.device)
        max_val = torch.empty((B, N, H, Q_len), dtype=torch.float32, device=q.device)
        stride_ab, stride_an, stride_ah, stride_aq = lse.stride()
    else:
        lse = dum_f32
        max_val = dum_f32
        stride_ab = stride_an = stride_ah = stride_aq = 0

    block_d = max(16, triton.next_power_of_2(D))
    prec_str = str(precision).lower() if precision is not None else None
    use_ieee = prec_str in ("ieee", "trimulprecision.ieee", "3")

    if use_ieee:
        block_q = 32 if Q_len >= 32 else 16
        block_k = 32 if K_len >= 32 else 16
        grid = (N, triton.cdiv(Q_len, block_q), B * H)
        _tri_attn_fwd_ieee_kernel[grid](
            q_v,
            k_v,
            v_v,
            b_v,
            m_v,
            out,
            lse,
            max_val,
            *q_v.stride(),
            *k_v.stride(),
            *v_v.stride(),
            *b_v.stride(),
            stride_mb,
            stride_mn,
            stride_mk,
            *out.stride(),
            stride_ab,
            stride_an,
            stride_ah,
            stride_aq,
            N,
            H,
            Q_len,
            K_len,
            D,
            float(scale),
            HAS_MASK=has_mask,
            RETURN_AUX=return_aux,
            BLOCK_Q=block_q,
            BLOCK_K=block_k,
            BLOCK_D=block_d,
            num_warps=4,
        )
    else:
        if prec_str in ("bf16", "bfloat16"):
            compute_kind = 0
        elif prec_str in ("fp16", "float16"):
            compute_kind = 1
        elif q.dtype == torch.bfloat16:
            compute_kind = 0
        elif q.dtype == torch.float16:
            compute_kind = 1
        else:
            compute_kind = 2  # TF32 TensorCore for FP32 inputs

        rg = _select_row_group(N, D, row_group)
        q_bucket = triton.next_power_of_2(max(32, Q_len))
        k_bucket = triton.next_power_of_2(max(32, K_len))
        even_d = D == block_d
        scale_log2 = float(scale) * _LOG2E

        if rg == 4:
            kernel = _tri_attn_fwd_g4_kernel
            n_blocks = triton.cdiv(N, 4)
        elif rg == 2:
            kernel = _tri_attn_fwd_g2_kernel
            n_blocks = triton.cdiv(N, 2)
        else:
            kernel = _tri_attn_fwd_g1_kernel
            n_blocks = N

        cache_key = (rg, q_bucket, k_bucket, block_d, has_mask, compute_kind)
        cached_cfg = _AUTOTUNE_FAST_CACHE.get(cache_key)
        if cached_cfg is not None:
            bq, bk, nw, ns = cached_cfg
            grid = (n_blocks, triton.cdiv(Q_len, bq), B * H)
            kernel.fn[grid](
                q_v,
                k_v,
                v_v,
                b_v,
                m_v,
                out,
                lse,
                max_val,
                *q_v.stride(),
                *k_v.stride(),
                *v_v.stride(),
                *b_v.stride(),
                stride_mb,
                stride_mn,
                stride_mk,
                *out.stride(),
                stride_ab,
                stride_an,
                stride_ah,
                stride_aq,
                N,
                H,
                Q_len,
                K_len,
                D,
                q_bucket,
                k_bucket,
                scale_log2,
                HAS_MASK=has_mask,
                RETURN_AUX=return_aux,
                EVEN_D=even_d,
                COMPUTE_KIND=compute_kind,
                BLOCK_Q=bq,
                BLOCK_K=bk,
                BLOCK_D=block_d,
                num_warps=nw,
                num_stages=ns,
            )
        else:
            grid = lambda meta: (n_blocks, triton.cdiv(Q_len, meta["BLOCK_Q"]), B * H)
            kernel[grid](
                q_v,
                k_v,
                v_v,
                b_v,
                m_v,
                out,
                lse,
                max_val,
                *q_v.stride(),
                *k_v.stride(),
                *v_v.stride(),
                *b_v.stride(),
                stride_mb,
                stride_mn,
                stride_mk,
                *out.stride(),
                stride_ab,
                stride_an,
                stride_ah,
                stride_aq,
                N,
                H,
                Q_len,
                K_len,
                D,
                q_bucket,
                k_bucket,
                scale_log2,
                HAS_MASK=has_mask,
                RETURN_AUX=return_aux,
                EVEN_D=even_d,
                COMPUTE_KIND=compute_kind,
                BLOCK_D=block_d,
            )
            best = getattr(kernel, "best_config", None)
            if best is not None:
                _AUTOTUNE_FAST_CACHE[cache_key] = (
                    int(best.kwargs["BLOCK_Q"]),
                    int(best.kwargs["BLOCK_K"]),
                    int(best.num_warps),
                    int(best.num_stages),
                )

    if squeezed:
        out = out.squeeze(0)
        if return_aux:
            return out, lse.squeeze(0), max_val.squeeze(0)
        return out
    if return_aux:
        return out, lse, max_val
    return out


__all__ = ["triangle_attention"]
