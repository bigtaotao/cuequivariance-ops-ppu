# SPDX-FileCopyrightText: Copyright (c) 2024 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: LicenseRef-NvidiaProprietary
#
# NVIDIA CORPORATION, its affiliates and licensors retain all intellectual
# property and proprietary rights in and to this material, related
# documentation and any modifications thereto. Any use, reproduction,
# disclosure or distribution of this material and related documentation
# without an express license agreement from NVIDIA CORPORATION or
# its affiliates is strictly prohibited.
#

"""Forward Triton kernels for the APB whole-operation route."""

import triton
import triton.language as tl

_LOG2_E = tl.constexpr(1.4426950408889634)

_PAIR_BR = 32
_PAIRF_BR = 32
_PAIRF_NW = 4
# Measured H100 crossover where the persistent D_z=128 schedule starts to win.
_PAIRF_H100_MIN_SEQ = 768
_PAIRFP_BR = 64
_PAIRFP_NW = 8
_PAIRFP_NS = 4
_PAIRFP_WAVES = 4


@triton.jit
def _attn_fwd_save_kernel(
    Q,
    K,
    V,
    G,
    BIAS,
    MASK,
    LSE,
    O,  # noqa: E741
    Y,
    stride_qb,
    stride_qh,
    stride_qm,
    stride_vb,
    stride_vh,
    stride_vm,
    N: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_D: tl.constexpr,
    H: tl.constexpr,
    DH: tl.constexpr,
    C: tl.constexpr,
    SCALE: tl.constexpr,
    INF: tl.constexpr,
    ROUND_FP16: tl.constexpr,
    SAVE_ACTIVATIONS: tl.constexpr = True,
):
    """Run attention with a separately materialized gate projection.

    The whole-op launcher uses this variant above the small-sequence fused-gate
    range. Training saves O/LSE; inference compiles those stores out.
    """
    # Training stores O/LSE so backward can skip recomputing attention. Inference
    # compiles those stores out; Y remains the output-projection input in both modes.
    pid_m = tl.program_id(0)
    pid_bh = tl.program_id(1)
    h = pid_bh % H
    b = pid_bh // H
    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n = tl.arange(0, BLOCK_N)
    offs_d = tl.arange(0, BLOCK_D)
    dvm = offs_d[None, :] < DH
    # q/k/v are native [B,H,N,DH] tensors addressed via runtime strides.
    q = tl.load(
        Q
        + b * stride_qb
        + h * stride_qh
        + offs_m[:, None] * stride_qm
        + offs_d[None, :],
        mask=(offs_m[:, None] < N) & dvm,
        other=0.0,
    )
    m_i = tl.full((BLOCK_M,), -1.0e20, tl.float32)
    l_i = tl.zeros((BLOCK_M,), tl.float32)
    acc = tl.zeros((BLOCK_M, BLOCK_D), tl.float32)
    nn = N * N
    for start_n in range(0, N, BLOCK_N):
        cols = start_n + offs_n
        k = tl.load(
            K
            + b * stride_qb
            + h * stride_qh
            + cols[:, None] * stride_qm
            + offs_d[None, :],
            mask=(cols[:, None] < N) & dvm,
            other=0.0,
        )
        v = tl.load(
            V
            + b * stride_vb
            + h * stride_vh
            + cols[:, None] * stride_vm
            + offs_d[None, :],
            mask=(cols[:, None] < N) & dvm,
            other=0.0,
        )
        scores = tl.dot(q, tl.trans(k)) * SCALE
        if ROUND_FP16:
            scores = scores.to(Q.dtype.element_ty).to(tl.float32)
        bias = tl.load(
            BIAS + b * (H * nn) + h * nn + offs_m[:, None] * N + cols[None, :],
            mask=(offs_m[:, None] < N) & (cols[None, :] < N),
            other=0.0,
        ).to(tl.float32)
        mask_value = tl.load(MASK + b * N + cols, mask=cols < N, other=0.0).to(
            tl.float32
        )
        masked_bias = (
            (bias + (1.0 - mask_value[None, :]) * -INF)
            .to(Q.dtype.element_ty)
            .to(tl.float32)
        )
        combined_scores = scores + masked_bias
        # The public path materializes masked logits in the activation dtype.
        # Preserve that sentinel behavior without re-rounding valid logits.
        scores = tl.where(
            mask_value[None, :] == 1.0,
            combined_scores,
            combined_scores.to(Q.dtype.element_ty).to(tl.float32),
        )
        scores = tl.where((offs_m[:, None] < N) & (cols[None, :] < N), scores, -1.0e20)
        m_new = tl.maximum(m_i, tl.max(scores, axis=1))
        p = tl.exp2((scores - m_new[:, None]) * _LOG2_E)
        alpha = tl.exp2((m_i - m_new) * _LOG2_E)
        acc = acc * alpha[:, None] + tl.dot(p.to(Q.dtype.element_ty), v)
        l_i = l_i * alpha + tl.sum(p, axis=1)
        m_i = m_new
    out = acc / l_i[:, None]
    if ROUND_FP16:
        out = out.to(O.dtype.element_ty).to(tl.float32)
    if SAVE_ACTIVATIONS:
        tl.store(
            LSE + b * (H * N) + h * N + offs_m,
            tl.log(l_i) + m_i,
            mask=offs_m < N,
        )
        tl.store(
            O + (b * N + offs_m[:, None]) * C + h * DH + offs_d[None, :],
            out.to(O.dtype.element_ty),
            mask=(offs_m[:, None] < N) & dvm,
        )
    g = tl.load(
        G + (b * N + offs_m[:, None]) * C + h * DH + offs_d[None, :],
        mask=(offs_m[:, None] < N) & dvm,
        other=0.0,
    ).to(tl.float32)
    sig = 1.0 / (1.0 + tl.exp(-g))
    if ROUND_FP16:
        sig = sig.to(Y.dtype.element_ty).to(tl.float32)
    y = sig * out
    tl.store(
        Y + (b * N + offs_m[:, None]) * C + h * DH + offs_d[None, :],
        y.to(Y.dtype.element_ty),
        mask=(offs_m[:, None] < N) & dvm,
    )


# =====================================================================================
# Small-N attention folds in the gate projection to remove a launch and the g[M,C]
# round-trip. Large N retains the separate matmul to avoid redundant s/w_g reloads.
# =====================================================================================
@triton.jit
def _attn_fwd_save_fused_gate_kernel(
    Q,
    K,
    V,
    S,
    WG,
    BIAS,
    MASK,
    LSE,
    O,  # noqa: E741
    Y,
    G,
    stride_qb,
    stride_qh,
    stride_qm,
    stride_vb,
    stride_vh,
    stride_vm,
    BG,  # bias-support: gate-projection bias b_proj_g [C] (or dummy ptr when HAS_BG=False)
    N: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_D: tl.constexpr,
    BLOCK_K: tl.constexpr,
    H: tl.constexpr,
    DH: tl.constexpr,
    C: tl.constexpr,
    SCALE: tl.constexpr,
    INF: tl.constexpr,
    HAS_BG: tl.constexpr,  # bias-support: fold b_proj_g into the fused gate (constexpr -> compiled out when False)
    ROUND_FP16: tl.constexpr,
    FP32_PARAMS: tl.constexpr = False,
    SAVE_ACTIVATIONS: tl.constexpr = True,
):
    """Run small-sequence attention while fusing the gate projection.

    This removes one launch and the gate tensor round trip for the validated
    whole-op route at sequence lengths up to 512.
    """
    pid_m = tl.program_id(0)
    pid_bh = tl.program_id(1)
    h = pid_bh % H
    b = pid_bh // H
    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n = tl.arange(0, BLOCK_N)
    offs_d = tl.arange(0, BLOCK_D)
    dvm = offs_d[None, :] < DH
    q = tl.load(
        Q
        + b * stride_qb
        + h * stride_qh
        + offs_m[:, None] * stride_qm
        + offs_d[None, :],
        mask=(offs_m[:, None] < N) & dvm,
        other=0.0,
    )
    m_i = tl.full((BLOCK_M,), -1.0e20, tl.float32)
    l_i = tl.zeros((BLOCK_M,), tl.float32)
    acc = tl.zeros((BLOCK_M, BLOCK_D), tl.float32)
    nn = N * N
    for start_n in range(0, N, BLOCK_N):
        cols = start_n + offs_n
        k = tl.load(
            K
            + b * stride_qb
            + h * stride_qh
            + cols[:, None] * stride_qm
            + offs_d[None, :],
            mask=(cols[:, None] < N) & dvm,
            other=0.0,
        )
        v = tl.load(
            V
            + b * stride_vb
            + h * stride_vh
            + cols[:, None] * stride_vm
            + offs_d[None, :],
            mask=(cols[:, None] < N) & dvm,
            other=0.0,
        )
        scores = tl.dot(q, tl.trans(k)) * SCALE
        if ROUND_FP16:
            scores = scores.to(Q.dtype.element_ty).to(tl.float32)
        bias = tl.load(
            BIAS + b * (H * nn) + h * nn + offs_m[:, None] * N + cols[None, :],
            mask=(offs_m[:, None] < N) & (cols[None, :] < N),
            other=0.0,
        ).to(tl.float32)
        mask_value = tl.load(MASK + b * N + cols, mask=cols < N, other=0.0).to(
            tl.float32
        )
        masked_bias = (
            (bias + (1.0 - mask_value[None, :]) * -INF)
            .to(Q.dtype.element_ty)
            .to(tl.float32)
        )
        combined_scores = scores + masked_bias
        # The public path materializes masked logits in the activation dtype.
        # Preserve that sentinel behavior without re-rounding valid logits.
        scores = tl.where(
            mask_value[None, :] == 1.0,
            combined_scores,
            combined_scores.to(Q.dtype.element_ty).to(tl.float32),
        )
        scores = tl.where((offs_m[:, None] < N) & (cols[None, :] < N), scores, -1.0e20)
        m_new = tl.maximum(m_i, tl.max(scores, axis=1))
        p = tl.exp2((scores - m_new[:, None]) * _LOG2_E)
        alpha = tl.exp2((m_i - m_new) * _LOG2_E)
        acc = acc * alpha[:, None] + tl.dot(p.to(Q.dtype.element_ty), v)
        l_i = l_i * alpha + tl.sum(p, axis=1)
        m_i = m_new
    out = acc / l_i[:, None]
    if ROUND_FP16:
        out = out.to(O.dtype.element_ty).to(tl.float32)
    if SAVE_ACTIVATIONS:
        tl.store(
            LSE + b * (H * N) + h * N + offs_m,
            tl.log(l_i) + m_i,
            mask=offs_m < N,
        )
        tl.store(
            O + (b * N + offs_m[:, None]) * C + h * DH + offs_d[None, :],
            out.to(O.dtype.element_ty),
            mask=(offs_m[:, None] < N) & dvm,
        )
    # ---- folded gate projection: g_h[bm,DH] = s[bm,:] @ w_proj_g[h*DH:(h+1)*DH, :]^T ----
    srow = b * N + offs_m  # row index into s [M, C]
    dcol = offs_d[:, None] < DH  # valid output-feature rows of WG
    g_acc = tl.zeros((BLOCK_M, BLOCK_D), tl.float32)
    for kc in range(0, C, BLOCK_K):
        kk = kc + tl.arange(0, BLOCK_K)
        kmsk = kk < C
        s_t = tl.load(
            S + srow[:, None] * C + kk[None, :],
            mask=(offs_m[:, None] < N) & kmsk[None, :],
            other=0.0,
        )
        wg_t = tl.load(
            WG + (h * DH + offs_d[:, None]) * C + kk[None, :],
            mask=dcol & kmsk[None, :],
            other=0.0,
        )  # [BLOCK_D, BLOCK_K]
        # FP32 parameters are converted to the activation dtype either by the
        # launcher or here at the load; already-low-precision parameters arrive
        # directly. Both use low-precision MMA with FP32 accumulation.
        g_acc += tl.dot(s_t, tl.trans(wg_t.to(S.dtype.element_ty)))
    # bias-support: fold b_proj_g into the PRE-sigmoid gate projection, matching
    # g = F.linear(s, w_proj_g, bias=b_proj_g). b_proj_g[h*DH+offs_d] broadcasts over rows;
    # added before sigmoid; training also stores the value for backward.
    if HAS_BG:
        bg = tl.load(BG + h * DH + offs_d, mask=offs_d < DH, other=0.0).to(tl.float32)
        g_acc += bg[None, :]
    if ROUND_FP16:
        g_acc = g_acc.to(G.dtype.element_ty).to(tl.float32)
    if SAVE_ACTIVATIONS:
        tl.store(
            G + (b * N + offs_m[:, None]) * C + h * DH + offs_d[None, :],
            g_acc.to(G.dtype.element_ty),
            mask=(offs_m[:, None] < N) & dvm,
        )
    sig = 1.0 / (1.0 + tl.exp(-g_acc))
    if ROUND_FP16:
        sig = sig.to(Y.dtype.element_ty).to(tl.float32)
    y = sig * out
    tl.store(
        Y + (b * N + offs_m[:, None]) * C + h * DH + offs_d[None, :],
        y.to(Y.dtype.element_ty),
        mask=(offs_m[:, None] < N) & dvm,
    )


@triton.jit
def _pair_bias_only_fwd_kernel(
    PAIR,
    W_BIAS,
    LN_W,
    LN_B,
    B_PROJ_Z,
    BIAS,
    MEAN,
    RSTD,
    TOTAL_ROWS: tl.constexpr,
    N: tl.constexpr,
    BLOCK_R: tl.constexpr,
    BLOCK_P: tl.constexpr,
    BLOCK_H: tl.constexpr,
    H: tl.constexpr,
    DZ: tl.constexpr,
    HAS_BZ: tl.constexpr,
    FP32_PARAMS: tl.constexpr = False,
    BF16_MMA: tl.constexpr = False,
    STORE_STATS: tl.constexpr = True,
    IS_RMSNORM: tl.constexpr = False,
):
    """Project pair features into attention bias with optional saved LN stats.

    This is the default pair-projection producer when the persistent D_z=128
    schedule has not crossed its measured sequence threshold. ``IS_RMSNORM``
    selects torch.nn.RMSNorm semantics (rstd = rsqrt(mean(x^2) + eps), no
    centering, weight-only affine); LN_B is never read and MEAN is never
    written in that mode, so callers may pass any valid dummy pointer.
    """
    # Pair-LN + bias projection ONLY (the pair-branch of _node_ln_pair_bias_fwd_kernel,
    # generalized over H/DZ). One launch over pair rows: bias[b,h,i,j] = sum_p
    # LN(pair)[b,i,j,p] * w_bias[h,p]; also saves pair mean/rstd for the LN backward.
    rb = tl.program_id(0)
    rows = rb * BLOCK_R + tl.arange(0, BLOCK_R)
    p = tl.arange(0, BLOCK_P)
    h = tl.arange(0, BLOCK_H)
    row_mask = rows < TOTAL_ROWS
    # BLOCK_P == DZ compiles exactly the historical validated kernel. Widths
    # that are not a power of two (D_z=384) run the feature axis as NT exact
    # BLOCK_P-wide sub-tiles unrolled at trace time: same one pair read and the
    # same two-pass LayerNorm statistics, with per-tile register tiles instead
    # of one padded vector. The constexpr branch dead-code-eliminates for the
    # exact widths.
    if BLOCK_P == DZ:
        pair_bp = tl.make_block_ptr(
            PAIR,
            (TOTAL_ROWS, DZ),
            (DZ, 1),
            (rb * BLOCK_R, 0),
            (BLOCK_R, BLOCK_P),
            (1, 0),
        )
        x = tl.load(pair_bp, boundary_check=(0,), eviction_policy="evict_first").to(
            tl.float32
        )
        mean = tl.sum(x, axis=1) / DZ
        xc = x - mean[:, None]
        var = tl.sum(xc * xc, axis=1) / DZ
        rstd = tl.rsqrt(var + 1.0e-5)
        w_ln = tl.load(LN_W + p).to(tl.float32)
        b_ln = tl.load(LN_B + p).to(tl.float32)
        if FP32_PARAMS:
            # Mirror autocast's parameter rounding, then keep LayerNorm affine math FP32.
            w_ln = w_ln.to(PAIR.dtype.element_ty).to(tl.float32)
            b_ln = b_ln.to(PAIR.dtype.element_ty).to(tl.float32)
        xn = xc * rstd[:, None] * w_ln[None, :] + b_ln[None, :]
        wb = tl.load(
            W_BIAS + h[None, :] * DZ + p[:, None], mask=h[None, :] < H, other=0.0
        ).to(tl.float32)
        # Only the projection operands are converted for low-precision Tensor Core MMA.
        out = tl.dot(
            xn.to(PAIR.dtype.element_ty),
            wb.to(PAIR.dtype.element_ty),
            input_precision="tf32",
        )
    else:
        # The only tiled specialization is the SM90 RMSNorm D_z=384 path.
        tl.static_assert(IS_RMSNORM, "the tiled pair path requires RMSNorm")
        tl.static_assert(DZ == 384, "the tiled pair path requires D_z=384")
        tl.static_assert(BLOCK_P == 128, "the tiled pair path requires 128-wide tiles")
        p0 = p
        p1 = BLOCK_P + p
        p2 = 2 * BLOCK_P + p
        bp0 = tl.make_block_ptr(
            PAIR,
            (TOTAL_ROWS, DZ),
            (DZ, 1),
            (rb * BLOCK_R, 0),
            (BLOCK_R, BLOCK_P),
            (1, 0),
        )
        bp1 = tl.make_block_ptr(
            PAIR,
            (TOTAL_ROWS, DZ),
            (DZ, 1),
            (rb * BLOCK_R, BLOCK_P),
            (BLOCK_R, BLOCK_P),
            (1, 0),
        )
        bp2 = tl.make_block_ptr(
            PAIR,
            (TOTAL_ROWS, DZ),
            (DZ, 1),
            (rb * BLOCK_R, 2 * BLOCK_P),
            (BLOCK_R, BLOCK_P),
            (1, 0),
        )
        x0 = tl.load(bp0, boundary_check=(0,), eviction_policy="evict_first").to(
            tl.float32
        )
        x1 = tl.load(bp1, boundary_check=(0,), eviction_policy="evict_first").to(
            tl.float32
        )
        x2 = tl.load(bp2, boundary_check=(0,), eviction_policy="evict_first").to(
            tl.float32
        )
        var = (
            tl.sum(x0 * x0, axis=1) + tl.sum(x1 * x1, axis=1) + tl.sum(x2 * x2, axis=1)
        ) / DZ
        rstd = tl.rsqrt(var + 1.0e-5)
        w_ln0 = tl.load(LN_W + p0).to(tl.float32)
        w_ln1 = tl.load(LN_W + p1).to(tl.float32)
        w_ln2 = tl.load(LN_W + p2).to(tl.float32)
        if FP32_PARAMS:
            w_ln0 = w_ln0.to(tl.bfloat16).to(tl.float32)
            w_ln1 = w_ln1.to(tl.bfloat16).to(tl.float32)
            w_ln2 = w_ln2.to(tl.bfloat16).to(tl.float32)
        wb0 = tl.load(
            W_BIAS + h[None, :] * DZ + p0[:, None], mask=h[None, :] < H, other=0.0
        ).to(tl.float32)
        wb1 = tl.load(
            W_BIAS + h[None, :] * DZ + p1[:, None], mask=h[None, :] < H, other=0.0
        ).to(tl.float32)
        wb2 = tl.load(
            W_BIAS + h[None, :] * DZ + p2[:, None], mask=h[None, :] < H, other=0.0
        ).to(tl.float32)
        xn0 = x0 * rstd[:, None] * w_ln0[None, :]
        xn1 = x1 * rstd[:, None] * w_ln1[None, :]
        xn2 = x2 * rstd[:, None] * w_ln2[None, :]
        out = tl.dot(xn0.to(tl.bfloat16), wb0.to(tl.bfloat16))
        out += tl.dot(xn1.to(tl.bfloat16), wb1.to(tl.bfloat16))
        out += tl.dot(xn2.to(tl.bfloat16), wb2.to(tl.bfloat16))
    if HAS_BZ:
        bz = tl.load(B_PROJ_Z + h, mask=h < H, other=0.0).to(tl.float32)
        # Preserve the public low-precision rounding point before adding the bias.
        if BF16_MMA:
            out = (out.to(tl.bfloat16) + bz[None, :].to(tl.bfloat16)).to(tl.bfloat16)
        else:
            out = (
                out.to(PAIR.dtype.element_ty) + bz[None, :].to(PAIR.dtype.element_ty)
            ).to(PAIR.dtype.element_ty)
    nn = N * N
    bidx = rows // nn
    rem = rows - bidx * nn
    if STORE_STATS:
        # RMSNorm backward never reads MEAN; the buffer stays untouched.
        if not IS_RMSNORM:
            tl.store(MEAN + rows, mean, mask=row_mask)
        tl.store(RSTD + rows, rstd, mask=row_mask)
    tl.store(
        BIAS + bidx[:, None] * (H * nn) + h[None, :] * nn + rem[:, None],
        out,
        mask=row_mask[:, None] & (h[None, :] < H),
    )


@triton.jit
def _pair_update_finalize_masked_bias_kernel(
    PAIR,
    TRANSITION,
    MASK,
    LN_W,
    W_BIAS,
    B_PROJ_Z,
    UPDATED,
    BIAS,
    TOTAL_ROWS: tl.constexpr,
    N: tl.constexpr,
    BLOCK_R: tl.constexpr,
    TILE_K: tl.constexpr,
    BLOCK_H: tl.constexpr,
    H: tl.constexpr,
    DZ: tl.constexpr,
    EPS: tl.constexpr,
    INF: tl.constexpr,
    HAS_BZ: tl.constexpr,
):
    """Finalize one pair residual and emit its next already-masked APB.

    ``updated = (pair + transition) * mask_i * mask_j`` is stored once, and the
    next layer's bias ``RMSNorm(updated) @ w^T + b - INF * (1 - mask_j)`` is
    emitted head-major from the same read. ``BLOCK_H`` pads ``H`` up to the
    tensor-core minimum (16); the padded columns are masked on load and store.
    """
    rb = tl.program_id(0)
    rows = tl.cast(rb * BLOCK_R + tl.arange(0, BLOCK_R), tl.int64)
    offs_k = tl.cast(tl.arange(0, TILE_K), tl.int64)
    dz64 = tl.cast(DZ, tl.int64)
    heads = tl.arange(0, BLOCK_H)
    row_mask = rows < TOTAL_ROWS
    nn = N * N
    bidx = rows // nn
    rem = rows - bidx * nn
    query = rem // N
    key = rem - query * N
    query_valid = tl.load(MASK + bidx * N + query, mask=row_mask, other=0.0).to(
        tl.float32
    )
    key_valid = tl.load(MASK + bidx * N + key, mask=row_mask, other=0.0).to(tl.float32)
    pair_valid = query_valid * key_valid
    sum_sq = tl.zeros((BLOCK_R,), tl.float32)
    acc = tl.zeros((BLOCK_R, BLOCK_H), tl.float32)

    # Own the FP32 residual/mask boundary and factor the row-wise RMS scale out
    # of the projection so the updated pair is read only once.
    for tile in range(0, tl.cdiv(DZ, TILE_K)):
        k = tl.cast(tile * TILE_K, tl.int64) + offs_k
        k_mask = k < DZ
        pair_offsets = rows[:, None] * dz64 + k[None, :]
        z = tl.load(
            PAIR + pair_offsets,
            mask=row_mask[:, None] & k_mask[None, :],
            other=0.0,
            eviction_policy="evict_first",
        ).to(tl.float32)
        transition = tl.load(
            TRANSITION + pair_offsets,
            mask=row_mask[:, None] & k_mask[None, :],
            other=0.0,
            eviction_policy="evict_first",
        ).to(tl.float32)
        # Native addition rounds to residual storage before masking: BF16
        # overflow must remain Inf * 0 -> NaN on a masked pair. Statistics
        # then use the stored update; FP32 storage is unchanged.
        z = (z + transition).to(UPDATED.dtype.element_ty).to(tl.float32)
        z = (z * pair_valid[:, None]).to(UPDATED.dtype.element_ty)
        tl.store(
            UPDATED + pair_offsets,
            z,
            mask=row_mask[:, None] & k_mask[None, :],
        )
        z = z.to(tl.float32)
        sum_sq += tl.sum(z * z, axis=1)
        gamma = tl.load(LN_W + k, mask=k_mask, other=0.0).to(tl.float32)
        weight = tl.load(
            W_BIAS + heads[None, :] * DZ + k[:, None],
            mask=k_mask[:, None] & (heads[None, :] < H),
            other=0.0,
        )
        if LN_W.dtype.element_ty == tl.float32 or W_BIAS.dtype.element_ty == tl.float32:
            # Avoid BF16 parameter/product rounding before a cancelling sum.
            acc = tl.dot(
                z * gamma[None, :], weight.to(tl.float32), acc, input_precision="tf32"
            )
        else:
            acc = tl.dot(
                (z * gamma[None, :]).to(tl.bfloat16),
                weight.to(tl.bfloat16),
                acc,
            )

    out = acc * tl.rsqrt(sum_sq / DZ + EPS)[:, None]
    # This factored RMSNorm projection rounds to BF16 before the optional BF16
    # bias add. Apply the mask penalty in FP32, then round again on store;
    # the factored projection need not round identically to native autocast.
    if HAS_BZ:
        bz = tl.load(B_PROJ_Z + heads, mask=heads < H, other=0.0).to(tl.float32)
        out = (
            out.to(BIAS.dtype.element_ty) + bz[None, :].to(BIAS.dtype.element_ty)
        ).to(BIAS.dtype.element_ty)
    out = out.to(BIAS.dtype.element_ty).to(tl.float32)
    out += (1.0 - key_valid[:, None]) * -INF
    tl.store(
        BIAS + bidx[:, None] * (H * nn) + heads[None, :] * nn + rem[:, None],
        out,
        mask=row_mask[:, None] & (heads[None, :] < H),
    )


@triton.jit
def _pair_bias_only_fwd_persist_kernel(
    PAIR,
    W_BIAS,
    LN_W,
    LN_B,
    B_PROJ_Z,
    BIAS,
    MEAN,
    RSTD,
    TOTAL_ROWS: tl.constexpr,
    N: tl.constexpr,
    ROWS_PER_PROG: tl.constexpr,
    BLOCK_R: tl.constexpr,
    BLOCK_P: tl.constexpr,
    BLOCK_H: tl.constexpr,
    H: tl.constexpr,
    DZ: tl.constexpr,
    HAS_BZ: tl.constexpr,
    FP32_PARAMS: tl.constexpr = False,
    STORE_STATS: tl.constexpr = True,
):
    """Run the persistent D_z=128 pair projection for measured long sequences.

    The launcher selects this software-pipelined variant only after enough rows
    amortize its persistent scheduling overhead.
    """
    # MID/HIGH-SEQ: persistent + software-pipelined twin of _pair_bias_only_fwd_kernel.
    # The non-persistent version launches ONE tile per program (no inner loop), so the pair
    # LOAD latency is fully exposed (load -> LN -> tiny dot -> tiny head-strided store, then
    # exit). Making it persistent with a row loop lets num_stages overlap the NEXT tile's
    # pair load with the CURRENT tile's LN+dot, hiding the giant-pair read latency. Same math,
    # numerically identical. Measured B200: 36% -> 43% of peak BW (~1.17x) at N>=2048.
    prog = tl.program_id(0)
    p = tl.arange(0, BLOCK_P)
    h = tl.arange(0, BLOCK_H)
    nn = N * N
    w_ln = tl.load(LN_W + p).to(tl.float32)
    b_ln = tl.load(LN_B + p).to(tl.float32)
    if FP32_PARAMS:
        # Mirror autocast's parameter rounding, then keep LayerNorm affine math FP32.
        w_ln = w_ln.to(PAIR.dtype.element_ty).to(tl.float32)
        b_ln = b_ln.to(PAIR.dtype.element_ty).to(tl.float32)
    wb = tl.load(
        W_BIAS + h[None, :] * DZ + p[:, None], mask=h[None, :] < H, other=0.0
    ).to(PAIR.dtype.element_ty)
    row_start = prog * ROWS_PER_PROG
    row_end = tl.minimum(row_start + ROWS_PER_PROG, TOTAL_ROWS)
    pair_bp = tl.make_block_ptr(
        PAIR, (TOTAL_ROWS, DZ), (DZ, 1), (row_start, 0), (BLOCK_R, BLOCK_P), (1, 0)
    )
    for start in range(row_start, row_end, BLOCK_R):
        rows = start + tl.arange(0, BLOCK_R)
        row_mask = rows < row_end
        x = tl.load(pair_bp, boundary_check=(0,), eviction_policy="evict_first").to(
            tl.float32
        )
        mean = tl.sum(x, axis=1) / DZ
        xc = x - mean[:, None]
        var = tl.sum(xc * xc, axis=1) / DZ
        rstd = tl.rsqrt(var + 1.0e-5)
        xn = xc * rstd[:, None] * w_ln[None, :] + b_ln[None, :]
        # Only the projection operands are low precision; accumulation remains FP32.
        out = tl.dot(xn.to(PAIR.dtype.element_ty), wb, input_precision="tf32")
        if HAS_BZ:
            bz = tl.load(B_PROJ_Z + h, mask=h < H, other=0.0).to(tl.float32)
            out = (
                out.to(PAIR.dtype.element_ty) + bz[None, :].to(PAIR.dtype.element_ty)
            ).to(PAIR.dtype.element_ty)
        bidx = rows // nn
        rem = rows - bidx * nn
        if STORE_STATS:
            tl.store(MEAN + rows, mean, mask=row_mask)
            tl.store(RSTD + rows, rstd, mask=row_mask)
        tl.store(
            BIAS + bidx[:, None] * (H * nn) + h[None, :] * nn + rem[:, None],
            out.to(BIAS.dtype.element_ty),
            mask=row_mask[:, None] & (h[None, :] < H),
        )
        pair_bp = tl.advance(pair_bp, (BLOCK_R, 0))
