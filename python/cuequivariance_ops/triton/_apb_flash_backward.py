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

"""Backward Triton kernels for the APB whole-operation route."""

import triton
import triton.language as tl

_LOG2_E = tl.constexpr(1.4426950408889634)
_PAIR_BR = 32


@triton.jit
def _reduce_rows2_kernel(
    P0,
    P1,
    O0,
    O1,
    N_ROWS: tl.constexpr,
    N_COLS: tl.constexpr,
    BLOCK_R: tl.constexpr,
):
    """Finish the two row reductions used by projection-bias gradients."""
    col = tl.program_id(0)
    offsets = tl.arange(0, BLOCK_R)
    acc0 = tl.zeros((), tl.float32)
    acc1 = tl.zeros((), tl.float32)
    for start in range(0, N_ROWS, BLOCK_R):
        rows = start + offsets
        mask = rows < N_ROWS
        acc0 += tl.sum(
            tl.load(P0 + rows * N_COLS + col, mask=mask, other=0.0).to(tl.float32),
            axis=0,
        )
        acc1 += tl.sum(
            tl.load(P1 + rows * N_COLS + col, mask=mask, other=0.0).to(tl.float32),
            axis=0,
        )
    tl.store(O0 + col, acc0)
    tl.store(O1 + col, acc1)


@triton.jit
def _attn_dq_dbias_native_kernel(
    Q,
    K,
    V,
    DO,
    BIAS,
    MASK,
    LSE,
    DELTA,
    DQ,
    DBIAS,
    PMAT,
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
):
    """Recompute probabilities from saved LSE and produce dQ plus pair-bias grad.

    This is the first attention-backward stage for H100 and Blackwell whole-op
    training routes. Q/K are saved in the activation dtype, so score
    recomputation uses the same low-precision operands and FP32 accumulation as
    forward. The dO/V and dS/K products below deliberately keep their FP32 dO
    and dS operands and use TF32; casting those intermediates back to the
    activation dtype would discard gradient information that was not present in
    the saved Q/K inputs.
    """
    pid_m = tl.program_id(0)
    pid_bh = tl.program_id(1)
    h = pid_bh % H
    b = pid_bh // H
    qbase = pid_bh * (N * DH)  # native [B,H,N,DH] head-block base
    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n = tl.arange(0, BLOCK_N)
    offs_d = tl.arange(0, BLOCK_D)
    dvm = offs_d[None, :] < DH  # head_dim padding mask
    q = tl.load(
        Q + qbase + offs_m[:, None] * DH + offs_d[None, :],
        mask=(offs_m[:, None] < N) & dvm,
        other=0.0,
    )
    do = tl.load(
        DO + (b * N + offs_m[:, None]) * C + h * DH + offs_d[None, :],
        mask=(offs_m[:, None] < N) & dvm,
        other=0.0,
    ).to(tl.float32)
    lse = tl.load(LSE + b * (H * N) + h * N + offs_m, mask=offs_m < N, other=0.0).to(
        tl.float32
    )
    delta = tl.load(
        DELTA + b * (H * N) + h * N + offs_m, mask=offs_m < N, other=0.0
    ).to(tl.float32)
    dq = tl.zeros((BLOCK_M, BLOCK_D), tl.float32)
    nn = N * N
    for start_n in range(0, N, BLOCK_N):
        cols = start_n + offs_n
        k = tl.load(
            K + qbase + cols[:, None] * DH + offs_d[None, :],
            mask=(cols[:, None] < N) & dvm,
            other=0.0,
        )
        v = tl.load(
            V + qbase + cols[:, None] * DH + offs_d[None, :],
            mask=(cols[:, None] < N) & dvm,
            other=0.0,
        )
        scores = tl.dot(q, tl.trans(k)) * SCALE
        if ROUND_FP16:
            scores = scores.to(BIAS.dtype.element_ty).to(tl.float32)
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
            .to(BIAS.dtype.element_ty)
            .to(tl.float32)
        )
        combined_logits = scores + masked_bias
        # Recompute forward's masked-logit sentinel behavior while retaining
        # the unrounded valid-logit path.
        logits = tl.where(
            mask_value[None, :] == 1.0,
            combined_logits,
            combined_logits.to(BIAS.dtype.element_ty).to(tl.float32),
        )
        p = tl.exp2((logits - lse[:, None]) * _LOG2_E)
        p = tl.where((offs_m[:, None] < N) & (cols[None, :] < N), p, 0.0)
        if ROUND_FP16:
            p = p.to(PMAT.dtype.element_ty).to(tl.float32)
        dp = tl.dot(do, tl.trans(v.to(tl.float32)), input_precision="tf32")
        if ROUND_FP16:
            dp = dp.to(DBIAS.dtype.element_ty).to(tl.float32)
        ds = p * (dp - delta[:, None])
        if ROUND_FP16:
            ds = ds.to(DBIAS.dtype.element_ty).to(tl.float32)
        dq += tl.dot(ds, k.to(tl.float32), input_precision="tf32") * SCALE
        moff = b * (H * nn) + h * nn + offs_m[:, None] * N + cols[None, :]
        store_mask = (offs_m[:, None] < N) & (cols[None, :] < N)
        tl.store(DBIAS + moff, ds, mask=store_mask)
        tl.store(PMAT + moff, p.to(PMAT.dtype.element_ty), mask=store_mask)
    tl.store(
        DQ + qbase + offs_m[:, None] * DH + offs_d[None, :],
        dq,
        mask=(offs_m[:, None] < N) & dvm,
    )


@triton.jit
def _attn_dkdv_native_kernel(
    Q,
    DO,
    PMAT,
    DBIAS,
    DK,
    DV,
    N: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_D: tl.constexpr,
    H: tl.constexpr,
    DH: tl.constexpr,
    C: tl.constexpr,
    SCALE: tl.constexpr,
):
    """Produce dK and dV after the dQ stage materializes the probability matrix."""
    pid_n = tl.program_id(0)
    pid_bh = tl.program_id(1)
    h = pid_bh % H
    b = pid_bh // H
    qbase = pid_bh * (N * DH)  # native [B,H,N,DH] head-block base
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    offs_m = tl.arange(0, BLOCK_M)
    offs_d = tl.arange(0, BLOCK_D)
    dvm = offs_d[None, :] < DH  # head_dim padding mask
    dk = tl.zeros((BLOCK_N, BLOCK_D), tl.float32)
    dv = tl.zeros((BLOCK_N, BLOCK_D), tl.float32)
    nn = N * N
    for start_m in range(0, N, BLOCK_M):
        rows = start_m + offs_m
        q = tl.load(
            Q + qbase + rows[:, None] * DH + offs_d[None, :],
            mask=(rows[:, None] < N) & dvm,
            other=0.0,
        ).to(tl.float32)
        do = tl.load(
            DO + (b * N + rows[:, None]) * C + h * DH + offs_d[None, :],
            mask=(rows[:, None] < N) & dvm,
            other=0.0,
        ).to(tl.float32)
        poff = b * (H * nn) + h * nn + rows[:, None] * N + offs_n[None, :]
        load_mask = (rows[:, None] < N) & (offs_n[None, :] < N)
        p = tl.load(PMAT + poff, mask=load_mask, other=0.0)
        ds = tl.load(DBIAS + poff, mask=load_mask, other=0.0)
        if DO.dtype.element_ty == tl.float32:
            # For FP32 dO (default BF16 saves), promote the probability tile
            # so the TF32 dot preserves that dO information.
            dv += tl.dot(tl.trans(p.to(tl.float32)), do, input_precision="tf32")
        else:
            # FP16, or BF16 with save_lowp, retains the low-precision dot.
            dv += tl.dot(tl.trans(p), do.to(p.dtype), input_precision="tf32")
        dk += tl.dot(tl.trans(ds), q.to(ds.dtype), input_precision="tf32") * SCALE
    tl.store(
        DK + qbase + offs_n[:, None] * DH + offs_d[None, :],
        dk,
        mask=(offs_n[:, None] < N) & dvm,
    )
    tl.store(
        DV + qbase + offs_n[:, None] * DH + offs_d[None, :],
        dv,
        mask=(offs_n[:, None] < N) & dvm,
    )


@triton.jit
def _pair_bwd_kernel(
    PAIR,
    W_BIAS,
    LN_W,
    LN_B,
    DBIAS,
    MEAN,
    RSTD,
    GRAD_PAIR,
    PART_W,
    PART_WBIAS,
    TOTAL_ROWS: tl.constexpr,
    N: tl.constexpr,
    ROWS_PER_PROG: tl.constexpr,
    BLOCK_R: tl.constexpr,
    BLOCK_P: tl.constexpr,
    BLOCK_H: tl.constexpr,
    DZ: tl.constexpr,
    H: tl.constexpr,
    OMIT_LN_BETA: tl.constexpr,
    USE_SUFFSTATS: tl.constexpr,
    FP32_PARAMS: tl.constexpr = False,
    IS_RMSNORM: tl.constexpr = False,
):
    """Fuse pair LayerNorm backward with pair-projection parameter gradients."""
    tl.static_assert(
        not USE_SUFFSTATS or OMIT_LN_BETA,
        "the sufficient-statistics path requires omitted LayerNorm beta",
    )
    tl.static_assert(
        not IS_RMSNORM or OMIT_LN_BETA,
        "RMSNorm has no beta parameter; the launch must omit it",
    )
    # Fused pair-LN backward: from a SINGLE pair read, write grad_pair AND
    # accumulate grad_w_bias[h,p]=sum_BNN db[r,h]*pnorm[r,p] and the grad_ln_pair
    # partials. Eliminates the standalone grad_w_bias pair-read kernel.
    prog = tl.program_id(0)
    p = tl.arange(0, BLOCK_P)
    h = tl.arange(0, BLOCK_H)
    nn = N * N
    row_start = prog * ROWS_PER_PROG
    row_end = tl.minimum(row_start + ROWS_PER_PROG, TOTAL_ROWS)
    # BLOCK_P == DZ compiles exactly the historical validated kernel. Widths
    # that are not a power of two (D_z=384) run the feature axis as NT exact
    # BLOCK_P-wide sub-tiles unrolled at trace time: one pair read, identical
    # LayerNorm-backward math, per-tile register tiles and accumulators instead
    # of one padded vector. The constexpr branch dead-code-eliminates for the
    # exact widths.
    if BLOCK_P == DZ:
        gamma = tl.load(LN_W + p).to(tl.float32)
        if not OMIT_LN_BETA:
            beta = tl.load(LN_B + p).to(tl.float32)
        if FP32_PARAMS:
            gamma = gamma.to(PAIR.dtype.element_ty).to(tl.float32)
            if not OMIT_LN_BETA:
                beta = beta.to(PAIR.dtype.element_ty).to(tl.float32)
        wb = tl.load(
            W_BIAS + h[:, None] * DZ + p[None, :], mask=h[:, None] < H, other=0.0
        ).to(PAIR.dtype.element_ty)
        acc_pw = tl.zeros((BLOCK_P,), tl.float32)
        acc_wbias = tl.zeros((BLOCK_H, BLOCK_P), tl.float32)
        # TMA block pointers for the contiguous [BLOCK_R,DZ] pair READ and grad_pair
        # WRITE. boundary_check(0) masks the final partial block exactly like the old
        # row_mask (loop start steps by BLOCK_R up to row_end, a BLOCK_R multiple of
        # row_start except the last program where row_end==TOTAL_ROWS).
        pair_bp = tl.make_block_ptr(
            PAIR, (TOTAL_ROWS, DZ), (DZ, 1), (row_start, 0), (BLOCK_R, BLOCK_P), (1, 0)
        )
        gp_bp = tl.make_block_ptr(
            GRAD_PAIR,
            (TOTAL_ROWS, DZ),
            (DZ, 1),
            (row_start, 0),
            (BLOCK_R, BLOCK_P),
            (1, 0),
        )
        for start in range(row_start, row_end, BLOCK_R):
            rows = start + tl.arange(0, BLOCK_R)
            row_mask = rows < row_end
            # Invalid rows enter parameter reductions; zero rstd/db cannot mask NaNs.
            x = tl.load(
                pair_bp,
                boundary_check=(0,),
                padding_option="zero",
                eviction_policy="evict_first",
            ).to(tl.float32)
            mean = tl.load(MEAN + rows, mask=row_mask, other=0.0).to(tl.float32)
            rstd = tl.load(RSTD + rows, mask=row_mask, other=0.0).to(tl.float32)
            xhat = (x - mean[:, None]) * rstd[:, None]
            bidx = rows // nn
            rem = rows - bidx * nn
            db = tl.load(
                DBIAS + bidx[:, None] * (H * nn) + h[None, :] * nn + rem[:, None],
                mask=row_mask[:, None] & (h[None, :] < H),
                other=0.0,
            ).to(PAIR.dtype.element_ty)
            dy = tl.dot(db, wb, input_precision="tf32")
            dyg = dy * gamma[None, :]
            sum1 = tl.sum(dyg, axis=1)
            sum2 = tl.sum(dyg * xhat, axis=1)
            dx = (dyg - (sum1[:, None] + xhat * sum2[:, None]) / DZ) * rstd[:, None]
            tl.store(gp_bp, dx.to(GRAD_PAIR.dtype.element_ty), boundary_check=(0,))
            if USE_SUFFSTATS:
                acc_wbias += tl.dot(
                    tl.trans(db),
                    xhat.to(PAIR.dtype.element_ty),
                    input_precision="tf32",
                )
            else:
                acc_pw += tl.sum(dy * xhat, axis=0)
                if OMIT_LN_BETA:
                    pnorm = (xhat * gamma[None, :]).to(PAIR.dtype.element_ty)
                else:
                    pnorm = (xhat * gamma[None, :] + beta[None, :]).to(
                        PAIR.dtype.element_ty
                    )
                acc_wbias += tl.dot(tl.trans(db), pnorm, input_precision="tf32")
            pair_bp = tl.advance(pair_bp, (BLOCK_R, 0))
            gp_bp = tl.advance(gp_bp, (BLOCK_R, 0))
        # Keep the fallback statement order intact to preserve its validated Triton schedule.
        if USE_SUFFSTATS:
            tl.store(
                PART_WBIAS + (prog * BLOCK_H + h)[:, None] * DZ + p[None, :],
                acc_wbias,
                mask=h[:, None] < H,
            )
        else:
            tl.store(PART_W + prog * DZ + p, acc_pw)
            tl.store(
                PART_WBIAS + (prog * BLOCK_H + h)[:, None] * DZ + p[None, :],
                acc_wbias,
                mask=h[:, None] < H,
            )
    else:
        # The only tiled specialization is the SM90 RMSNorm D_z=384 path.
        tl.static_assert(IS_RMSNORM, "the tiled pair path requires RMSNorm")
        tl.static_assert(DZ == 384, "the tiled pair path requires D_z=384")
        tl.static_assert(BLOCK_P == 128, "the tiled pair path requires 128-wide tiles")
        p0 = p
        p1 = BLOCK_P + p
        p2 = 2 * BLOCK_P + p
        gamma0 = tl.load(LN_W + p0).to(tl.float32)
        gamma1 = tl.load(LN_W + p1).to(tl.float32)
        gamma2 = tl.load(LN_W + p2).to(tl.float32)
        if FP32_PARAMS:
            gamma0 = gamma0.to(tl.bfloat16).to(tl.float32)
            gamma1 = gamma1.to(tl.bfloat16).to(tl.float32)
            gamma2 = gamma2.to(tl.bfloat16).to(tl.float32)
        wb0 = tl.load(
            W_BIAS + h[:, None] * DZ + p0[None, :], mask=h[:, None] < H, other=0.0
        ).to(tl.bfloat16)
        wb1 = tl.load(
            W_BIAS + h[:, None] * DZ + p1[None, :], mask=h[:, None] < H, other=0.0
        ).to(tl.bfloat16)
        wb2 = tl.load(
            W_BIAS + h[:, None] * DZ + p2[None, :], mask=h[:, None] < H, other=0.0
        ).to(tl.bfloat16)
        acc_pw0 = tl.zeros((BLOCK_P,), tl.float32)
        acc_pw1 = tl.zeros((BLOCK_P,), tl.float32)
        acc_pw2 = tl.zeros((BLOCK_P,), tl.float32)
        acc_wbias0 = tl.zeros((BLOCK_H, BLOCK_P), tl.float32)
        acc_wbias1 = tl.zeros((BLOCK_H, BLOCK_P), tl.float32)
        acc_wbias2 = tl.zeros((BLOCK_H, BLOCK_P), tl.float32)
        pair_bp0 = tl.make_block_ptr(
            PAIR, (TOTAL_ROWS, DZ), (DZ, 1), (row_start, 0), (BLOCK_R, BLOCK_P), (1, 0)
        )
        pair_bp1 = tl.make_block_ptr(
            PAIR,
            (TOTAL_ROWS, DZ),
            (DZ, 1),
            (row_start, BLOCK_P),
            (BLOCK_R, BLOCK_P),
            (1, 0),
        )
        pair_bp2 = tl.make_block_ptr(
            PAIR,
            (TOTAL_ROWS, DZ),
            (DZ, 1),
            (row_start, 2 * BLOCK_P),
            (BLOCK_R, BLOCK_P),
            (1, 0),
        )
        gp_bp0 = tl.make_block_ptr(
            GRAD_PAIR,
            (TOTAL_ROWS, DZ),
            (DZ, 1),
            (row_start, 0),
            (BLOCK_R, BLOCK_P),
            (1, 0),
        )
        gp_bp1 = tl.make_block_ptr(
            GRAD_PAIR,
            (TOTAL_ROWS, DZ),
            (DZ, 1),
            (row_start, BLOCK_P),
            (BLOCK_R, BLOCK_P),
            (1, 0),
        )
        gp_bp2 = tl.make_block_ptr(
            GRAD_PAIR,
            (TOTAL_ROWS, DZ),
            (DZ, 1),
            (row_start, 2 * BLOCK_P),
            (BLOCK_R, BLOCK_P),
            (1, 0),
        )
        for start in range(row_start, row_end, BLOCK_R):
            rows = start + tl.arange(0, BLOCK_R)
            row_mask = rows < row_end
            rstd = tl.load(RSTD + rows, mask=row_mask, other=0.0).to(tl.float32)
            bidx = rows // nn
            rem = rows - bidx * nn
            db = tl.load(
                DBIAS + bidx[:, None] * (H * nn) + h[None, :] * nn + rem[:, None],
                mask=row_mask[:, None] & (h[None, :] < H),
                other=0.0,
            ).to(tl.bfloat16)
            # Define tail rows before xhat feeds the row-reduced parameter partials.
            x0 = tl.load(
                pair_bp0,
                boundary_check=(0,),
                padding_option="zero",
                eviction_policy="evict_first",
            ).to(tl.float32)
            x1 = tl.load(
                pair_bp1,
                boundary_check=(0,),
                padding_option="zero",
                eviction_policy="evict_first",
            ).to(tl.float32)
            x2 = tl.load(
                pair_bp2,
                boundary_check=(0,),
                padding_option="zero",
                eviction_policy="evict_first",
            ).to(tl.float32)
            xhat0 = x0 * rstd[:, None]
            xhat1 = x1 * rstd[:, None]
            xhat2 = x2 * rstd[:, None]
            dy0 = tl.dot(db, wb0, input_precision="tf32")
            dy1 = tl.dot(db, wb1, input_precision="tf32")
            dy2 = tl.dot(db, wb2, input_precision="tf32")
            dyg0 = dy0 * gamma0[None, :]
            dyg1 = dy1 * gamma1[None, :]
            dyg2 = dy2 * gamma2[None, :]
            sum2 = (
                tl.sum(dyg0 * xhat0, axis=1)
                + tl.sum(dyg1 * xhat1, axis=1)
                + tl.sum(dyg2 * xhat2, axis=1)
            )
            dx0 = (dyg0 - xhat0 * sum2[:, None] / DZ) * rstd[:, None]
            dx1 = (dyg1 - xhat1 * sum2[:, None] / DZ) * rstd[:, None]
            dx2 = (dyg2 - xhat2 * sum2[:, None] / DZ) * rstd[:, None]
            tl.store(gp_bp0, dx0.to(GRAD_PAIR.dtype.element_ty), boundary_check=(0,))
            tl.store(gp_bp1, dx1.to(GRAD_PAIR.dtype.element_ty), boundary_check=(0,))
            tl.store(gp_bp2, dx2.to(GRAD_PAIR.dtype.element_ty), boundary_check=(0,))
            if USE_SUFFSTATS:
                acc_wbias0 += tl.dot(
                    tl.trans(db),
                    xhat0.to(tl.bfloat16),
                    input_precision="tf32",
                )
                acc_wbias1 += tl.dot(
                    tl.trans(db),
                    xhat1.to(tl.bfloat16),
                    input_precision="tf32",
                )
                acc_wbias2 += tl.dot(
                    tl.trans(db),
                    xhat2.to(tl.bfloat16),
                    input_precision="tf32",
                )
            else:
                acc_pw0 += tl.sum(dy0 * xhat0, axis=0)
                acc_pw1 += tl.sum(dy1 * xhat1, axis=0)
                acc_pw2 += tl.sum(dy2 * xhat2, axis=0)
                pnorm0 = (xhat0 * gamma0[None, :]).to(tl.bfloat16)
                pnorm1 = (xhat1 * gamma1[None, :]).to(tl.bfloat16)
                pnorm2 = (xhat2 * gamma2[None, :]).to(tl.bfloat16)
                acc_wbias0 += tl.dot(tl.trans(db), pnorm0, input_precision="tf32")
                acc_wbias1 += tl.dot(tl.trans(db), pnorm1, input_precision="tf32")
                acc_wbias2 += tl.dot(tl.trans(db), pnorm2, input_precision="tf32")
            pair_bp0 = tl.advance(pair_bp0, (BLOCK_R, 0))
            pair_bp1 = tl.advance(pair_bp1, (BLOCK_R, 0))
            pair_bp2 = tl.advance(pair_bp2, (BLOCK_R, 0))
            gp_bp0 = tl.advance(gp_bp0, (BLOCK_R, 0))
            gp_bp1 = tl.advance(gp_bp1, (BLOCK_R, 0))
            gp_bp2 = tl.advance(gp_bp2, (BLOCK_R, 0))
        wrow = (prog * BLOCK_H + h)[:, None] * DZ
        if USE_SUFFSTATS:
            tl.store(PART_WBIAS + wrow + p0[None, :], acc_wbias0, mask=h[:, None] < H)
            tl.store(PART_WBIAS + wrow + p1[None, :], acc_wbias1, mask=h[:, None] < H)
            tl.store(PART_WBIAS + wrow + p2[None, :], acc_wbias2, mask=h[:, None] < H)
        else:
            tl.store(PART_W + prog * DZ + p0, acc_pw0)
            tl.store(PART_W + prog * DZ + p1, acc_pw1)
            tl.store(PART_W + prog * DZ + p2, acc_pw2)
            tl.store(PART_WBIAS + wrow + p0[None, :], acc_wbias0, mask=h[:, None] < H)
            tl.store(PART_WBIAS + wrow + p1[None, :], acc_wbias1, mask=h[:, None] < H)
            tl.store(PART_WBIAS + wrow + p2[None, :], acc_wbias2, mask=h[:, None] < H)


@triton.jit
def _dout_gate_bwd_delta_kernel(
    DOUT,
    W_OUT,
    G,
    ATTN_OUT,
    DO,
    DG,
    DELTA,
    N: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_K: tl.constexpr,
    BLOCK_D: tl.constexpr,
    H: tl.constexpr,
    DH: tl.constexpr,
    C: tl.constexpr,
    ROUND_FP16: tl.constexpr,
):
    """Fuse ``dy = d_out @ w_out`` with gate backward and row-delta reduction.

    Each program owns one token tile and one head, so its output columns exactly cover
    the reduction domain for FlashAttention's delta. This removes the M*C FP32 dy
    materialization and the following gate launch while preserving low-precision operands and
    FP32 accumulation used by the separate implementation.
    """
    pid_m = tl.program_id(0)
    pid_bh = tl.program_id(1)
    h = pid_bh % H
    b = pid_bh // H
    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_d = tl.arange(0, BLOCK_D)
    offs_k = tl.arange(0, BLOCK_K)
    token = b * N + offs_m
    dmask = offs_d < DH
    acc = tl.zeros((BLOCK_M, BLOCK_D), tl.float32)
    for k0 in range(0, C, BLOCK_K):
        k = k0 + offs_k
        dout = tl.load(
            DOUT + token[:, None] * C + k[None, :],
            mask=(offs_m[:, None] < N) & (k[None, :] < C),
            other=0.0,
        ).to(DOUT.dtype.element_ty)
        w = tl.load(
            W_OUT + k[:, None] * C + h * DH + offs_d[None, :],
            mask=(k[:, None] < C) & dmask[None, :],
            other=0.0,
        ).to(DOUT.dtype.element_ty)
        acc += tl.dot(dout, w, input_precision="tf32")

    base = token[:, None] * C + h * DH + offs_d[None, :]
    mask = (offs_m[:, None] < N) & dmask[None, :]
    g = tl.load(G + base, mask=mask, other=0.0).to(tl.float32)
    o = tl.load(ATTN_OUT + base, mask=mask, other=0.0).to(tl.float32)
    sig = 1.0 / (1.0 + tl.exp(-g))
    if ROUND_FP16:
        acc = acc.to(DO.dtype.element_ty).to(tl.float32)
        sig = sig.to(DG.dtype.element_ty).to(tl.float32)
    do = acc * sig
    dg = acc * o * sig * (1.0 - sig)
    if ROUND_FP16:
        dg = dg.to(DG.dtype.element_ty).to(tl.float32)
    # Delta and the attention backward dot must use the same stored dO.
    do = do.to(DO.dtype.element_ty).to(tl.float32)
    tl.store(DO + base, do, mask=mask)
    tl.store(DG + base, dg.to(DG.dtype.element_ty), mask=mask)
    tl.store(
        DELTA + pid_bh * N + offs_m,
        tl.sum(do * o, axis=1),
        mask=offs_m < N,
    )


@triton.jit
def _gate_bwd_delta_gen_kernel(
    DY,
    G,
    O,  # noqa: E741
    DO,
    DG,
    DELTA,
    N: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_D: tl.constexpr,
    H: tl.constexpr,
    DH: tl.constexpr,
    C: tl.constexpr,
    ROUND_FP16: tl.constexpr,
):
    """Apply gate backward and flash-attention delta after a separate dY GEMM."""
    # Backward gate + flash-attn delta from SAVED pre-gate attention output O.
    # do = dy*sig(g); dg = dy*o*sig*(1-sig); delta = sum_d do*o. General over H/DH.
    pid_m = tl.program_id(0)
    pid_bh = tl.program_id(1)
    h = pid_bh % H
    b = pid_bh // H
    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_d = tl.arange(0, BLOCK_D)
    dvm = offs_d[None, :] < DH
    base = (b * N + offs_m[:, None]) * C + h * DH + offs_d[None, :]
    m2 = (offs_m[:, None] < N) & dvm
    dy = tl.load(DY + base, mask=m2, other=0.0).to(tl.float32)
    g = tl.load(G + base, mask=m2, other=0.0).to(tl.float32)
    o = tl.load(O + base, mask=m2, other=0.0).to(tl.float32)
    sig = 1.0 / (1.0 + tl.exp(-g))
    do_v = dy * sig
    dg_v = dy * o * sig * (1.0 - sig)
    if ROUND_FP16:
        dg_v = dg_v.to(DG.dtype.element_ty).to(tl.float32)
    # save_lowp stores BF16 dO too; retain its rounding in the delta reduction.
    do_v = do_v.to(DO.dtype.element_ty).to(tl.float32)
    tl.store(DO + base, do_v, mask=m2)
    tl.store(DG + base, dg_v.to(DG.dtype.element_ty), mask=m2)
    delta = tl.sum(do_v * o, axis=1)
    tl.store(DELTA + b * (H * N) + h * N + offs_m, delta, mask=offs_m < N)


@triton.jit
def _grad_wbias_reduce_gen_kernel(
    PART_WB,
    PART_WLN,
    OUT_WB,
    OUT_WLN,
    OUT_BLN,
    OUT_BPZ,
    NPROG: tl.constexpr,
    H: tl.constexpr,
    DZ: tl.constexpr,
    BLOCK_P: tl.constexpr,
    BLOCK_H: tl.constexpr,
    WRITE_BPZ: tl.constexpr,
):
    """Reduce pair-projection and LayerNorm parameter-gradient partials."""
    # Reduce both per-program outputs in one launch. Lanes [0,H) reduce grad_w_bias;
    # lane H reduces grad_w_ln and materializes the exact-zero grad_b_ln.
    pb = tl.program_id(0)
    h = tl.program_id(1)
    p = pb * BLOCK_P + tl.arange(0, BLOCK_P)
    if h == H:
        acc = tl.zeros((BLOCK_P,), tl.float32)
        for prog in range(0, NPROG):
            acc += tl.load(PART_WLN + prog * DZ + p, mask=p < DZ, other=0.0).to(
                tl.float32
            )
        tl.store(OUT_WLN + p, acc, mask=p < DZ)
        tl.store(OUT_BLN + p, 0.0, mask=p < DZ)
        if WRITE_BPZ and pb == 0:
            heads = tl.arange(0, BLOCK_H)
            tl.store(OUT_BPZ + heads, 0.0, mask=heads < H)
    else:
        acc = tl.zeros((BLOCK_P,), tl.float32)
        for prog in range(0, NPROG):
            acc += tl.load(
                PART_WB + (prog * BLOCK_H + h) * DZ + p,
                mask=p < DZ,
                other=0.0,
            ).to(tl.float32)
        tl.store(OUT_WB + h * DZ + p, acc, mask=p < DZ)


@triton.jit
def _pair_sufficient_stats_finalize_kernel(
    RAW,
    W_BIAS,
    LN_W,
    PAIR_REF,
    OUT_WBIAS,
    OUT_WLN,
    OUT_BLN,
    OUT_BPZ,
    H: tl.constexpr,
    DZ: tl.constexpr,
    BLOCK_P: tl.constexpr,
    BLOCK_H: tl.constexpr,
    FP32_PARAMS: tl.constexpr,
    BF16_PARAM_ROUNDING: tl.constexpr,
    HAS_BPZ: tl.constexpr,
):
    """Finalize the sufficient-statistics pair-gradient reduction.

    Default on B200; forced on the SM90 RMSNorm D_z=384 route.
    ``BF16_PARAM_ROUNDING`` selects the dtype FP32 parameters are rounded
    through (BF16 on that route, the pair storage dtype otherwise) so the
    parameter gradients see the same operand precision as the pair kernels.
    """
    pb = tl.program_id(0)
    p = pb * BLOCK_P + tl.arange(0, BLOCK_P)
    h = tl.arange(0, BLOCK_H)
    mask = (h[:, None] < H) & (p[None, :] < DZ)
    raw = tl.load(RAW + h[:, None] * DZ + p[None, :], mask=mask, other=0.0).to(
        tl.float32
    )
    wb = tl.load(W_BIAS + h[:, None] * DZ + p[None, :], mask=mask, other=0.0).to(
        tl.bfloat16 if BF16_PARAM_ROUNDING else PAIR_REF.dtype.element_ty
    )
    gamma = tl.load(LN_W + p, mask=p < DZ, other=0.0).to(tl.float32)
    if FP32_PARAMS:
        gamma = gamma.to(
            tl.bfloat16 if BF16_PARAM_ROUNDING else PAIR_REF.dtype.element_ty
        ).to(tl.float32)
    grad_wbias = raw * gamma[None, :]
    grad_wln = tl.sum(wb * raw, axis=0)
    tl.store(OUT_WBIAS + h[:, None] * DZ + p[None, :], grad_wbias, mask=mask)
    tl.store(OUT_WLN + p, grad_wln, mask=p < DZ)
    tl.store(OUT_BLN + p, 0.0, mask=p < DZ)
    if HAS_BPZ and pb == 0:
        heads = tl.arange(0, BLOCK_H)
        tl.store(OUT_BPZ + heads, 0.0, mask=heads < H)
