# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: LicenseRef-NvidiaProprietary
#
# NVIDIA CORPORATION, its affiliates and licensors retain all intellectual
# property and proprietary rights in and to this material, related
# documentation and any modifications thereto. Any use, reproduction,
# disclosure or distribution of this material and related documentation
# without an express license agreement from NVIDIA CORPORATION or
# its affiliates is strictly prohibited.
# ruff: noqa


import cutlass
import cutlass.cute as cute
from cutlass import BFloat16, Float32

from ..dsl import emission
from ..dsl import global_access as ga
from ..dsl import pdl_ops as pdl
from ..schema.enums import TmemLeaseKind
from .common import model_attributes


# ---------------------------------------------------------------------------
# LayerNorm folding.  LN is a per-row affine map, so for any weight W
#   LN(z) W^T = rstd * (z Wc^T) + v,   Wc_ck = W_ck gamma_k - mean_k(W_ck gamma_k),
#   v_c = sum_k W_ck beta_k + bias_c.
# Centering over k absorbs the row-mean term, so the GEMMs consume the raw
# activations (x, prod) and their epilogues only need rstd per row.
# ---------------------------------------------------------------------------
@model_attributes(
    "C", "D", "TN", "NT", "NBp", "R", "has_bias", "wrows", "ROWS_PER_CTA", "block"
)
class WFold:
    """Folded/packed bf16 weights plus fp32 epilogue vectors, one warp per weight row.

    uv layout (fp32): [u_cat(R) | v_cat(R) | u_go(C) | v_go(C) | u_po(C) | v_po(C)]
    with R = NBp*NT rows of the packed projection weight (u = 0 with centering).
    Gate rows (g, go) store 0.5*v so epilogues directly get the tanh argument of
    sigmoid(z) = 0.5 + 0.5*tanh(z/2).
    """

    barrier_init = ()  # the kernel's barrier groups in init order, its row's twin: none
    tmem_lease = TmemLeaseKind.NONE  # no TmemLease

    def __init__(self, row, model):
        self.row, self.model = row, model

    @property
    def has_v_in(self):
        return self.model.v_in_eff

    @property
    def has_v_out(self):
        return self.model.v_out_eff

    @cute.jit
    def __call__(
        self,
        mWp: cute.Tensor,
        mWg: cute.Tensor,
        mWgo: cute.Tensor,
        mWpo: cute.Tensor,
        mGin: cute.Tensor,
        mBin: cute.Tensor,
        mGout: cute.Tensor,
        mBout: cute.Tensor,
        mBp: cute.Tensor,
        mBg: cute.Tensor,
        mBgo: cute.Tensor,
        mBpo: cute.Tensor,
        mWcat: cute.Tensor,
        mWgo2: cute.Tensor,
        mWpo2: cute.Tensor,
        mUV: cute.Tensor,
        stream,
    ):
        emission.begin(self)
        self.kernel(
            mWp,
            mWg,
            mWgo,
            mWpo,
            mGin,
            mBin,
            mGout,
            mBout,
            mBp,
            mBg,
            mBgo,
            mBpo,
            mWcat,
            mWgo2,
            mWpo2,
            mUV,
        ).launch(
            grid=[self.model.grid(), 1, 1],
            block=[self.block, 1, 1],  # ROWS_PER_CTA warps, one row each
            stream=stream,
            use_pdl=pdl.PDL_ENABLED,
        )
        emission.end(pdl.PDL_ENABLED, (1, 1, 1))

    @cute.kernel
    def kernel(
        self,
        mWp: cute.Tensor,
        mWg: cute.Tensor,
        mWgo: cute.Tensor,
        mWpo: cute.Tensor,
        mGin: cute.Tensor,
        mBin: cute.Tensor,
        mGout: cute.Tensor,
        mBout: cute.Tensor,
        mBp: cute.Tensor,
        mBg: cute.Tensor,
        mBgo: cute.Tensor,
        mBpo: cute.Tensor,
        mWcat: cute.Tensor,
        mWgo2: cute.Tensor,
        mWpo2: cute.Tensor,
        mUV: cute.Tensor,
    ):
        tidx, _, _ = cute.arch.thread_idx()
        bidx, _, _ = cute.arch.block_idx()
        # PDL launch: wait for the previous grid before reading anything (the weights may be its outputs); the
        # projection GEMM (PDL) may then start its x statistics right away
        pdl.wait("all")
        pdl.trigger("all")
        warp = tidx // 32
        lane = tidx % 32
        gr = bidx * self.ROWS_PER_CTA + warp
        R = self.R
        C = self.C
        if gr < R:
            blk = gr // self.NT
            i = gr - blk * self.NT
            if i < self.TN:
                self._fold_row(
                    mWp,
                    blk * self.TN + i,
                    mGin,
                    mBin,
                    mBp,
                    mWcat,
                    gr,
                    "wcat",
                    mUV,
                    gr,
                    R + gr,
                    C,
                    lane,
                    self.has_v_in,
                )
            else:
                self._fold_row(
                    mWg,
                    blk * self.TN + i - self.TN,
                    mGin,
                    mBin,
                    mBg,
                    mWcat,
                    gr,
                    "wcat",
                    mUV,
                    gr,
                    R + gr,
                    C,
                    lane,
                    self.has_v_in,
                    0.5,
                )
        elif gr < R + C:
            c = gr - R
            self._fold_row(
                mWgo,
                c,
                mGin,
                mBin,
                mBgo,
                mWgo2,
                c,
                "wgo",
                mUV,
                2 * R + c,
                2 * R + C + c,
                C,
                lane,
                self.has_v_out,
                0.5,
            )
        elif gr < R + 2 * C:
            c = gr - R - C
            self._fold_row(
                mWpo,
                c,
                mGout,
                mBout,
                mBpo,
                mWpo2,
                c,
                "wpo",
                mUV,
                2 * R + 2 * C + c,
                2 * R + 3 * C + c,
                self.D,
                lane,
                self.has_v_out,
            )

    @cute.jit
    def _fold_row(
        self,
        mW: cute.Tensor,
        src_row,
        mG: cute.Tensor,
        mBeta: cute.Tensor,
        mBias: cute.Tensor,
        mDst: cute.Tensor,
        dst_row,
        dst: cutlass.Constexpr,
        mUV: cute.Tensor,
        u_idx,
        v_idx,
        K: cutlass.Constexpr,
        lane,
        has_v: cutlass.Constexpr,
        scale: cutlass.Constexpr = 1.0,
    ):
        NJ = (K + 255) // 256
        fr = cute.make_rmem_tensor((NJ, 8), Float32)
        fr.fill(0.0)
        vs = Float32(0.0)
        for j in cutlass.range_constexpr(NJ):
            kv = lane + 32 * j
            if kv * 8 < K:
                w8 = cute.make_rmem_tensor((1, 8), BFloat16)
                g8 = cute.make_rmem_tensor((1, 8), BFloat16)
                if cutlass.const_expr(has_v):
                    b8 = cute.make_rmem_tensor((1, 8), BFloat16)
                cute.autovec_copy(
                    ga.vload(
                        "all", "weights", cute.local_tile(mW, (1, 8), (src_row, kv))
                    ),
                    w8,
                )
                cute.autovec_copy(
                    ga.vload(
                        "all",
                        "weights",
                        cute.local_tile(
                            cute.make_tensor(
                                mG.iterator, cute.make_layout((1, K), stride=(0, 1))
                            ),
                            (1, 8),
                            (0, kv),
                        ),
                    ),
                    g8,
                )
                if cutlass.const_expr(has_v):
                    cute.autovec_copy(
                        ga.vload(
                            "all",
                            "weights",
                            cute.local_tile(
                                cute.make_tensor(
                                    mBeta.iterator,
                                    cute.make_layout((1, K), stride=(0, 1)),
                                ),
                                (1, 8),
                                (0, kv),
                            ),
                        ),
                        b8,
                    )
                for e in cutlass.range_constexpr(8):
                    w = Float32(w8[e])
                    fr[j, e] = w * Float32(g8[e])
                    if cutlass.const_expr(has_v):
                        vs = vs + w * Float32(b8[e])
        # mean anchored at the row's first element: identical rows give an exactly
        # zero centered row (the constant-input probes rely on exact cancellation)
        anc = cute.arch.shuffle_sync(fr[0, 0], 0)
        us = Float32(0.0)
        for j in cutlass.range_constexpr(NJ):
            kv = lane + 32 * j
            if kv * 8 < K:
                for e in cutlass.range_constexpr(8):
                    us = us + (fr[j, e] - anc)
        us = cute.arch.warp_reduction_sum(us)
        vs = cute.arch.warp_reduction_sum(vs)
        wmean = anc + us / Float32(K)
        for j in cutlass.range_constexpr(NJ):
            kv = lane + 32 * j
            if kv * 8 < K:
                o8 = cute.make_rmem_tensor((1, 8), BFloat16)
                for e in cutlass.range_constexpr(8):
                    o8[e] = (fr[j, e] - wmean).to(BFloat16)
                cute.autovec_copy(
                    o8,
                    ga.vstore("all", dst, cute.local_tile(mDst, (1, 8), (dst_row, kv))),
                )
        if lane == 0:
            mUV[u_idx] = ga.write("all", "uv", Float32(0.0))
            if cutlass.const_expr(has_v):
                if cutlass.const_expr(self.has_bias):
                    mUV[v_idx] = ga.write(
                        "all",
                        "uv",
                        (vs + Float32(ga.read("all", "bias", mBias[src_row]))) * scale,
                    )
                else:
                    mUV[v_idx] = ga.write("all", "uv", vs * scale)
