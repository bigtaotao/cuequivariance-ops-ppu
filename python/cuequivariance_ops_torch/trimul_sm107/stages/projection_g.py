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
from cutlass import BFloat16, Float32, Int32
from cutlass.cute.nvgpu import cpasync, tcgen05

from ..dsl import emission
from ..dsl import pdl_ops as pdl
from ..dsl.storage import make_storage
from ..schema.enums import (
    BarrierInit,
    TmemLeaseKind,
    WeightRing,
    XTileBuffers,
    XTileCopy,
)
from ..schema.widths import GLocation
from .common import model_attributes
from .projection import ResidentXGemm


# ---------------------------------------------------------------------------
# ProjGemmAR (projection.py; one x buffer, the half-slot ring, the tile-boundary x copies) plus the OUTPUT stage's gate
# GEMM (the O6 composition): after a row tile's NB T-units
# come NG gate units, one W'go chunk of TN rows each (B through the same half-slot ring, 8 MMAs on the resident x tile into
# one accumulator slot), whose epilogue writes g[row, c] = sigmoid(rstd_x acc + v_go) bf16 position-major into the g buffer
# (one (64 ch, 8 pos, 2 halves, 16) TMA box of 256 B rows per unit from a SW128 staging tile; the buffer is the output
# tensor itself under GLocation.OUTPUT_IN_PLACE, the fp32 workspace's view behind rstd under WORKSPACE_VIEW) -- the
# output kernel (OutGemmRP) then has one GEMM.  The tile's last reader of the x image is gate unit NG - 1 (the x_free
# commits and the next tile's copies move there).
#   T[h*B+b, d, r] = (rs*acc_p+v_p) * sigmoid(rs*acc_g+v_g) * mask   (channel-major);  g[r, c] = sigmoid(rs acc_go + v_go)
# ---------------------------------------------------------------------------
@model_attributes(
    "C",
    "D",
    "TN",
    "NT",
    "NB",
    "tma_store",
    "V",
    "BK",
    "num_k",
    "uv_len",
    "XB",
    "EB",
    "stages",
    "CHUNKS",
    "slot_chunks",
    "ring_slots",
    "weight_ring",
    "x_copy",
    "acc_slots",
    "X_TMEM_COL",
    "tmem_cols",
    "mma_tiler",
    "partition",
    "EPI_WARPS",
    "SW",
    "G",
    "STATS_WARP0",
    "MMA_WARP",
    "TMA_WARP",
    "STORE_WARP0",
    "NUM_WARPS",
    "EPI_REGS",
    "STATS_REGS",
    "CTRL_REGS",
    "NG",
    "NU",
    "uvg_len",
    "g_location",
    "block",
    "tmem_barrier_threads",
)
class ProjGemmARG(ResidentXGemm):
    # whole warpgroups per role so setmaxnreg splits the 64K-register pool:
    # epilogue WG0/WG1 = warps 0-7, statistics WG2 = warps 8-11, control WG3 = warps 12-15

    # the kernel's barrier groups in init order, its row's twin: the statistics, staging and x_free barriers
    # (lane_per_barrier_init), then the pipelines under lane_parallel_arrays
    barrier_init = (BarrierInit.LANE_PER_BARRIER, BarrierInit.LANE_PARALLEL_ARRAY)
    tmem_lease = TmemLeaseKind.EPI_WARP0  # TmemLease(allocator_warp=0)

    def __init__(self, row, model):
        self.row, self.model = row, model
        # the one form this kernel implements: one x buffer, the half-slot ring, the tile-boundary x copies, TMA_BOX
        # stores (the model refuses DIRECT before any resource; this class has no DIRECT body)
        assert row.x_buffers is XTileBuffers.SINGLE, row.name
        assert row.weight_ring is WeightRing.HALF_SLOT, row.name
        assert row.x_copy is XTileCopy.AT_TILE_BOUNDARY, row.name
        assert model.tma_store, row.name
        self.storage_cls = make_storage(model.footprint.fields)

    @property
    def gate_units(self):
        return self.NG

    @property
    def in_place(self):
        return self.model.g_location is GLocation.OUTPUT_IN_PLACE

    @cute.jit
    def __call__(
        self,
        mA: cute.Tensor,
        mB: cute.Tensor,
        mUV: cute.Tensor,
        mRs: cute.Tensor,
        mMask: cute.Tensor,
        mT: cute.Tensor,
        mT4: cute.Tensor,
        mOut: cute.Tensor,
        eps: Float32,
        num_ctas: Int32,
        stream,
    ):
        self._setup_attributes()
        tma_op = cpasync.CopyBulkTensorTileG2SOp(tcgen05.CtaGroup.TWO)
        tma_x = cute.nvgpu.make_tiled_tma_atom_A(
            tma_op,
            mA,
            self.a_smem,
            self.mma_tiler,
            self.tiled_mma_s,
            self.cta_layout_vmnk.shape,
        )
        tma_wcat = cute.nvgpu.make_tiled_tma_atom_B(
            tma_op,
            mB,
            self.b_smem,
            self.mma_tiler,
            self.tiled_mma,
            self.cta_layout_vmnk.shape,
        )
        # W'go (C x C, right behind W'cat in the workspace) as the gate units' B operand through the same ring slots
        C = self.C
        R = self.NB * self.NT
        mWgo = cute.make_tensor(
            mB.iterator + R * C, cute.make_layout((C, C), stride=(C, 1))
        )
        tma_wgo = cute.nvgpu.make_tiled_tma_atom_B(
            tma_op,
            mWgo,
            self.b_smem,
            self.mma_tiler,
            self.tiled_mma,
            self.cta_layout_vmnk.shape,
        )
        # g bf16 [NN, C, B] position-major -- the output tensor itself (in place) or the fp32 workspace right behind rstd
        # (Bn NN floats after mRs) -- viewed (64 ch, 8 pos, C / 64 halves, NN / 8, B) for the (64, 8, 2, 16) store box
        # (a position row's halves 1 KiB apart)
        NN = mA.shape[0]
        Bn = mA.shape[2]
        if cutlass.const_expr(self.in_place):
            # the production form: g into the output tensor itself (out [NN, C, B] bf16 is the same view), read and
            # overwritten in place by OutGemmRP one unit later
            mG5 = cute.make_tensor(
                mOut.iterator,
                cute.make_layout(
                    (64, 8, C // 64, NN // 8, Bn),
                    stride=(1, C, 64, 8 * C, mOut.stride[2]),
                ),
            )
        else:
            mG5 = cute.make_tensor(
                cute.recast_ptr(mRs.iterator + Bn * NN, dtype=BFloat16),
                cute.make_layout(
                    (64, 8, C // 64, NN // 8, Bn),
                    stride=(1, C, 64, 8 * C, cutlass.Int64(NN) * C),
                ),
            )
        tma_g = cpasync.make_tiled_tma_atom(
            cpasync.CopyBulkTensorTileS2GOp(), mG5, self.g_layout, (64, 8, 2, 16)
        )
        # channel-major a/b store: T as an M-major (r, d, h*B+b) matrix, (128 x 32) boxes from
        # swizzled M-major group staging tiles written with stmatrix.trans
        mTc = cute.make_tensor(
            mT.iterator,
            cute.make_layout(
                (mT.shape[1], mT.shape[0], mT.shape[2]),
                stride=(mT.stride[1], mT.stride[0], mT.stride[2]),
            ),
        )
        tma_t = cpasync.make_tiled_tma_atom(
            cpasync.CopyBulkTensorTileS2GOp(),
            mTc,
            cute.slice_(self.epi_t, (None, None, 0)),
            (128, 32),
        )
        emission.begin(self)
        self.kernel(
            self.tiled_mma,
            self.x_tmem,
            self.g_layout,
            tma_x,
            tma_wcat,
            tma_wgo,
            tma_t,
            tma_g,
            self.cta_layout_vmnk,
            mUV,
            mRs,
            mMask,
            mT,
            mT4,
            eps,
        ).launch(
            grid=[num_ctas, 1, 1],
            block=[self.block, 1, 1],
            stream=stream,
            cluster=[2, 1, 1],
            use_pdl=pdl.PDL_ENABLED,
            min_blocks_per_mp=1,  # pins the launch register budget (65536 / threads) the setmaxnreg split redistributes
        )
        emission.end(pdl.PDL_ENABLED, (2, 1, 1))

    @cute.kernel
    def kernel(
        self,
        tiled_mma: cute.TiledMma,
        x_tmem: cute.ComposedLayout,
        g_layout: cute.ComposedLayout,
        tma_x: cpasync.TmaInfo,
        tma_wcat: cpasync.TmaInfo,
        tma_wgo: cpasync.TmaInfo,
        tma_t: cpasync.TmaInfo,
        tma_g: cpasync.TmaInfo,
        cta_layout_vmnk: cute.Layout,
        mUV: cute.Tensor,
        mRs: cute.Tensor,
        mMask: cute.Tensor,
        mT: cute.Tensor,
        mT4: cute.Tensor,
        eps: Float32,
    ):
        self._body(
            tiled_mma,
            x_tmem,
            g_layout,
            tma_x,
            tma_wcat,
            tma_wgo,
            tma_t,
            tma_g,
            cta_layout_vmnk,
            mUV,
            mRs,
            mMask,
            mT,
            mT4,
            eps,
        )


ProjGemmARG.WRITES_OUT = True  # the harness passes the output tensor to the projection stage (g-in-out production pair)
