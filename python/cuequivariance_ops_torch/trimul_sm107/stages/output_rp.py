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


from dataclasses import dataclass

import cutlass
import cutlass.cute as cute
import cutlass.pipeline as pipeline
import cutlass.utils.blackwell_helpers as sm100_utils
from cutlass import BFloat16, Float32, Int32, Int64
from cutlass.cute.nvgpu import cpasync, tcgen05, OperandMajorMode
from cutlass.pipeline import pipeline_init_arrive, pipeline_init_wait
from cutlass._mlir.dialects import nvvm as _nvvm
from cutlass.cutlass_dsl import dsl_user_op

from ..dsl import emission
from ..dsl import global_access as ga
from ..dsl import pdl_ops as pdl
from ..dsl import staging
from ..dsl import tile_load
from ..dsl.gating import GatedEpilogueMath, Same, SmemPairs
from ..dsl.bias import BiasVectorStaging
from ..dsl.barriers import (
    NamedBarrier,
    edge,
    forward_full_to_peer,
    lane_parallel_arrays,
    lane_per_barrier_init,
    release_after_generic_reads,
)
from ..dsl.partition import WorkPartition
from ..dsl.producer import TmaProducer
from ..dsl.stats import ColumnStats
from ..dsl.storage import check_sizes, make_storage
from ..dsl.tmem import TmemLease
from ..schema.enums import BarrierInit, TmemLeaseKind
from ..schema.resources import SM107
from ..schema.widths import GLocation
from .common import model_attributes

LDSM_X4_TRANS = "ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {{$w0}, {$w1}, {$w2}, {$w3}}, [{$r0}];"
TMEM_LANE_STRIDE = (
    65536  # 32-bit elements between consecutive TMEM lanes in the DSL's address layout
)
HALF_CH = (
    64  # channels per 128-byte half of a position's out row (one SW128 staging row)
)
STORE_BOX = (
    HALF_CH,
    8,
    2,
    16,
)  # (channels, positions, halves, position groups of 8): 128 positions x 128 channels


@dsl_user_op
def tcgen05_fence_before_sync(*, loc=None, ip=None):
    # tcgen05.fence::before_thread_sync: the issuing thread's tcgen05 ops are ordered before its following arrive
    _nvvm.tcgen05_fence(_nvvm.Tcgen05FenceKind.BEFORE_THREAD_SYNC, loc=loc, ip=ip)


@dsl_user_op
def tcgen05_fence_after_sync(*, loc=None, ip=None):
    # tcgen05.fence::after_thread_sync: the thread's following tcgen05 ops are ordered after its preceding wait
    _nvvm.tcgen05_fence(_nvvm.Tcgen05FenceKind.AFTER_THREAD_SYNC, loc=loc, ip=ip)


@dataclass(frozen=True)
class Bf16Pairs:
    """(g[base + i], g[base + i + 1]) widened to f32: the gate's bf16 row fragment (read from the staging tile) as the value multiplier."""

    t: object
    base: int

    def __call__(self, i):
        return (
            self.t[self.base + i].to(Float32),
            self.t[self.base + i + 1].to(Float32),
        )


# ---------------------------------------------------------------------------
# OUT_RESIDENT_PROD: one GEMM per 256-position pair tile with the prod tile resident in tensor memory (TS mode):
# acc[pos, c] = prod[pos, :] . W'po[c, :] for the tile's 4 blocks of 128 output channels (units of 8 x m256n128k64 = 2048
# MMA cycles, one of two accumulator slots each).  prod is MN-major and the TS operand must be K-major (tcgen05.cp cannot
# transpose): the tile lands once per tile in a single 128 KiB SMEM buffer (8 k-blocks of 128 x 64) and the statistics
# warps transpose it per k-block with ldmatrix.x4.trans + tcgen05.st.16x256b into 256 TMEM columns behind the
# accumulators, behind the previous tile's last MMA of that k-block (a_free), publishing each k-block to the MMA
# (a_full); they also reduce rstd_o over d of the landed tile (ColumnStats).  W'po streams as B through 16 half-slots of
# one 128-row chunk x 64 K.  The epilogue stores out = (rstd_o acc + v_po) g with the gate plane g the projection's gate
# units wrote (GLocation: in `out` itself, overwritten in place one unit later, or the fp32 workspace's view behind
# rstd), TMA-loaded into the staging tile by the STORE warp right after the previous store drained it and read back with
# LDS: 32x32b TMEM loads (one position per lane), one (128 positions x 128 channels) SW128 staging tile per unit stored
# by one 4-D TMA box of 256 B per position row (the two 128 B halves 1 KiB apart in the walk).
# ---------------------------------------------------------------------------
@model_attributes(
    "C",
    "D",
    "TN",
    "NB",
    "uv_off",
    "V",
    "BK",
    "num_k",
    "EB",
    "stages",
    "acc_slots",
    "A_TMEM_COL",
    "a_tmem_cols",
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
    "block",
    "tmem_barrier_threads",
    "g_location",
)
class OutGemmRP:
    # whole warpgroups per role so setmaxnreg splits the 64K-register pool:
    # epilogue WG0/WG1 = warps 0-7, statistics WG2 = warps 8-11, control WG3 = warps 12-15

    # the kernel's barrier groups in init order, its row's twin: the statistics, staging and A-image barriers
    # (lane_per_barrier_init), then the pipelines under lane_parallel_arrays
    barrier_init = (BarrierInit.LANE_PER_BARRIER, BarrierInit.LANE_PARALLEL_ARRAY)
    tmem_lease = TmemLeaseKind.EPI_WARP0  # TmemLease(allocator_warp=0)

    def __init__(self, row, model):
        self.row, self.model = row, model
        self.storage_cls = make_storage(model.footprint.fields)

    @property
    def has_v(self):
        return self.model.v_eff

    @property
    def in_place(self):
        return self.g_location is GLocation.OUTPUT_IN_PLACE

    def _setup_attributes(self):
        # MMAs and smem layouts from the model; the observed sizes must equal the model's (the resource model's twins, sizes only)
        op_s = tcgen05.MmaF16BF16Op(
            BFloat16,
            Float32,
            (256, self.TN, 16),
            tcgen05.CtaGroup.TWO,
            tcgen05.OperandSource.SMEM,
            OperandMajorMode.MN,
            OperandMajorMode.K,
        )
        self.tiled_mma_s = cute.make_tiled_mma(
            op_s
        )  # the A landing layout / TMA partitioning only
        op = tcgen05.MmaF16BF16Op(
            BFloat16,
            Float32,
            (256, self.TN, 16),
            tcgen05.CtaGroup.TWO,
            tcgen05.OperandSource.TMEM,
            OperandMajorMode.K,
            OperandMajorMode.K,
        )
        self.tiled_mma = cute.make_tiled_mma(op)
        self.a_smem = sm100_utils.make_smem_layout_a(
            self.tiled_mma_s, self.mma_tiler, BFloat16, self.num_k
        )
        # the K-major source layout of the TS A fragment: one "stage" per k-block of 32 TMEM columns
        self.a_tmem = sm100_utils.make_smem_layout_a(
            self.tiled_mma, self.mma_tiler, BFloat16, self.num_k
        )
        self.b_smem = sm100_utils.make_smem_layout_b(
            self.tiled_mma, self.mma_tiler, BFloat16, self.stages
        )
        self.cta_layout_vmnk = cute.tiled_divide(
            cute.make_layout((2, 1, 1)), (self.tiled_mma.thr_id,)
        )
        # staging tiles: 128 B rows r = pos % 8 + 8 half + 16 (pos // 8) under the SW128 swizzle, in the store box's mode order
        self.st_layout = cute.make_composed_layout(
            cute.make_swizzle(3, 4, 3),
            0,
            cute.make_layout(
                STORE_BOX + (self.EB,),
                stride=(1, HALF_CH, 8 * HALF_CH, 16 * HALF_CH, 256 * HALF_CH),
            ),
        )
        check_sizes(
            self.model,
            self.storage_cls,
            {
                "sA": cute.size_in_bytes(BFloat16, self.a_smem),
                "sB": cute.size_in_bytes(BFloat16, self.b_smem),
                "sE_all": cute.size_in_bytes(BFloat16, self.st_layout),
            },
        )

    @cute.jit
    def __call__(
        self,
        mA: cute.Tensor,
        mB: cute.Tensor,
        mA2: cute.Tensor,
        mB2: cute.Tensor,
        mUV: cute.Tensor,
        mRs: cute.Tensor,
        mOut: cute.Tensor,
        eps: Float32,
        nn: Int32,
        num_ctas: Int32,
        stream,
    ):
        # mA = prod (NN, D, B) position-contiguous, mB = W'po (C, D); mA2 = x and mB2 = W'go are the output stage's
        # common operands (the gate GEMM runs in the projection's gate units: unused here)
        self._setup_attributes()
        tma_op = cpasync.CopyBulkTensorTileG2SOp(tcgen05.CtaGroup.TWO)
        tma_a = cute.nvgpu.make_tiled_tma_atom_A(
            tma_op,
            mA,
            self.a_smem,
            self.mma_tiler,
            self.tiled_mma_s,
            self.cta_layout_vmnk.shape,
        )
        tma_w = cute.nvgpu.make_tiled_tma_atom_B(
            tma_op,
            mB,
            self.b_smem,
            self.mma_tiler,
            self.tiled_mma,
            self.cta_layout_vmnk.shape,
        )
        # out (NN, C, B) viewed (64 ch, 8 pos, C / 64 halves, NN / 8, B): the box walks a position row's two halves 1 KiB apart
        C = self.C
        mO5 = cute.make_tensor(
            mOut.iterator,
            cute.make_layout(
                (HALF_CH, 8, C // HALF_CH, mOut.shape[0] // 8, mOut.shape[2]),
                stride=(1, C, HALF_CH, 8 * C, mOut.stride[2]),
            ),
        )
        tma_t = cpasync.make_tiled_tma_atom(
            cpasync.CopyBulkTensorTileS2GOp(),
            mO5,
            cute.slice_(self.st_layout, (None, None, None, None, 0)),
            STORE_BOX,
        )
        # the same box as a load: the unit's g tile into the staging buffer; g sits in out (OUTPUT_IN_PLACE: the same view)
        # or in the fp32 workspace behind rstd (WORKSPACE_VIEW: B NN floats after mRs, the same [NN, C, B] bf16 view)
        if cutlass.const_expr(self.in_place):
            mG5 = mO5
        else:
            mG5 = cute.make_tensor(
                cute.recast_ptr(
                    mRs.iterator + mOut.shape[2] * mOut.shape[0], dtype=BFloat16
                ),
                cute.make_layout(
                    (HALF_CH, 8, C // HALF_CH, mOut.shape[0] // 8, mOut.shape[2]),
                    stride=(1, C, HALF_CH, 8 * C, Int64(mOut.shape[0]) * C),
                ),
            )
        tma_g = cpasync.make_tiled_tma_atom(
            cpasync.CopyBulkTensorTileG2SOp(),
            mG5,
            cute.slice_(self.st_layout, (None, None, None, None, 0)),
            STORE_BOX,
        )
        emission.begin(self)
        self.kernel(
            self.tiled_mma_s,
            self.tiled_mma,
            self.a_tmem,
            self.st_layout,
            tma_a,
            tma_w,
            tma_t,
            tma_g,
            self.cta_layout_vmnk,
            mUV,
            mRs,
            mOut,
            eps,
            nn,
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
        tiled_mma_s: cute.TiledMma,
        tiled_mma: cute.TiledMma,
        a_tmem: cute.ComposedLayout,
        st_layout: cute.ComposedLayout,
        tma_a: cpasync.TmaInfo,
        tma_w: cpasync.TmaInfo,
        tma_t: cpasync.TmaInfo,
        tma_g: cpasync.TmaInfo,
        cta_layout_vmnk: cute.Layout,
        mUV: cute.Tensor,
        mRs: cute.Tensor,
        mOut: cute.Tensor,
        eps: Float32,
        nn: Int32,
    ):
        warp_idx = cute.arch.make_warp_uniform(cute.arch.warp_idx())
        tidx, _, _ = cute.arch.thread_idx()
        bidx, _, _ = cute.arch.block_idx()
        nctas, _, _ = cute.arch.grid_dim()
        mma_warp = self.MMA_WARP
        tma_warp = self.TMA_WARP
        tma = TmaProducer("TMA")
        tma_s = TmaProducer(
            "STORE"
        )  # the STORE warp's g loads carry their own role in the emission record
        gs = staging.GroupStagedTmaStore(
            self.EB, self.row.store_warp_release, "STORE", "out"
        )
        g_operand = (
            "out" if self.in_place else "g"
        )  # the g loads' operand in the emission record (the PDL declaration's)
        V = self.V
        NB = self.NB
        NK = self.num_k
        TN = self.TN
        C = self.C
        EB = self.EB
        BK = self.BK
        rank_v = bidx % V
        is_leader = rank_v == 0
        cid = bidx // V
        ncl = nctas // V
        cl_coord = cta_layout_vmnk.get_flat_coord(
            cute.arch.make_warp_uniform(cute.arch.block_idx_in_cluster())
        )
        a_mask = cpasync.create_tma_multicast_mask(
            cta_layout_vmnk, cl_coord, mcast_mode=2
        )
        b_mask = cpasync.create_tma_multicast_mask(
            cta_layout_vmnk, cl_coord, mcast_mode=1
        )
        pair_mask = cute.make_layout_image_mask(cta_layout_vmnk, cl_coord, mode=0)

        if warp_idx == tma_warp:
            cpasync.prefetch_descriptor(tma_a.atom)
            cpasync.prefetch_descriptor(tma_w.atom)
            cpasync.prefetch_descriptor(tma_t.atom)
            cpasync.prefetch_descriptor(tma_g.atom)

        smem = cutlass.utils.SmemAllocator()
        storage = smem.allocate(self.storage_cls)
        stat_full = storage.stat_full.data_ptr()
        stat_empty = storage.stat_empty.data_ptr()
        st_staged = storage.st_staged.data_ptr()
        st_free = storage.st_free.data_ptr()
        a_free = storage.a_free_mbar.data_ptr()
        a_full = storage.a_full_mbar.data_ptr()
        g_full = storage.g_full_mbar.data_ptr()
        lane_per_barrier_init(
            warp_idx,
            tidx,
            (
                (2, ((stat_full, 32 * self.SW), (stat_empty, 32 * self.EPI_WARPS))),
                # one staging tile per unit: written by all epilogue warps, drained by the store warp, which refills it
                # with the next unit's g tile (g_full: its transaction bytes); st_free is retained layout -- initialised,
                # never arrived or waited (the cycle orders through g_full and st_staged)
                (EB, ((st_staged, self.EPI_WARPS), (st_free, 1), (g_full, 1))),
                # a_free[k]: the tile's last MMA k committed (one arrive per CTA barrier); a_full[k]: k-block k of the next
                # tile stored by both CTAs' statistics warps (collected on the leader's barrier)
                (NK, ((a_free, 1), (a_full, 2 * self.SW))),
            ),
        )
        cute.arch.mbarrier_init_fence()
        tmem_alloc_barrier = NamedBarrier(
            barrier_id=2, num_threads=self.tmem_barrier_threads
        )
        tmem = TmemLease(
            self.tmem_cols,
            storage.tmem_holding_buffer.ptr,
            tmem_alloc_barrier,
            allocator_warp=0,
            two_cta=True,
            dealloc_mbar=storage.tmem_dealloc_mbar.ptr,
            capability=SM107.dsl_capability,
        )
        tmem.init_dealloc_barrier()

        a_bytes = (
            cute.size_in_bytes(BFloat16, cute.select(tma_a.smem_layout, mode=[0, 1, 2]))
            * V
        )
        b_bytes = (
            cute.size_in_bytes(BFloat16, cute.select(tma_w.smem_layout, mode=[0, 1, 2]))
            * V
        )
        with lane_parallel_arrays():
            # the landing's consumers: the statistics warps' releases after the transpose
            pA = pipeline.PipelineTmaUmma.create(
                barrier_storage=storage.a_mbar.data_ptr(),
                num_stages=NK,
                producer_group=pipeline.CooperativeGroup(pipeline.Agent.Thread),
                consumer_group=pipeline.CooperativeGroup(
                    pipeline.Agent.Thread, self.SW
                ),
                tx_count=a_bytes,
                cta_layout_vmnk=cta_layout_vmnk,
                defer_sync=True,
            )
            w_producer, w_consumer = pipeline.PipelineTmaUmma.create(
                barrier_storage=storage.w_mbar.data_ptr(),
                num_stages=self.stages,
                producer_group=pipeline.CooperativeGroup(pipeline.Agent.Thread),
                consumer_group=pipeline.CooperativeGroup(pipeline.Agent.Thread, 1),
                tx_count=b_bytes,
                cta_layout_vmnk=cta_layout_vmnk,
                defer_sync=True,
            ).make_participants()
            acc_producer, acc_consumer = pipeline.PipelineUmmaAsync.create(
                barrier_storage=storage.acc_mbar_ptr.data_ptr(),
                num_stages=self.acc_slots,
                producer_group=pipeline.CooperativeGroup(pipeline.Agent.Thread),
                consumer_group=pipeline.CooperativeGroup(
                    pipeline.Agent.Thread, size=V * self.EPI_WARPS
                ),
                cta_layout_vmnk=cta_layout_vmnk,
                defer_sync=True,
            ).make_participants()
        pipeline_init_arrive(cluster_shape_mn=(V, 1, 1), is_relaxed=True)

        sA = smem.allocate_tensor(
            element_type=BFloat16,
            layout=tma_a.smem_layout.outer,
            byte_alignment=1024,
            swizzle=tma_a.smem_layout.inner,
        )
        sB = smem.allocate_tensor(
            element_type=BFloat16,
            layout=tma_w.smem_layout.outer,
            byte_alignment=1024,
            swizzle=tma_w.smem_layout.inner,
        )
        sUV = smem.allocate_tensor(Float32, cute.make_layout((C,)), 16)
        # per position tile: rstd_o of the CTA's 128 positions, two tiles in flight
        sStat = smem.allocate_tensor(
            Float32, cute.make_layout((2, 128), stride=(128, 1)), 16
        )
        sE = smem.allocate_tensor(
            BFloat16,
            layout=st_layout.outer,
            byte_alignment=1024,
            swizzle=st_layout.inner,
        )
        # the staging tiles as (128 B row, element) for the epilogue's chunk stores; the iterator carries the swizzle
        sE2 = cute.make_tensor(
            sE.iterator,
            cute.make_layout((256, HALF_CH, EB), stride=(HALF_CH, 1, 256 * HALF_CH)),
        )

        tCrB = tiled_mma.make_fragment_B(sB)
        acc_shape = tiled_mma.partition_shape_C(self.mma_tiler[:2])
        tCtAcc_fake = tiled_mma.make_fragment_C(cute.append(acc_shape, self.acc_slots))
        thr_mma_s = tiled_mma_s.get_slice(rank_v)
        thr_mma = tiled_mma.get_slice(rank_v)
        gA = cute.local_tile(
            tma_a.tma_tensor,
            cute.slice_(self.mma_tiler, (None, 0, None)),
            (None, None, None),
        )
        gB = cute.local_tile(
            tma_w.tma_tensor,
            cute.slice_(self.mma_tiler, (0, None, None)),
            (None, None),
        )
        tAsA, tAgA = cpasync.tma_partition(
            tma_a.atom,
            0,
            cute.make_layout(1),
            cute.group_modes(sA, 0, 3),
            cute.group_modes(thr_mma_s.partition_A(gA), 0, 3),
        )
        tBsB, tBgB = cpasync.tma_partition(
            tma_w.atom,
            0,
            cute.make_layout(1),
            cute.group_modes(sB, 0, 3),
            cute.group_modes(thr_mma.partition_B(gB), 0, 3),
        )

        edge("a_full", "TMA", "STATS")
        edge("w_full", "TMA", "MMA")
        edge("acc_full", "MMA", "EPI")
        edge("stat_full", "STATS", "EPI")
        edge("st_staged", "EPI", "STORE")
        edge("a_free_mbar", "MMA", "STATS")
        edge("a_full_mbar", "STATS", "MMA")
        pipeline_init_wait(cluster_shape_mn=(V, 1, 1))
        pdl.trigger("all")

        # per-batch position tiles (positions past NN are zero-filled on load, clipped on store)
        mt_per_b = cute.size(gA, mode=[2])
        num_m_tiles = mt_per_b * cute.size(gA, mode=[4])
        total = num_m_tiles * NB
        t_beg, t_end = WorkPartition(self.partition).range(
            cid, ncl, total, num_m_tiles, NB
        )

        # control warpgroup first in the instruction stream (TMA / MMA / store), then epilogue, then statistics
        if warp_idx >= self.STATS_WARP0 + self.SW:
            cute.arch.warpgroup_reg_dealloc(self.CTRL_REGS)
            if warp_idx == tma_warp:
                m_first = t_beg // NB
                m_last = (t_end - 1) // NB
                b0 = m_first // mt_per_b
                pdl.wait("TMA")
                # prod is the contraction's output: after the wait
                if t_beg < t_end:
                    for k in cutlass.range(NK, unroll=1):
                        st = pipeline.PipelineState(NK, Int32(0), k, Int32(1))
                        pA.producer_acquire(st)
                        tma.load(
                            "prod",
                            tma_a.atom,
                            tAgA[(None, m_first - b0 * mt_per_b, k, b0)],
                            tAsA[(None, k)],
                            pA.producer_get_barrier(st),
                            a_mask,
                        )
                t = t_beg
                cur_m = m_first
                mseq = Int32(1)
                xq = Int32(0)
                while t < t_end:
                    m_t = t // NB
                    n_b = t - m_t * NB
                    first = m_t != cur_m
                    cur_m = m_t
                    if first:
                        xq = Int32(0)
                    # the next tile's prod goes into the single landing once this tile's second unit is reached, after this
                    # unit's weights (its acquire waits for this tile's copy into tensor memory, which needs those weights)
                    do_pf = (xq == 0) & (n_b >= 1) & (m_t < m_last)
                    for k in cutlass.range(NK, unroll=1):
                        h = w_producer.acquire_and_advance()
                        tma.load(
                            "wpo",
                            tma_w.atom,
                            tBgB[(None, n_b, k)],
                            tBsB[(None, h.index)],
                            h.barrier,
                            b_mask,
                        )
                    if do_pf:
                        xq = Int32(1)
                        mn = m_t + 1
                        bn = mn // mt_per_b
                        aph = (mseq % 2) ^ 1
                        for k in cutlass.range(NK, unroll=1):
                            st = pipeline.PipelineState(NK, Int32(0), k, aph)
                            pA.producer_acquire(st)
                            tma.load(
                                "prod",
                                tma_a.atom,
                                tAgA[(None, mn - bn * mt_per_b, k, bn)],
                                tAsA[(None, k)],
                                pA.producer_get_barrier(st),
                                a_mask,
                            )
                        mseq = mseq + 1
                    t = t + 1
                w_producer.tail()

            elif warp_idx == mma_warp:
                tmem.wait()
                tmem_ptr = tmem.base(Float32)
                tCtAcc_base = cute.make_tensor(tmem_ptr, tCtAcc_fake.layout)
                # the A tile in tensor memory (TS operand), one k-block per "stage" behind the accumulators: the TMEM
                # tensor carries the MMA's K-major A-fragment layout (mixed_input_gemm.py's form)
                tCrA = cute.make_tensor(
                    cute.recast_ptr(tmem_ptr + self.A_TMEM_COL, dtype=BFloat16),
                    tiled_mma.make_fragment_A(a_tmem.outer).layout,
                )
                t = t_beg
                cur_m = Int32(-1)
                mseq = Int32(0)
                while t < t_end:
                    m_t = t // NB
                    n_b = t - m_t * NB
                    first = m_t != cur_m
                    last = (n_b == NB - 1) | (t == t_end - 1)
                    cur_m = m_t
                    aph = mseq % 2
                    if is_leader:
                        acc = acc_producer.acquire_and_advance()
                        tAcc = tCtAcc_base[(None, None, None, acc.index)]
                        # a rolled k-loop keeps the MMA sites' descriptors out of the 40-register control warp (STACK 0)
                        for k in cutlass.range(NK, unroll=1):
                            h = w_consumer.wait_and_advance()
                            if first:
                                # k-block k of this tile's A image was stored by both CTAs' statistics warps
                                cute.arch.mbarrier_wait(a_full + k, aph)
                                tcgen05_fence_after_sync()
                            tiled_mma.set(tcgen05.Field.ACCUMULATE, k != 0)
                            cute.gemm(
                                tiled_mma,
                                tAcc,
                                tCrA[(None, None, None, k)],
                                tCrB[(None, None, None, h.index)],
                                tAcc,
                            )
                            h.release()
                            if last & (t < t_end - 1):
                                # the tile's last reader of A k-block k: its completion frees the image columns
                                with cute.arch.elect_one():
                                    tcgen05.commit(
                                        a_free + k, pair_mask, tcgen05.CtaGroup.TWO
                                    )
                        acc.commit()
                    if last:
                        mseq = mseq + 1
                    t = t + 1
                acc_producer.tail()

            elif warp_idx == self.STORE_WARP0:
                # one 4-D TMA box per unit: the unit's 128 positions x 128 channels of out (256 B per position row)
                # g (written by the projection grid) is read here: this warp waits the PDL dependency itself
                pdl.wait("STORE")
                lane = tidx % 32
                g_bytes = cute.size_in_bytes(
                    BFloat16, cute.slice_(st_layout, (None, None, None, None, 0))
                )
                # the first EB units' g tiles into their staging buffers (later ones follow each drained store)
                for bi0 in cutlass.range_constexpr(EB):
                    tg = t_beg + bi0
                    if tg < t_end:
                        m_g = tg // NB
                        n_g = tg - m_g * NB
                        b_g = m_g // mt_per_b
                        gG = cute.local_tile(
                            tma_g.tma_tensor,
                            STORE_BOX + (1,),
                            (0, 0, n_g, 2 * (m_g - b_g * mt_per_b) + rank_v, b_g),
                        )
                        tGs, tGg = cpasync.tma_partition(
                            tma_g.atom,
                            0,
                            cute.make_layout(1),
                            cute.group_modes(sE[(None, None, None, None, bi0)], 0, 4),
                            cute.group_modes(gG, 0, 5),
                        )
                        if lane == 0:
                            cute.arch.mbarrier_arrive_and_expect_tx(
                                g_full + bi0, g_bytes
                            )
                        tma_s.load(g_operand, tma_g.atom, tGg, tGs, g_full + bi0, None)
                sub = Int32(0)
                t = t_beg
                while t < t_end:
                    m_t = t // NB
                    n_b = t - m_t * NB
                    b = m_t // mt_per_b
                    mt = m_t - b * mt_per_b
                    bi = sub % EB
                    cute.arch.mbarrier_wait(st_staged + bi, (sub // EB) % 2)
                    gT = cute.local_tile(
                        tma_t.tma_tensor,
                        STORE_BOX + (1,),
                        (0, 0, n_b, 2 * mt + rank_v, b),
                    )
                    tEs, tEg = cpasync.tma_partition(
                        tma_t.atom,
                        0,
                        cute.make_layout(1),
                        cute.group_modes(sE[(None, None, None, None, bi)], 0, 4),
                        cute.group_modes(gT, 0, 5),
                    )
                    if lane == 0:
                        cute.copy(ga.tma_store("STORE", "out", tma_t.atom), tEs, tEg)
                    cute.arch.cp_async_bulk_commit_group()
                    # the tile is free once this store has read it (AFTER_OWN_READ)
                    cute.arch.cp_async_bulk_wait_group(0, read=True)
                    cute.arch.sync_warp()
                    # the next unit of this buffer takes its g tile now (EB units ahead of its epilogue)
                    tg = t + EB
                    if tg < t_end:
                        m_g = tg // NB
                        n_g = tg - m_g * NB
                        b_g = m_g // mt_per_b
                        gG = cute.local_tile(
                            tma_g.tma_tensor,
                            STORE_BOX + (1,),
                            (0, 0, n_g, 2 * (m_g - b_g * mt_per_b) + rank_v, b_g),
                        )
                        tGs, tGg = cpasync.tma_partition(
                            tma_g.atom,
                            0,
                            cute.make_layout(1),
                            cute.group_modes(sE[(None, None, None, None, bi)], 0, 4),
                            cute.group_modes(gG, 0, 5),
                        )
                        if lane == 0:
                            cute.arch.mbarrier_arrive_and_expect_tx(
                                g_full + bi, g_bytes
                            )
                        tma_s.load(g_operand, tma_g.atom, tGg, tGs, g_full + bi, None)
                    sub = sub + 1
                    t = t + 1
                staging.store_warps_drain(self.row.drain)
            else:
                staging.store_warps_drain(self.row.drain)
        elif warp_idx < self.EPI_WARPS:
            gm = GatedEpilogueMath(self.row.gate_form, self.has_v)
            cute.arch.warpgroup_reg_alloc(self.EPI_REGS)
            pdl.wait("EPI")
            tmem.allocate()
            tmem.wait()
            tmem_ptr = tmem.base(Float32)
            tCtAcc_base = cute.make_tensor(tmem_ptr, tCtAcc_fake.layout)
            acc0 = tCtAcc_base[(None, None, None, 0)]
            acc0_epi = tile_load.subtiles(acc0)
            tiled_t2r = tile_load.EpilogueTileLoader(self.row.epilogue_tile_load).tiled(
                acc0_epi, (128, TN, BK)
            )
            row = (
                tidx % 128
            )  # accumulator row == TMEM lane == position within the CTA's tile
            grp = (
                tidx // 128
            )  # the G epilogue warpgroups split the unit's channels: 64 per group
            lane = tidx % 32
            thr_t2r = tiled_t2r.get_slice(row)
            cAcc_epi = tile_load.coords(TN)
            tTR_c = thr_t2r.partition_D(cAcc_epi)
            fshape = tTR_c[(None, None, None, 0, 0)].shape
            PSH = (TN // 32) // self.G
            rPs = [cute.make_rmem_tensor(fshape, Float32) for _ in range(PSH)]
            ob = cute.make_rmem_tensor((1, 32), BFloat16)
            # the gate row of this unit (64 channels per thread) read from the staging tile
            rG = cute.make_rmem_tensor((PSH * 32,), BFloat16)
            # the thread's staging row: pos % 8 + 8 half + 16 (pos // 8) (its 16 B chunk XOR is pos % 8: conflict-free)
            crow = row % 8 + 8 * grp + 16 * (row // 8)
            v_base = 3 * C  # sUV = v_po; the u vectors are zero (centered weights)
            if cutlass.const_expr(self.has_v):
                BiasVectorStaging(False, 32 * self.EPI_WARPS).stage(
                    sUV,
                    C,
                    tidx,
                    lambda idx, put: put(
                        idx, ga.read("EPI", "uv", mUV[self.uv_off + v_base + idx])
                    ),
                )
            sub = Int32(0)
            t = t_beg
            cur_m = Int32(-1)
            mseq = Int32(0)
            c0 = Float32(0.0)
            while t < t_end:
                m_t = t // NB
                n_b = t - m_t * NB
                if m_t != cur_m:
                    cur_m = m_t
                    sb = mseq % 2
                    cute.arch.mbarrier_wait(stat_full + sb, (mseq // 2) % 2)
                    c0 = sStat[sb, row]
                    cute.arch.mbarrier_arrive(stat_empty + sb)
                    mseq = mseq + 1
                acc = acc_consumer.wait_and_advance()
                accs = tCtAcc_base[(None, None, None, acc.index)]
                tTR = thr_t2r.partition_S(
                    cute.flat_divide(accs[((None, None), 0, 0)], (128, 32))
                )
                # the group's subtiles first, one wait for all of them, then the slot is released before any math
                for si in cutlass.range_constexpr(PSH):
                    cute.copy(
                        tiled_t2r, tTR[(None, None, None, 0, grp * PSH + si)], rPs[si]
                    )
                cute.arch.fence_view_async_tmem_load()
                with cute.arch.elect_one():
                    acc.release()
                bi = sub % EB
                # the unit's g tile landed in this buffer (the store warp loaded it after draining the previous use)
                cute.arch.mbarrier_wait(g_full + bi, (sub // EB) % 2)
                for si in cutlass.range_constexpr(PSH):
                    for q in cutlass.range_constexpr(4):
                        cute.autovec_copy(
                            cute.local_tile(
                                sE2[(None, None, bi)], (1, 8), (crow, 4 * si + q)
                            ),
                            cute.local_tile(rG, (8,), (4 * si + q,)),
                        )
                for si in cutlass.range_constexpr(PSH):
                    sp = grp * PSH + si
                    rP = rPs[si]
                    vb = SmemPairs(sUV, 128 * n_b + 32 * sp)
                    # out = (rstd_o acc + v_po) g; c0 = rstd_o
                    gm.value(rP, 32, Same(c0), vb, Bf16Pairs(rG, 32 * si))
                    for j in cutlass.range_constexpr(32):
                        ob[j] = rP[j].to(BFloat16)
                    for q in cutlass.range_constexpr(4):
                        cute.autovec_copy(
                            cute.local_tile(ob, (1, 8), (0, q)),
                            cute.local_tile(
                                sE2[(None, None, bi)], (1, 8), (crow, 4 * si + q)
                            ),
                        )
                gs.stage_publish(st_staged, 0, bi, lane)
                sub = sub + 1
                t = t + 1
            staging.epilogue_exit(
                self.row.drain,
                NamedBarrier(barrier_id=3, num_threads=32 * self.EPI_WARPS),
                tmem,
                tmem_ptr,
                tma_store=True,
            )
        else:
            cute.arch.warpgroup_reg_dealloc(self.STATS_REGS)
            pdl.wait("STATS")
            sw = warp_idx - self.STATS_WARP0
            lane = tidx % 32
            r = sw * 32 + lane  # the position (TMEM lane) this lane publishes
            # the statistics warps join the TMEM retrieve barrier: they write the A image
            tmem.wait()
            # ---------------- statistics warps: rstd_o over d of the landed prod tile, then its transposed copy into the
            # TMEM A image, per k-block behind the previous tile's last MMA of that k-block
            tmem_ptr = tmem.base(Float32)
            tA32 = cute.make_tensor(
                cute.recast_ptr(tmem_ptr + self.A_TMEM_COL, dtype=Int32),
                cute.make_layout((128, self.a_tmem_cols), stride=(TMEM_LANE_STRIDE, 1)),
            )
            tA32_sub = cute.flat_divide(tA32, (128, 32))
            atom_st = cute.make_copy_atom(
                tcgen05.St16x256bOp(tcgen05.Repetition.x4), Int32
            )
            tiled_st = tcgen05.make_tmem_copy(atom_st, tA32_sub[(None, None, 0, 0)])
            thr_st = tiled_st.get_slice(tidx - 32 * self.STATS_WARP0)
            tTS = thr_st.partition_D(tA32_sub)
            cA = cute.flat_divide(
                cute.make_identity_tensor((128, self.a_tmem_cols)), (128, 32)
            )
            # the thread's store fragment: value c2 + 2 kind + 4 g + 16 h -> (lane t/4 + 8 kind + 16 h, column 2 (t%4) + c2 + 8 g)
            rA = cute.make_rmem_tensor(
                thr_st.partition_S(cA)[(None, None, None, 0, 0)].shape, Int32
            )
            # ldmatrix.x4.trans: lane L addresses row L % 8 of matrix L // 8; matrices (even d pairs, odd d pairs) x
            # (positions 0-7, 8-15) of a (16 positions x 16 d) block; row = 8 consecutive positions of one d
            base = sA.iterator.toint()
            i_m = lane // 8
            r_m = lane % 8
            d_rel = 4 * (r_m // 2) + 2 * (i_m % 2) + (r_m % 2)
            cx = 4 * (sw % 2) + (
                i_m // 2
            )  # 16 B chunk of the 8 positions before the swizzle
            row_off = (
                Int32(8192) * (sw // 2) + Int32(128) * d_rel
            )  # bytes: positions 64.. are 8 KiB into a stage, one d = 128 B
            a_stage_bytes = 128 * BK * 2  # one landing k-block stage (16 KiB)
            # rstd_o: 8 lanes per 8-position group each own a d-slice (OutGemmAR's reduction)
            cs = ColumnStats(8)
            ds = lane % 8
            pg = sw * 4 + lane // 8
            hh = pg // 8
            cc = pg - hh * 8
            sCol = cute.make_tensor(
                sA.iterator,
                cute.make_layout((NK, 2, BK, 64), stride=(128 * BK, 64 * BK, 64, 1)),
            )
            a_full_l = storage.a_mbar.data_ptr()
            a_empty_l = a_full_l + NK
            c8 = cute.make_layout((1, 1, 1, 8), stride=(8, 8, 8, 1))
            vb = cute.make_rmem_tensor(c8, BFloat16)
            anc = cute.make_rmem_tensor(c8, Float32)
            a1 = cute.make_rmem_tensor(c8, Float32)
            a2 = cute.make_rmem_tensor(c8, Float32)
            t = t_beg
            cur_m = Int32(-1)
            mseq = Int32(0)
            while t < t_end:
                m_t = t // NB
                if m_t != cur_m:
                    cur_m = m_t
                    aph = mseq % 2
                    for k in cutlass.range(NK, unroll=1):
                        cute.arch.mbarrier_wait(a_full_l + k, aph)
                        # 2-CTA TMA only signals the leader's full barrier: forward to the peer
                        forward_full_to_peer(
                            a_full_l + k, is_leader and sw == 0 and lane == 0
                        )
                        for j in cutlass.range_constexpr(BK // 8):
                            cute.autovec_copy(
                                cute.local_tile(
                                    sCol, (1, 1, 1, 8), (k, hh, ds + 8 * j, cc)
                                ),
                                vb,
                            )
                            if cutlass.const_expr(j == 0):
                                if k == 0:
                                    cs.anchor(anc, vb, lane, ds)
                                    a1.fill(0.0)
                                    a2.fill(0.0)
                            cs.accumulate(a1, a2, vb, anc)
                    cs.combine(a1, a2, ds)
                    q = cs.shifted(a1, a2, self.D)
                    sc = mseq % 2
                    cute.arch.mbarrier_wait(stat_empty + sc, 1 - (mseq // 2) % 2)
                    sStat[sc, r] = cs.rstd(q, self.D, eps)
                    cute.arch.mbarrier_arrive(stat_full + sc)
                    for k in cutlass.range(NK, unroll=1):
                        # the previous tile's last MMA k has read the image columns of k-block k
                        cute.arch.mbarrier_wait(a_free + k, aph ^ 1)
                        tcgen05_fence_after_sync()
                        kbase = base + Int32(a_stage_bytes) * k + row_off
                        for h in cutlass.range_constexpr(2):
                            for g in cutlass.range_constexpr(4):
                                addr = (
                                    kbase
                                    + Int32(2048 * g)
                                    + Int32(16) * ((cx + 2 * h) ^ (d_rel % 8))
                                )
                                v0, v1, v2, v3 = cute.arch.inline_ptx(
                                    LDSM_X4_TRANS,
                                    write_only_types=[Int32, Int32, Int32, Int32],
                                    read_only_args=[addr],
                                )
                                rA[16 * h + 4 * g] = v0
                                rA[16 * h + 4 * g + 1] = v1
                                rA[16 * h + 4 * g + 2] = v2
                                rA[16 * h + 4 * g + 3] = v3
                        cute.copy(tiled_st, rA, tTS[(None, None, None, 0, k)])
                        cute.arch.fence_view_async_tmem_store()
                        # the leader's MMA collects both CTAs' stores of k-block k
                        tcgen05_fence_before_sync()
                        cute.arch.sync_warp()
                        if lane == 0:
                            cute.arch.mbarrier_arrive(
                                a_full + k, peer_cta_rank_in_cluster=0
                            )
                        # order this lane's generic reads before the TMA refill (async proxy) of the landing stage
                        release_after_generic_reads(a_empty_l, k, lane)
                    mseq = mseq + 1
                t = t + 1
