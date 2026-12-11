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
import cutlass.utils as utils
import cutlass.pipeline as pipeline
import cutlass.utils.blackwell_helpers as sm100_utils
from cutlass import BFloat16, Float32, Int32
from cutlass.cute.nvgpu import cpasync, tcgen05, OperandMajorMode
from cutlass.pipeline import pipeline_init_arrive, pipeline_init_wait

from ..dsl import emission
from ..dsl import global_access as ga
from ..dsl import pdl_ops as pdl
from ..dsl import staging
from ..dsl import tile_load
from ..dsl.gating import (
    Gate,
    GatedEpilogueMath,
    Groups8,
    HalfPairs,
    Pairs,
    Same,
    SmemPairs,
)
from ..dsl.bias import BiasVectorStaging
from ..dsl.barriers import (
    NamedBarrier,
    edge,
    elected_loop_init,
    forward_full_to_peer,
    lane_parallel_arrays,
    lane_per_barrier_init,
    release_after_generic_reads,
)
from ..dsl.partition import WorkPartition
from ..dsl.producer import TmaProducer
from ..dsl.stats import ColumnStats, RowStats
from ..dsl.storage import check_sizes, make_storage
from ..dsl.tmem import TmemLease
from ..schema.enums import (
    BarrierInit,
    EpilogueTileLoad,
    TmemLeaseKind,
    WeightRing,
    XTileCopy,
)
from ..schema.resources import SM107
from .common import model_attributes


# ---------------------------------------------------------------------------
# Persistent warp-specialized tcgen05 GEMM  acc[128 x NT] = A[m-tile] * B[n-block]^T
# with problem-specific fused epilogues.
#   warps [0, E)      : epilogue (TMEM -> registers -> smem -> TMA store)
#   warp E            : MMA issue       warp E+1 : TMA producer
#   warps [E+2, E+2+S): per-row LayerNorm statistics of the current m-tile
# Each CTA (pair) owns a contiguous range of tiles in m-major order, so the
# statistics of an m-tile are computed once and its A tile is re-read from L2.
# The stats warps run up to two m-tiles ahead and hand (rstd, aux) per row to
# the epilogue through a 2-slot smem ring guarded by mbarriers.
#
# PROJ_STREAMED: A = x [M, C], B = packed centered Wcat.  Stats: rstd of x rows.
#   T[h*B+b, d, r] = (rs*acc_p+v_p) * sigmoid(rs*acc_g+v_g) * mask[m]   (channel-major)
# OUT_STREAMED: A = prod [NN, D, B] (MN-major), B = Wpo; A2 = x, B2 = Wgo.
#   Stats: rstd of prod over d per position.
#   out[m, c] = (rs_o*acc1+v_po) * sigmoid(rs_x*acc2+v_go).
# ---------------------------------------------------------------------------
@model_attributes(
    "dual",
    "K",
    "K2",
    "NT",
    "NB",
    "partition",
    "C",
    "D",
    "TN",
    "uv_off",
    "two_cta",
    "V",
    "BK",
    "num_k",
    "num_k2",
    "alias_a",
    "uv_len",
    "stages",
    "acc_stages",
    "acc_per_stage",
    "tmem_cols",
    "mma_tiler",
    "tma_store",
    "EPI_WARPS",
    "G",
    "SW",
    "MMA_WARP",
    "TMA_WARP",
    "STATS_WARP0",
    "block",
    "tmem_barrier_threads",
)
class _StreamedGemm:
    """The persistent ring GEMM shared by PROJ_STREAMED and OUT_STREAMED; operands and kernel signature per KIND."""

    # the kernel's barrier groups in init order, its row's twin: the statistics barriers (elected_loop_init) and the
    # pipelines' own elected-thread init
    barrier_init = (BarrierInit.ELECTED_LOOP,)
    tmem_lease = TmemLeaseKind.EPI_WARP0  # TmemLease(allocator_warp=0)

    def __init__(self, row, model):
        self.row, self.model = row, model
        self.storage_cls = make_storage(model.footprint.fields)

    def _setup_attributes(self):
        # MMAs and smem layouts from the model; the observed sizes must equal the model's (the resource model's twins, sizes only)
        a_major = OperandMajorMode.MN if self.dual else OperandMajorMode.K
        grp = tcgen05.CtaGroup.TWO if self.two_cta else tcgen05.CtaGroup.ONE
        op1 = tcgen05.MmaF16BF16Op(
            BFloat16,
            Float32,
            (128 * self.V, self.NT, 16),
            grp,
            tcgen05.OperandSource.SMEM,
            a_major,
            OperandMajorMode.K,
        )
        op2 = tcgen05.MmaF16BF16Op(
            BFloat16,
            Float32,
            (128 * self.V, self.NT, 16),
            grp,
            tcgen05.OperandSource.SMEM,
            OperandMajorMode.K,
            OperandMajorMode.K,
        )
        self.tiled_mma = cute.make_tiled_mma(op1)
        self.tiled_mma2 = cute.make_tiled_mma(op2)
        self.a_smem = sm100_utils.make_smem_layout_a(
            self.tiled_mma, self.mma_tiler, BFloat16, self.stages
        )
        self.a2_smem = sm100_utils.make_smem_layout_a(
            self.tiled_mma2, self.mma_tiler, BFloat16, self.stages
        )
        self.b2_smem = sm100_utils.make_smem_layout_b(
            self.tiled_mma2, self.mma_tiler, BFloat16, self.stages
        )
        self.b_smem = sm100_utils.make_smem_layout_b(
            self.tiled_mma, self.mma_tiler, BFloat16, self.stages
        )
        self.cta_layout_vmnk = cute.tiled_divide(
            cute.make_layout((self.V, 1, 1)), (self.tiled_mma.thr_id,)
        )
        sizes = {
            "sA": cute.size_in_bytes(BFloat16, self.a_smem),
            "sB": cute.size_in_bytes(BFloat16, self.b_smem),
        }
        if self.dual and not self.alias_a:
            sizes["sA2"] = cute.size_in_bytes(BFloat16, self.a2_smem)
        if self.dual:
            # row-major output store: 32 x 32 boxes from 64B-swizzled smem [row][col]
            self.epi_smem = sm100_utils.make_smem_layout_epi(
                BFloat16, utils.LayoutEnum.ROW_MAJOR, (32, 32), 2 * self.EPI_WARPS
            )
            sizes["sE_all"] = cute.size_in_bytes(BFloat16, self.epi_smem)
        else:
            # per-epilogue-warp double-buffered [channel][row] tiles: the kernel's `[d][r]` staging layout
            sizes["sE_all"] = cute.size_in_bytes(
                BFloat16,
                cute.make_layout(
                    (self.EPI_WARPS, 2, 32, 32), stride=(2048, 1024, 32, 1)
                ),
            )
        check_sizes(self.model, self.storage_cls, sizes)

    def _tma_atoms(self, mA, mB, mA2, mB2):
        """TMA load atoms of the operands given (A2 / B2 None for the single GEMM), per cta_group."""
        if self.two_cta:
            tma_op1 = cpasync.CopyBulkTensorTileG2SOp(tcgen05.CtaGroup.TWO)
            tma_a = cute.nvgpu.make_tiled_tma_atom_A(
                tma_op1,
                mA,
                self.a_smem,
                self.mma_tiler,
                self.tiled_mma,
                self.cta_layout_vmnk.shape,
            )
            tma_b = cute.nvgpu.make_tiled_tma_atom_B(
                tma_op1,
                mB,
                self.b_smem,
                self.mma_tiler,
                self.tiled_mma,
                self.cta_layout_vmnk.shape,
            )
            if mA2 is None:
                return tma_a, tma_b, None, None
            tma_a2 = cute.nvgpu.make_tiled_tma_atom_A(
                tma_op1,
                mA2,
                self.a2_smem,
                self.mma_tiler,
                self.tiled_mma2,
                self.cta_layout_vmnk.shape,
            )
            tma_b2 = cute.nvgpu.make_tiled_tma_atom_B(
                tma_op1,
                mB2,
                self.b2_smem,
                self.mma_tiler,
                self.tiled_mma2,
                self.cta_layout_vmnk.shape,
            )
        else:
            tma_op = cpasync.CopyBulkTensorTileG2SOp(tcgen05.CtaGroup.ONE)
            tma_a = cute.nvgpu.make_tiled_tma_atom_A(
                tma_op, mA, self.a_smem, self.mma_tiler, self.tiled_mma
            )
            tma_b = cute.nvgpu.make_tiled_tma_atom_B(
                tma_op, mB, self.b_smem, self.mma_tiler, self.tiled_mma
            )
            if mA2 is None:
                return tma_a, tma_b, None, None
            tma_a2 = cute.nvgpu.make_tiled_tma_atom_A(
                tma_op, mA2, self.a2_smem, self.mma_tiler, self.tiled_mma2
            )
            tma_b2 = cute.nvgpu.make_tiled_tma_atom_B(
                tma_op, mB2, self.b2_smem, self.mma_tiler, self.tiled_mma2
            )
        return tma_a, tma_b, tma_a2, tma_b2

    def _launch(self, kernel, num_ctas, stream):
        emission.begin(self)
        kernel.launch(
            grid=[num_ctas, 1, 1],
            block=[self.block, 1, 1],
            stream=stream,
            cluster=[self.V, 1, 1],
            use_pdl=pdl.PDL_ENABLED,
        )
        emission.end(pdl.PDL_ENABLED, (self.V, 1, 1))

    @cute.jit
    def _body(
        self,
        tiled_mma,
        tiled_mma2,
        tma_a,
        tma_b,
        tma_a2,
        tma_b2,
        tma_t,
        cta_layout_vmnk,
        mUV,
        mRs,
        mMask,
        mT,
        mT4,
        eps,
        nn,
    ):
        # the kernel body of both STREAMED KINDs (operands the KIND does not take are None and never read)
        warp_idx = cute.arch.make_warp_uniform(cute.arch.warp_idx())
        tidx, _, _ = cute.arch.thread_idx()
        bidx, _, _ = cute.arch.block_idx()
        nctas, _, _ = cute.arch.grid_dim()
        mma_warp = self.MMA_WARP
        tma_warp = self.TMA_WARP
        tma = TmaProducer("TMA")
        dual = self.dual
        V = self.V
        rank_v = bidx % V  # position of this CTA inside the MMA CTA pair
        is_leader = rank_v == 0
        cid = bidx // V  # cluster (MMA tile) index
        ncl = nctas // V
        cl_coord = cta_layout_vmnk.get_flat_coord(
            cute.arch.make_warp_uniform(cute.arch.block_idx_in_cluster())
        )
        a_mask = None
        b_mask = None
        if cutlass.const_expr(self.two_cta):
            a_mask = cpasync.create_tma_multicast_mask(
                cta_layout_vmnk, cl_coord, mcast_mode=2
            )
            b_mask = cpasync.create_tma_multicast_mask(
                cta_layout_vmnk, cl_coord, mcast_mode=1
            )

        if warp_idx == tma_warp:
            cpasync.prefetch_descriptor(tma_a.atom)
            cpasync.prefetch_descriptor(tma_b.atom)
            cpasync.prefetch_descriptor(tma_t.atom)
            if cutlass.const_expr(dual):
                cpasync.prefetch_descriptor(tma_a2.atom)
                cpasync.prefetch_descriptor(tma_b2.atom)

        smem = cutlass.utils.SmemAllocator()
        storage = smem.allocate(self.storage_cls)
        stat_full = storage.stat_full.data_ptr()
        stat_empty = storage.stat_empty.data_ptr()
        elected_loop_init(
            warp_idx, 2, ((stat_full, 32 * self.SW), (stat_empty, 32 * self.EPI_WARPS))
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
            two_cta=self.two_cta,
            dealloc_mbar=storage.tmem_dealloc_mbar.ptr,
            capability=SM107.dsl_capability,
        )
        tmem.init_dealloc_barrier()

        tx_bytes = (
            cute.size_in_bytes(BFloat16, cute.select(tma_a.smem_layout, mode=[0, 1, 2]))
            + cute.size_in_bytes(
                BFloat16, cute.select(tma_b.smem_layout, mode=[0, 1, 2])
            )
        ) * V
        ab_producer, ab_consumer = pipeline.PipelineTmaUmma.create(
            barrier_storage=storage.ab_mbar_ptr.data_ptr(),
            num_stages=self.stages,
            producer_group=pipeline.CooperativeGroup(pipeline.Agent.Thread),
            # projection: the stage is also read by the stats warps (one arrive per warp)
            # the A stages are also read by the stats warps (one arrive per warp)
            consumer_group=pipeline.CooperativeGroup(
                pipeline.Agent.Thread, 1 + self.SW
            ),
            tx_count=tx_bytes,
            cta_layout_vmnk=cta_layout_vmnk,
        ).make_participants()
        acc_producer, acc_consumer = pipeline.PipelineUmmaAsync.create(
            barrier_storage=storage.acc_mbar_ptr.data_ptr(),
            num_stages=self.acc_stages,
            producer_group=pipeline.CooperativeGroup(pipeline.Agent.Thread),
            consumer_group=pipeline.CooperativeGroup(
                pipeline.Agent.Thread, size=V * self.EPI_WARPS
            ),
            cta_layout_vmnk=cta_layout_vmnk,
        ).make_participants()
        pipeline_init_arrive(cluster_shape_mn=(V, 1, 1), is_relaxed=True)

        sA = smem.allocate_tensor(
            element_type=BFloat16,
            layout=tma_a.smem_layout.outer,
            byte_alignment=128,
            swizzle=tma_a.smem_layout.inner,
        )
        sB = smem.allocate_tensor(
            element_type=BFloat16,
            layout=tma_b.smem_layout.outer,
            byte_alignment=128,
            swizzle=tma_b.smem_layout.inner,
        )
        # With BK=64 the K-major A2 stages alias the A1 stages: both layouts use the
        # S<3,4,3> swizzle and a 16 KB stage stride, and a stage holds either.
        sA2 = sA
        if cutlass.const_expr(dual and self.alias_a):
            sA2 = cute.make_tensor(sA.iterator, tma_a2.smem_layout.outer)
        elif cutlass.const_expr(dual):
            sA2 = smem.allocate_tensor(
                element_type=BFloat16,
                layout=tma_a2.smem_layout.outer,
                byte_alignment=128,
                swizzle=tma_a2.smem_layout.inner,
            )
        sUV = smem.allocate_tensor(Float32, cute.make_layout((self.uv_len,)), 16)
        # per-row (rstd, aux) for two m-tiles in flight
        sStat = smem.allocate_tensor(
            Float32, cute.make_layout((2, 128, 2), stride=(256, 2, 1)), 16
        )
        if cutlass.const_expr(dual):
            # per-epilogue-warp double-buffered row-major [row][col] tiles (64B swizzle), TMA-stored
            epi_smem = sm100_utils.make_smem_layout_epi(
                BFloat16, utils.LayoutEnum.ROW_MAJOR, (32, 32), 2 * self.EPI_WARPS
            )
            sE_all = smem.allocate_tensor(
                BFloat16,
                layout=epi_smem.outer,
                byte_alignment=1024,
                swizzle=epi_smem.inner,
            )
        else:
            # per-epilogue-warp double-buffered [channel][row] tiles, TMA-stored to T
            sE_all = smem.allocate_tensor(
                BFloat16,
                cute.make_layout(
                    (self.EPI_WARPS, 2, 32, 32), stride=(2048, 1024, 32, 1)
                ),
                128,
            )

        tCrA = tiled_mma.make_fragment_A(sA)
        tCrB = tiled_mma.make_fragment_B(sB)
        tCrA2 = None
        tCrB2 = None
        if cutlass.const_expr(dual):
            tCrA2 = tiled_mma2.make_fragment_A(sA2)
            tCrB2 = tiled_mma2.make_fragment_B(sB)
        acc_shape = tiled_mma.partition_shape_C(self.mma_tiler[:2])
        tCtAcc_fake = tiled_mma.make_fragment_C(
            cute.append(acc_shape, self.acc_stages * self.acc_per_stage)
        )
        thr_mma = tiled_mma.get_slice(rank_v)

        # (bM, bK, RestM, RestK) / (bN, bK, RestN, RestK), partitioned for TMA
        gA = cute.local_tile(
            tma_a.tma_tensor,
            cute.slice_(self.mma_tiler, (None, 0, None)),
            (None, None, None),
        )
        gB = cute.local_tile(
            tma_b.tma_tensor, cute.slice_(self.mma_tiler, (0, None, None)), (None, None)
        )
        tAsA, tAgA = cpasync.tma_partition(
            tma_a.atom,
            0,
            cute.make_layout(1),
            cute.group_modes(sA, 0, 3),
            cute.group_modes(thr_mma.partition_A(gA), 0, 3),
        )
        tBsB, tBgB = cpasync.tma_partition(
            tma_b.atom,
            0,
            cute.make_layout(1),
            cute.group_modes(sB, 0, 3),
            cute.group_modes(thr_mma.partition_B(gB), 0, 3),
        )
        gA2 = None
        tAsA2 = None
        tAgA2 = None
        tBsB2 = None
        tBgB2 = None
        if cutlass.const_expr(dual):
            thr_mma2 = tiled_mma2.get_slice(rank_v)
            gA2 = cute.local_tile(
                tma_a2.tma_tensor,
                cute.slice_(self.mma_tiler, (None, 0, None)),
                (None, None, None),
            )
            gB2 = cute.local_tile(
                tma_b2.tma_tensor,
                cute.slice_(self.mma_tiler, (0, None, None)),
                (None, None),
            )
            tAsA2, tAgA2 = cpasync.tma_partition(
                tma_a2.atom,
                0,
                cute.make_layout(1),
                cute.group_modes(sA2, 0, 3),
                cute.group_modes(thr_mma2.partition_A(gA2), 0, 3),
            )
            tBsB2, tBgB2 = cpasync.tma_partition(
                tma_b2.atom,
                0,
                cute.make_layout(1),
                cute.group_modes(sB, 0, 3),
                cute.group_modes(thr_mma2.partition_B(gB2), 0, 3),
            )

        edge("ab_full", "TMA", ("MMA", "STATS"))
        edge("acc_full", "MMA", "EPI")
        edge("stat_full", "STATS", "EPI")
        pipeline_init_wait(cluster_shape_mn=(V, 1, 1))
        pdl.trigger("all")
        # PDL: everything above overlaps the producer kernel's tail.  The projection's
        # stats warps only read x / mask (true inputs) and skip the wait.
        if cutlass.const_expr(dual):
            pdl.wait("all")
        elif warp_idx < self.STATS_WARP0:
            pdl.wait(("TMA", "MMA", "EPI"))

        # m-tiles are per batch element (128*V rows; CTA pairs when two_cta); rows past
        # NN are zero-filled by TMA on load and clipped on store
        mt_per_b = cute.size(gA, mode=[2])
        num_m_tiles = mt_per_b * cute.size(gA, mode=[4])
        total = num_m_tiles * self.NB
        if cutlass.const_expr(dual):
            NNr = nn
        else:
            NNr = mMask.shape[0]
        # contiguous m-major tile range of this CTA pair
        t_beg, t_end = WorkPartition(self.partition).range(
            cid, ncl, total, num_m_tiles, self.NB
        )

        if warp_idx == tma_warp:
            t = t_beg
            while t < t_end:
                m_t = t // self.NB
                n_b = t - m_t * self.NB
                b = m_t // mt_per_b
                mi = m_t - b * mt_per_b
                for k in cutlass.range(self.num_k, unroll=1):
                    h = ab_producer.acquire_and_advance()
                    tma.load(
                        self.OPERANDS["a"],
                        tma_a.atom,
                        tAgA[(None, mi, k, b)],
                        tAsA[(None, h.index)],
                        h.barrier,
                        a_mask,
                    )
                    tma.load(
                        self.OPERANDS["b"],
                        tma_b.atom,
                        tBgB[(None, n_b, k)],
                        tBsB[(None, h.index)],
                        h.barrier,
                        b_mask,
                    )
                if cutlass.const_expr(dual):
                    for k in cutlass.range(self.num_k2, unroll=1):
                        h = ab_producer.acquire_and_advance()
                        tma.load(
                            self.OPERANDS["a2"],
                            tma_a2.atom,
                            tAgA2[(None, mi, k, b)],
                            tAsA2[(None, h.index)],
                            h.barrier,
                            a_mask,
                        )
                        tma.load(
                            self.OPERANDS["b2"],
                            tma_b2.atom,
                            tBgB2[(None, n_b, k)],
                            tBsB2[(None, h.index)],
                            h.barrier,
                            b_mask,
                        )
                t = t + 1
            ab_producer.tail()

        elif warp_idx == mma_warp:
            tmem.wait()
            tmem_ptr = tmem.base(Float32)
            tCtAcc_base = cute.make_tensor(tmem_ptr, tCtAcc_fake.layout)
            t = t_beg
            while t < t_end:
                if is_leader:
                    acc_empty = acc_producer.acquire_and_advance()
                    tAcc1 = tCtAcc_base[
                        (None, None, None, acc_empty.index * self.acc_per_stage)
                    ]
                    for k in cutlass.range(self.num_k, unroll=1):
                        h = ab_consumer.wait_and_advance()
                        tiled_mma.set(tcgen05.Field.ACCUMULATE, k != 0)
                        crd = (None, None, None, h.index)
                        cute.gemm(tiled_mma, tAcc1, tCrA[crd], tCrB[crd], tAcc1)
                        h.release()
                    if cutlass.const_expr(dual):
                        tAcc2 = tCtAcc_base[
                            (None, None, None, acc_empty.index * self.acc_per_stage + 1)
                        ]
                        for k in cutlass.range(self.num_k2, unroll=1):
                            h = ab_consumer.wait_and_advance()
                            tiled_mma2.set(tcgen05.Field.ACCUMULATE, k != 0)
                            crd = (None, None, None, h.index)
                            cute.gemm(tiled_mma2, tAcc2, tCrA2[crd], tCrB2[crd], tAcc2)
                            h.release()
                    acc_empty.commit()
                t = t + 1
            acc_producer.tail()

        elif warp_idx < mma_warp:
            gm = GatedEpilogueMath(
                self.row.gate_form, bias=True
            )  # the streamed rows apply the bias vectors always
            ws = staging.WarpStagedTmaStore(2, "EPI", self.OPERANDS["t"])
            tmem.allocate()
            tmem.wait()
            tmem_ptr = tmem.base(Float32)
            tCtAcc_base = cute.make_tensor(tmem_ptr, tCtAcc_fake.layout)

            acc0 = tCtAcc_base[(None, None, None, 0)]
            acc0_epi = tile_load.subtiles(acc0)
            tiled_t2r = tile_load.EpilogueTileLoader(self.row.epilogue_tile_load).tiled(
                acc0_epi, (128, self.NT, self.BK)
            )
            row = tidx % 128  # accumulator row == TMEM lane (warp w -> lanes 32*(w%4))
            grp = tidx // 128  # the G epilogue warpgroups split the columns
            lane = tidx % 32
            wq = (tidx // 32) % 4
            thr_t2r = tiled_t2r.get_slice(row)
            cAcc_epi = tile_load.coords(self.NT)
            tTR_c = thr_t2r.partition_D(cAcc_epi)
            rP = cute.make_rmem_tensor(tTR_c[(None, None, None, 0, 0)].shape, Float32)
            rG = cute.make_rmem_tensor(tTR_c[(None, None, None, 0, 0)].shape, Float32)
            if cutlass.const_expr(dual):
                sE = sE_all
            else:
                sE = sE_all[warp_idx, None, None, None]
            sub_cnt = Int32(0)
            NT, TN, D = self.NT, self.TN, self.D
            G = self.G
            SUB = NT // 32
            SH = (SUB + G - 1) // G
            BiasVectorStaging(False, 32 * self.EPI_WARPS).stage(
                sUV,
                self.uv_len,
                tidx,
                lambda idx, put: put(idx, ga.read("EPI", "uv", mUV[self.uv_off + idx])),
            )
            R = self.NB * NT
            vA = cute.make_rmem_tensor(rP.shape, Float32)
            vB = cute.make_rmem_tensor(rP.shape, Float32)
            cshape = cute.make_layout(rP.shape)

            # per-row statistics arrive from the stats warps through the smem ring
            t = t_beg
            cur_m = Int32(-1)
            mseq = Int32(0)
            c0 = Float32(0.0)
            c1 = Float32(0.0)
            while t < t_end:
                m_t = t // self.NB
                n_b = t - m_t * self.NB
                if m_t != cur_m:
                    cur_m = m_t
                    sb = mseq % 2
                    cute.arch.mbarrier_wait(stat_full + sb, (mseq // 2) % 2)
                    c0 = sStat[sb, row, 0]
                    c1 = sStat[sb, row, 1]
                    cute.arch.mbarrier_arrive(stat_empty + sb)
                    mseq = mseq + 1
                b = m_t // mt_per_b
                m0 = (
                    (m_t - b * mt_per_b) * V + rank_v
                ) * 128  # this CTA's rows in batch b
                if cutlass.const_expr(not self.dual):
                    rs = c0
                    hmk = c1  # 0.5 * mask
                    hrs = rs * 0.5
                    nb = mT.shape[2] // 2
                    rw0 = m0 + 32 * wq
                    Nn = mT4.shape[1]
                    il = (rw0 + lane) // Nn
                    jl = rw0 + lane - il * Nn
                    acc_full = acc_consumer.wait_and_advance()
                    accs = tCtAcc_base[(None, None, None, acc_full.index)]
                    tTR = thr_t2r.partition_S(
                        cute.flat_divide(accs[((None, None), 0, 0)], (128, 32))
                    )
                    PSH = (TN // 32) // G
                    for si in cutlass.range_constexpr(PSH):
                        sp = grp * PSH + si
                        cute.copy(tiled_t2r, tTR[(None, None, None, 0, sp)], rP)
                        cute.copy(
                            tiled_t2r, tTR[(None, None, None, 0, TN // 32 + sp)], rG
                        )
                        cute.arch.fence_view_async_tmem_load()
                        base = n_b * NT + 32 * sp
                        cute.autovec_copy(
                            cute.make_tensor(
                                cute.local_tile(
                                    sUV, (32,), ((R + base) // 32,)
                                ).iterator,
                                cshape,
                            ),
                            vA,
                        )
                        cute.autovec_copy(
                            cute.make_tensor(
                                cute.local_tile(
                                    sUV, (32,), ((R + base + TN) // 32,)
                                ).iterator,
                                cshape,
                            ),
                            vB,
                        )
                        gm.pre_gate(rG, 32, Same(hrs), Pairs(vB))
                        gm.tanh(rG)
                        gm.value(rP, 32, Same(rs), Pairs(vA), Gate(rG, Same(hmk)))
                        ch = n_b * TN + 32 * sp
                        h = ch // D
                        d0 = ch - h * D
                        hb = h * nb + b
                        if cutlass.const_expr(self.tma_store):
                            bi = sub_cnt % 2
                            sEb = sE[bi, None, None]
                            # buffer bi was last read by the store issued two subtiles ago
                            ws.acquire()
                            for j in cutlass.range_constexpr(32):
                                sEb[j, lane] = rP[j].to(BFloat16)
                            gT = cute.local_tile(
                                tma_t.tma_tensor, (32, 32, 1), (d0 // 32, rw0 // 32, hb)
                            )
                            ws.issue(tma_t.atom, sEb, gT, lane)
                            sub_cnt = sub_cnt + 1
                        else:
                            # padded-row planes: direct stores, a warp writes 32 consecutive positions
                            if rw0 + lane < NNr:
                                for j in cutlass.range_constexpr(32):
                                    mT4[d0 + j, jl, il, hb] = ga.write(
                                        "EPI", self.OPERANDS["t"], rP[j].to(BFloat16)
                                    )
                else:
                    mw0 = m0 + 32 * wq
                    rs_o = c0
                    hrs_i = c1  # 0.5 * rstd(x)
                    acc_full = acc_consumer.wait_and_advance()
                    accs1 = tCtAcc_base[(None, None, None, acc_full.index * 2)]
                    accs2 = tCtAcc_base[(None, None, None, acc_full.index * 2 + 1)]
                    tTR1 = thr_t2r.partition_S(
                        cute.flat_divide(accs1[((None, None), 0, 0)], (128, 32))
                    )
                    tTR2 = thr_t2r.partition_S(
                        cute.flat_divide(accs2[((None, None), 0, 0)], (128, 32))
                    )
                    for si in cutlass.range_constexpr(SH):
                        so = grp * SH + si
                        if so < SUB:
                            cute.copy(tiled_t2r, tTR1[(None, None, None, 0, so)], rP)
                            cute.copy(tiled_t2r, tTR2[(None, None, None, 0, so)], rG)
                            cute.arch.fence_view_async_tmem_load()
                            # sUV (out mode) = [u_go | v_go | u_po | v_po], each C long
                            base = (n_b * NT + 32 * so) // 32
                            cute.autovec_copy(
                                cute.make_tensor(
                                    cute.local_tile(
                                        sUV, (32,), (3 * self.C // 32 + base,)
                                    ).iterator,
                                    cshape,
                                ),
                                vA,
                            )
                            cute.autovec_copy(
                                cute.make_tensor(
                                    cute.local_tile(
                                        sUV, (32,), (self.C // 32 + base,)
                                    ).iterator,
                                    cshape,
                                ),
                                vB,
                            )
                            gm.pre_gate(rG, 32, Same(hrs_i), Pairs(vB))
                            gm.tanh(rG)
                            gm.value(
                                rP,
                                32,
                                Same(rs_o),
                                Pairs(vA),
                                Gate(rG, Same(Float32(0.5))),
                            )
                            ob = cute.make_rmem_tensor((1, 32), BFloat16)
                            for j in cutlass.range_constexpr(32):
                                ob[j] = rP[j].to(BFloat16)
                            bi = sub_cnt % 2
                            sEb = sE[(None, None, 2 * warp_idx + bi)]
                            # buffer bi was last read by the store issued two subtiles ago
                            ws.acquire()
                            for k in cutlass.range_constexpr(4):
                                cute.autovec_copy(
                                    cute.local_tile(ob, (1, 8), (0, k)),
                                    cute.local_tile(sEb, (1, 8), (lane, k)),
                                )
                            gO = cute.local_tile(
                                tma_t.tma_tensor,
                                (32, 32, 1),
                                (mw0 // 32, (n_b * NT + 32 * so) // 32, b),
                            )
                            ws.issue(tma_t.atom, sEb, gO, lane)
                            sub_cnt = sub_cnt + 1
                with cute.arch.elect_one():
                    acc_full.release()
                t = t + 1

            staging.epilogue_exit(
                self.row.drain,
                NamedBarrier(barrier_id=3, num_threads=32 * self.EPI_WARPS),
                tmem,
                tmem_ptr,
                tma_store=self.tma_store,
            )

        else:
            # ---------------- statistics warps ----------------
            sw = warp_idx - self.STATS_WARP0
            lane = tidx % 32
            rs = RowStats.of(self.row.reduction_order)
            cs = ColumnStats(8)
            if cutlass.const_expr(not dual):
                # rstd of x rows read straight from the A stages the TMA loads for the MMA
                # (row r of a K-major stage is one contiguous BK*2-byte segment; the swizzle
                # only permutes 16 B chunks inside it, which sums do not care about).
                # Every stage is waited on and released so the phases stay in lockstep with
                # the producer; only the first tile of each m-tile is actually read.
                r = sw * 32 + lane
                ab_full = storage.ab_mbar_ptr.data_ptr()
                ab_empty = ab_full + self.stages
                BK = self.BK
                sRow = cute.make_tensor(
                    sA.iterator,
                    cute.make_layout((self.stages, 128, BK), stride=(128 * BK, BK, 1)),
                )
                xr = cute.make_rmem_tensor(
                    cute.make_layout((1, 1, BK), stride=(BK, BK, 1)), BFloat16
                )
                idx = Int32(0)
                ph = Int32(0)
                cur_m = Int32(-1)
                mseq = Int32(0)
                g = Int32(0)
                rr = Int32(0)
                a1, a2 = rs.zero()
                anc = Float32(0.0)
                mk = Float32(0.0)
                t = t_beg
                while t < t_end:
                    m_t = t // self.NB
                    newm = Int32(0)
                    if m_t != cur_m:
                        newm = Int32(1)
                        cur_m = m_t
                        b = m_t // mt_per_b
                        rr = ((m_t - b * mt_per_b) * V + rank_v) * 128 + r
                        g = b * NNr + rr
                        mk = Float32(0.0)
                        if rr < NNr:
                            mk = Float32(ga.read("STATS", "mask", mMask[rr, b]))
                        a1, a2 = rs.zero()
                    for k in cutlass.range(self.num_k, unroll=1):
                        cute.arch.mbarrier_wait(ab_full + idx, ph)
                        if cutlass.const_expr(self.two_cta):
                            # 2-CTA TMA only signals the leader's full barrier: the leader's
                            # first stats lane forwards "stage landed" to the peer's barrier
                            forward_full_to_peer(
                                ab_full + idx, is_leader and sw == 0 and lane == 0
                            )
                        if newm == 1:
                            cute.autovec_copy(
                                cute.local_tile(sRow, (1, 1, BK), (idx, r, 0)), xr
                            )
                            if k == 0:
                                anc = rs.anchor(xr)
                            a1, a2 = rs.accumulate(a1, a2, xr, anc)
                        # order this lane's generic reads before the TMA refill (async proxy) of the row block
                        release_after_generic_reads(ab_empty, idx, lane)
                        idx = idx + 1
                        if idx == self.stages:
                            idx = Int32(0)
                            ph = ph ^ 1
                    if newm == 1:
                        rsv = rs.finish(a1, a2, self.C, eps)
                        sb = mseq % 2
                        cute.arch.mbarrier_wait(stat_empty + sb, 1 - (mseq // 2) % 2)
                        sStat[sb, r, 0] = rsv
                        sStat[sb, r, 1] = mk * 0.5
                        if rr < NNr:
                            mRs[g] = ga.write("STATS", "rstd", rsv)
                        cute.arch.mbarrier_arrive(stat_full + sb)
                        mseq = mseq + 1
                    t = t + 1
            else:
                # rstd over d of prod per position, read from the MN-major prod stages of
                # the first tile of each m-tile: element (m, k) of a stage sits at
                # (m % 64) + (m // 64) * 64 * BK + k * 64 (the pointer applies the swizzle).
                # 16 groups of 8 positions x 8 d-slices; per-slice shifted sums are merged
                # with the parallel-variance formula through smem.
                st = sw * 32 + lane
                ds = lane % 8
                pg = sw * 4 + lane // 8
                hh = pg // 8
                cc = pg - hh * 8
                ab_full = storage.ab_mbar_ptr.data_ptr()
                ab_empty = ab_full + self.stages
                BK = self.BK
                sCol = cute.make_tensor(
                    sA.iterator,
                    cute.make_layout(
                        (self.stages, 2, BK, 64), stride=(128 * BK, 64 * BK, 64, 1)
                    ),
                )
                c8 = cute.make_layout((1, 1, 1, 8), stride=(8, 8, 8, 1))
                vb = cute.make_rmem_tensor(c8, BFloat16)
                anc = cute.make_rmem_tensor(c8, Float32)
                a1 = cute.make_rmem_tensor(c8, Float32)
                a2 = cute.make_rmem_tensor(c8, Float32)
                idx = Int32(0)
                ph = Int32(0)
                cur_m = Int32(-1)
                mseq = Int32(0)
                rsx = Float32(0.0)
                t = t_beg
                while t < t_end:
                    m_t = t // self.NB
                    newm = Int32(0)
                    if m_t != cur_m:
                        newm = Int32(1)
                        cur_m = m_t
                        b = m_t // mt_per_b
                        rr = ((m_t - b * mt_per_b) * V + rank_v) * 128 + st
                        rsx = Float32(0.0)
                        if rr < NNr:
                            rsx = ga.read("STATS", "rstd", mRs[b * NNr + rr])
                    for k in cutlass.range(self.num_k + self.num_k2, unroll=1):
                        cute.arch.mbarrier_wait(ab_full + idx, ph)
                        if cutlass.const_expr(self.two_cta):
                            forward_full_to_peer(
                                ab_full + idx, is_leader and sw == 0 and lane == 0
                            )
                        if newm == 1 and k < self.num_k:
                            for j in cutlass.range_constexpr(BK // 8):
                                cute.autovec_copy(
                                    cute.local_tile(
                                        sCol, (1, 1, 1, 8), (idx, hh, ds + 8 * j, cc)
                                    ),
                                    vb,
                                )
                                if cutlass.const_expr(j == 0):
                                    if k == 0:
                                        cs.anchor(anc, vb, lane, ds)
                                        a1.fill(0.0)
                                        a2.fill(0.0)
                                cs.accumulate(a1, a2, vb, anc)
                        # order this lane's generic reads before the TMA refill (async proxy) of the row block
                        release_after_generic_reads(ab_empty, idx, lane)
                        idx = idx + 1
                        if idx == self.stages:
                            idx = Int32(0)
                            ph = ph ^ 1
                    if newm == 1:
                        sc = mseq % 2
                        cs.combine(a1, a2, ds)
                        m2 = cs.shifted(a1, a2, self.D)
                        cute.arch.mbarrier_wait(stat_empty + sc, 1 - (mseq // 2) % 2)
                        sStat[sc, st, 0] = cs.rstd(m2, self.D, eps)
                        sStat[sc, st, 1] = rsx * 0.5
                        cute.arch.mbarrier_arrive(stat_full + sc)
                        mseq = mseq + 1
                    t = t + 1


class ProjGemmStreamed(_StreamedGemm):
    """PROJ_STREAMED: A = x [M, C], B = packed centered W'cat; the statistics warps compute rstd of the x rows."""

    OPERANDS = {
        "a": "x",
        "b": "wcat",
        "t": "T",
    }  # the shared body's operands by TMA atom (emission records)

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
        eps: Float32,
        num_ctas: Int32,
        stream,
    ):
        self._setup_attributes()
        tma_a, tma_b, _, _ = self._tma_atoms(mA, mB, None, None)
        # channel-major a/b store: T viewed as (d, r, h*B+b), 32 x 32 boxes from smem [d][r]
        tma_t = cpasync.make_tiled_tma_atom(
            cpasync.CopyBulkTensorTileS2GOp(),
            mT,
            cute.make_layout((32, 32), stride=(32, 1)),
            (32, 32),
        )
        self._launch(
            self.kernel(
                self.tiled_mma,
                tma_a,
                tma_b,
                tma_t,
                self.cta_layout_vmnk,
                mUV,
                mRs,
                mMask,
                mT,
                mT4,
                eps,
            ),
            num_ctas,
            stream,
        )

    @cute.kernel
    def kernel(
        self,
        tiled_mma: cute.TiledMma,
        tma_a: cpasync.TmaInfo,
        tma_b: cpasync.TmaInfo,
        tma_t: cpasync.TmaInfo,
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
            None,
            tma_a,
            tma_b,
            None,
            None,
            tma_t,
            cta_layout_vmnk,
            mUV,
            mRs,
            mMask,
            mT,
            mT4,
            eps,
            None,
        )


class ResidentXGemm:
    """The resident-x projection engine of ProjGemmAR and its gate-unit form ProjGemmARG: the role bodies over a row
    tile's units -- NB T-units, then the form's gate units (the declared axis `gate_units`; none here) -- each kernel
    keeping its own ABI wrapper."""

    gate_units = 0

    @property
    def units_per_tile(self):
        return self.NB + self.gate_units

    @property
    def has_v(self):
        return self.model.v_eff

    def _setup_attributes(self):
        # MMAs and smem layouts from the model; the observed sizes must equal the model's (the resource model's twins, sizes only)
        op_s = tcgen05.MmaF16BF16Op(
            BFloat16,
            Float32,
            (256, self.TN, 16),
            tcgen05.CtaGroup.TWO,
            tcgen05.OperandSource.SMEM,
            OperandMajorMode.K,
            OperandMajorMode.K,
        )
        self.tiled_mma_s = cute.make_tiled_mma(
            op_s
        )  # x smem layout / TMA partitioning only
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
            self.tiled_mma_s, self.mma_tiler, BFloat16, self.XB * self.num_k
        )
        # the resident x row tile in tensor memory: one "stage" per k-block
        self.x_tmem = sm100_utils.make_smem_layout_a(
            self.tiled_mma, self.mma_tiler, BFloat16, self.num_k
        )
        self.b_smem = sm100_utils.make_smem_layout_b(
            self.tiled_mma, self.mma_tiler, BFloat16, self.stages * self.CHUNKS
        )
        self.cta_layout_vmnk = cute.tiled_divide(
            cute.make_layout((2, 1, 1)), (self.tiled_mma.thr_id,)
        )
        sizes = {
            "sA": cute.size_in_bytes(BFloat16, self.a_smem),
            "sB": cute.size_in_bytes(BFloat16, self.b_smem),
        }
        if self.tma_store:
            self.epi_t = sm100_utils.make_smem_layout_epi(
                BFloat16, utils.LayoutEnum.COL_MAJOR, (128, 32), self.EB * self.G
            )
            sizes["sE_all"] = cute.size_in_bytes(BFloat16, self.epi_t)
        if self.gate_units:
            # the gate units' staging tile: 128 B rows r = pos % 8 + 8 half + 16 (pos // 8) under SW128, in the g box's mode order
            self.g_layout = cute.make_composed_layout(
                cute.make_swizzle(3, 4, 3),
                0,
                cute.make_layout((64, 8, 2, 16), stride=(1, 64, 512, 1024)),
            )
            sizes["sG"] = cute.size_in_bytes(BFloat16, self.g_layout)
        check_sizes(self.model, self.storage_cls, sizes)

    @cute.jit
    def _statistics_role(
        self,
        warp_idx,
        tidx,
        storage,
        sA,
        sStat,
        mMask,
        mRs,
        eps,
        t_beg,
        t_end,
        mt_per_b,
        rank_v,
        is_leader,
        NNr,
        stat_full,
        stat_empty,
    ):
        NU, V, NK = self.units_per_tile, self.V, self.num_k
        XNK = self.XB * NK
        cute.arch.warpgroup_reg_dealloc(self.STATS_REGS)
        # ---------------- statistics warps: rstd of x rows from the resident x tile ----------------
        # (row r of a K-major k-block is one contiguous BK*2-byte segment; the swizzle only
        # permutes 16 B chunks inside it, which sums do not care about)
        sw = warp_idx - self.STATS_WARP0
        lane = tidx % 32
        rs = RowStats.of(self.row.reduction_order)
        r = sw * 32 + lane
        BK = self.BK
        x_full = storage.x_mbar.data_ptr()
        x_empty = x_full + XNK
        sRow = cute.make_tensor(
            sA.iterator, cute.make_layout((XNK, 128, BK), stride=(128 * BK, BK, 1))
        )
        xr = cute.make_rmem_tensor(
            cute.make_layout((1, 1, BK), stride=(BK, BK, 1)), BFloat16
        )
        cur_m = Int32(-1)
        mseq = Int32(0)
        anc = Float32(0.0)
        t = t_beg
        while t < t_end:
            m_t = t // NU
            if m_t != cur_m:
                cur_m = m_t
                b = m_t // mt_per_b
                rr = ((m_t - b * mt_per_b) * V + rank_v) * 128 + r
                g = b * NNr + rr
                # unconditional mask load from a clamped row, converted and bounds-selected only after
                # the k-loop, so its latency overlaps the x sums
                mkb = ga.read("STATS", "mask", mMask[cutlass.min(rr, NNr - 1), b])
                s1, s2 = rs.zero()
                aph = (mseq // self.XB) % 2
                xb = (mseq % self.XB) * NK
                for k in cutlass.range(NK, unroll=1):
                    cute.arch.mbarrier_wait(x_full + xb + k, aph)
                    # 2-CTA TMA only signals the leader's full barrier: forward to the peer
                    forward_full_to_peer(
                        x_full + xb + k, is_leader and sw == 0 and lane == 0
                    )
                    cute.autovec_copy(
                        cute.local_tile(sRow, (1, 1, BK), (xb + k, r, 0)), xr
                    )
                    if k == 0:
                        anc = rs.anchor(xr)
                    s1, s2 = rs.accumulate(s1, s2, xr, anc)
                    # order this lane's generic reads before the TMA refill (async proxy) of the row block
                    release_after_generic_reads(x_empty, xb + k, lane)
                rsv = rs.finish(s1, s2, self.C, eps)
                mk = Float32(cutlass.select_(rr < NNr, mkb.to(Float32), Float32(0.0)))
                sb = mseq % 2
                cute.arch.mbarrier_wait(stat_empty + sb, 1 - (mseq // 2) % 2)
                sStat[sb, r, 0] = rsv
                sStat[sb, r, 1] = mk * 0.5
                if rr < NNr:
                    mRs[g] = ga.write("STATS", "rstd", rsv)
                cute.arch.mbarrier_arrive(stat_full + sb)
                mseq = mseq + 1
            t = t + 1

    @cute.jit
    def _store_role(
        self,
        warp_idx,
        tidx,
        mT,
        tma_t,
        sE_all,
        gs,
        st_staged,
        st_free,
        t_beg,
        t_end,
        mt_per_b,
        rank_v,
    ):
        NB, NU, V = self.NB, self.units_per_tile, self.V
        # output store warp of epilogue group sg: issues the (128 x 32) TMA store of every
        # staged subtile and frees the buffer once the bulk read of its previous use is done
        sg = warp_idx - self.STORE_WARP0
        lane = tidx % 32
        nb = mT.shape[2] // 2
        PSH = (self.TN // 32) // self.G
        sub_cnt = Int32(0)
        t = t_beg
        while t < t_end:
            m_t = t // NU
            n_b = t - m_t * NU
            b = m_t // mt_per_b
            m0 = ((m_t - b * mt_per_b) * V + rank_v) * 128
            if cutlass.const_expr(
                NU > NB
            ):  # a gate unit stages nothing for the store warps
                if n_b < NB:
                    sub_cnt = self._store_t_unit(
                        sg,
                        lane,
                        nb,
                        PSH,
                        n_b,
                        b,
                        m0,
                        tma_t,
                        sE_all,
                        gs,
                        st_staged,
                        st_free,
                        sub_cnt,
                    )
            else:
                sub_cnt = self._store_t_unit(
                    sg,
                    lane,
                    nb,
                    PSH,
                    n_b,
                    b,
                    m0,
                    tma_t,
                    sE_all,
                    gs,
                    st_staged,
                    st_free,
                    sub_cnt,
                )
            t = t + 1
        staging.store_warps_drain(self.row.drain)

    @cute.jit
    def _store_t_unit(
        self,
        sg,
        lane,
        nb,
        PSH,
        n_b,
        b,
        m0,
        tma_t,
        sE_all,
        gs,
        st_staged,
        st_free,
        sub_cnt,
    ):
        # the T-unit's PSH staged subtiles of group sg: one (128 x 32) TMA store each, the buffer freed behind its bulk read
        for si in cutlass.range_constexpr(PSH):
            sp = sg * PSH + si
            ch = n_b * self.TN + 32 * sp
            h = ch // self.D
            d0 = ch - h * self.D
            hb = h * nb + b
            bi = sub_cnt % self.EB
            gs.store_wait(st_staged, self.EB * sg, bi, sub_cnt)
            gT = cute.local_tile(
                tma_t.tma_tensor,
                (128, 32, 1),
                (m0 // 128, d0 // 32, hb),
            )
            gs.store(
                tma_t.atom,
                sE_all[(None, None, self.EB * sg + bi)],
                gT,
                lane,
            )
            gs.store_release(st_free, self.EB * sg, bi, sub_cnt, lane)
            sub_cnt = sub_cnt + 1
        return sub_cnt

    @cute.jit
    def _tma_role(
        self,
        tma,
        tma_x,
        tma_wcat,
        tma_wgo,
        tAgA,
        tAsA,
        tBgB,
        tBsB,
        tBgBg,
        pX,
        b_producer,
        storage,
        a_mask,
        b_mask,
        t_beg,
        t_end,
        mt_per_b,
    ):
        NB, NU, NK = self.NB, self.units_per_tile, self.num_k
        XNK = self.XB * NK
        # x does not depend on the weight-fold kernel: issue the first m-tile's x
        # before the PDL wait so it overlaps the fold
        m_first = t_beg // NU
        m_last = (t_end - 1) // NU
        if t_beg < t_end:
            b0 = m_first // mt_per_b
            for k in cutlass.range(NK, unroll=1):
                st = pipeline.PipelineState(XNK, Int32(0), k, Int32(1))
                pX.producer_acquire(st)
                tma.load(
                    "x",
                    tma_x.atom,
                    tAgA[(None, m_first - b0 * mt_per_b, k, b0)],
                    tAsA[(None, k)],
                    pX.producer_get_barrier(st),
                    a_mask,
                )
        pdl.wait("TMA")
        t = t_beg
        cur_m = m_first
        mseq = Int32(1)
        xq = Int32(0)
        if cutlass.const_expr(self.XB > 1):
            w_first = (t_end - t_beg) <= self.W_FIRST_MAX_UNITS
            x_first = (t_end - t_beg) > self.W_FIRST_MAX_UNITS
        while t < t_end:
            m_t = t // NU
            n_b = t - m_t * NU  # the unit: T-units below NB, then the gate units
            first = m_t != cur_m
            cur_m = m_t
            if first:
                xq = Int32(0)
            # the next row tile's x goes into the other buffer (with one buffer: the same one) once
            # this tile's second unit is reached: the tile that used that buffer is complete by then
            # and the load lands two units before the MMA and the statistics need it
            do_pf = (xq == 0) & (n_b >= 1) & (m_t < m_last)
            # at the first unit this prefetch is deferred until the unit's weights are issued and
            # the first x tile has landed
            if cutlass.const_expr(self.XB > 1):
                if do_pf & (t != t_beg) & x_first:
                    xq = Int32(1)
                    mn = m_t + 1
                    bn = mn // mt_per_b
                    xb = (mseq % self.XB) * NK
                    aph = ((mseq // self.XB) % 2) ^ 1
                    for k in cutlass.range(NK, unroll=1):
                        st = pipeline.PipelineState(XNK, Int32(0), xb + k, aph)
                        pX.producer_acquire(st)
                        tma.load(
                            "x",
                            tma_x.atom,
                            tAgA[(None, mn - bn * mt_per_b, k, bn)],
                            tAsA[(None, xb + k)],
                            pX.producer_get_barrier(st),
                            a_mask,
                        )
                    mseq = mseq + 1
            if cutlass.const_expr(self.weight_ring is WeightRing.HALF_SLOT):
                if cutlass.const_expr(NU > NB):
                    if n_b < NB:
                        b_producer = b_producer = self._load_t_unit_half_slot(
                            tma, tma_wcat, tBgB, tBsB, b_producer, b_mask, n_b
                        )
                    else:
                        b_producer = b_producer = self._load_gate_unit(
                            tma, tma_wgo, tBgBg, tBsB, b_producer, b_mask, n_b
                        )
                else:
                    b_producer = b_producer = self._load_t_unit_half_slot(
                        tma, tma_wcat, tBgB, tBsB, b_producer, b_mask, n_b
                    )
            else:
                for k in cutlass.range(NK, unroll=1):
                    h = b_producer.acquire_and_advance()
                    for c in cutlass.range_constexpr(self.CHUNKS):
                        tma.load(
                            "wcat",
                            tma_wcat.atom,
                            tBgB[(None, n_b * self.CHUNKS + c, k)],
                            tBsB[(None, h.index * self.CHUNKS + c)],
                            h.barrier,
                            b_mask,
                        )
            # start-of-kernel burst: the second unit's weights wait for the first x tile to land
            if cutlass.const_expr(self.XB > 1):
                if (t == t_beg) & x_first:
                    a_full_t = storage.x_mbar.data_ptr()
                    for k in cutlass.range(NK, unroll=1):
                        cute.arch.mbarrier_wait(a_full_t + k, Int32(0))
                    if do_pf:
                        xq = Int32(1)
                        mn = m_t + 1
                        bn = mn // mt_per_b
                        xb = (mseq % self.XB) * NK
                        aph = ((mseq // self.XB) % 2) ^ 1
                        for k in cutlass.range(NK, unroll=1):
                            st = pipeline.PipelineState(XNK, Int32(0), xb + k, aph)
                            pX.producer_acquire(st)
                            tma.load(
                                "x",
                                tma_x.atom,
                                tAgA[(None, mn - bn * mt_per_b, k, bn)],
                                tAsA[(None, xb + k)],
                                pX.producer_get_barrier(st),
                                a_mask,
                            )
                        mseq = mseq + 1
            # short ranges, and every range with one x buffer (its acquire waits for this tile's TMEM
            # copy, which needs the weights issued above): the next row tile's x prefetch follows them
            if cutlass.const_expr(self.XB > 1):
                pf_after_w = do_pf & w_first
            else:
                pf_after_w = do_pf
            if pf_after_w:
                xq = Int32(1)
                mn = m_t + 1
                bn = mn // mt_per_b
                xb = (mseq % self.XB) * NK
                aph = ((mseq // self.XB) % 2) ^ 1
                for k in cutlass.range(NK, unroll=1):
                    st = pipeline.PipelineState(XNK, Int32(0), xb + k, aph)
                    pX.producer_acquire(st)
                    tma.load(
                        "x",
                        tma_x.atom,
                        tAgA[(None, mn - bn * mt_per_b, k, bn)],
                        tAsA[(None, xb + k)],
                        pX.producer_get_barrier(st),
                        a_mask,
                    )
                mseq = mseq + 1
            t = t + 1
        b_producer.tail()

    @cute.jit
    def _load_t_unit_half_slot(
        self, tma, tma_wcat, tBgB, tBsB, b_producer, b_mask, n_b
    ):
        NK = self.num_k
        # half-slot ring: the gate chunk's k-blocks, then the value chunk's, one chunk per slot in the
        # MMA's consumption order (a slot is released right after its MMA: no handle outlives a pass)
        for ci in cutlass.range_constexpr(self.CHUNKS):
            chunk = self.CHUNKS - 1 - ci
            for k in cutlass.range(NK, unroll=1):
                h = b_producer.acquire_and_advance()
                tma.load(
                    "wcat",
                    tma_wcat.atom,
                    tBgB[(None, n_b * self.CHUNKS + chunk, k)],
                    tBsB[(None, h.index)],
                    h.barrier,
                    b_mask,
                )
        return b_producer

    @cute.jit
    def _load_gate_unit(self, tma, tma_wgo, tBgBg, tBsB, b_producer, b_mask, u):
        # a gate unit streams one W'go chunk (its TN rows) through the same half-slots
        NB, NK = self.NB, self.num_k
        for k in cutlass.range(NK, unroll=1):
            h = b_producer.acquire_and_advance()
            tma.load(
                "wgo",
                tma_wgo.atom,
                tBgBg[(None, u - NB, k)],
                tBsB[(None, h.index)],
                h.barrier,
                b_mask,
            )
        return b_producer

    @cute.jit
    def _epilogue_role(
        self,
        warp_idx,
        tidx,
        tmem,
        tCtAcc_fake,
        sUV,
        sStat,
        sE_all,
        mUV,
        mT,
        mT4,
        gs,
        acc_consumer,
        stat_full,
        stat_empty,
        st_staged,
        st_free,
        t_beg,
        t_end,
        mt_per_b,
        rank_v,
        NNr,
        sUVg,
        sG,
        sG2,
        tma_g,
    ):
        NB, NU, V, C = self.NB, self.units_per_tile, self.V, self.C
        if cutlass.const_expr(NU > NB):
            g_operand = (
                "out" if self.in_place else "g"
            )  # the gate plane's operand identity (its PDL declaration)
        gm = GatedEpilogueMath(self.row.gate_form, self.has_v)
        cute.arch.warpgroup_reg_alloc(self.EPI_REGS)
        pdl.wait("EPI")
        tmem.allocate()
        tmem.wait()
        tmem_ptr = tmem.base(Float32)
        tCtAcc_base = cute.make_tensor(tmem_ptr, tCtAcc_fake.layout)
        acc0 = tCtAcc_base[(None, None, None, 0)]
        acc0_epi = tile_load.subtiles(acc0)
        tiled_t2r = tile_load.EpilogueTileLoader(EpilogueTileLoad.LANE_ROW_32x32).tiled(
            acc0_epi, (128, self.NT, self.BK)
        )
        row = tidx % 128
        grp = tidx // 128
        lane = tidx % 32
        thr_t2r = tiled_t2r.get_slice(row)
        cAcc_epi = tile_load.coords(self.NT)
        tTR_c = thr_t2r.partition_D(cAcc_epi)
        NT, TN, D, G = self.NT, self.TN, self.D, self.G
        R = NB * NT
        if cutlass.const_expr(self.has_v):
            BiasVectorStaging(self.tma_store, 32 * self.EPI_WARPS).stage(
                sUV,
                self.uv_len,
                tidx,
                lambda idx, put: put(idx, ga.read("EPI", "uv", mUV[idx])),
                permute_from=R,
            )

        if cutlass.const_expr(self.tma_store):
            # 16-datapath TMEM loads (two rows x column pairs per thread) feed a transposing
            # stmatrix into the group's 128-position x 32-channel staging tile: 4 stmatrix per warp
            # and subtile instead of 32 scalar 16-bit smem stores, one TMA box per group
            tiled_t2r16 = tile_load.EpilogueTileLoader(
                self.row.epilogue_tile_load
            ).tiled(acc0_epi, (128, NT, self.BK))
            thr_t2r16 = tiled_t2r16.get_slice(row)
            tTR_cs = thr_t2r16.partition_D(cAcc_epi)[(None, None, None, 0, 0)]
            rP16s = [
                cute.make_rmem_tensor(tTR_cs.shape, Float32)
                for _ in range((TN // 32) // G)
            ]
            rG16s = [
                cute.make_rmem_tensor(tTR_cs.shape, Float32)
                for _ in range((TN // 32) // G)
            ]
            atom_r2s = sm100_utils.get_smem_store_op(
                utils.LayoutEnum.COL_MAJOR, BFloat16, Float32, tiled_t2r16
            )
            tiled_r2s = cute.make_tiled_copy_D(atom_r2s, tiled_t2r16)
            thr_r2s = tiled_r2s.get_slice(row)
            tRS_sE = thr_r2s.partition_D(sE_all)
            tRS_rPs = [tiled_r2s.retile(rP) for rP in rP16s]
            tRS_rC = cute.make_rmem_tensor(tRS_rPs[0].shape, BFloat16)
            NV = cute.size(rP16s[0])
            rRs = cute.make_rmem_tensor(tTR_cs.shape, Float32)
            rMk = cute.make_rmem_tensor(tTR_cs.shape, Float32)
            vB8s = [
                cute.make_rmem_tensor((8,), Float32) for _ in range((TN // 32) // G)
            ]
            vA8 = cute.make_rmem_tensor((8,), Float32)
            v8l = cute.make_layout((8,))
            if cutlass.const_expr(NU > NB):
                # the gate units: 32x32b fragments (one row per lane), the thread's g staging row pos % 8 + 8 half + 16 (pos // 8)
                PSG = (
                    (TN // 32) // G
                )  # subtiles per group (a Python constant: the T-unit body's PSH is assigned inside the loop)
                rGl = [
                    cute.make_rmem_tensor(
                        tTR_c[(None, None, None, 0, 0)].shape, Float32
                    )
                    for _ in range(PSG)
                ]
                obg = cute.make_rmem_tensor((1, 32), BFloat16)
                crowg = row % 8 + 8 * grp + 16 * (row // 8)
                c0g = Float32(0.0)
                if cutlass.const_expr(self.has_v):
                    # v_go (the output gate bias, halved by the fold) next to the W'cat vectors
                    BiasVectorStaging(False, 32 * self.EPI_WARPS).stage(
                        sUVg,
                        C,
                        tidx,
                        lambda idx, put: put(
                            idx, ga.read("EPI", "uv", mUV[2 * R + C + idx])
                        ),
                    )
            sub_cnt = Int32(0)
            t = t_beg
            cur_m = Int32(-1)
            mseq = Int32(0)
            while t < t_end:
                m_t = t // NU
                n_b = t - m_t * NU  # the unit: T-units below NB, then the gate units
                if m_t != cur_m:
                    cur_m = m_t
                    sb = mseq % 2
                    cute.arch.mbarrier_wait(stat_full + sb, (mseq // 2) % 2)
                    # two distinct rows per lane in the 16-datapath mapping: keep their
                    # statistics in registers across the row tile's channel blocks
                    for i in cutlass.range_constexpr(NV):
                        rr, cc = tTR_cs[i]
                        rRs[i] = sStat[sb, rr, 0]
                        rMk[i] = sStat[sb, rr, 1]
                    if cutlass.const_expr(NU > NB):
                        c0g = sStat[
                            sb, row, 0
                        ]  # this lane's row rstd for the gate units (the slot is released below)
                    cute.arch.mbarrier_arrive(stat_empty + sb)
                    mseq = mseq + 1
                if cutlass.const_expr(NU > NB):
                    if n_b < NB:
                        sub_cnt, acc_consumer = self._epilogue_t_unit(
                            n_b,
                            sub_cnt,
                            gm,
                            grp,
                            lane,
                            gs,
                            st_free,
                            st_staged,
                            acc_consumer,
                            tCtAcc_base,
                            sUV,
                            tTR_cs,
                            thr_t2r16,
                            tiled_t2r16,
                            rG16s,
                            rP16s,
                            tRS_rPs,
                            tRS_rC,
                            tRS_sE,
                            tiled_r2s,
                            rRs,
                            rMk,
                            vA8,
                            vB8s,
                            v8l,
                            NV,
                        )
                    else:
                        # gate unit u - NB: g[row, c] = sigmoid(rstd_x acc + v_go) = fma(tanh(0.5 rstd_x acc + v_go / 2), 0.5, 0.5)
                        # (the fold keeps v_go halved) over the tile's 128 rows x 128 gate channels, bf16 position-major
                        ig = n_b - NB
                        bg = m_t // mt_per_b
                        mtg = m_t - bg * mt_per_b
                        acc_go = acc_consumer.wait_and_advance()
                        accs_go = tCtAcc_base[(None, None, None, acc_go.index)]
                        tTR_go = thr_t2r.partition_S(
                            cute.flat_divide(accs_go[((None, None), 0, 0)], (128, 32))
                        )
                        for si in cutlass.range_constexpr(PSG):
                            cute.copy(
                                tiled_t2r,
                                tTR_go[(None, None, None, 0, grp * PSG + si)],
                                rGl[si],
                            )
                        cute.arch.fence_view_async_tmem_load()
                        with cute.arch.elect_one():
                            acc_go.release()
                        # the previous gate unit's store has read the staging tile before it is rewritten
                        if warp_idx == 0:
                            cute.arch.cp_async_bulk_wait_group(0, read=True)
                        NamedBarrier(
                            barrier_id=5, num_threads=32 * self.EPI_WARPS
                        ).arrive_and_wait()
                        for si in cutlass.range_constexpr(PSG):
                            sp = grp * PSG + si
                            rGx = rGl[si]
                            gm.pre_gate(
                                rGx,
                                32,
                                Same(c0g * 0.5),
                                SmemPairs(sUVg, 128 * ig + 32 * sp),
                            )
                            gm.tanh(rGx)
                            gm.gate(rGx, 32, Same(Float32(0.5)))
                            for jj in cutlass.range_constexpr(32):
                                obg[jj] = rGx[jj].to(BFloat16)
                            for q in cutlass.range_constexpr(4):
                                cute.autovec_copy(
                                    cute.local_tile(obg, (1, 8), (0, q)),
                                    cute.local_tile(sG2, (1, 8), (crowg, 4 * si + q)),
                                )
                        cute.arch.fence_view_async_shared()
                        NamedBarrier(
                            barrier_id=6, num_threads=32 * self.EPI_WARPS
                        ).arrive_and_wait()
                        if warp_idx == 0:
                            gG = cute.local_tile(
                                tma_g.tma_tensor,
                                (64, 8, 2, 16, 1),
                                (0, 0, ig, 2 * mtg + rank_v, bg),
                            )
                            tGs, tGg = cpasync.tma_partition(
                                tma_g.atom,
                                0,
                                cute.make_layout(1),
                                cute.group_modes(sG, 0, 4),
                                cute.group_modes(gG, 0, 5),
                            )
                            if lane == 0:
                                cute.copy(
                                    ga.tma_store("EPI", g_operand, tma_g.atom), tGs, tGg
                                )
                            cute.arch.cp_async_bulk_commit_group()
                else:
                    sub_cnt, acc_consumer = self._epilogue_t_unit(
                        n_b,
                        sub_cnt,
                        gm,
                        grp,
                        lane,
                        gs,
                        st_free,
                        st_staged,
                        acc_consumer,
                        tCtAcc_base,
                        sUV,
                        tTR_cs,
                        thr_t2r16,
                        tiled_t2r16,
                        rG16s,
                        rP16s,
                        tRS_rPs,
                        tRS_rC,
                        tRS_sE,
                        tiled_r2s,
                        rRs,
                        rMk,
                        vA8,
                        vB8s,
                        v8l,
                        NV,
                    )
                t = t + 1
            if cutlass.const_expr(NU > NB):
                # the last gate unit's g store must have read its staging tile before the block exits
                if warp_idx == 0:
                    cute.arch.cp_async_bulk_wait_group(0, read=True)
        else:
            wq = (tidx // 32) % 4
            rP = cute.make_rmem_tensor(tTR_c[(None, None, None, 0, 0)].shape, Float32)
            rGs = [
                cute.make_rmem_tensor(tTR_c[(None, None, None, 0, 0)].shape, Float32)
                for _ in range((self.TN // 32) // self.G)
            ]
            vA = cute.make_rmem_tensor(rP.shape, Float32)
            vB = cute.make_rmem_tensor(rP.shape, Float32)
            cshape = cute.make_layout(rP.shape)
            t = t_beg
            cur_m = Int32(-1)
            mseq = Int32(0)
            c0 = Float32(0.0)
            c1 = Float32(0.0)
            nb = mT.shape[2] // 2
            Nn = mT4.shape[1]
            while t < t_end:
                m_t = t // NB
                n_b = t - m_t * NB
                if m_t != cur_m:
                    cur_m = m_t
                    sb = mseq % 2
                    cute.arch.mbarrier_wait(stat_full + sb, (mseq // 2) % 2)
                    c0 = sStat[sb, row, 0]
                    c1 = sStat[sb, row, 1]
                    cute.arch.mbarrier_arrive(stat_empty + sb)
                    mseq = mseq + 1
                rs = c0
                hmk = c1  # 0.5 * mask
                hrs = rs * 0.5
                b = m_t // mt_per_b
                rw0 = ((m_t - b * mt_per_b) * V + rank_v) * 128 + 32 * wq
                il = (rw0 + lane) // Nn
                jl = rw0 + lane - il * Nn
                PSH = (TN // 32) // G
                # gate half: load both subtiles, release the slot, run the tanh chain
                acc_g = acc_consumer.wait_and_advance()
                accs_g = tCtAcc_base[(None, None, None, acc_g.index)]
                tTR_g = thr_t2r.partition_S(
                    cute.flat_divide(accs_g[((None, None), 0, 0)], (128, 32))
                )
                for si in cutlass.range_constexpr(PSH):
                    cute.copy(
                        tiled_t2r,
                        tTR_g[(None, None, None, 0, grp * PSH + si)],
                        rGs[si],
                    )
                cute.arch.fence_view_async_tmem_load()
                with cute.arch.elect_one():
                    acc_g.release()
                for si in cutlass.range_constexpr(PSH):
                    sp = grp * PSH + si
                    base = n_b * NT + 32 * sp
                    rG = rGs[si]
                    if cutlass.const_expr(self.has_v):
                        cute.autovec_copy(
                            cute.make_tensor(
                                cute.local_tile(
                                    sUV, (32,), ((R + base + TN) // 32,)
                                ).iterator,
                                cshape,
                            ),
                            vB,
                        )
                    gm.pre_gate(rG, 32, Same(hrs), Pairs(vB))
                    gm.tanh(rG)
                    gm.gate(rG, 32, Same(hmk))
                # value half: per subtile load, affine, gate multiply, convert, store
                acc_p = acc_consumer.wait_and_advance()
                accs_p = tCtAcc_base[(None, None, None, acc_p.index)]
                tTR_p = thr_t2r.partition_S(
                    cute.flat_divide(accs_p[((None, None), 0, 0)], (128, 32))
                )
                for si in cutlass.range_constexpr(PSH):
                    sp = grp * PSH + si
                    rG = rGs[si]
                    cute.copy(tiled_t2r, tTR_p[(None, None, None, 0, sp)], rP)
                    cute.arch.fence_view_async_tmem_load()
                    if cutlass.const_expr(si == PSH - 1):
                        with cute.arch.elect_one():
                            acc_p.release()
                    base = n_b * NT + 32 * sp
                    if cutlass.const_expr(self.has_v):
                        cute.autovec_copy(
                            cute.make_tensor(
                                cute.local_tile(
                                    sUV, (32,), ((R + base) // 32,)
                                ).iterator,
                                cshape,
                            ),
                            vA,
                        )
                    gm.value(rP, 32, Same(rs), Pairs(vA), Pairs(rG))
                    ch = n_b * TN + 32 * sp
                    h = ch // D
                    d0 = ch - h * D
                    hb = h * nb + b
                    # padded-row planes: direct stores, a warp writes 32 consecutive positions
                    if rw0 + lane < NNr:
                        for j in cutlass.range_constexpr(32):
                            mT4[d0 + j, jl, il, hb] = ga.write(
                                "EPI", "T", rP[j].to(BFloat16)
                            )
                    if cutlass.const_expr(not self.has_v):
                        # keeps the next subtile's accumulator load behind these stores: hoisted over them it
                        # spills two loop invariants (STACK 8); the bias form's staged-bias loads order them already
                        cute.arch.sync_warp()
                t = t + 1

        staging.epilogue_exit(
            self.row.drain,
            NamedBarrier(barrier_id=3, num_threads=32 * self.EPI_WARPS),
            tmem,
            tmem_ptr,
            tma_store=self.tma_store,
        )

    @cute.jit
    def _epilogue_t_unit(
        self,
        n_b,
        sub_cnt,
        gm,
        grp,
        lane,
        gs,
        st_free,
        st_staged,
        acc_consumer,
        tCtAcc_base,
        sUV,
        tTR_cs,
        thr_t2r16,
        tiled_t2r16,
        rG16s,
        rP16s,
        tRS_rPs,
        tRS_rC,
        tRS_sE,
        tiled_r2s,
        rRs,
        rMk,
        vA8,
        vB8s,
        v8l,
        NV,
    ):
        # a T-unit of the TMA_BOX epilogue: the gate half's tanh chain, then the value half per subtile into the
        # group's staging tiles (published to the store warp)
        NT, TN, G = self.NT, self.TN, self.G
        R = self.NB * NT
        PSH = (TN // 32) // G
        # the thread's 8 bias values per subtile are contiguous in the permuted sUV: two 128-bit loads
        _, cb = tTR_cs[0]
        if cutlass.const_expr(self.has_v):
            for si in cutlass.range_constexpr(PSH):
                cute.autovec_copy(
                    cute.make_tensor(
                        cute.local_tile(
                            sUV,
                            (8,),
                            (
                                (R + n_b * NT + 32 * (grp * PSH + si) + TN) // 8
                                + cb // 2,
                            ),
                        ).iterator,
                        v8l,
                    ),
                    vB8s[si],
                )
        # gate half: load both subtiles, release the slot, run the tanh chain
        acc_g = acc_consumer.wait_and_advance()
        accs_g = tCtAcc_base[(None, None, None, acc_g.index)]
        tTR_g = thr_t2r16.partition_S(
            cute.flat_divide(accs_g[((None, None), 0, 0)], (128, 32))
        )
        for si in cutlass.range_constexpr(PSH):
            cute.copy(
                tiled_t2r16,
                tTR_g[(None, None, None, 0, grp * PSH + si)],
                rG16s[si],
            )
        # release the gate slot as soon as its loads land and run the tanh chain
        # while the value half is still accumulating
        cute.arch.fence_view_async_tmem_load()
        with cute.arch.elect_one():
            acc_g.release()
        for si in cutlass.range_constexpr(PSH):
            sp = grp * PSH + si
            base = n_b * NT + 32 * sp
            rG = rG16s[si]
            gm.pre_gate(rG, NV, HalfPairs(rRs), Groups8(vB8s[si]))
            gm.tanh(rG)
            gm.gate(rG, NV, Pairs(rMk))
        acc_p = acc_consumer.wait_and_advance()
        accs_p = tCtAcc_base[(None, None, None, acc_p.index)]
        tTR_p = thr_t2r16.partition_S(
            cute.flat_divide(accs_p[((None, None), 0, 0)], (128, 32))
        )
        cute.copy(tiled_t2r16, tTR_p[(None, None, None, 0, grp * PSH)], rP16s[0])
        cute.arch.fence_view_async_tmem_load()
        # value half: affine, gate multiply, convert, group store per subtile
        for si in cutlass.range_constexpr(PSH):
            sp = grp * PSH + si
            rG = rG16s[si]
            rP16 = rP16s[si]
            tRS_rP = tRS_rPs[si]
            if cutlass.const_expr(si + 1 < PSH):
                cute.copy(
                    tiled_t2r16,
                    tTR_p[(None, None, None, 0, sp + 1)],
                    rP16s[si + 1],
                )
            if cutlass.const_expr(si == PSH - 1):
                cute.arch.fence_view_async_tmem_load()
                with cute.arch.elect_one():
                    acc_p.release()
            base = n_b * NT + 32 * sp
            if cutlass.const_expr(self.has_v):
                cute.autovec_copy(
                    cute.make_tensor(
                        cute.local_tile(
                            sUV, (8,), ((R + base) // 8 + cb // 2,)
                        ).iterator,
                        v8l,
                    ),
                    vA8,
                )
            gm.value(rP16, NV, Pairs(rRs), Groups8(vA8), Pairs(rG))
            bi = sub_cnt % self.EB
            # buffer bi is free once the store warp has drained its previous use
            gs.stage_acquire(st_free, self.EB * grp, bi, sub_cnt)
            tRS_rC.store(tRS_rP.load().to(BFloat16))
            cute.copy(
                tiled_r2s,
                tRS_rC,
                tRS_sE[(None, None, None, self.EB * grp + bi)],
            )
            gs.stage_publish(st_staged, self.EB * grp, bi, lane)
            sub_cnt = sub_cnt + 1
        return sub_cnt, acc_consumer

    @cute.jit
    def _body(
        self,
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
    ):
        # the kernel of both forms: the gate-unit operands (g_layout, tma_wgo, tma_g) are the gate-unit form's, None
        # in the T-unit form
        warp_idx = cute.arch.make_warp_uniform(cute.arch.warp_idx())
        tidx, _, _ = cute.arch.thread_idx()
        bidx, _, _ = cute.arch.block_idx()
        nctas, _, _ = cute.arch.grid_dim()
        mma_warp = self.MMA_WARP
        tma_warp = self.TMA_WARP
        tma = TmaProducer("TMA")
        gs = staging.GroupStagedTmaStore(
            self.EB, self.row.store_warp_release, "STORE", "T"
        )
        V = self.V
        NB = self.NB
        NU = self.units_per_tile
        NK = self.num_k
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

        if warp_idx == tma_warp:
            cpasync.prefetch_descriptor(tma_x.atom)
            cpasync.prefetch_descriptor(tma_wcat.atom)
            if cutlass.const_expr(NU > NB):
                cpasync.prefetch_descriptor(tma_wgo.atom)
            cpasync.prefetch_descriptor(tma_t.atom)
            if cutlass.const_expr(NU > NB):
                cpasync.prefetch_descriptor(tma_g.atom)

        smem = cutlass.utils.SmemAllocator()
        storage = smem.allocate(self.storage_cls)
        stat_full = storage.stat_full.data_ptr()
        stat_empty = storage.stat_empty.data_ptr()
        st_staged = storage.st_staged.data_ptr()
        st_free = storage.st_free.data_ptr()
        barrier_groups = [
            (2, ((stat_full, 32 * self.SW), (stat_empty, 32 * self.EPI_WARPS))),
            # staging buffers: written by the 4 warps of a group, drained by its store warp
            (self.EB * self.G, ((st_staged, 4), (st_free, 1))),
        ]
        x_free = None  # the tile-boundary form's barriers
        if cutlass.const_expr(self.x_copy is XTileCopy.AT_TILE_BOUNDARY):
            # x_free[k]: one tcgen05.commit per tile boundary after the last unit's value MMA k
            x_free = storage.x_free_mbar.data_ptr()
            barrier_groups.append((NK, ((x_free, 1),)))
        lane_per_barrier_init(warp_idx, tidx, tuple(barrier_groups))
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
            cute.size_in_bytes(BFloat16, cute.select(tma_x.smem_layout, mode=[0, 1, 2]))
            * V
        )
        b_bytes = (
            cute.size_in_bytes(
                BFloat16, cute.select(tma_wcat.smem_layout, mode=[0, 1, 2])
            )
            * V
            * self.slot_chunks
        )  # the chunks of one ring slot
        with lane_parallel_arrays():
            # x k-blocks of the XB resident buffers: released by the MMA and read by the stats warps
            pX = pipeline.PipelineTmaUmma.create(
                barrier_storage=storage.x_mbar.data_ptr(),
                num_stages=self.XB * NK,
                producer_group=pipeline.CooperativeGroup(pipeline.Agent.Thread),
                consumer_group=pipeline.CooperativeGroup(
                    pipeline.Agent.Thread, 1 + self.SW
                ),
                tx_count=a_bytes,
                cta_layout_vmnk=cta_layout_vmnk,
                defer_sync=True,
            )
            b_producer, b_consumer = pipeline.PipelineTmaUmma.create(
                barrier_storage=storage.w_mbar.data_ptr(),
                num_stages=self.ring_slots,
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
            layout=tma_x.smem_layout.outer,
            byte_alignment=1024,
            swizzle=tma_x.smem_layout.inner,
        )
        sB = smem.allocate_tensor(
            element_type=BFloat16,
            layout=tma_wcat.smem_layout.outer,
            byte_alignment=1024,
            swizzle=tma_wcat.smem_layout.inner,
        )
        sUV = smem.allocate_tensor(Float32, cute.make_layout((self.uv_len,)), 16)
        sStat = smem.allocate_tensor(
            Float32, cute.make_layout((2, 128, 2), stride=(256, 2, 1)), 16
        )
        if cutlass.const_expr(self.tma_store):
            epi_t = sm100_utils.make_smem_layout_epi(
                BFloat16, utils.LayoutEnum.COL_MAJOR, (128, 32), self.EB * self.G
            )
            sE_all = smem.allocate_tensor(
                BFloat16, layout=epi_t.outer, byte_alignment=1024, swizzle=epi_t.inner
            )
        else:
            sE_all = smem.allocate_tensor(
                BFloat16,
                cute.make_layout(
                    (self.EPI_WARPS, 2, 32, 32), stride=(2048, 1024, 32, 1)
                ),
                128,
            )

        if cutlass.const_expr(NU > NB):
            sUVg = smem.allocate_tensor(Float32, cute.make_layout((self.uvg_len,)), 16)
            sG = smem.allocate_tensor(
                BFloat16,
                layout=g_layout.outer,
                byte_alignment=1024,
                swizzle=g_layout.inner,
            )
            # the g staging tile as (128 B row, element) for the epilogue's chunk stores; the iterator carries the swizzle
            sG2 = cute.make_tensor(
                sG.iterator, cute.make_layout((256, 64), stride=(64, 1))
            )
        else:
            sUVg = sG = sG2 = None

        tCrB = tiled_mma.make_fragment_B(sB)
        acc_shape = tiled_mma.partition_shape_C(self.mma_tiler[:2])
        tCtAcc_fake = tiled_mma.make_fragment_C(cute.append(acc_shape, self.acc_slots))
        thr_mma = tiled_mma.get_slice(rank_v)
        gA = cute.local_tile(
            tma_x.tma_tensor,
            cute.slice_(self.mma_tiler, (None, 0, None)),
            (None, None, None),
        )
        gB = cute.local_tile(
            tma_wcat.tma_tensor,
            cute.slice_(self.mma_tiler, (0, None, None)),
            (None, None),
        )
        tAsA, tAgA = cpasync.tma_partition(
            tma_x.atom,
            0,
            cute.make_layout(1),
            cute.group_modes(sA, 0, 3),
            cute.group_modes(thr_mma.partition_A(gA), 0, 3),
        )
        tBsB, tBgB = cpasync.tma_partition(
            tma_wcat.atom,
            0,
            cute.make_layout(1),
            cute.group_modes(sB, 0, 3),
            cute.group_modes(thr_mma.partition_B(gB), 0, 3),
        )
        if cutlass.const_expr(NU > NB):
            gBg = cute.local_tile(
                tma_wgo.tma_tensor,
                cute.slice_(self.mma_tiler, (0, None, None)),
                (None, None),
            )
            _, tBgBg = cpasync.tma_partition(
                tma_wgo.atom,
                0,
                cute.make_layout(1),
                cute.group_modes(sB, 0, 3),
                cute.group_modes(thr_mma.partition_B(gBg), 0, 3),
            )
        else:
            tBgBg = None

        edge("x_full", "TMA", ("MMA", "STATS"))
        edge("w_full", "TMA", "MMA")
        edge("acc_full", "MMA", "EPI")
        edge("stat_full", "STATS", "EPI")
        edge("st_staged", "EPI", "STORE")
        pipeline_init_wait(cluster_shape_mn=(V, 1, 1))
        pdl.trigger("all")

        # per-batch m-tiles (rows past NN are zero-filled on load, clipped on store)
        mt_per_b = cute.size(gA, mode=[2])
        num_m_tiles = mt_per_b * cute.size(gA, mode=[4])
        total = num_m_tiles * NU
        NNr = mMask.shape[0]
        t_beg, t_end = WorkPartition(self.partition).range(
            cid, ncl, total, num_m_tiles, NU
        )

        # control warpgroup first in the instruction stream (TMA / MMA / store), then epilogue, then statistics
        if warp_idx >= self.STATS_WARP0 + self.SW:
            cute.arch.warpgroup_reg_dealloc(self.CTRL_REGS)
            if warp_idx == tma_warp:
                self._tma_role(
                    tma,
                    tma_x,
                    tma_wcat,
                    tma_wgo,
                    tAgA,
                    tAsA,
                    tBgB,
                    tBsB,
                    tBgBg,
                    pX,
                    b_producer,
                    storage,
                    a_mask,
                    b_mask,
                    t_beg,
                    t_end,
                    mt_per_b,
                )

            elif warp_idx == mma_warp:
                if cutlass.const_expr(NU > NB):
                    self._mma_role_gate_units(
                        tmem,
                        tiled_mma,
                        tCtAcc_fake,
                        x_tmem,
                        sA,
                        tCrB,
                        pX,
                        b_consumer,
                        acc_producer,
                        x_free,
                        is_leader,
                        t_beg,
                        t_end,
                    )
                else:
                    self._mma_role(
                        tmem,
                        tiled_mma,
                        tCtAcc_fake,
                        x_tmem,
                        sA,
                        tCrB,
                        pX,
                        b_consumer,
                        acc_producer,
                        x_free,
                        is_leader,
                        t_beg,
                        t_end,
                    )

            elif warp_idx >= self.STORE_WARP0:
                if cutlass.const_expr(self.tma_store):
                    self._store_role(
                        warp_idx,
                        tidx,
                        mT,
                        tma_t,
                        sE_all,
                        gs,
                        st_staged,
                        st_free,
                        t_beg,
                        t_end,
                        mt_per_b,
                        rank_v,
                    )
        elif warp_idx < self.EPI_WARPS:
            self._epilogue_role(
                warp_idx,
                tidx,
                tmem,
                tCtAcc_fake,
                sUV,
                sStat,
                sE_all,
                mUV,
                mT,
                mT4,
                gs,
                acc_consumer,
                stat_full,
                stat_empty,
                st_staged,
                st_free,
                t_beg,
                t_end,
                mt_per_b,
                rank_v,
                NNr,
                sUVg,
                sG,
                sG2,
                tma_g,
            )
        else:
            self._statistics_role(
                warp_idx,
                tidx,
                storage,
                sA,
                sStat,
                mMask,
                mRs,
                eps,
                t_beg,
                t_end,
                mt_per_b,
                rank_v,
                is_leader,
                NNr,
                stat_full,
                stat_empty,
            )

    @cute.jit
    def _mma_role(
        self,
        tmem,
        tiled_mma,
        tCtAcc_fake,
        x_tmem,
        sA,
        tCrB,
        pX,
        b_consumer,
        acc_producer,
        x_free,
        is_leader,
        t_beg,
        t_end,
    ):
        NB, NK = self.NB, self.num_k
        XNK = self.XB * NK
        tmem.wait()
        tmem_ptr = tmem.base(Float32)
        tCtAcc_base = cute.make_tensor(tmem_ptr, tCtAcc_fake.layout)
        # x row tile in tensor memory (A operand), one k-block per stage, behind the accumulators:
        # the TMEM tensor carries the MMA's A-fragment layout derived from the (unswizzled) smem
        # layout, as the DSL's TS-mode kernels do (mixed_input_gemm.py)
        tCrA = cute.make_tensor(
            cute.recast_ptr(tmem_ptr + self.X_TMEM_COL, dtype=BFloat16),
            tiled_mma.make_fragment_A(x_tmem.outer).layout,
        )
        # the smem -> TMEM copy is partitioned on that TMEM tensor (compact views on both sides)
        atom_s2t = cute.make_copy_atom(
            tcgen05.Cp128x256bOp(tcgen05.CtaGroup.TWO), BFloat16
        )
        tCtX_compact = cute.filter_zeros(tCrA)
        tiled_s2t = tcgen05.make_s2t_copy(atom_s2t, tCtX_compact)
        thr_s2t = tiled_s2t.get_slice(0)
        tCsX_s2t = tcgen05.get_s2t_smem_desc_tensor(
            tiled_s2t, thr_s2t.partition_S(cute.filter_zeros(sA))
        )
        tCtX_s2t = thr_s2t.partition_D(tCtX_compact)
        t = t_beg
        cur_m = Int32(-1)
        mseq = Int32(0)
        if cutlass.const_expr(self.x_copy is XTileCopy.AT_TILE_BOUNDARY):
            xf_par = Int32(0)
        while t < t_end:
            m_t = t // NB
            n_b = t - m_t * NB
            first = m_t != cur_m
            last = (n_b == NB - 1) | (t == t_end - 1)
            cur_m = m_t
            aph = (mseq // self.XB) % 2
            xb = (mseq % self.XB) * NK
            if is_leader:
                if cutlass.const_expr(self.XB == 1):
                    if cutlass.const_expr(self.x_copy is XTileCopy.AT_TILE_BOUNDARY):
                        # the range's first tile only: later tiles are copied behind the previous tile's
                        # last value pass
                        copy_now = first & (mseq == 0)
                    else:
                        copy_now = first
                    if copy_now:
                        # one x buffer: with a constant slot index the unrolled loop below would keep all
                        # 4 * NK smem descriptors of the copy live across the tile loop (spills in the
                        # 40-register control warps): copy the tile in a rolled loop that recomputes them
                        for k in cutlass.range(NK, unroll=1):
                            st = pipeline.PipelineState(XNK, Int32(0), k, aph)
                            pX.consumer_wait(st)
                            cute.copy(
                                tiled_s2t,
                                tCsX_s2t[(None, None, None, None, k)],
                                tCtX_s2t[(None, None, None, None, k)],
                            )
                            pX.consumer_release(st)
                if cutlass.const_expr(self.weight_ring is WeightRing.HALF_SLOT):
                    for ci in cutlass.range_constexpr(self.CHUNKS):
                        # gate half first, value half second (the ring slots arrive in this order)
                        acc_empty = acc_producer.acquire_and_advance()
                        tAcc = tCtAcc_base[(None, None, None, acc_empty.index)]
                        # the tile's k-blocks are in tensor memory already (one x buffer); a rolled loop keeps
                        # the 2 x NK MMA sites' descriptors out of the 40-register control warp (STACK 0)
                        for k in cutlass.range(NK, unroll=1):
                            h = b_consumer.wait_and_advance()
                            tiled_mma.set(tcgen05.Field.ACCUMULATE, k != 0)
                            cute.gemm(
                                tiled_mma,
                                tAcc,
                                tCrA[(None, None, None, k)],
                                tCrB[(None, None, None, h.index)],
                                tAcc,
                            )
                            h.release()
                            if cutlass.const_expr(
                                ci == self.CHUNKS - 1
                                and self.x_copy is XTileCopy.AT_TILE_BOUNDARY
                            ):
                                if last & (t < t_end - 1):
                                    # the tile's last reader of x k-block k: its completion frees the columns
                                    with cute.arch.elect_one():
                                        tcgen05.commit(
                                            x_free + k,
                                            None,
                                            tcgen05.CtaGroup.TWO,
                                        )
                        acc_empty.commit()
                else:
                    hs = [None] * NK
                    for ci in cutlass.range_constexpr(self.CHUNKS):
                        chunk = (
                            self.CHUNKS - 1 - ci
                        )  # gate half first, value half second
                        acc_empty = acc_producer.acquire_and_advance()
                        tAcc = tCtAcc_base[(None, None, None, acc_empty.index)]
                        for k in cutlass.range_constexpr(NK):
                            st = pipeline.PipelineState(XNK, Int32(0), xb + k, aph)
                            if cutlass.const_expr(ci == 0):
                                if cutlass.const_expr(self.XB > 1):
                                    if first:
                                        # x k-block landed: copy it to tensor memory (the MMAs below read
                                        # it, pipelined behind the copy) and release the smem stage
                                        pX.consumer_wait(st)
                                        cute.copy(
                                            tiled_s2t,
                                            tCsX_s2t[(None, None, None, None, xb + k)],
                                            tCtX_s2t[(None, None, None, None, k)],
                                        )
                                        pX.consumer_release(st)
                                hs[k] = b_consumer.wait_and_advance()
                            tiled_mma.set(tcgen05.Field.ACCUMULATE, k != 0)
                            cute.gemm(
                                tiled_mma,
                                tAcc,
                                tCrA[(None, None, None, k)],
                                tCrB[
                                    (
                                        None,
                                        None,
                                        None,
                                        hs[k].index * self.CHUNKS + chunk,
                                    )
                                ],
                                tAcc,
                            )
                            if cutlass.const_expr(ci == self.CHUNKS - 1):
                                hs[k].release()
                        acc_empty.commit()
                if cutlass.const_expr(self.x_copy is XTileCopy.AT_TILE_BOUNDARY):
                    if last & (t < t_end - 1):
                        # the next tile's x k-block k goes to tensor memory as soon as this tile's value MMA k
                        # has completed; copies 0..NK-2 overlap the remaining value MMAs
                        aph_n = ((mseq + 1) // self.XB) % 2
                        for k in cutlass.range(NK, unroll=1):
                            cute.arch.mbarrier_wait(x_free + k, xf_par)
                            stn = pipeline.PipelineState(XNK, Int32(0), k, aph_n)
                            pX.consumer_wait(stn)
                            cute.copy(
                                tiled_s2t,
                                tCsX_s2t[(None, None, None, None, k)],
                                tCtX_s2t[(None, None, None, None, k)],
                            )
                            pX.consumer_release(stn)
                        xf_par = xf_par ^ 1
            if last:
                mseq = mseq + 1
            t = t + 1
        acc_producer.tail()

    @cute.jit
    def _mma_role_gate_units(
        self,
        tmem,
        tiled_mma,
        tCtAcc_fake,
        x_tmem,
        sA,
        tCrB,
        pX,
        b_consumer,
        acc_producer,
        x_free,
        is_leader,
        t_beg,
        t_end,
    ):
        # the gate-unit form's MMA loop: a gate unit's GEMM, then the T-unit's under its own branch -- the T-unit
        # MMAs are _mma_role's half-slot ones; a shared helper changes the generated code (the tracer threads the
        # pipeline participants through a nested helper differently), so the two stay pinned equal by a test
        NB, NU, NK = self.NB, self.units_per_tile, self.num_k
        XNK = self.XB * NK
        tmem.wait()
        tmem_ptr = tmem.base(Float32)
        tCtAcc_base = cute.make_tensor(tmem_ptr, tCtAcc_fake.layout)
        # x row tile in tensor memory (A operand), one k-block per stage, behind the accumulators:
        # the TMEM tensor carries the MMA's A-fragment layout derived from the (unswizzled) smem
        # layout, as the DSL's TS-mode kernels do (mixed_input_gemm.py)
        tCrA = cute.make_tensor(
            cute.recast_ptr(tmem_ptr + self.X_TMEM_COL, dtype=BFloat16),
            tiled_mma.make_fragment_A(x_tmem.outer).layout,
        )
        # the smem -> TMEM copy is partitioned on that TMEM tensor (compact views on both sides)
        atom_s2t = cute.make_copy_atom(
            tcgen05.Cp128x256bOp(tcgen05.CtaGroup.TWO), BFloat16
        )
        tCtX_compact = cute.filter_zeros(tCrA)
        tiled_s2t = tcgen05.make_s2t_copy(atom_s2t, tCtX_compact)
        thr_s2t = tiled_s2t.get_slice(0)
        tCsX_s2t = tcgen05.get_s2t_smem_desc_tensor(
            tiled_s2t, thr_s2t.partition_S(cute.filter_zeros(sA))
        )
        tCtX_s2t = thr_s2t.partition_D(tCtX_compact)
        t = t_beg
        cur_m = Int32(-1)
        mseq = Int32(0)
        xf_par = Int32(0)
        while t < t_end:
            m_t = t // NU
            u = t - m_t * NU
            first = m_t != cur_m
            last = (u == NU - 1) | (t == t_end - 1)
            cur_m = m_t
            aph = (mseq // self.XB) % 2
            if is_leader:
                if cutlass.const_expr(self.x_copy is XTileCopy.AT_TILE_BOUNDARY):
                    if first & (mseq == 0):
                        # one x buffer, the range's first tile: with a constant slot index the unrolled loop
                        # below would keep all 4 * NK smem descriptors of the copy live across the tile loop
                        # (spills in the 40-register control warps): copy the tile in a rolled loop that
                        # recomputes them (later tiles are copied behind the previous tile's last value pass)
                        for k in cutlass.range(NK, unroll=1):
                            st = pipeline.PipelineState(XNK, Int32(0), k, aph)
                            pX.consumer_wait(st)
                            cute.copy(
                                tiled_s2t,
                                tCsX_s2t[(None, None, None, None, k)],
                                tCtX_s2t[(None, None, None, None, k)],
                            )
                            pX.consumer_release(st)
                if u >= NB:
                    # gate unit: one W'go chunk into one accumulator slot (the tile's last unit frees the x image)
                    acc_g = acc_producer.acquire_and_advance()
                    tAccg = tCtAcc_base[(None, None, None, acc_g.index)]
                    for k in cutlass.range(NK, unroll=1):
                        h = b_consumer.wait_and_advance()
                        tiled_mma.set(tcgen05.Field.ACCUMULATE, k != 0)
                        cute.gemm(
                            tiled_mma,
                            tAccg,
                            tCrA[(None, None, None, k)],
                            tCrB[(None, None, None, h.index)],
                            tAccg,
                        )
                        h.release()
                        if cutlass.const_expr(
                            self.x_copy is XTileCopy.AT_TILE_BOUNDARY
                        ):
                            if last & (t < t_end - 1):
                                with cute.arch.elect_one():
                                    tcgen05.commit(
                                        x_free + k, None, tcgen05.CtaGroup.TWO
                                    )
                    acc_g.commit()
                if u < NB:
                    for ci in cutlass.range_constexpr(self.CHUNKS):
                        # gate half first, value half second (the ring slots arrive in this order)
                        acc_empty = acc_producer.acquire_and_advance()
                        tAcc = tCtAcc_base[(None, None, None, acc_empty.index)]
                        # the tile's k-blocks are in tensor memory already (one x buffer); a rolled loop keeps
                        # the 2 x NK MMA sites' descriptors out of the 40-register control warp (STACK 0)
                        for k in cutlass.range(NK, unroll=1):
                            h = b_consumer.wait_and_advance()
                            tiled_mma.set(tcgen05.Field.ACCUMULATE, k != 0)
                            cute.gemm(
                                tiled_mma,
                                tAcc,
                                tCrA[(None, None, None, k)],
                                tCrB[(None, None, None, h.index)],
                                tAcc,
                            )
                            h.release()
                            if cutlass.const_expr(
                                ci == self.CHUNKS - 1
                                and self.x_copy is XTileCopy.AT_TILE_BOUNDARY
                            ):
                                if last & (t < t_end - 1):
                                    # the tile's last reader of x k-block k: its completion frees the columns
                                    with cute.arch.elect_one():
                                        tcgen05.commit(
                                            x_free + k,
                                            None,
                                            tcgen05.CtaGroup.TWO,
                                        )
                        acc_empty.commit()
                if cutlass.const_expr(self.x_copy is XTileCopy.AT_TILE_BOUNDARY):
                    if last & (t < t_end - 1):
                        # copy the next tile's x k-block k into tensor memory as soon as this tile's value
                        # MMA k has completed; copies 0..NK-2 overlap the remaining value MMAs
                        aph_n = ((mseq + 1) // self.XB) % 2
                        for k in cutlass.range(NK, unroll=1):
                            cute.arch.mbarrier_wait(x_free + k, xf_par)
                            stn = pipeline.PipelineState(XNK, Int32(0), k, aph_n)
                            pX.consumer_wait(stn)
                            cute.copy(
                                tiled_s2t,
                                tCsX_s2t[(None, None, None, None, k)],
                                tCtX_s2t[(None, None, None, None, k)],
                            )
                            pX.consumer_release(stn)
                        xf_par = xf_par ^ 1
            if last:
                mseq = mseq + 1
            t = t + 1
        acc_producer.tail()


# ---------------------------------------------------------------------------
# Projection GEMM with the x tile resident in SMEM across the NB n-blocks of an
# m-tile (same scheme as OutGemmAR): x is fetched from DRAM once per m-tile and
# only the packed weights stream through the ring.  The first m-tile's x loads
# are issued before the PDL wait (x does not depend on the weight-fold kernel).
#   T[h*B+b, d, r] = (rs*acc_p+v_p) * sigmoid(rs*acc_g+v_g) * mask   (channel-major)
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
    "W_FIRST_MAX_UNITS",
    "block",
    "tmem_barrier_threads",
)
class ProjGemmAR(ResidentXGemm):
    # whole warpgroups per role so setmaxnreg splits the 64K-register pool:
    # epilogue WG0/WG1 = warps 0-7, statistics WG2 = warps 8-11, control WG3 = warps 12-15

    # the kernel's barrier groups in init order, its row's twin: the statistics and staging barriers
    # (lane_per_barrier_init), then the pipelines under lane_parallel_arrays
    barrier_init = (BarrierInit.LANE_PER_BARRIER, BarrierInit.LANE_PARALLEL_ARRAY)
    tmem_lease = TmemLeaseKind.EPI_WARP0  # TmemLease(allocator_warp=0)

    def __init__(self, row, model):
        self.row, self.model = row, model
        self.storage_cls = make_storage(model.footprint.fields)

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
        if cutlass.const_expr(self.tma_store):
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
        else:
            # channel-major a/b store: T viewed as (d, r, h*B+b), 32 x 32 boxes from smem [d][r]
            tma_t = cpasync.make_tiled_tma_atom(
                cpasync.CopyBulkTensorTileS2GOp(),
                mT,
                cute.make_layout((32, 32), stride=(32, 1)),
                (32, 32),
            )
        emission.begin(self)
        self.kernel(
            self.tiled_mma,
            self.x_tmem,
            tma_x,
            tma_wcat,
            tma_t,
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
        tma_x: cpasync.TmaInfo,
        tma_wcat: cpasync.TmaInfo,
        tma_t: cpasync.TmaInfo,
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
            None,
            tma_x,
            tma_wcat,
            None,
            tma_t,
            None,
            cta_layout_vmnk,
            mUV,
            mRs,
            mMask,
            mT,
            mT4,
            eps,
        )
