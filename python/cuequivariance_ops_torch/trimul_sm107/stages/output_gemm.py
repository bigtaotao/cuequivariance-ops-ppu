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
from ..dsl.gating import Gate, GatedEpilogueMath, Groups8, Pairs, Same
from ..dsl.bias import BiasVectorStaging
from ..dsl.band import BandScheduler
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
from ..dsl.stats import ColumnStats
from ..dsl.storage import check_sizes, make_storage
from ..dsl.tmem import TmemLease
from ..schema.enums import BarrierInit, TmemLeaseKind
from ..schema.resources import SM107
from .common import model_attributes
from .projection import _StreamedGemm


# ---------------------------------------------------------------------------
# Output dual GEMM with SMEM-resident A operands.
#   acc_o = prod_tile @ Wpo'^T (A MN-major, K = D),  acc_g = x_tile @ Wgo'^T (K = C)
# The prod and x k-blocks of an m-tile are loaded ONCE and stay resident while the
# C // NT output n-blocks stream only the weights through a small ring; each A
# k-block is released (tcgen05.commit) by the MMA of the m-tile's last n-block, so
# the next m-tile's loads start while that n-block is still multiplying.  This
# cuts the per-m-tile L2->SMEM feed from NB*(A+B) to A+NB*B.
# Stats warps: rstd over d of prod per position from the resident prod k-blocks;
# 8 lanes per 8-position group each own a d-slice, merged by butterfly shuffles.
# ---------------------------------------------------------------------------
@model_attributes(
    "C",
    "D",
    "NT",
    "NB",
    "V",
    "BK",
    "num_k",
    "num_k2",
    "uv_off",
    "uv_len",
    "EB",
    "stages",
    "band",
    "w_res",
    "acc_stages",
    "tmem_cols",
    "mma_tiler",
    "partition",
    "EPI_WARPS",
    "SW",
    "G",
    "DYN_Q",
    "MMA_WARP",
    "TMA_WARP",
    "STATS_WARP0",
    "block",
    "tmem_barrier_threads",
)
class OutGemmAR:
    tmem_lease = TmemLeaseKind.EPI_WARP0  # TmemLease(allocator_warp=0)

    def __init__(self, row, model):
        self.row, self.model = row, model
        self.storage_cls = make_storage(model.footprint.fields)

    @property
    def barrier_init(self):
        # the kernel's barrier groups in init order, its row's twin: the statistics barriers (lane_per_barrier_init),
        # the band's claimed-unit slots (elected_loop_init), then the pipelines under lane_parallel_arrays
        slots = (BarrierInit.ELECTED_LOOP,) if self.band else ()
        return (BarrierInit.LANE_PER_BARRIER, *slots, BarrierInit.LANE_PARALLEL_ARRAY)

    @property
    def has_v(self):
        return self.model.v_eff

    def _setup_attributes(self):
        # MMAs and smem layouts from the model; the observed sizes must equal the model's (the resource model's twins, sizes only)
        grp = tcgen05.CtaGroup.TWO
        op1 = tcgen05.MmaF16BF16Op(
            BFloat16,
            Float32,
            (256, self.NT, 16),
            grp,
            tcgen05.OperandSource.SMEM,
            OperandMajorMode.MN,
            OperandMajorMode.K,
        )
        op2 = tcgen05.MmaF16BF16Op(
            BFloat16,
            Float32,
            (256, self.NT, 16),
            grp,
            tcgen05.OperandSource.SMEM,
            OperandMajorMode.K,
            OperandMajorMode.K,
        )
        self.tiled_mma = cute.make_tiled_mma(op1)
        self.tiled_mma2 = cute.make_tiled_mma(op2)
        self.a_smem = sm100_utils.make_smem_layout_a(
            self.tiled_mma, self.mma_tiler, BFloat16, self.num_k
        )
        self.a2_smem = sm100_utils.make_smem_layout_a(
            self.tiled_mma2, self.mma_tiler, BFloat16, self.num_k2
        )
        self.b_smem = sm100_utils.make_smem_layout_b(
            self.tiled_mma, self.mma_tiler, BFloat16, self.stages
        )
        self.b2_smem = sm100_utils.make_smem_layout_b(
            self.tiled_mma2, self.mma_tiler, BFloat16, self.stages
        )
        self.cta_layout_vmnk = cute.tiled_divide(
            cute.make_layout((2, 1, 1)), (self.tiled_mma.thr_id,)
        )
        self.epi_smem = sm100_utils.make_smem_layout_epi(
            BFloat16, utils.LayoutEnum.ROW_MAJOR, (32, 32), self.EB * self.EPI_WARPS
        )
        check_sizes(
            self.model,
            self.storage_cls,
            {
                "sA": cute.size_in_bytes(BFloat16, self.a_smem),
                "sA2": cute.size_in_bytes(BFloat16, self.a2_smem),
                "sB": cute.size_in_bytes(BFloat16, self.b_smem),
                "sE": cute.size_in_bytes(BFloat16, self.epi_smem),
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
        self._setup_attributes()
        tma_op = cpasync.CopyBulkTensorTileG2SOp(tcgen05.CtaGroup.TWO)
        tma_p = cute.nvgpu.make_tiled_tma_atom_A(
            tma_op,
            mA,
            self.a_smem,
            self.mma_tiler,
            self.tiled_mma,
            self.cta_layout_vmnk.shape,
        )
        tma_wp = cute.nvgpu.make_tiled_tma_atom_B(
            tma_op,
            mB,
            self.b_smem,
            self.mma_tiler,
            self.tiled_mma,
            self.cta_layout_vmnk.shape,
        )
        tma_x = cute.nvgpu.make_tiled_tma_atom_A(
            tma_op,
            mA2,
            self.a2_smem,
            self.mma_tiler,
            self.tiled_mma2,
            self.cta_layout_vmnk.shape,
        )
        tma_wg = cute.nvgpu.make_tiled_tma_atom_B(
            tma_op,
            mB2,
            self.b2_smem,
            self.mma_tiler,
            self.tiled_mma2,
            self.cta_layout_vmnk.shape,
        )
        tma_t = cpasync.make_tiled_tma_atom(
            cpasync.CopyBulkTensorTileS2GOp(),
            mOut,
            cute.slice_(self.epi_smem, (None, None, 0)),
            (32, 32),
        )
        emission.begin(self)
        self.kernel(
            self.tiled_mma,
            self.tiled_mma2,
            tma_p,
            tma_wp,
            tma_x,
            tma_wg,
            tma_t,
            self.cta_layout_vmnk,
            mUV,
            mRs,
            eps,
            nn,
        ).launch(
            grid=[num_ctas, 1, 1],
            block=[self.block, 1, 1],
            stream=stream,
            cluster=[2, 1, 1],
            use_pdl=pdl.PDL_ENABLED,
        )
        emission.end(pdl.PDL_ENABLED, (2, 1, 1))

    @cute.kernel
    def kernel(
        self,
        tiled_mma: cute.TiledMma,
        tiled_mma2: cute.TiledMma,
        tma_p: cpasync.TmaInfo,
        tma_wp: cpasync.TmaInfo,
        tma_x: cpasync.TmaInfo,
        tma_wg: cpasync.TmaInfo,
        tma_t: cpasync.TmaInfo,
        cta_layout_vmnk: cute.Layout,
        mUV: cute.Tensor,
        mRs: cute.Tensor,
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
        V = self.V
        NB = self.NB
        NK1 = self.num_k
        NK2 = self.num_k2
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
            cpasync.prefetch_descriptor(tma_p.atom)
            cpasync.prefetch_descriptor(tma_wp.atom)
            cpasync.prefetch_descriptor(tma_x.atom)
            cpasync.prefetch_descriptor(tma_wg.atom)
            cpasync.prefetch_descriptor(tma_t.atom)

        smem = cutlass.utils.SmemAllocator()
        storage = smem.allocate(self.storage_cls)
        stat_full = storage.stat_full.data_ptr()
        stat_empty = storage.stat_empty.data_ptr()
        dyn_full = storage.dyn_full.data_ptr() if self.band else None
        sDyn = (
            cute.make_tensor(
                storage.dyn_val.data_ptr(), cute.make_layout((self.DYN_Q,))
            )
            if self.band
            else None
        )
        lane_per_barrier_init(
            warp_idx,
            tidx,
            ((2, ((stat_full, 32 * self.SW), (stat_empty, 32 * self.EPI_WARPS))),),
        )
        if cutlass.const_expr(self.band):
            # claimed-unit slot q: completed by the leader's local arrive, or in the peer by the 4 st.async
            # bytes against its own expect-tx arrive
            elected_loop_init(warp_idx, self.DYN_Q, ((dyn_full, 1),))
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

        a1_bytes = (
            cute.size_in_bytes(BFloat16, cute.select(tma_p.smem_layout, mode=[0, 1, 2]))
            * V
        )
        a2_bytes = (
            cute.size_in_bytes(BFloat16, cute.select(tma_x.smem_layout, mode=[0, 1, 2]))
            * V
        )
        b_bytes = (
            cute.size_in_bytes(
                BFloat16, cute.select(tma_wp.smem_layout, mode=[0, 1, 2])
            )
            * V
        )
        with lane_parallel_arrays():
            # prod k-blocks: released by the MMA and read by the stats warps
            pP = pipeline.PipelineTmaUmma.create(
                barrier_storage=storage.p_mbar.data_ptr(),
                num_stages=NK1,
                producer_group=pipeline.CooperativeGroup(pipeline.Agent.Thread),
                consumer_group=pipeline.CooperativeGroup(
                    pipeline.Agent.Thread, 1 + self.SW
                ),
                tx_count=a1_bytes,
                cta_layout_vmnk=cta_layout_vmnk,
                defer_sync=True,
            )
            pX = pipeline.PipelineTmaUmma.create(
                barrier_storage=storage.x_mbar.data_ptr(),
                num_stages=NK2,
                producer_group=pipeline.CooperativeGroup(pipeline.Agent.Thread),
                consumer_group=pipeline.CooperativeGroup(pipeline.Agent.Thread, 1),
                tx_count=a2_bytes,
                cta_layout_vmnk=cta_layout_vmnk,
                defer_sync=True,
            )
            pW = pipeline.PipelineTmaUmma.create(
                barrier_storage=storage.w_mbar.data_ptr(),
                num_stages=self.stages,
                producer_group=pipeline.CooperativeGroup(pipeline.Agent.Thread),
                consumer_group=pipeline.CooperativeGroup(pipeline.Agent.Thread, 1),
                tx_count=b_bytes,
                cta_layout_vmnk=cta_layout_vmnk,
                defer_sync=True,
            )
            b_producer, b_consumer = pW.make_participants()
            acc_producer, acc_consumer = pipeline.PipelineUmmaAsync.create(
                barrier_storage=storage.acc_mbar_ptr.data_ptr(),
                num_stages=self.acc_stages,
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
            layout=tma_p.smem_layout.outer,
            byte_alignment=1024,
            swizzle=tma_p.smem_layout.inner,
        )
        sA2 = smem.allocate_tensor(
            element_type=BFloat16,
            layout=tma_x.smem_layout.outer,
            byte_alignment=1024,
            swizzle=tma_x.smem_layout.inner,
        )
        sB = smem.allocate_tensor(
            element_type=BFloat16,
            layout=tma_wp.smem_layout.outer,
            byte_alignment=1024,
            swizzle=tma_wp.smem_layout.inner,
        )
        sUV = smem.allocate_tensor(Float32, cute.make_layout((self.uv_len,)), 16)
        sStat = smem.allocate_tensor(
            Float32, cute.make_layout((2, 128, 2), stride=(256, 2, 1)), 16
        )
        epi_smem = sm100_utils.make_smem_layout_epi(
            BFloat16, utils.LayoutEnum.ROW_MAJOR, (32, 32), self.EB * self.EPI_WARPS
        )
        sE = smem.allocate_tensor(
            BFloat16, layout=epi_smem.outer, byte_alignment=1024, swizzle=epi_smem.inner
        )

        tCrA = tiled_mma.make_fragment_A(sA)
        tCrB = tiled_mma.make_fragment_B(sB)
        tCrA2 = tiled_mma2.make_fragment_A(sA2)
        tCrB2 = tiled_mma2.make_fragment_B(sB)
        acc_shape = tiled_mma.partition_shape_C(self.mma_tiler[:2])
        tCtAcc_fake = tiled_mma.make_fragment_C(
            cute.append(acc_shape, self.acc_stages * 2)
        )
        thr_mma = tiled_mma.get_slice(rank_v)
        thr_mma2 = tiled_mma2.get_slice(rank_v)

        gA = cute.local_tile(
            tma_p.tma_tensor,
            cute.slice_(self.mma_tiler, (None, 0, None)),
            (None, None, None),
        )
        gB = cute.local_tile(
            tma_wp.tma_tensor,
            cute.slice_(self.mma_tiler, (0, None, None)),
            (None, None),
        )
        gA2 = cute.local_tile(
            tma_x.tma_tensor,
            cute.slice_(self.mma_tiler, (None, 0, None)),
            (None, None, None),
        )
        gB2 = cute.local_tile(
            tma_wg.tma_tensor,
            cute.slice_(self.mma_tiler, (0, None, None)),
            (None, None),
        )
        tAsA, tAgA = cpasync.tma_partition(
            tma_p.atom,
            0,
            cute.make_layout(1),
            cute.group_modes(sA, 0, 3),
            cute.group_modes(thr_mma.partition_A(gA), 0, 3),
        )
        tBsB, tBgB = cpasync.tma_partition(
            tma_wp.atom,
            0,
            cute.make_layout(1),
            cute.group_modes(sB, 0, 3),
            cute.group_modes(thr_mma.partition_B(gB), 0, 3),
        )
        tAsA2, tAgA2 = cpasync.tma_partition(
            tma_x.atom,
            0,
            cute.make_layout(1),
            cute.group_modes(sA2, 0, 3),
            cute.group_modes(thr_mma2.partition_A(gA2), 0, 3),
        )
        tBsB2, tBgB2 = cpasync.tma_partition(
            tma_wg.atom,
            0,
            cute.make_layout(1),
            cute.group_modes(sB, 0, 3),
            cute.group_modes(thr_mma2.partition_B(gB2), 0, 3),
        )

        edge("p_full", "TMA", ("MMA", "STATS"))
        edge("x_full", "TMA", "MMA")
        edge("w_full", "TMA", "MMA")
        edge("acc_full", "MMA", "EPI")
        edge("stat_full", "STATS", "EPI")
        pipeline_init_wait(cluster_shape_mn=(V, 1, 1))

        # per-batch m-tiles (rows past NN are zero-filled on load, clipped on store); the partition needs no data from
        # the earlier kernels, so it is derived before the PDL wait
        mt_per_b = cute.size(gA, mode=[2])
        num_m_tiles = mt_per_b * cute.size(gA, mode=[4])
        total = num_m_tiles * NB
        NNr = nn
        part = WorkPartition(self.partition)
        t_beg, t_end = part.range(cid, ncl, total, num_m_tiles, NB)
        t_lim = t_end
        dyn_base = total
        if cutlass.const_expr(self.band):
            # the units from dyn_base on are claimed at run time (t_lim: sentinel = total)
            dyn_base = part.static_units(ncl, num_m_tiles, NB) * ncl
            t_lim = total
            # claim counter and stop counter: the first two words of u_go (zero in every forward)
            mCtr = cute.make_tensor(
                cute.recast_ptr(mUV.iterator + self.uv_off, dtype=Int32),
                cute.make_layout((2,)),
            )
            band = BandScheduler(
                self.DYN_Q, dyn_full, sDyn, t_end, t_lim, dyn_base, total
            )
        # a following PDL grid (the next layer's weight fold) may become resident now; it waits for this grid
        pdl.trigger("all")
        pdl.wait("all")

        if warp_idx == tma_warp:
            t = t_beg
            cur_m = Int32(-1)
            mseq = Int32(0)
            w_seen = Int32(0)  # bit n: n-block n's weights issued
            lane_t = tidx % 32
            p0_empty = (
                storage.p_mbar.data_ptr() + NK1
            )  # empty barrier of the first prod k-block
            if cutlass.const_expr(self.band):
                band.peer_expect_claims(is_leader, lane_t)
            dq = Int32(0)
            if cutlass.const_expr(self.band):
                # claim once the previous m-tile's first A k-block is free (~one unit before this cluster runs out
                # of work); publish to every role of both CTAs
                t, dq = band.startup(
                    t,
                    dq,
                    lambda t, dq: band.claim(
                        t,
                        dq,
                        is_leader,
                        lane_t,
                        mCtr,
                        lambda: cute.arch.mbarrier_wait(p0_empty, (mseq % 2) ^ 1),
                    ),
                )
            while t < t_lim:
                m_t = t // NB
                n_b = t - m_t * NB
                first = m_t != cur_m
                if cutlass.const_expr(self.band):
                    first = first | band.claimed(t)
                cur_m = m_t
                w_new = ((w_seen >> n_b) & 1) == 0
                aph = (mseq % 2) ^ 1
                b = m_t // mt_per_b
                for k in cutlass.range(NK1, unroll=1):
                    if first:
                        st = pipeline.PipelineState(NK1, Int32(0), k, aph)
                        pP.producer_acquire(st)
                        tma.load(
                            "prod",
                            tma_p.atom,
                            tAgA[(None, m_t - b * mt_per_b, k, b)],
                            tAsA[(None, k)],
                            pP.producer_get_barrier(st),
                            a_mask,
                        )
                    if cutlass.const_expr(self.w_res):
                        if w_new:
                            ws = pipeline.PipelineState(
                                self.stages, Int32(0), n_b * (NK1 + NK2) + k, Int32(1)
                            )
                            pW.producer_acquire(ws)
                            tma.load(
                                "wpo",
                                tma_wp.atom,
                                tBgB[(None, n_b, k)],
                                tBsB[(None, ws.index)],
                                pW.producer_get_barrier(ws),
                                b_mask,
                            )
                    else:
                        h = b_producer.acquire_and_advance()
                        tma.load(
                            "wpo",
                            tma_wp.atom,
                            tBgB[(None, n_b, k)],
                            tBsB[(None, h.index)],
                            h.barrier,
                            b_mask,
                        )
                for k in cutlass.range(NK2, unroll=1):
                    if first:
                        st = pipeline.PipelineState(NK2, Int32(0), k, aph)
                        pX.producer_acquire(st)
                        tma.load(
                            "x",
                            tma_x.atom,
                            tAgA2[(None, m_t - b * mt_per_b, k, b)],
                            tAsA2[(None, k)],
                            pX.producer_get_barrier(st),
                            a_mask,
                        )
                    if cutlass.const_expr(self.w_res):
                        if w_new:
                            ws = pipeline.PipelineState(
                                self.stages,
                                Int32(0),
                                n_b * (NK1 + NK2) + NK1 + k,
                                Int32(1),
                            )
                            pW.producer_acquire(ws)
                            tma.load(
                                "wgo",
                                tma_wg.atom,
                                tBgB2[(None, n_b, k)],
                                tBsB2[(None, ws.index)],
                                pW.producer_get_barrier(ws),
                                b_mask,
                            )
                    else:
                        h = b_producer.acquire_and_advance()
                        tma.load(
                            "wgo",
                            tma_wg.atom,
                            tBgB2[(None, n_b, k)],
                            tBsB2[(None, h.index)],
                            h.barrier,
                            b_mask,
                        )
                if first:
                    mseq = mseq + 1
                w_seen = w_seen | (Int32(1) << n_b)
                if cutlass.const_expr(self.band):
                    # claim once the last loaded m-tile's last x k-block has landed: the atomic's round trip overlaps
                    # the current unit; publish to every role of both CTAs
                    t, dq = band.claim(
                        t,
                        dq,
                        is_leader,
                        lane_t,
                        mCtr,
                        lambda: cute.arch.mbarrier_wait(
                            pX.producer_get_barrier(
                                pipeline.PipelineState(NK2, Int32(0), NK2 - 1, Int32(0))
                            ),
                            (mseq + 1) % 2,
                        ),
                    )
                else:
                    t = t + 1
            b_producer.tail()
            if cutlass.const_expr(self.band):
                if is_leader:
                    if lane_t == 0:
                        # every cluster stops claiming once: the last one resets the counters for the next launch
                        old = ga.atomic(
                            "TMA",
                            "claim_counter",
                            cute.arch.atomic_add(mCtr.iterator + 1, Int32(1)),
                        )
                        if old == ncl - 1:
                            mCtr[0] = ga.write("TMA", "claim_counter", Int32(0))
                            mCtr[1] = ga.write("TMA", "claim_counter", Int32(0))

        elif warp_idx == mma_warp:
            tmem.wait()
            tmem_ptr = tmem.base(Float32)
            tCtAcc_base = cute.make_tensor(tmem_ptr, tCtAcc_fake.layout)
            t = t_beg
            cur_m = Int32(-1)
            mseq = Int32(0)
            dq = Int32(0)
            if cutlass.const_expr(self.band):
                t, dq = band.startup(t, dq, band.follow)
            while t < t_lim:
                m_t = t // NB
                n_b = t - m_t * NB
                first = m_t != cur_m
                last = (n_b == NB - 1) | (t == t_end - 1)
                if cutlass.const_expr(self.band):
                    first = first | band.claimed(t)
                    last = last | band.claimed(t)
                cur_m = m_t
                aph = mseq % 2
                if is_leader:
                    acc_empty = acc_producer.acquire_and_advance()
                    tAcc1 = tCtAcc_base[(None, None, None, acc_empty.index * 2)]
                    tAcc2 = tCtAcc_base[(None, None, None, acc_empty.index * 2 + 1)]
                    for k in cutlass.range(NK1, unroll=1):
                        st = pipeline.PipelineState(NK1, Int32(0), k, aph)
                        if first:
                            pP.consumer_wait(st)
                        if cutlass.const_expr(self.w_res):
                            ws = pipeline.PipelineState(
                                self.stages, Int32(0), n_b * (NK1 + NK2) + k, Int32(0)
                            )
                            pW.consumer_wait(ws)
                            wi = ws.index
                        else:
                            h = b_consumer.wait_and_advance()
                            wi = h.index
                        tiled_mma.set(tcgen05.Field.ACCUMULATE, k != 0)
                        cute.gemm(
                            tiled_mma,
                            tAcc1,
                            tCrA[(None, None, None, k)],
                            tCrB[(None, None, None, wi)],
                            tAcc1,
                        )
                        if cutlass.const_expr(not self.w_res):
                            h.release()
                        if last:
                            pP.consumer_release(st)
                    for k in cutlass.range(NK2, unroll=1):
                        st = pipeline.PipelineState(NK2, Int32(0), k, aph)
                        if first:
                            pX.consumer_wait(st)
                        if cutlass.const_expr(self.w_res):
                            ws = pipeline.PipelineState(
                                self.stages,
                                Int32(0),
                                n_b * (NK1 + NK2) + NK1 + k,
                                Int32(0),
                            )
                            pW.consumer_wait(ws)
                            wi = ws.index
                        else:
                            h = b_consumer.wait_and_advance()
                            wi = h.index
                        tiled_mma2.set(tcgen05.Field.ACCUMULATE, k != 0)
                        cute.gemm(
                            tiled_mma2,
                            tAcc2,
                            tCrA2[(None, None, None, k)],
                            tCrB2[(None, None, None, wi)],
                            tAcc2,
                        )
                        if cutlass.const_expr(not self.w_res):
                            h.release()
                        if last:
                            pX.consumer_release(st)
                    acc_empty.commit()
                if last:
                    mseq = mseq + 1
                if cutlass.const_expr(self.band):
                    t, dq = band.follow(t, dq)
                else:
                    t = t + 1
            acc_producer.tail()

        elif warp_idx < mma_warp:
            gm = GatedEpilogueMath(self.row.gate_form, self.has_v)
            tmem.allocate()
            tmem.wait()
            tmem_ptr = tmem.base(Float32)
            tCtAcc_base = cute.make_tensor(tmem_ptr, tCtAcc_fake.layout)
            acc0 = tCtAcc_base[(None, None, None, 0)]
            acc0_epi = tile_load.subtiles(acc0)
            tiled_t2r = tile_load.EpilogueTileLoader(self.row.epilogue_tile_load).tiled(
                acc0_epi, (128, self.NT, self.BK)
            )
            row = tidx % 128
            grp = tidx // 128
            lane = tidx % 32
            wq = (tidx // 32) % 4
            thr_t2r = tiled_t2r.get_slice(row)
            cAcc_epi = tile_load.coords(self.NT)
            tTR_c = thr_t2r.partition_D(cAcc_epi)
            rP = cute.make_rmem_tensor(tTR_c[(None, None, None, 0, 0)].shape, Float32)
            rG = cute.make_rmem_tensor(tTR_c[(None, None, None, 0, 0)].shape, Float32)
            vA = cute.make_rmem_tensor(rP.shape, Float32)
            vB = cute.make_rmem_tensor(rP.shape, Float32)
            cshape = cute.make_layout(rP.shape)
            C = self.C
            NT = self.NT
            SUB = NT // 32
            SH = (SUB + self.G - 1) // self.G
            EB = self.EB
            ws = staging.WarpStagedTmaStore(EB, "EPI", "out", 0x12F0000000000000)
            # sUV = [v_go (C) | v_po (C)]; the u vectors are zero (centered weights)
            if cutlass.const_expr(self.has_v):
                BiasVectorStaging(False, 32 * self.EPI_WARPS).stage(
                    sUV,
                    C,
                    tidx,
                    lambda idx, put: (
                        put(idx, ga.read("EPI", "uv", mUV[self.uv_off + C + idx])),
                        put(
                            C + idx,
                            ga.read("EPI", "uv", mUV[self.uv_off + 3 * C + idx]),
                        ),
                    ),
                )

            sub_cnt = Int32(0)
            t = t_beg
            cur_m = Int32(-1)
            mseq = Int32(0)
            c0 = Float32(0.0)
            c1 = Float32(0.0)
            dq = Int32(0)
            if cutlass.const_expr(self.band):
                t, dq = band.startup(t, dq, band.follow)
            while t < t_lim:
                m_t = t // NB
                n_b = t - m_t * NB
                newm = m_t != cur_m
                if cutlass.const_expr(self.band):
                    newm = newm | band.claimed(t)
                if newm:
                    cur_m = m_t
                    sb = mseq % 2
                    cute.arch.mbarrier_wait(stat_full + sb, (mseq // 2) % 2)
                    c0 = sStat[sb, row, 0]
                    c1 = sStat[sb, row, 1]
                    cute.arch.mbarrier_arrive(stat_empty + sb)
                    mseq = mseq + 1
                b = m_t // mt_per_b
                mw0 = ((m_t - b * mt_per_b) * V + rank_v) * 128 + 32 * wq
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
                    cute.copy(tiled_t2r, tTR1[(None, None, None, 0, so)], rP)
                    cute.copy(tiled_t2r, tTR2[(None, None, None, 0, so)], rG)
                    cute.arch.fence_view_async_tmem_load()
                    base = (n_b * NT + 32 * so) // 32
                    if cutlass.const_expr(self.has_v):
                        cute.autovec_copy(
                            cute.make_tensor(
                                cute.local_tile(sUV, (32,), (C // 32 + base,)).iterator,
                                cshape,
                            ),
                            vA,
                        )
                        cute.autovec_copy(
                            cute.make_tensor(
                                cute.local_tile(sUV, (32,), (base,)).iterator, cshape
                            ),
                            vB,
                        )
                    gm.pre_gate(rG, 32, Same(hrs_i), Pairs(vB))
                    gm.tanh(rG)
                    gm.value(
                        rP, 32, Same(rs_o), Pairs(vA), Gate(rG, Same(Float32(0.5)))
                    )
                    ob = cute.make_rmem_tensor((1, 32), BFloat16)
                    for j in cutlass.range_constexpr(32):
                        ob[j] = rP[j].to(BFloat16)
                    bi = sub_cnt % EB
                    sEb = sE[(None, None, EB * warp_idx + bi)]
                    # buffer bi was last read by the store issued EB subtiles ago
                    ws.acquire()
                    for q in cutlass.range_constexpr(4):
                        cute.autovec_copy(
                            cute.local_tile(ob, (1, 8), (0, q)),
                            cute.local_tile(sEb, (1, 8), (lane, q)),
                        )
                    gO = cute.local_tile(
                        tma_t.tma_tensor, (32, 32, 1), (mw0 // 32, base, b)
                    )
                    ws.issue(tma_t.atom, sEb, gO, lane)
                    sub_cnt = sub_cnt + 1
                with cute.arch.elect_one():
                    acc_full.release()
                if cutlass.const_expr(self.band):
                    t, dq = band.follow(t, dq)
                else:
                    t = t + 1

            staging.epilogue_exit(
                self.row.drain,
                NamedBarrier(barrier_id=3, num_threads=32 * self.EPI_WARPS),
                tmem,
                tmem_ptr,
                tma_store=True,
            )

        else:
            # ---------------- statistics warps: rstd over d of prod per position ----------------
            sw = warp_idx - self.STATS_WARP0
            lane = tidx % 32
            cs = ColumnStats(8)
            ds = lane % 8  # d-slice owned by this lane
            pg = sw * 4 + lane // 8  # 8-position group
            hh = pg // 8
            cc = pg - hh * 8
            st = sw * 32 + lane  # position whose stats this lane publishes
            BK = self.BK
            # element (m, k) of a resident MN-major prod k-block sits at
            # (m % 64) + (m // 64) * 64 * BK + k * 64 (the pointer applies the swizzle)
            sCol = cute.make_tensor(
                sA.iterator,
                cute.make_layout((NK1, 2, BK, 64), stride=(128 * BK, 64 * BK, 64, 1)),
            )
            p_full = storage.p_mbar.data_ptr()
            p_empty = p_full + NK1
            c8 = cute.make_layout((1, 1, 1, 8), stride=(8, 8, 8, 1))
            vb = cute.make_rmem_tensor(c8, BFloat16)
            anc = cute.make_rmem_tensor(c8, Float32)
            a1 = cute.make_rmem_tensor(c8, Float32)
            a2 = cute.make_rmem_tensor(c8, Float32)
            t = t_beg
            cur_m = Int32(-1)
            mseq = Int32(0)
            dq = Int32(0)
            if cutlass.const_expr(self.band):
                t, dq = band.startup(t, dq, band.follow)
            while t < t_lim:
                m_t = t // NB
                newm = m_t != cur_m
                if cutlass.const_expr(self.band):
                    newm = newm | band.claimed(t)
                if newm:
                    cur_m = m_t
                    b = m_t // mt_per_b
                    rr = ((m_t - b * mt_per_b) * V + rank_v) * 128 + st
                    rsx = Float32(0.0)
                    if rr < NNr:
                        rsx = ga.read("STATS", "rstd", mRs[b * NNr + rr])
                    aph = mseq % 2
                    for k in cutlass.range(NK1, unroll=1):
                        cute.arch.mbarrier_wait(p_full + k, aph)
                        # 2-CTA TMA only signals the leader's full barrier: forward to the peer
                        forward_full_to_peer(
                            p_full + k, is_leader and sw == 0 and lane == 0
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
                        # order this lane's generic reads before the TMA refill (async proxy) of the stage
                        release_after_generic_reads(p_empty, k, lane)
                    cs.combine(a1, a2, ds)
                    q = cs.shifted(a1, a2, self.D)
                    sc = mseq % 2
                    cute.arch.mbarrier_wait(stat_empty + sc, 1 - (mseq // 2) % 2)
                    sStat[sc, st, 0] = cs.rstd(q, self.D, eps)
                    sStat[sc, st, 1] = rsx * 0.5
                    cute.arch.mbarrier_arrive(stat_full + sc)
                    mseq = mseq + 1
                if cutlass.const_expr(self.band):
                    t, dq = band.follow(t, dq)
                else:
                    t = t + 1


# ---------------------------------------------------------------------------
# Output dual GEMM, weight-stationary:
#   out^T[c, p]: M = the C output channels over the CTA pair, A = Wgo' / Wpo' resident in TMEM
#   (TS mode, copied once), N = 128 positions per chunk streamed as B (x K-major, prod MN-major,
#   64 positions per CTA) through two rings.  Gate and value accumulators alternate (one slot each);
#   the epilogue stores the transposed tile with stmatrix.trans.  rstd_o of a chunk: each CTA's
#   statistics warps reduce its 64 positions and publish them to both CTAs (DSMEM); two statistics
#   warpgroups take alternate chunks.
# ---------------------------------------------------------------------------
@model_attributes(
    "C",
    "D",
    "V",
    "BK",
    "NP",
    "num_k",
    "uv_off",
    "partition",
    "WST",
    "XST",
    "PST",
    "EB",
    "acc_stages",
    "W_COL",
    "tmem_cols",
    "mma_tiler",
    "chunks_per_ring",
    "NSTAT",
    "EPI_WARPS",
    "SW",
    "G",
    "STATS_WARP0",
    "NSG",
    "MMA_WARP",
    "TMA_WARP",
    "STORE_WARP0",
    "NUM_WARPS",
    "EPI_REGS",
    "STATS_REGS",
    "CTRL_REGS",
    "block",
    "tmem_barrier_threads",
)
class OutGemmWT:
    # the kernel's barrier groups in init order, its row's twin: the statistics and staging barriers
    # (lane_per_barrier_init), then the pipelines under lane_parallel_arrays
    barrier_init = (BarrierInit.LANE_PER_BARRIER, BarrierInit.LANE_PARALLEL_ARRAY)
    tmem_lease = TmemLeaseKind.EPI_WARP0  # TmemLease(allocator_warp=0)

    def __init__(self, row, model):
        self.row, self.model = row, model
        self.storage_cls = make_storage(model.footprint.fields)

    @property
    def has_v(self):
        return self.model.v_eff

    def _setup_attributes(self):
        # MMAs and smem layouts from the model; the observed sizes must equal the model's (the resource model's twins, sizes only)
        grp = tcgen05.CtaGroup.TWO
        op_s = tcgen05.MmaF16BF16Op(
            BFloat16,
            Float32,
            (256, self.NP, 16),
            grp,
            tcgen05.OperandSource.SMEM,
            OperandMajorMode.K,
            OperandMajorMode.K,
        )
        self.tiled_mma_s = cute.make_tiled_mma(
            op_s
        )  # weight smem layout / TMA partitioning only
        op_g = tcgen05.MmaF16BF16Op(
            BFloat16,
            Float32,
            (256, self.NP, 16),
            grp,
            tcgen05.OperandSource.TMEM,
            OperandMajorMode.K,
            OperandMajorMode.K,
        )
        op_v = tcgen05.MmaF16BF16Op(
            BFloat16,
            Float32,
            (256, self.NP, 16),
            grp,
            tcgen05.OperandSource.TMEM,
            OperandMajorMode.K,
            OperandMajorMode.MN,
        )
        self.tiled_mma_g = cute.make_tiled_mma(op_g)
        self.tiled_mma_v = cute.make_tiled_mma(op_v)
        self.w_smem = sm100_utils.make_smem_layout_a(
            self.tiled_mma_s, self.mma_tiler, BFloat16, self.WST
        )
        # a resident weight matrix in tensor memory: one "stage" per k-block
        self.w_tmem = sm100_utils.make_smem_layout_a(
            self.tiled_mma_g, self.mma_tiler, BFloat16, self.num_k
        )
        self.x_smem = sm100_utils.make_smem_layout_b(
            self.tiled_mma_g, self.mma_tiler, BFloat16, self.XST
        )
        self.p_smem = sm100_utils.make_smem_layout_b(
            self.tiled_mma_v, self.mma_tiler, BFloat16, self.PST
        )
        self.cta_layout_vmnk = cute.tiled_divide(
            cute.make_layout((2, 1, 1)), (self.tiled_mma_g.thr_id,)
        )
        self.epi_t = sm100_utils.make_smem_layout_epi(
            BFloat16, utils.LayoutEnum.COL_MAJOR, (128, 32), self.EB * self.G
        )
        check_sizes(
            self.model,
            self.storage_cls,
            {
                "sW": cute.size_in_bytes(BFloat16, self.w_smem),
                "sX": cute.size_in_bytes(BFloat16, self.x_smem),
                "sP": cute.size_in_bytes(BFloat16, self.p_smem),
                "sE_all": cute.size_in_bytes(BFloat16, self.epi_t),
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
        # mA = prod (NN, D, B) position-contiguous, mB = Wpo' (C, D), mA2 = x (NN, C, B), mB2 = Wgo' (C, C)
        self._setup_attributes()
        tma_op = cpasync.CopyBulkTensorTileG2SOp(tcgen05.CtaGroup.TWO)
        tma_wg = cute.nvgpu.make_tiled_tma_atom_A(
            tma_op,
            mB2,
            self.w_smem,
            self.mma_tiler,
            self.tiled_mma_s,
            self.cta_layout_vmnk.shape,
        )
        tma_wp = cute.nvgpu.make_tiled_tma_atom_A(
            tma_op,
            mB,
            self.w_smem,
            self.mma_tiler,
            self.tiled_mma_s,
            self.cta_layout_vmnk.shape,
        )
        tma_x = cute.nvgpu.make_tiled_tma_atom_B(
            tma_op,
            mA2,
            self.x_smem,
            self.mma_tiler,
            self.tiled_mma_g,
            self.cta_layout_vmnk.shape,
        )
        tma_p = cute.nvgpu.make_tiled_tma_atom_B(
            tma_op,
            mA,
            self.p_smem,
            self.mma_tiler,
            self.tiled_mma_v,
            self.cta_layout_vmnk.shape,
        )
        # out viewed channel-major (c, p, b): (128 x 32) boxes from stmatrix.trans staging tiles
        mOc = cute.make_tensor(
            mOut.iterator,
            cute.make_layout(
                (mOut.shape[1], mOut.shape[0], mOut.shape[2]),
                stride=(mOut.stride[1], mOut.stride[0], mOut.stride[2]),
            ),
        )
        tma_t = cpasync.make_tiled_tma_atom(
            cpasync.CopyBulkTensorTileS2GOp(),
            mOc,
            cute.slice_(self.epi_t, (None, None, 0)),
            (128, 32),
        )
        emission.begin(self)
        self.kernel(
            self.tiled_mma_s,
            self.tiled_mma_g,
            self.tiled_mma_v,
            self.w_tmem,
            tma_wg,
            tma_wp,
            tma_x,
            tma_p,
            tma_t,
            self.cta_layout_vmnk,
            mUV,
            mRs,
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
        tiled_mma_g: cute.TiledMma,
        tiled_mma_v: cute.TiledMma,
        w_tmem: cute.ComposedLayout,
        tma_wg: cpasync.TmaInfo,
        tma_wp: cpasync.TmaInfo,
        tma_x: cpasync.TmaInfo,
        tma_p: cpasync.TmaInfo,
        tma_t: cpasync.TmaInfo,
        cta_layout_vmnk: cute.Layout,
        mUV: cute.Tensor,
        mRs: cute.Tensor,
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
        gs = staging.GroupStagedTmaStore(
            self.EB, self.row.store_warp_release, "STORE", "out"
        )
        V = self.V
        NK = self.num_k
        NP = self.NP
        C = self.C
        rank_v = bidx % V
        peer = 1 - rank_v
        is_leader = rank_v == 0
        cid = bidx // V
        ncl = nctas // V
        rot = cid % NK  # weight k-block issue order of this cluster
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
            cpasync.prefetch_descriptor(tma_wg.atom)
            cpasync.prefetch_descriptor(tma_wp.atom)
            cpasync.prefetch_descriptor(tma_x.atom)
            cpasync.prefetch_descriptor(tma_p.atom)
            cpasync.prefetch_descriptor(tma_t.atom)

        smem = cutlass.utils.SmemAllocator()
        storage = smem.allocate(self.storage_cls)
        stat_full = storage.stat_full.data_ptr()
        stat_empty = storage.stat_empty.data_ptr()
        st_staged = storage.st_staged.data_ptr()
        st_free = storage.st_free.data_ptr()
        lane_per_barrier_init(
            warp_idx,
            tidx,
            (
                # slot i: [i] = this CTA's threads (one arrive each); [NSTAT + i] = the peer: its rstd_o half lands
                # as st.async bytes on stat_full[NSTAT + i] (this CTA arrives once with the expected bytes), its
                # epilogue warps release stat_empty[NSTAT + i]
                (
                    self.NSTAT,
                    (
                        (stat_full, 32 * self.SW),
                        (stat_full + self.NSTAT, 1),
                        (stat_empty, 32 * self.EPI_WARPS),
                        (stat_empty + self.NSTAT, self.EPI_WARPS),
                    ),
                ),
                # staging buffers: written by the 4 warps of a group, drained by its store warp
                (self.EB * self.G, ((st_staged, 4), (st_free, 1))),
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

        w_bytes = (
            cute.size_in_bytes(
                BFloat16, cute.select(tma_wg.smem_layout, mode=[0, 1, 2])
            )
            * V
        )
        x_bytes = (
            cute.size_in_bytes(BFloat16, cute.select(tma_x.smem_layout, mode=[0, 1, 2]))
            * V
        )
        p_bytes = (
            cute.size_in_bytes(BFloat16, cute.select(tma_p.smem_layout, mode=[0, 1, 2]))
            * V
        )
        with lane_parallel_arrays():
            w_producer, w_consumer = pipeline.PipelineTmaUmma.create(
                barrier_storage=storage.w_mbar.data_ptr(),
                num_stages=self.WST,
                producer_group=pipeline.CooperativeGroup(pipeline.Agent.Thread),
                consumer_group=pipeline.CooperativeGroup(pipeline.Agent.Thread, 1),
                tx_count=w_bytes,
                cta_layout_vmnk=cta_layout_vmnk,
                defer_sync=True,
            ).make_participants()
            x_producer, x_consumer = pipeline.PipelineTmaUmma.create(
                barrier_storage=storage.x_mbar.data_ptr(),
                num_stages=self.XST,
                producer_group=pipeline.CooperativeGroup(pipeline.Agent.Thread),
                consumer_group=pipeline.CooperativeGroup(pipeline.Agent.Thread, 1),
                tx_count=x_bytes,
                cta_layout_vmnk=cta_layout_vmnk,
                defer_sync=True,
            ).make_participants()
            # prod k-blocks: released by the MMA and read by the statistics warps
            p_producer, p_consumer = pipeline.PipelineTmaUmma.create(
                barrier_storage=storage.p_mbar.data_ptr(),
                num_stages=self.PST,
                producer_group=pipeline.CooperativeGroup(pipeline.Agent.Thread),
                consumer_group=pipeline.CooperativeGroup(
                    pipeline.Agent.Thread, 1 + self.SW
                ),
                tx_count=p_bytes,
                cta_layout_vmnk=cta_layout_vmnk,
                defer_sync=True,
            ).make_participants()
            acc_producer, acc_consumer = pipeline.PipelineUmmaAsync.create(
                barrier_storage=storage.acc_mbar_ptr.data_ptr(),
                num_stages=self.acc_stages,
                producer_group=pipeline.CooperativeGroup(pipeline.Agent.Thread),
                consumer_group=pipeline.CooperativeGroup(
                    pipeline.Agent.Thread, size=V * self.EPI_WARPS
                ),
                cta_layout_vmnk=cta_layout_vmnk,
                defer_sync=True,
            ).make_participants()
        pipeline_init_arrive(cluster_shape_mn=(V, 1, 1), is_relaxed=True)

        sW = smem.allocate_tensor(
            element_type=BFloat16,
            layout=tma_wg.smem_layout.outer,
            byte_alignment=1024,
            swizzle=tma_wg.smem_layout.inner,
        )
        sX = smem.allocate_tensor(
            element_type=BFloat16,
            layout=tma_x.smem_layout.outer,
            byte_alignment=1024,
            swizzle=tma_x.smem_layout.inner,
        )
        sP = smem.allocate_tensor(
            element_type=BFloat16,
            layout=tma_p.smem_layout.outer,
            byte_alignment=1024,
            swizzle=tma_p.smem_layout.inner,
        )
        # per chunk: [rstd_x / 2 | rstd_o / 2] for its 128 positions, each 32-position block permuted so
        # that a thread's 8 epilogue columns are one contiguous 8-float run
        sStat = smem.allocate_tensor(
            Float32, cute.make_layout((self.NSTAT, 2, NP), stride=(2 * NP, NP, 1)), 16
        )
        epi_t = sm100_utils.make_smem_layout_epi(
            BFloat16, utils.LayoutEnum.COL_MAJOR, (128, 32), self.EB * self.G
        )
        sE_all = smem.allocate_tensor(
            BFloat16, layout=epi_t.outer, byte_alignment=1024, swizzle=epi_t.inner
        )

        tCrBx = tiled_mma_g.make_fragment_B(sX)
        tCrBp = tiled_mma_v.make_fragment_B(sP)
        acc_shape = tiled_mma_g.partition_shape_C(self.mma_tiler[:2])
        tCtAcc_fake = tiled_mma_g.make_fragment_C(
            cute.append(acc_shape, self.acc_stages)
        )
        thr_mma_s = tiled_mma_s.get_slice(rank_v)
        thr_mma_g = tiled_mma_g.get_slice(rank_v)
        thr_mma_v = tiled_mma_v.get_slice(rank_v)
        gWg = cute.local_tile(
            tma_wg.tma_tensor,
            cute.slice_(self.mma_tiler, (None, 0, None)),
            (None, None),
        )
        gWp = cute.local_tile(
            tma_wp.tma_tensor,
            cute.slice_(self.mma_tiler, (None, 0, None)),
            (None, None),
        )
        gX = cute.local_tile(
            tma_x.tma_tensor,
            cute.slice_(self.mma_tiler, (0, None, None)),
            (None, None, None),
        )
        gP = cute.local_tile(
            tma_p.tma_tensor,
            cute.slice_(self.mma_tiler, (0, None, None)),
            (None, None, None),
        )
        tWsWg, tWgWg = cpasync.tma_partition(
            tma_wg.atom,
            0,
            cute.make_layout(1),
            cute.group_modes(sW, 0, 3),
            cute.group_modes(thr_mma_s.partition_A(gWg), 0, 3),
        )
        tWsWp, tWgWp = cpasync.tma_partition(
            tma_wp.atom,
            0,
            cute.make_layout(1),
            cute.group_modes(sW, 0, 3),
            cute.group_modes(thr_mma_s.partition_A(gWp), 0, 3),
        )
        tXsX, tXgX = cpasync.tma_partition(
            tma_x.atom,
            0,
            cute.make_layout(1),
            cute.group_modes(sX, 0, 3),
            cute.group_modes(thr_mma_g.partition_B(gX), 0, 3),
        )
        tPsP, tPgP = cpasync.tma_partition(
            tma_p.atom,
            0,
            cute.make_layout(1),
            cute.group_modes(sP, 0, 3),
            cute.group_modes(thr_mma_v.partition_B(gP), 0, 3),
        )

        edge("w_full", "TMA", "MMA")
        edge("x_full", "TMA", "MMA")
        edge("p_full", "TMA", ("MMA", "STATS"))
        edge("acc_full", "MMA", "EPI")
        edge("stat_full", "STATS", "EPI")
        edge("st_staged", "EPI", "STORE")
        pipeline_init_wait(cluster_shape_mn=(V, 1, 1))
        # a following PDL grid (the next layer's weight fold) may become resident now; it waits for this grid
        pdl.trigger("all")

        # chunks of NP positions per batch (positions past NN are zero-filled on load, clipped on store)
        nt_per_b = cute.size(gX, mode=[2])
        total = nt_per_b * cute.size(gX, mode=[4])
        NNr = nn
        t_beg, t_end = WorkPartition(self.partition).range(
            cid, ncl, total, total, 1
        )  # the units are the position chunks

        if warp_idx < self.EPI_WARPS:
            gm = GatedEpilogueMath(self.row.gate_form, self.has_v)
            cute.arch.warpgroup_reg_alloc(self.EPI_REGS)
            pdl.wait("EPI")
            tmem.allocate()
            tmem.wait()
            tmem_ptr = tmem.base(Float32)
            tCtAcc_base = cute.make_tensor(tmem_ptr, tCtAcc_fake.layout)
            acc0 = tCtAcc_base[(None, None, None, 0)]
            acc0_epi = tile_load.subtiles(acc0)
            row = tidx % 128
            grp = tidx // 128
            lane = tidx % 32
            cAcc_epi = tile_load.coords(NP)
            # 16-datapath TMEM loads (two channels x position pairs per thread) feed a transposing
            # stmatrix into the group's 128-channel x 32-position staging tile
            tiled_t2r16 = tile_load.EpilogueTileLoader(
                self.row.epilogue_tile_load
            ).tiled(acc0_epi, (128, NP, self.BK))
            thr_t2r16 = tiled_t2r16.get_slice(row)
            tTR_cs = thr_t2r16.partition_D(cAcc_epi)[(None, None, None, 0, 0)]
            PSH = (NP // 32) // self.G
            rG16s = [cute.make_rmem_tensor(tTR_cs.shape, Float32) for _ in range(PSH)]
            rP16 = cute.make_rmem_tensor(tTR_cs.shape, Float32)
            atom_r2s = sm100_utils.get_smem_store_op(
                utils.LayoutEnum.COL_MAJOR, BFloat16, Float32, tiled_t2r16
            )
            tiled_r2s = cute.make_tiled_copy_D(atom_r2s, tiled_t2r16)
            thr_r2s = tiled_r2s.get_slice(row)
            tRS_sE = thr_r2s.partition_D(sE_all)
            tRS_rP = tiled_r2s.retile(rP16)
            tRS_rC = cute.make_rmem_tensor(tRS_rP.shape, BFloat16)
            NV = cute.size(rP16)
            # channel constants of the thread's registers: v_go and v_po / 2 (centered weights: no u terms)
            vG = cute.make_rmem_tensor(tTR_cs.shape, Float32)
            vP = cute.make_rmem_tensor(tTR_cs.shape, Float32)
            if cutlass.const_expr(self.has_v):
                for i in cutlass.range_constexpr(NV):
                    rr, cc = tTR_cs[i]
                    ch = rank_v * 128 + rr
                    vG[i] = ga.read("EPI", "uv", mUV[self.uv_off + C + ch])
                    vP[i] = ga.read("EPI", "uv", mUV[self.uv_off + 3 * C + ch]) * 0.5
            rX8s = [cute.make_rmem_tensor((8,), Float32) for _ in range(PSH)]
            rO8s = [cute.make_rmem_tensor((8,), Float32) for _ in range(PSH)]
            v8l = cute.make_layout((8,))
            _, cb = tTR_cs[0]
            sub_cnt = Int32(0)
            cseq = Int32(0)
            t = t_beg
            while t < t_end:
                # gate slot first: load the group's subtiles and release the slot before waiting for the
                # chunk's statistics, so the next gate GEMM never waits on the statistics warps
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
                cute.arch.fence_view_async_tmem_load()
                with cute.arch.elect_one():
                    acc_g.release()
                sb = cseq % self.NSTAT
                cute.arch.mbarrier_wait(stat_full + sb, (cseq // self.NSTAT) % 2)
                # the peer's rstd_o half arrived by st.async: the transaction count completes this phase
                cute.arch.mbarrier_wait(
                    stat_full + self.NSTAT + sb, (cseq // self.NSTAT) % 2
                )
                for si in cutlass.range_constexpr(PSH):
                    sp = grp * PSH + si
                    cute.autovec_copy(
                        cute.make_tensor(
                            cute.local_tile(
                                sStat[sb, 0, None], (8,), (sp * 4 + cb // 2,)
                            ).iterator,
                            v8l,
                        ),
                        rX8s[si],
                    )
                    cute.autovec_copy(
                        cute.make_tensor(
                            cute.local_tile(
                                sStat[sb, 1, None], (8,), (sp * 4 + cb // 2,)
                            ).iterator,
                            v8l,
                        ),
                        rO8s[si],
                    )
                cseq = cseq + 1
                # tanh chain on the loaded gate subtiles
                for si in cutlass.range_constexpr(PSH):
                    rG = rG16s[si]
                    gm.pre_gate(rG, NV, Groups8(rX8s[si]), Pairs(vG))
                    gm.tanh(rG)
                # value slot: affine, (1 + tanh) gate, convert, group store per subtile
                acc_p = acc_consumer.wait_and_advance()
                accs_p = tCtAcc_base[(None, None, None, acc_p.index)]
                tTR_p = thr_t2r16.partition_S(
                    cute.flat_divide(accs_p[((None, None), 0, 0)], (128, 32))
                )
                for si in cutlass.range_constexpr(PSH):
                    sp = grp * PSH + si
                    rG = rG16s[si]
                    cute.copy(tiled_t2r16, tTR_p[(None, None, None, 0, sp)], rP16)
                    cute.arch.fence_view_async_tmem_load()
                    if cutlass.const_expr(si == PSH - 1):
                        with cute.arch.elect_one():
                            acc_p.release()
                    gm.value(rP16, NV, Groups8(rO8s[si]), Pairs(vP), Pairs(rG))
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
                # release the statistics slot: every value read from it was consumed above.  Only slots a later
                # chunk reuses: the peer may have exited after its last chunk
                if t + self.NSTAT < t_end:
                    cute.arch.mbarrier_arrive(stat_empty + (cseq - 1) % self.NSTAT)
                    cute.arch.sync_warp()
                    if lane == 0:
                        cute.arch.mbarrier_arrive(
                            stat_empty + self.NSTAT + (cseq - 1) % self.NSTAT,
                            peer_cta_rank_in_cluster=peer,
                        )
                t = t + 1
            staging.epilogue_exit(
                self.row.drain,
                NamedBarrier(barrier_id=3, num_threads=32 * self.EPI_WARPS),
                tmem,
                tmem_ptr,
                tma_store=True,
            )

        elif warp_idx < self.STATS_WARP0 + self.NSG * self.SW:
            cute.arch.warpgroup_reg_dealloc(self.STATS_REGS)
            pdl.wait("STATS")
            # rstd over d of this CTA's 64 positions of a chunk from the prod k-blocks (MN-major); warpgroup sg
            # takes the chunks j = sg, sg + NSG, ...; lanes 16h..16h+15 of a warp own the 8-position group 2w + h,
            # lane l a 4-d slice per k-block
            sg = (warp_idx - self.STATS_WARP0) // self.SW
            sw = (warp_idx - self.STATS_WARP0) % self.SW
            cs = ColumnStats(16)
            lane = tidx % 32
            ts = tidx - 32 * (
                self.STATS_WARP0 + self.SW * sg
            )  # 0..127: also the position whose rstd_x it loads
            dl = lane % 16
            pg = 2 * sw + lane // 16
            BK = self.BK
            # element (n, k) of a prod k-block stage sits at n + 64 k (the pointer applies the swizzle)
            sCol = cute.make_tensor(
                sP.iterator,
                cute.make_layout((self.PST, BK, 64), stride=(64 * BK, 64, 1)),
            )
            p_full = storage.p_mbar.data_ptr()
            p_empty = p_full + self.PST
            c8 = cute.make_layout((1, 1, 8), stride=(8, 8, 1))
            vbs = [cute.make_rmem_tensor(c8, BFloat16) for _ in range(BK // 16)]
            anc = cute.make_rmem_tensor(c8, Float32)
            a1 = cute.make_rmem_tensor(c8, Float32)
            a2 = cute.make_rmem_tensor(c8, Float32)
            # permuted slot index of chunk position q (see sStat)
            qx = ts % 32
            ix = ts - qx + (qx % 8) // 2 * 8 + (qx // 8) * 2 + qx % 2
            qo = rank_v * 64 + 8 * pg + dl % 8
            jo = qo % 32
            io = qo - jo + (jo % 8) // 2 * 8 + (jo // 8) * 2 + jo % 2
            # chunk j's prod k-blocks sit in ring stages NK * (j % chunks_per_ring) .. + NK - 1, phase (j // chunks_per_ring) % 2
            jr = Int32(sg % self.chunks_per_ring)
            jq = Int32(sg // self.chunks_per_ring)
            # rstd_x of the warpgroup's next chunk is loaded one chunk ahead (its latency stays off the chunk's path)
            t = t_beg + sg
            rsx_n = Float32(0.0)
            if t < t_end:
                bn = t // nt_per_b
                mn = (t - bn * nt_per_b) * NP
                if mn + ts < NNr:
                    rsx_n = ga.read("STATS", "rstd", mRs[bn * NNr + mn + ts])
            while t < t_end:
                jc = t - t_beg
                rsx = rsx_n
                tn = t + self.NSG
                rsx_n = Float32(0.0)
                if tn < t_end:
                    bn = tn // nt_per_b
                    mn = (tn - bn * nt_per_b) * NP
                    if mn + ts < NNr:
                        rsx_n = ga.read("STATS", "rstd", mRs[bn * NNr + mn + ts])
                for k in cutlass.range(NK, unroll=1):
                    stg = jr * NK + k
                    if jq > 0:
                        # parity guard: with odd chunks per ring, a stage's consecutive uses alternate warpgroups
                        # and one can arrive a phase early, aliasing the wait below; at four chunks it returns at once
                        cute.arch.mbarrier_wait(p_empty + stg, (jq - 1) % 2)
                    cute.arch.mbarrier_wait(p_full + stg, jq % 2)
                    # 2-CTA TMA only signals the leader's full barrier: forward to the peer
                    if is_leader and sw == 0 and lane == 0:
                        cute.arch.mbarrier_arrive(
                            p_full + stg, peer_cta_rank_in_cluster=1
                        )
                    # the k-block's four 16-byte loads go out together (independent registers)
                    for j in cutlass.range_constexpr(BK // 16):
                        cute.autovec_copy(
                            cute.local_tile(sCol, (1, 1, 8), (stg, dl + 16 * j, pg)),
                            vbs[j],
                        )
                    if k == 0:
                        cs.anchor(anc, vbs[0], lane, dl)
                        a1.fill(0.0)
                        a2.fill(0.0)
                    for j in cutlass.range_constexpr(BK // 16):
                        cs.accumulate(a1, a2, vbs[j], anc)
                    # order this lane's generic reads before the TMA refill (async proxy) of the stage
                    release_after_generic_reads(p_empty, stg, lane)
                cs.combine(a1, a2, dl)
                ro2 = cs.rstd(cs.shifted(a1, a2, self.D), self.D, eps) * 0.5
                sb = jc % self.NSTAT
                cute.arch.mbarrier_wait(stat_empty + sb, 1 - (jc // self.NSTAT) % 2)
                cute.arch.mbarrier_wait(
                    stat_empty + self.NSTAT + sb, 1 - (jc // self.NSTAT) % 2
                )
                if ts == 0:
                    # the peer's 64 rstd_o values of this chunk (st.async below, from its side)
                    cute.arch.mbarrier_arrive_and_expect_tx(
                        stat_full + self.NSTAT + sb, 64 * 4
                    )
                sStat[sb, 0, ix] = rsx * 0.5
                if dl < 8:
                    sStat[sb, 1, io] = ro2
                    cute.arch.store_async_dsmem(
                        sStat.iterator + (sb * 2 * NP + NP + io),
                        ro2.bitcast(Int32),
                        stat_full + self.NSTAT + sb,
                        peer,
                    )
                cute.arch.mbarrier_arrive(stat_full + sb)
                t = t + self.NSG
                jr = jr + self.NSG
                if jr >= self.chunks_per_ring:
                    jr = jr - self.chunks_per_ring
                    jq = jq + 1
        else:
            cute.arch.warpgroup_reg_dealloc(self.CTRL_REGS)
            if warp_idx == tma_warp:
                # x does not depend on the earlier kernels: the first chunk's x goes before the PDL wait;
                # the weights (WFold) and prod (Contract) after it
                b0 = t_beg // nt_per_b
                if t_beg < t_end:
                    for k in cutlass.range(NK, unroll=1):
                        h = x_producer.acquire_and_advance()
                        tma.load(
                            "x",
                            tma_x.atom,
                            tXgX[(None, t_beg - b0 * nt_per_b, k, b0)],
                            tXsX[(None, h.index)],
                            h.barrier,
                            b_mask,
                        )
                pdl.wait("TMA")
                if t_beg < t_end:
                    for k in cutlass.range(NK, unroll=1):
                        h = w_producer.acquire_and_advance()
                        tma.load(
                            "wgo",
                            tma_wg.atom,
                            tWgWg[(None, 0, (k + rot) % NK)],
                            tWsWg[(None, h.index)],
                            h.barrier,
                            a_mask,
                        )
                    # the first two chunks' prod before Wpo' (which waits for the staging Wgo' vacates)
                    for k in cutlass.range(NK, unroll=1):
                        h = p_producer.acquire_and_advance()
                        tma.load(
                            "prod",
                            tma_p.atom,
                            tPgP[(None, t_beg - b0 * nt_per_b, k, b0)],
                            tPsP[(None, h.index)],
                            h.barrier,
                            b_mask,
                        )
                    if t_beg + 1 < t_end:
                        lb1 = (t_beg + 1) // nt_per_b
                        for k in cutlass.range(NK, unroll=1):
                            h = p_producer.acquire_and_advance()
                            tma.load(
                                "prod",
                                tma_p.atom,
                                tPgP[(None, t_beg + 1 - lb1 * nt_per_b, k, lb1)],
                                tPsP[(None, h.index)],
                                h.barrier,
                                b_mask,
                            )
                    for k in cutlass.range(NK, unroll=1):
                        h = w_producer.acquire_and_advance()
                        tma.load(
                            "wpo",
                            tma_wp.atom,
                            tWgWp[(None, 0, (k + rot) % NK)],
                            tWsWp[(None, h.index)],
                            h.barrier,
                            a_mask,
                        )
                t = t_beg
                while t < t_end:
                    b = t // nt_per_b
                    n_t = t - b * nt_per_b
                    if t > t_beg:
                        for k in cutlass.range(NK, unroll=1):
                            h = x_producer.acquire_and_advance()
                            tma.load(
                                "x",
                                tma_x.atom,
                                tXgX[(None, n_t, k, b)],
                                tXsX[(None, h.index)],
                                h.barrier,
                                b_mask,
                            )
                    if t > t_beg + 1:
                        for k in cutlass.range(NK, unroll=1):
                            h = p_producer.acquire_and_advance()
                            tma.load(
                                "prod",
                                tma_p.atom,
                                tPgP[(None, n_t, k, b)],
                                tPsP[(None, h.index)],
                                h.barrier,
                                b_mask,
                            )
                    t = t + 1
                w_producer.tail()
                x_producer.tail()
                p_producer.tail()

            elif warp_idx == mma_warp:
                tmem.wait()
                tmem_ptr = tmem.base(Float32)
                tCtAcc_base = cute.make_tensor(tmem_ptr, tCtAcc_fake.layout)
                # the weights in tensor memory (A operand), one k-block per stage, behind the accumulators
                tCrAg = cute.make_tensor(
                    cute.recast_ptr(tmem_ptr + self.W_COL, dtype=BFloat16),
                    tiled_mma_g.make_fragment_A(w_tmem.outer).layout,
                )
                tCrAv = cute.make_tensor(
                    cute.recast_ptr(tmem_ptr + self.W_COL + 128, dtype=BFloat16),
                    tiled_mma_v.make_fragment_A(w_tmem.outer).layout,
                )
                atom_s2t = cute.make_copy_atom(
                    tcgen05.Cp128x256bOp(tcgen05.CtaGroup.TWO), BFloat16
                )
                tCtWg_compact = cute.filter_zeros(tCrAg)
                tiled_s2t = tcgen05.make_s2t_copy(atom_s2t, tCtWg_compact)
                thr_s2t = tiled_s2t.get_slice(0)
                tCsW_s2t = tcgen05.get_s2t_smem_desc_tensor(
                    tiled_s2t, thr_s2t.partition_S(cute.filter_zeros(sW))
                )
                tCtWg_s2t = thr_s2t.partition_D(tCtWg_compact)
                tCtWv_s2t = thr_s2t.partition_D(cute.filter_zeros(tCrAv))
                t = t_beg
                while t < t_end:
                    if is_leader:
                        if t == t_beg:
                            # Wgo' k-blocks into tensor memory; the gate MMAs below read them in order
                            for k in cutlass.range(NK, unroll=1):
                                h = w_consumer.wait_and_advance()
                                cute.copy(
                                    tiled_s2t,
                                    tCsW_s2t[(None, None, None, None, h.index)],
                                    tCtWg_s2t[(None, None, None, None, (k + rot) % NK)],
                                )
                                h.release()
                        acc_g = acc_producer.acquire_and_advance()
                        tAccG = tCtAcc_base[(None, None, None, acc_g.index)]
                        for k in cutlass.range(NK, unroll=1):
                            h = x_consumer.wait_and_advance()
                            tiled_mma_g.set(tcgen05.Field.ACCUMULATE, k != 0)
                            cute.gemm(
                                tiled_mma_g,
                                tAccG,
                                tCrAg[(None, None, None, k)],
                                tCrBx[(None, None, None, h.index)],
                                tAccG,
                            )
                            h.release()
                        acc_g.commit()
                        if t == t_beg:
                            for k in cutlass.range(NK, unroll=1):
                                h = w_consumer.wait_and_advance()
                                cute.copy(
                                    tiled_s2t,
                                    tCsW_s2t[(None, None, None, None, h.index)],
                                    tCtWv_s2t[(None, None, None, None, (k + rot) % NK)],
                                )
                                h.release()
                        acc_v = acc_producer.acquire_and_advance()
                        tAccV = tCtAcc_base[(None, None, None, acc_v.index)]
                        for k in cutlass.range(NK, unroll=1):
                            h = p_consumer.wait_and_advance()
                            tiled_mma_v.set(tcgen05.Field.ACCUMULATE, k != 0)
                            cute.gemm(
                                tiled_mma_v,
                                tAccV,
                                tCrAv[(None, None, None, k)],
                                tCrBp[(None, None, None, h.index)],
                                tAccV,
                            )
                            h.release()
                        acc_v.commit()
                    t = t + 1
                acc_producer.tail()

            elif warp_idx >= self.STORE_WARP0:
                # output store warp of epilogue group sg: issues the (128 x 32) TMA store of every staged
                # subtile and frees the buffer once the bulk read of its previous use is done
                sg = warp_idx - self.STORE_WARP0
                lane = tidx % 32
                PSH = (NP // 32) // self.G
                sub_cnt = Int32(0)
                t = t_beg
                while t < t_end:
                    b = t // nt_per_b
                    m0 = (t - b * nt_per_b) * NP
                    for si in cutlass.range_constexpr(PSH):
                        sp = sg * PSH + si
                        bi = sub_cnt % self.EB
                        gs.store_wait(st_staged, self.EB * sg, bi, sub_cnt)
                        gT = cute.local_tile(
                            tma_t.tma_tensor, (128, 32, 1), (rank_v, m0 // 32 + sp, b)
                        )
                        gs.store(
                            tma_t.atom,
                            sE_all[(None, None, self.EB * sg + bi)],
                            gT,
                            lane,
                        )
                        gs.store_release(st_free, self.EB * sg, bi, sub_cnt, lane)
                        sub_cnt = sub_cnt + 1
                    t = t + 1
                staging.store_warps_drain(self.row.drain)


class OutGemmStreamed(_StreamedGemm):
    """OUT_STREAMED: the dual GEMM prod x W'po (A MN-major) and x x W'go; the statistics warps compute rstd of prod."""

    OPERANDS = {
        "a": "prod",
        "b": "wpo",
        "a2": "x",
        "b2": "wgo",
        "t": "out",
    }  # the shared body's operands by TMA atom (emission records)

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
        self._setup_attributes()
        tma_a, tma_b, tma_a2, tma_b2 = self._tma_atoms(mA, mB, mA2, mB2)
        tma_t = cpasync.make_tiled_tma_atom(
            cpasync.CopyBulkTensorTileS2GOp(),
            mOut,
            cute.slice_(self.epi_smem, (None, None, 0)),
            (32, 32),
        )
        self._launch(
            self.kernel(
                self.tiled_mma,
                self.tiled_mma2,
                tma_a,
                tma_b,
                tma_a2,
                tma_b2,
                tma_t,
                self.cta_layout_vmnk,
                mUV,
                mRs,
                eps,
                nn,
            ),
            num_ctas,
            stream,
        )

    @cute.kernel
    def kernel(
        self,
        tiled_mma: cute.TiledMma,
        tiled_mma2: cute.TiledMma,
        tma_a: cpasync.TmaInfo,
        tma_b: cpasync.TmaInfo,
        tma_a2: cpasync.TmaInfo,
        tma_b2: cpasync.TmaInfo,
        tma_t: cpasync.TmaInfo,
        cta_layout_vmnk: cute.Layout,
        mUV: cute.Tensor,
        mRs: cute.Tensor,
        eps: Float32,
        nn: Int32,
    ):
        self._body(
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
            None,
            None,
            None,
            eps,
            nn,
        )
