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
from ..dsl.producer import TmaProducer
from ..dsl.barriers import (
    NamedBarrier,
    edge,
    lane_parallel_arrays,
    lane_per_barrier_init,
)
from ..dsl.storage import check_sizes, make_storage
from ..dsl.tmem import TmemLease
from ..schema.enums import BarrierInit, StoreTopology, TmemLeaseKind
from ..schema.resources import SM107
from .common import model_attributes


# ---------------------------------------------------------------------------
# Triangular contraction: one N x N x N GEMM per plane l = b*D + d.
#   outgoing: P_l[i, j] = sum_k A_l[i, k] B_l[j, k]    (A, B K-major)
#   incoming: P_l[i, j] = sum_k A_l[k, i] B_l[k, j]    (A, B MN-major)
# A_l / B_l are the gated a / b planes (rows padded to Np for TMA); P_l is stored as a
# flat N*N plane (plane stride NNp) so the output GEMM reads positions contiguously.
# Persistent, warp-specialized: TMA warp, MMA warp, 8 epilogue warps, and under StoreTopology.GROUP_STORE_WARP one
# store warp per epilogue group (SW = G).
# Epilogue: TMEM -> bf16 -> smem -> TMA store (N % 8 == 0: a (128 x 32) group box issued by the group's store warp from
# a group staging ring, or under PER_WARP each warp's (32 x 32) box from its own ring) or coalesced row stores.
# ---------------------------------------------------------------------------
@model_attributes(
    "outgoing",
    "two_cta",
    "V",
    "NT",
    "planes",
    "BK",
    "tma_store",
    "stages",
    "acc_stages",
    "tmem_cols",
    "mma_tiler",
    "EPI_WARPS",
    "G",
    "MMA_WARP",
    "TMA_WARP",
    "block",
    "tmem_barrier_threads",
    "SW",
    "STORE_WARP0",
    "EB",
    "store_topology",
    "staging_tile",
    "staging_buffers",
    "staging_arrivals",
)
class Contract:
    tmem_lease = TmemLeaseKind.EPI_WARP0  # TmemLease(allocator_warp=0)

    def __init__(self, row, model):
        self.row, self.model = row, model
        self.storage_cls = make_storage(model.footprint.fields)
        # the kernel's barrier groups in init order, its row's twin: under GROUP_STORE_WARP the group staging ring's
        # barriers (lane_per_barrier_init; none in a DIRECT instance, which stages nothing), then the pipelines under
        # lane_parallel_arrays
        self.barrier_init = (
            (BarrierInit.LANE_PER_BARRIER, BarrierInit.LANE_PARALLEL_ARRAY)
            if model.store_topology is StoreTopology.GROUP_STORE_WARP
            else (BarrierInit.LANE_PARALLEL_ARRAY,)
        )

    def _setup_attributes(self):
        # MMA and smem layouts from the model; the observed sizes must equal the model's (the resource model's twins, sizes only)
        major = OperandMajorMode.K if self.outgoing else OperandMajorMode.MN
        grp = tcgen05.CtaGroup.TWO if self.two_cta else tcgen05.CtaGroup.ONE
        op = tcgen05.MmaF16BF16Op(
            BFloat16,
            Float32,
            (128 * self.V, self.NT, 16),
            grp,
            tcgen05.OperandSource.SMEM,
            major,
            major,
        )
        self.tiled_mma = cute.make_tiled_mma(op)
        self.a_smem = sm100_utils.make_smem_layout_a(
            self.tiled_mma, self.mma_tiler, BFloat16, self.stages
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
        if self.tma_store:
            self.epi_smem = sm100_utils.make_smem_layout_epi(
                BFloat16,
                utils.LayoutEnum.ROW_MAJOR,
                self.staging_tile,
                self.staging_buffers,
            )
            sizes["sE"] = cute.size_in_bytes(BFloat16, self.epi_smem)
        check_sizes(self.model, self.storage_cls, sizes)

    @cute.jit
    def __call__(
        self,
        mA: cute.Tensor,
        mB: cute.Tensor,
        mP: cute.Tensor,
        n: Int32,
        nnp: Int32,
        num_ctas: Int32,
        stream,
    ):
        self._setup_attributes()
        # Ragged outputs use TMEM lanes for consecutive output columns. Computing
        # B @ A.T makes each register vector one original output column, so the
        # warp can store contiguous rows without a shared-memory transpose.
        a_src = mA
        b_src = mB
        if cutlass.const_expr(not self.tma_store):
            a_src = mB
            b_src = mA
        if cutlass.const_expr(self.planes > 1):
            # rows (i, p) of `planes` consecutive planes form one 128-row tile; N = 128 / planes (route-checked)
            rows_per_plane = 128 // self.planes
            a_src = cute.make_tensor(
                mA.iterator,
                cute.make_layout(
                    (
                        (rows_per_plane, self.planes),
                        mA.shape[1],
                        mA.shape[2] // self.planes,
                    ),
                    stride=(
                        (mA.stride[0], mA.stride[2]),
                        mA.stride[1],
                        mA.stride[2] * self.planes,
                    ),
                ),
            )
            b_src = cute.make_tensor(
                mB.iterator,
                cute.make_layout(
                    (
                        (rows_per_plane, self.planes),
                        mB.shape[1],
                        mB.shape[2] // self.planes,
                    ),
                    stride=(
                        (mB.stride[0], mB.stride[2]),
                        mB.stride[1],
                        mB.stride[2] * self.planes,
                    ),
                ),
            )
        if cutlass.const_expr(self.two_cta):
            tma_op = cpasync.CopyBulkTensorTileG2SOp(tcgen05.CtaGroup.TWO)
            tma_a = cute.nvgpu.make_tiled_tma_atom_A(
                tma_op,
                a_src,
                self.a_smem,
                self.mma_tiler,
                self.tiled_mma,
                self.cta_layout_vmnk.shape,
            )
            tma_b = cute.nvgpu.make_tiled_tma_atom_B(
                tma_op,
                b_src,
                self.b_smem,
                self.mma_tiler,
                self.tiled_mma,
                self.cta_layout_vmnk.shape,
            )
        else:
            tma_op = cpasync.CopyBulkTensorTileG2SOp(tcgen05.CtaGroup.ONE)
            tma_a = cute.nvgpu.make_tiled_tma_atom_A(
                tma_op, a_src, self.a_smem, self.mma_tiler, self.tiled_mma
            )
            tma_b = cute.nvgpu.make_tiled_tma_atom_B(
                tma_op, b_src, self.b_smem, self.mma_tiler, self.tiled_mma
            )
        tma_p = tma_a  # _unused in the DIRECT store mode: the kernel signature carries a store atom either way
        if cutlass.const_expr(self.tma_store):
            tma_p = cpasync.make_tiled_tma_atom(
                cpasync.CopyBulkTensorTileS2GOp(),
                mP,
                cute.slice_(self.epi_smem, (None, None, 0)),
                self.staging_tile,
            )
        emission.begin(self)
        self.kernel(
            self.tiled_mma, tma_a, tma_b, tma_p, self.cta_layout_vmnk, mP, n, nnp
        ).launch(
            grid=[num_ctas, 1, 1],
            block=[self.block, 1, 1],
            stream=stream,
            cluster=[self.V, 1, 1],
            use_pdl=pdl.PDL_ENABLED,
        )
        emission.end(pdl.PDL_ENABLED, (self.V, 1, 1))

    @cute.kernel
    def kernel(
        self,
        tiled_mma: cute.TiledMma,
        tma_a: cpasync.TmaInfo,
        tma_b: cpasync.TmaInfo,
        tma_p: cpasync.TmaInfo,
        cta_layout_vmnk: cute.Layout,
        mP: cute.Tensor,
        n: Int32,
        nnp: Int32,
    ):
        warp_idx = cute.arch.make_warp_uniform(cute.arch.warp_idx())
        tidx, _, _ = cute.arch.thread_idx()
        bidx, _, _ = cute.arch.block_idx()
        nctas, _, _ = cute.arch.grid_dim()
        mma_warp = self.MMA_WARP
        tma_warp = self.TMA_WARP
        tma = TmaProducer("TMA")
        V = self.V
        rank_v = bidx % V
        is_leader = rank_v == 0
        cid = bidx // V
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
            if cutlass.const_expr(self.tma_store):
                cpasync.prefetch_descriptor(tma_p.atom)

        smem = cutlass.utils.SmemAllocator()
        storage = smem.allocate(self.storage_cls)
        st_staged = (
            storage.tmem_dealloc_mbar.ptr
        )  # _unused without store warps (bound so one epilogue body traces)
        st_free = storage.tmem_dealloc_mbar.ptr
        if cutlass.const_expr(self.SW > 0):
            st_staged = storage.st_staged.data_ptr()
            st_free = storage.st_free.data_ptr()
            # group staging buffers: written by the warps of a group, drained by its store warp (staging_arrivals)
            staged_arrivals, free_arrivals = self.staging_arrivals
            lane_per_barrier_init(
                warp_idx,
                tidx,
                (
                    (
                        self.EB * self.G,
                        ((st_staged, staged_arrivals), (st_free, free_arrivals)),
                    ),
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
        with lane_parallel_arrays():
            ab_producer, ab_consumer = pipeline.PipelineTmaUmma.create(
                barrier_storage=storage.ab_mbar_ptr.data_ptr(),
                num_stages=self.stages,
                producer_group=pipeline.CooperativeGroup(pipeline.Agent.Thread),
                consumer_group=pipeline.CooperativeGroup(pipeline.Agent.Thread, 1),
                tx_count=tx_bytes,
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

        sA = smem.allocate_tensor(
            element_type=BFloat16,
            layout=tma_a.smem_layout.outer,
            byte_alignment=1024,
            swizzle=tma_a.smem_layout.inner,
        )
        sB = smem.allocate_tensor(
            element_type=BFloat16,
            layout=tma_b.smem_layout.outer,
            byte_alignment=1024,
            swizzle=tma_b.smem_layout.inner,
        )
        if cutlass.const_expr(self.tma_store):
            epi_smem = sm100_utils.make_smem_layout_epi(
                BFloat16,
                utils.LayoutEnum.ROW_MAJOR,
                self.staging_tile,
                self.staging_buffers,
            )
            sE = smem.allocate_tensor(
                BFloat16,
                layout=epi_smem.outer,
                byte_alignment=1024,
                swizzle=epi_smem.inner,
            )
        else:
            sE = sA  # _unused in the DIRECT store mode: bound so both store modes trace one epilogue body

        tCrA = tiled_mma.make_fragment_A(sA)
        tCrB = tiled_mma.make_fragment_B(sB)
        acc_shape = tiled_mma.partition_shape_C(self.mma_tiler[:2])
        tCtAcc_fake = tiled_mma.make_fragment_C(cute.append(acc_shape, self.acc_stages))
        thr_mma = tiled_mma.get_slice(rank_v)
        gA = cute.local_tile(
            tma_a.tma_tensor,
            cute.slice_(self.mma_tiler, (None, 0, None)),
            (None, None, None),
        )
        gB = cute.local_tile(
            tma_b.tma_tensor,
            cute.slice_(self.mma_tiler, (0, None, None)),
            (None, None, None),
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

        edge("ab_full", "TMA", "MMA")
        edge("acc_full", "MMA", "EPI")
        if cutlass.const_expr(self.SW > 0):
            edge("st_staged", "EPI", "STORE")
        pipeline_init_wait(cluster_shape_mn=(V, 1, 1))
        # the output GEMM may launch now (its CTAs become resident as these retire)
        pdl.trigger("all")

        MT = cute.size(gA, mode=[2])
        KT = cute.size(gA, mode=[3])
        NL = cute.size(gA, mode=[4])
        NTt = cute.size(gB, mode=[2])
        per_l = MT * NTt
        total = NL * per_l

        if warp_idx == tma_warp:
            # only this warp reads the projection's a / b: it waits for the projection after its
            # first tile's index math and stage acquire, right before the first load
            waited = Int32(0)
            t = cid
            while t < total:
                l = t // per_l
                rem = t - l * per_l
                mt = rem // NTt
                nt = rem - mt * NTt
                for k in cutlass.range(KT, unroll=1):
                    h = ab_producer.acquire_and_advance()
                    if waited == 0:
                        pdl.wait("TMA")
                        waited = Int32(1)
                    tma.load(
                        "T",
                        tma_a.atom,
                        tAgA[(None, mt, k, l)],
                        tAsA[(None, h.index)],
                        h.barrier,
                        a_mask,
                    )
                    tma.load(
                        "T",
                        tma_b.atom,
                        tBgB[(None, nt, k, l)],
                        tBsB[(None, h.index)],
                        h.barrier,
                        b_mask,
                    )
                t = t + ncl
            ab_producer.tail()

        elif warp_idx == mma_warp:
            tmem.wait()
            tmem_ptr = tmem.base(Float32)
            tCtAcc_base = cute.make_tensor(tmem_ptr, tCtAcc_fake.layout)
            t = cid
            while t < total:
                if is_leader:
                    acc_empty = acc_producer.acquire_and_advance()
                    tAcc = tCtAcc_base[(None, None, None, acc_empty.index)]
                    for k in cutlass.range(KT, unroll=1):
                        h = ab_consumer.wait_and_advance()
                        tiled_mma.set(tcgen05.Field.ACCUMULATE, k != 0)
                        crd = (None, None, None, h.index)
                        cute.gemm(tiled_mma, tAcc, tCrA[crd], tCrB[crd], tAcc)
                        h.release()
                    acc_empty.commit()
                t = t + ncl
            acc_producer.tail()

        elif warp_idx >= self.STORE_WARP0:
            if cutlass.const_expr(self.SW > 0):
                # store warp of epilogue group sg: issues the (128 x 32) TMA box of every staged subtile of its group
                # and frees the buffer once the bulk read of its previous use is done
                gs_s = staging.GroupStagedTmaStore(
                    self.EB, self.row.store_warp_release, "STORE", "prod"
                )
                sg = warp_idx - self.STORE_WARP0
                lane_s = tidx % 32
                SH_s = (self.NT // 32) // self.G
                cnt_s = Int32(0)
                t = cid
                while t < total:
                    l = t // per_l
                    rem = t - l * per_l
                    mt = rem // NTt
                    nt = rem - mt * NTt
                    r0g_s = (mt * V + rank_v) * 128
                    for si in cutlass.range_constexpr(SH_s):
                        c0_s = nt * self.NT + 32 * (sg * SH_s + si)
                        keep_s = (r0g_s < n) & (c0_s < n)
                        if keep_s:
                            bi_s = cnt_s % self.EB
                            gs_s.store_wait(st_staged, self.EB * sg, bi_s, cnt_s)
                            gO_s = cute.local_tile(
                                tma_p.tma_tensor,
                                (128, 32, 1),
                                (r0g_s // 128, c0_s // 32, l),
                            )
                            gs_s.store(
                                tma_p.atom,
                                sE[(None, None, self.EB * sg + bi_s)],
                                gO_s,
                                lane_s,
                            )
                            gs_s.store_release(
                                st_free, self.EB * sg, bi_s, cnt_s, lane_s
                            )
                            cnt_s = cnt_s + 1
                    t = t + ncl
                staging.store_warps_drain(self.row.drain)

        elif warp_idx < mma_warp:
            ws = staging.WarpStagedTmaStore(self.EB, "EPI", "prod")
            gs = staging.GroupStagedTmaStore(
                self.EB, self.row.store_warp_release, "STORE", "prod"
            )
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
            SUB = self.NT // 32
            SH = SUB // self.G
            sub_cnt = Int32(0)
            t = cid
            while t < total:
                l = t // per_l
                rem = t - l * per_l
                mt = rem // NTt
                nt = rem - mt * NTt
                r0 = (mt * V + rank_v) * 128 + 32 * wq
                acc_full = acc_consumer.wait_and_advance()
                accs = tCtAcc_base[(None, None, None, acc_full.index)]
                tTR = thr_t2r.partition_S(
                    cute.flat_divide(accs[((None, None), 0, 0)], (128, 32))
                )
                if cutlass.const_expr(self.SW > 0):
                    # the group's 4 warps stage one (128 x 32) buffer per subtile; the group's store warp issues it
                    r0g = (mt * V + rank_v) * 128
                    for si in cutlass.range_constexpr(SH):
                        so_g = grp * SH + si
                        c0_g = nt * self.NT + 32 * so_g
                        keep_g = (r0g < n) & (
                            c0_g < n
                        )  # the group box (its rows >= n are clipped by the TMA)
                        keep_wg = (r0 < n) & (c0_g < n)  # this warp's rows carry data
                        if keep_g:
                            bi_g = sub_cnt % self.EB
                            gs.stage_acquire(st_free, self.EB * grp, bi_g, sub_cnt)
                            if keep_wg:
                                cute.copy(
                                    tiled_t2r, tTR[(None, None, None, 0, so_g)], rP
                                )
                                cute.arch.fence_view_async_tmem_load()
                                ob_g = cute.make_rmem_tensor((1, 32), BFloat16)
                                for j in cutlass.range_constexpr(32):
                                    ob_g[j] = rP[j].to(BFloat16)
                                sEw_g = cute.local_tile(
                                    sE[(None, None, self.EB * grp + bi_g)],
                                    (32, 32),
                                    (wq, 0),
                                )
                                for q in cutlass.range_constexpr(4):
                                    cute.autovec_copy(
                                        cute.local_tile(ob_g, (1, 8), (0, q)),
                                        cute.local_tile(sEw_g, (1, 8), (lane, q)),
                                    )
                            gs.stage_publish(st_staged, self.EB * grp, bi_g, lane)
                            sub_cnt = sub_cnt + 1
                for si in cutlass.range_constexpr(SH if self.SW == 0 else 0):
                    so = grp * SH + si
                    c0 = nt * self.NT + 32 * so
                    keep = (r0 < n) & (c0 < n)
                    lo, ro, co = l, r0, c0
                    if cutlass.const_expr(self.planes > 1):
                        # only the diagonal plane blocks of a packed tile are plane products
                        pr = (32 * wq) // (128 // self.planes)
                        keep = pr == (32 * so) // (128 // self.planes)
                        lo = l * self.planes + pr
                        ro = r0 - pr * (128 // self.planes)
                        co = c0 - pr * (128 // self.planes)
                    if keep:
                        cute.copy(tiled_t2r, tTR[(None, None, None, 0, so)], rP)
                        cute.arch.fence_view_async_tmem_load()
                        ob = cute.make_rmem_tensor((1, 32), BFloat16)
                        for j in cutlass.range_constexpr(32):
                            ob[j] = rP[j].to(BFloat16)
                        if cutlass.const_expr(self.tma_store):
                            bi = sub_cnt % self.EB
                            sEb = sE[(None, None, self.EB * warp_idx + bi)]
                            ws.acquire()
                            for q in cutlass.range_constexpr(4):
                                cute.autovec_copy(
                                    cute.local_tile(ob, (1, 8), (0, q)),
                                    cute.local_tile(sEb, (1, 8), (lane, q)),
                                )
                            gO = cute.local_tile(
                                tma_p.tma_tensor, (32, 32, 1), (ro // 32, co // 32, lo)
                            )
                            ws.issue(tma_p.atom, sEb, gO, lane)
                            sub_cnt = sub_cnt + 1
                        else:
                            col = r0 + lane
                            stride_n = cutlass.Int64(n)
                            base = (
                                cutlass.Int64(l) * cutlass.Int64(nnp)
                                + cutlass.Int64(c0) * stride_n
                                + cutlass.Int64(col)
                            )
                            for q in cutlass.range_constexpr(32):
                                rq = c0 + q
                                if rq < n and col < n:
                                    mP[base + q * stride_n] = ga.write(
                                        "EPI", "prod", ob[q]
                                    )
                with cute.arch.elect_one():
                    acc_full.release()
                t = t + ncl
            staging.epilogue_exit(
                self.row.drain,
                NamedBarrier(barrier_id=3, num_threads=32 * self.EPI_WARPS),
                tmem,
                tmem_ptr,
                tma_store=self.tma_store,
            )
