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
from cutlass import BFloat16, Float32, Int32
from cutlass.cute.nvgpu import cpasync, tcgen05, OperandMajorMode
from cutlass.pipeline import pipeline_init_arrive, pipeline_init_wait

from ..dsl import emission
from ..dsl import global_access as ga
from ..dsl import pdl_ops as pdl
from ..dsl import staging
from ..dsl import tile_load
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
from ..dsl.stats import RowStats
from ..dsl.storage import check_sizes, make_storage
from ..dsl.tmem import TmemLease
from ..models.instance_models import MMA_M_PER_CTA
from ..schema.enums import BarrierInit, GateForm, TmemLeaseKind
from ..schema.resources import SM107
from .common import model_attributes

SUB8 = 8  # positions per statistics vector load / 16-byte staging chunk
SWIZZLE_ROW = 64  # bf16 per 128-byte SW128 row = the TMA box's inner extent (positions)
# The staging / store groups split the channel LANES (rows 0..63, 64..127), not the positions: each group's tile
# holds the unit's NP positions of 64 channels, so one bulk store writes 256-byte plane-row segments (HBM: 128-byte
# segments ~4 TB/s, 256-byte ~7 TB/s) and the two groups stay independent (their own tiles, barriers, store warp).
# The SW128 swizzle caps the box's inner extent at 128 bytes, so a tile is two 64-position halves per channel row
# with 128-byte rows ordered (d_lo, half, d_hi), d = d_lo + 8 d_hi: conflict-free staging STS (row phase = d_lo); a
# row's halves are 8 transactions apart in the bulk store, which L2 merges (measured equal to adjacent halves).
LANE_GROUP_ROWS = (
    MMA_M_PER_CTA // 2
)  # channel rows per staging group (one store warp each)
# statistics-vector prefetch depth (sub-chunks of SUB8 positions ahead of their math); both store modes stage
# through the group tiles, so the depths agree (the former element-store path held more state and spilled beyond 0)
STATS_PREFETCH_TMA = 2
STATS_PREFETCH_DIRECT = 2


@cute.jit
def _load8(src, v, dst8):
    """Vector `v` (SUB8 positions) of a statistics slot into an 8-float register fragment (two 16-byte LDS)."""
    cute.autovec_copy(
        cute.make_tensor(
            cute.local_tile(src, (SUB8,), (v,)).iterator, cute.make_layout((SUB8,))
        ),
        dst8,
    )


@dataclass(
    frozen=True
)  # frozen: the DSL reads a frozen dataclass inside its loops instead of carrying it
class ColumnScaledGate:
    """GateForm.HALF_TANH_GATE with per-column (position) statistics and per-lane (channel) bias: over column pairs,
    g <- g * hrs (+ hbg), p <- p * hrs (+ hbv) with hrs = 0.5 rstd[c], hbg = 0.5 v_g[d], hbv = 0.5 v_p[d]; t = tanh(g);
    out = p * fma(t, mask[c], mask[c]) = (rstd p + v_p) * mask * sigmoid(rstd g + v_g).  Packed f32x2 ops as the
    kernels' gated math; the fragments are the kernel's 32-column chunks, `j0` the pair group's first column."""

    form: GateForm
    bias: bool  # the bias vectors are applied (fma) or absent (mul)

    def __post_init__(self):
        assert self.form is GateForm.HALF_TANH_GATE, (
            "the column-scaled form keeps tanh in the fragment and multiplies value by gate"
        )

    @cute.jit
    def pre_gate(self, rG, j0, hrs8, hbg):
        """g <- g * hrs (+ hbg) over the pair group at j0."""
        for i in cutlass.range_constexpr(0, SUB8, 2):
            s = (hrs8[i], hrs8[i + 1])
            if cutlass.const_expr(self.bias):
                rG[j0 + i], rG[j0 + i + 1] = cute.arch.fma_packed_f32x2(
                    (rG[j0 + i], rG[j0 + i + 1]), s, (hbg, hbg)
                )
            else:
                rG[j0 + i], rG[j0 + i + 1] = cute.arch.mul_packed_f32x2(
                    (rG[j0 + i], rG[j0 + i + 1]), s
                )

    @staticmethod
    @cute.jit
    def tanh(rG):
        rG.store(cute.tanh(rG.load(), fastmath=True))

    @staticmethod
    @cute.jit
    def gate(rG, j0, mask8):
        """t <- fma(t, mask, mask) in place: the gate kept in the fragment for the value pass."""
        for i in cutlass.range_constexpr(0, SUB8, 2):
            m = (mask8[i], mask8[i + 1])
            rG[j0 + i], rG[j0 + i + 1] = cute.arch.fma_packed_f32x2(
                (rG[j0 + i], rG[j0 + i + 1]), m, m
            )

    @cute.jit
    def value(self, rP, rG, j0, hrs8, hbv, out8):
        """out <- (p * hrs (+ hbv)) * gate over the pair group at j0, packed to bf16."""
        for i in cutlass.range_constexpr(0, SUB8, 2):
            s = (hrs8[i], hrs8[i + 1])
            if cutlass.const_expr(self.bias):
                p0, p1 = cute.arch.fma_packed_f32x2(
                    (rP[j0 + i], rP[j0 + i + 1]), s, (hbv, hbv)
                )
            else:
                p0, p1 = cute.arch.mul_packed_f32x2((rP[j0 + i], rP[j0 + i + 1]), s)
            o0, o1 = cute.arch.mul_packed_f32x2((p0, p1), (rG[j0 + i], rG[j0 + i + 1]))
            out8[i] = o0.to(BFloat16)
            out8[i + 1] = o1.to(BFloat16)


# ---------------------------------------------------------------------------
# Weight-stationary projection GEMM: M = the channels of the CTA pair (plane 0 on CTA 0, plane 1 on CTA 1), A = the
# value-channel and gate-channel tiles of W'cat resident in TMEM (TS mode, copied once), N = 128 positions per unit
# streamed as B through a ring (K-major x, 64 positions per CTA; the sibling's 64 positions are loaded too, for the
# statistics).  Gate and value accumulators alternate (one slot each + a spare); the accumulator IS T's channel-major
# order, so the epilogue stages the unit's 128 positions per channel row and TMA-stores (64 x 128) boxes.
#   T[h*B+b, d, r] = (rs*acc_p+v_p) * sigmoid(rs*acc_g+v_g) * mask   (channel-major)
# ---------------------------------------------------------------------------
@model_attributes(
    "C",
    "D",
    "TN",
    "NT",
    "NB",
    "R",
    "tma_store",
    "V",
    "BK",
    "num_k",
    "NP",
    "HALF",
    "TILES",
    "EB",
    "G",
    "stages",
    "XNK",
    "W_SLABS",
    "W_ALIAS_STAGE0",
    "acc_slots",
    "ACC_COLS",
    "W_TILE_COLS",
    "tmem_cols",
    "mma_tiler",
    "partition",
    "EPI_WARPS",
    "SW",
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
)
class ProjGemmWS:
    # whole warpgroups per role so setmaxnreg splits the 64K-register pool:
    # epilogue WG0/WG1 = warps 0-7, statistics WG2 = warps 8-11, control WG3 = warps 12-15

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
        op_s = tcgen05.MmaF16BF16Op(
            BFloat16,
            Float32,
            (256, self.NP, 16),
            tcgen05.CtaGroup.TWO,
            tcgen05.OperandSource.SMEM,
            OperandMajorMode.K,
            OperandMajorMode.K,
        )
        self.tiled_mma_s = cute.make_tiled_mma(
            op_s
        )  # W smem layout / TMA partitioning only
        op = tcgen05.MmaF16BF16Op(
            BFloat16,
            Float32,
            (256, self.NP, 16),
            tcgen05.CtaGroup.TWO,
            tcgen05.OperandSource.TMEM,
            OperandMajorMode.K,
            OperandMajorMode.K,
        )
        self.tiled_mma = cute.make_tiled_mma(op)
        # one resident tile's k-slabs: the W landing in smem and its tensor-memory image
        self.w_smem = sm100_utils.make_smem_layout_a(
            self.tiled_mma_s, self.mma_tiler, BFloat16, self.num_k
        )
        self.w_tmem = sm100_utils.make_smem_layout_a(
            self.tiled_mma, self.mma_tiler, BFloat16, self.num_k
        )
        # the x ring: [own half | sibling half] x stages x k-blocks, one [HALF x BK] box per slot
        self.x_smem = sm100_utils.make_smem_layout_b(
            self.tiled_mma, self.mma_tiler, BFloat16, 2 * self.XNK
        )
        self.cta_layout_vmnk = cute.tiled_divide(
            cute.make_layout((2, 1, 1)), (self.tiled_mma.thr_id,)
        )
        sizes = {"sX": cute.size_in_bytes(BFloat16, self.x_smem)}
        # EB [64 channels][NP positions] bf16 tiles per lane group (the model's EB x G tiles: the same bytes); both
        # store modes stage through them (DIRECT: the store warps read them back for coalesced row stores)
        self.epi_t = self._staging_layout(self.EB * self.G)
        sizes["sE_all"] = cute.size_in_bytes(BFloat16, self.epi_t)
        check_sizes(self.model, self.storage_cls, sizes)

    def _staging_layout(self, tiles):
        """Swizzle<3,4,3> over `tiles` group tiles of ((d_lo 8, d_hi), (pos_lo SWIZZLE_ROW, half)): 128-byte rows
        indexed d_lo + 8 half + 16 d_hi (d = d_lo + 8 d_hi)."""
        halves = self.NP // SWIZZLE_ROW
        tile = LANE_GROUP_ROWS * self.NP
        outer = cute.make_layout(
            ((8, LANE_GROUP_ROWS // 8), (SWIZZLE_ROW, halves), tiles),
            stride=((SWIZZLE_ROW, 8 * self.NP), (1, 8 * SWIZZLE_ROW), tile),
        )
        return cute.make_composed_layout(cute.make_swizzle(3, 4, 3), 0, outer)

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
        # W'cat gathered for the pair's A tiles: view row (i, plane, tile) = plane*NT + tile*TN + i, so the 2-CTA
        # partition lands plane r's value (tile 0) and gate (tile 1) channels on CTA r's 128 lanes
        rs = mB.stride[0]
        mWg = cute.make_tensor(
            mB.iterator,
            cute.make_layout(
                ((MMA_M_PER_CTA, self.V), self.C, self.TILES),
                stride=((rs, self.NT * rs), 1, self.TN * rs),
            ),
        )
        tma_w = cute.nvgpu.make_tiled_tma_atom_A(
            tma_op,
            mWg,
            self.w_smem,
            self.mma_tiler,
            self.tiled_mma_s,
            self.cta_layout_vmnk.shape,
        )
        tma_x = cute.nvgpu.make_tiled_tma_atom_B(
            tma_op,
            mA,
            self.x_smem,
            self.mma_tiler,
            self.tiled_mma,
            self.cta_layout_vmnk.shape,
        )
        if cutlass.const_expr(self.tma_store):
            # channel-major a/b store: T viewed as ((d_lo, d_hi), (64 positions, 64-blocks), h*B+b) -- NN % 64 == 0
            # in this store mode -- (64 x NP) boxes of two 64-blocks from a group's staging tile
            nn64 = mT.shape[1] // SWIZZLE_ROW
            mTv = cute.make_tensor(
                mT.iterator,
                cute.make_layout(
                    ((8, mT.shape[0] // 8), (SWIZZLE_ROW, nn64), mT.shape[2]),
                    stride=(
                        (mT.stride[0], 8 * mT.stride[0]),
                        (mT.stride[1], SWIZZLE_ROW * mT.stride[1]),
                        mT.stride[2],
                    ),
                ),
            )
            tma_t = cpasync.make_tiled_tma_atom(
                cpasync.CopyBulkTensorTileS2GOp(),
                mTv,
                cute.slice_(self.epi_t, (None, None, 0)),
                (LANE_GROUP_ROWS, self.NP),
            )
        else:
            # DIRECT stores need no box; the atom only keeps the kernel signature (its descriptor is prefetched, unused)
            tma_t = cpasync.make_tiled_tma_atom(
                cpasync.CopyBulkTensorTileS2GOp(),
                mT,
                cute.make_layout((32, 32), stride=(32, 1)),
                (32, 32),
            )
        emission.begin(self)
        self.kernel(
            self.tiled_mma_s,
            self.tiled_mma,
            self.w_tmem,
            tma_w,
            tma_x,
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
        tiled_mma_s: cute.TiledMma,
        tiled_mma: cute.TiledMma,
        w_tmem: cute.ComposedLayout,
        tma_w: cpasync.TmaInfo,
        tma_x: cpasync.TmaInfo,
        tma_t: cpasync.TmaInfo,
        cta_layout_vmnk: cute.Layout,
        mUV: cute.Tensor,
        mRs: cute.Tensor,
        mMask: cute.Tensor,
        mT: cute.Tensor,
        mT4: cute.Tensor,
        eps: Float32,
    ):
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
        NK = self.num_k
        NP = self.NP
        HALF = self.HALF
        XNK = self.XNK
        CH = HALF // 32  # 32-column chunks per epilogue thread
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
            cpasync.prefetch_descriptor(tma_w.atom)
            cpasync.prefetch_descriptor(tma_x.atom)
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
                (2, ((stat_full, 32 * self.SW), (stat_empty, 32 * self.EPI_WARPS))),
                # staging tiles: written by the 4 warps of a lane group, drained by its store warp
                (
                    self.EB * self.G,
                    (
                        (st_staged, 4 if self.tma_store else 4 * 32),
                        (st_free, 1 if self.tma_store else 32),
                    ),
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
            two_cta=True,
            dealloc_mbar=storage.tmem_dealloc_mbar.ptr,
            capability=SM107.dsl_capability,
        )
        tmem.init_dealloc_barrier()

        slot_bytes = cute.size_in_bytes(
            BFloat16, cute.select(tma_x.smem_layout, mode=[0, 1, 2])
        )
        # a unit-stage: own and sibling halves, NK k-blocks each, both CTAs' bytes on the leader's barrier
        x_bytes = slot_bytes * 2 * NK * V
        w_bytes = (
            cute.size_in_bytes(BFloat16, cute.select(tma_w.smem_layout, mode=[0, 1, 2]))
            * V
        )
        with lane_parallel_arrays():
            # x unit-stages: released by the MMA (after the value pass) and by the 4 statistics warps
            x_producer, x_consumer = pipeline.PipelineTmaUmma.create(
                barrier_storage=storage.x_mbar.data_ptr(),
                num_stages=self.stages,
                producer_group=pipeline.CooperativeGroup(pipeline.Agent.Thread),
                consumer_group=pipeline.CooperativeGroup(
                    pipeline.Agent.Thread, 1 + self.SW
                ),
                tx_count=x_bytes,
                cta_layout_vmnk=cta_layout_vmnk,
                defer_sync=True,
            ).make_participants()
            # W slabs: landed once, released by the tcgen05.cp commit
            w_producer, w_consumer = pipeline.PipelineTmaUmma.create(
                barrier_storage=storage.w_mbar.data_ptr(),
                num_stages=self.W_SLABS,
                producer_group=pipeline.CooperativeGroup(pipeline.Agent.Thread),
                consumer_group=pipeline.CooperativeGroup(pipeline.Agent.Thread, 1),
                tx_count=w_bytes,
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

        sX = smem.allocate_tensor(
            element_type=BFloat16,
            layout=tma_x.smem_layout.outer,
            byte_alignment=1024,
            swizzle=tma_x.smem_layout.inner,
        )
        # per unit: [hrs = 0.5 rstd | mask] for its NP positions, two units in flight
        sStat = smem.allocate_tensor(
            Float32, cute.make_layout((2, 2, NP), stride=(2 * NP, NP, 1)), 16
        )
        # the staging tiles: a plain alias for the epilogue's stores (their swizzled offsets are computed by
        # hand, see the epilogue) and the swizzled view the TMA store partitions; the DIRECT store warps read the
        # plain alias back row by row
        epi_t = self._staging_layout(self.EB * self.G)
        sE_plain = smem.allocate_tensor(
            BFloat16,
            cute.make_layout((self.EB * self.G * LANE_GROUP_ROWS * NP,)),
            1024,
        )
        sE_all = cute.make_tensor(
            cute.recast_ptr(sE_plain.iterator, epi_t.inner, BFloat16), epi_t.outer
        )
        # the W landing aliases ring stages W_ALIAS_STAGE0 .. stages-1: the value tile's k-slabs in their own halves,
        # the gate tile's in their sibling halves (dead after the tensor-memory copy; see the TMA warp's protocol)
        w_slot = self.W_ALIAS_STAGE0 * NK
        sWv = cute.make_tensor(
            sX[(None, None, None, w_slot)].iterator, tma_w.smem_layout.outer
        )
        sWg = cute.make_tensor(
            sX[(None, None, None, XNK + w_slot)].iterator, tma_w.smem_layout.outer
        )

        tCrB = tiled_mma.make_fragment_B(sX)
        acc_shape = tiled_mma.partition_shape_C(self.mma_tiler[:2])
        tCtAcc_fake = tiled_mma.make_fragment_C(cute.append(acc_shape, self.acc_slots))
        thr_mma_s = tiled_mma_s.get_slice(rank_v)
        thr_mma = tiled_mma.get_slice(rank_v)
        thr_mma_peer = tiled_mma.get_slice(V - 1 - rank_v)
        gW = cute.local_tile(
            tma_w.tma_tensor,
            cute.slice_(self.mma_tiler, (None, 0, None)),
            (None, None, None),
        )
        gX = cute.local_tile(
            tma_x.tma_tensor,
            cute.slice_(self.mma_tiler, (0, None, None)),
            (None, None, None),
        )
        tWsWv, tWgW = cpasync.tma_partition(
            tma_w.atom,
            0,
            cute.make_layout(1),
            cute.group_modes(sWv, 0, 3),
            cute.group_modes(thr_mma_s.partition_A(gW), 0, 3),
        )
        tWsWg, _ = cpasync.tma_partition(
            tma_w.atom,
            0,
            cute.make_layout(1),
            cute.group_modes(sWg, 0, 3),
            cute.group_modes(thr_mma_s.partition_A(gW), 0, 3),
        )
        tXsX, tXgX = cpasync.tma_partition(
            tma_x.atom,
            0,
            cute.make_layout(1),
            cute.group_modes(sX, 0, 3),
            cute.group_modes(thr_mma.partition_B(gX), 0, 3),
        )
        # the sibling's half of the unit (statistics only): the peer's B partition into this CTA's smem
        _, tXgXp = cpasync.tma_partition(
            tma_x.atom,
            0,
            cute.make_layout(1),
            cute.group_modes(sX, 0, 3),
            cute.group_modes(thr_mma_peer.partition_B(gX), 0, 3),
        )

        edge("x_full", "TMA", ("MMA", "STATS"))
        edge("w_full", "TMA", "MMA")
        edge("acc_full", "MMA", "EPI")
        edge("stat_full", "STATS", "EPI")
        edge("st_staged", "EPI", "STORE")
        pipeline_init_wait(cluster_shape_mn=(V, 1, 1))
        pdl.trigger("all")

        # units of NP positions per batch (positions past NN are zero-filled on load, clipped on store)
        nt_per_b = cute.size(gX, mode=[2])
        total = nt_per_b * cute.size(gX, mode=[4])
        NNr = mMask.shape[0]
        t_beg, t_end = WorkPartition(self.partition).range(cid, ncl, total, total, 1)
        units = (
            t_end - t_beg
        )  # every role counts the range down and carries the unit's (batch, position tile)

        # control warpgroup first in the instruction stream (TMA / MMA / store), then epilogue, then statistics.
        # Each control role deallocates inside its own branch: at the dealloc only that role's live values must fit
        # the 40 registers, not the union of the three roles' (which spills a kernel-wide value otherwise)
        if warp_idx >= self.STATS_WARP0 + self.SW:
            if warp_idx == tma_warp:
                cute.arch.warpgroup_reg_dealloc(self.CTRL_REGS)
                # x does not depend on the weight-fold kernel: the units of the non-aliased ring stages go before
                # the PDL wait so they overlap the fold (a unit-stage = own half + sibling half, NK k-blocks each).
                # The range's emptiness is a predicate here so t_beg is dead before the loop (40 registers)
                has_units = units > 0
                b = t_beg // nt_per_b
                n_t = t_beg - b * nt_per_b
                pre = cutlass.min(units, self.W_ALIAS_STAGE0)
                u = pre
                while u > 0:
                    h = x_producer.acquire_and_advance()
                    for k in cutlass.range_constexpr(NK):
                        tma.load(
                            "x",
                            tma_x.atom,
                            tXgX[(None, n_t, k, b)],
                            tXsX[(None, h.index * NK + k)],
                            h.barrier,
                            b_mask,
                        )
                        tma.load(
                            "x",
                            tma_x.atom,
                            tXgXp[(None, n_t, k, b)],
                            tXsX[(None, XNK + h.index * NK + k)],
                            h.barrier,
                            b_mask,
                        )
                    u = u - 1
                    n_t = n_t + 1
                    if n_t == nt_per_b:
                        n_t = Int32(0)
                        b = b + 1
                pdl.wait("TMA")
                if has_units:
                    # gate tile first: the first unit's MMAs read it first (each slab's tensor-memory copy and that
                    # k-block's MMA pipeline behind its landing, see the MMA warp)
                    for t in cutlass.range_constexpr(self.TILES):
                        tile = self.TILES - 1 - t
                        for k in cutlass.range_constexpr(NK):
                            h = w_producer.acquire_and_advance()
                            tma.load(
                                "wcat",
                                tma_w.atom,
                                tWgW[(None, 0, k, tile)],
                                (tWsWv if tile == 0 else tWsWg)[(None, k)],
                                h.barrier,
                                a_mask,
                            )
                    # the aliased stages take x only once the four tcgen05.cp have read the landing (their commit
                    # completes w_empty in both CTAs); until then the stages have no other reader
                    w_empty = storage.w_mbar.data_ptr() + self.W_SLABS
                    for i in cutlass.range_constexpr(self.W_SLABS):
                        cute.arch.mbarrier_wait(w_empty + i, Int32(0))
                u = units - pre
                while u > 0:
                    h = x_producer.acquire_and_advance()
                    for k in cutlass.range_constexpr(NK):
                        tma.load(
                            "x",
                            tma_x.atom,
                            tXgX[(None, n_t, k, b)],
                            tXsX[(None, h.index * NK + k)],
                            h.barrier,
                            b_mask,
                        )
                        tma.load(
                            "x",
                            tma_x.atom,
                            tXgXp[(None, n_t, k, b)],
                            tXsX[(None, XNK + h.index * NK + k)],
                            h.barrier,
                            b_mask,
                        )
                    u = u - 1
                    n_t = n_t + 1
                    if n_t == nt_per_b:
                        n_t = Int32(0)
                        b = b + 1
                x_producer.tail()
                w_producer.tail()

            elif warp_idx == mma_warp:
                cute.arch.warpgroup_reg_dealloc(self.CTRL_REGS)
                tmem.wait()
                tmem_ptr = tmem.base(Float32)
                tCtAcc_base = cute.make_tensor(tmem_ptr, tCtAcc_fake.layout)
                # the resident tiles behind the accumulators (A operands), one k-block per "stage": the TMEM tensors
                # carry the MMA's A-fragment layout derived from the (unswizzled) smem layout (mixed_input_gemm.py)
                tCrAv = cute.make_tensor(
                    cute.recast_ptr(tmem_ptr + self.ACC_COLS, dtype=BFloat16),
                    tiled_mma.make_fragment_A(w_tmem.outer).layout,
                )
                tCrAg = cute.make_tensor(
                    cute.recast_ptr(
                        tmem_ptr + self.ACC_COLS + self.W_TILE_COLS, dtype=BFloat16
                    ),
                    tiled_mma.make_fragment_A(w_tmem.outer).layout,
                )
                u = units
                if is_leader:
                    if units > 0:
                        # the first unit lands W: each slab's tensor-memory copy as the slab lands (gate k-slabs
                        # first, the TMA warp's order) with that k-block's MMA right behind it -- tcgen05.cp and
                        # tcgen05.mma of one thread execute in issue order, so the mma reads the copied columns
                        # without a commit between them.  Kept apart from the unit loop so the copy's smem
                        # descriptors are dead in the 40-register control warp afterwards
                        atom_s2t = cute.make_copy_atom(
                            tcgen05.Cp128x256bOp(tcgen05.CtaGroup.TWO), BFloat16
                        )
                        tCtWv_compact = cute.filter_zeros(tCrAv)
                        tiled_s2t = tcgen05.make_s2t_copy(atom_s2t, tCtWv_compact)
                        thr_s2t = tiled_s2t.get_slice(0)
                        tCsWv_s2t = tcgen05.get_s2t_smem_desc_tensor(
                            tiled_s2t, thr_s2t.partition_S(cute.filter_zeros(sWv))
                        )
                        tCsWg_s2t = tcgen05.get_s2t_smem_desc_tensor(
                            tiled_s2t, thr_s2t.partition_S(cute.filter_zeros(sWg))
                        )
                        tCtWv_s2t = thr_s2t.partition_D(tCtWv_compact)
                        tCtWg_s2t = thr_s2t.partition_D(cute.filter_zeros(tCrAg))
                        h = x_consumer.wait_and_advance()
                        acc_g = acc_producer.acquire_and_advance()
                        tAccG = tCtAcc_base[(None, None, None, acc_g.index)]
                        for k in cutlass.range_constexpr(NK):
                            hw = w_consumer.wait_and_advance()
                            cute.copy(
                                tiled_s2t,
                                tCsWg_s2t[(None, None, None, None, k)],
                                tCtWg_s2t[(None, None, None, None, k)],
                            )
                            hw.release()
                            tiled_mma.set(tcgen05.Field.ACCUMULATE, k != 0)
                            cute.gemm(
                                tiled_mma,
                                tAccG,
                                tCrAg[(None, None, None, k)],
                                tCrB[(None, None, None, h.index * NK + k)],
                                tAccG,
                            )
                        acc_g.commit()
                        acc_v = acc_producer.acquire_and_advance()
                        tAccV = tCtAcc_base[(None, None, None, acc_v.index)]
                        for k in cutlass.range_constexpr(NK):
                            hw = w_consumer.wait_and_advance()
                            cute.copy(
                                tiled_s2t,
                                tCsWv_s2t[(None, None, None, None, k)],
                                tCtWv_s2t[(None, None, None, None, k)],
                            )
                            hw.release()
                            tiled_mma.set(tcgen05.Field.ACCUMULATE, k != 0)
                            cute.gemm(
                                tiled_mma,
                                tAccV,
                                tCrAv[(None, None, None, k)],
                                tCrB[(None, None, None, h.index * NK + k)],
                                tAccV,
                            )
                        h.release()
                        acc_v.commit()
                        u = units - 1
                while u > 0:
                    if is_leader:
                        h = x_consumer.wait_and_advance()
                        # gate tile first, value tile second (the epilogue's tanh chain overlaps the value pass)
                        acc_g = acc_producer.acquire_and_advance()
                        tAccG = tCtAcc_base[(None, None, None, acc_g.index)]
                        for k in cutlass.range_constexpr(NK):
                            tiled_mma.set(tcgen05.Field.ACCUMULATE, k != 0)
                            cute.gemm(
                                tiled_mma,
                                tAccG,
                                tCrAg[(None, None, None, k)],
                                tCrB[(None, None, None, h.index * NK + k)],
                                tAccG,
                            )
                        acc_g.commit()
                        acc_v = acc_producer.acquire_and_advance()
                        tAccV = tCtAcc_base[(None, None, None, acc_v.index)]
                        for k in cutlass.range_constexpr(NK):
                            tiled_mma.set(tcgen05.Field.ACCUMULATE, k != 0)
                            cute.gemm(
                                tiled_mma,
                                tAccV,
                                tCrAv[(None, None, None, k)],
                                tCrB[(None, None, None, h.index * NK + k)],
                                tAccV,
                            )
                        # the stage's last reader is the value pass: its commit frees the stage for the TMA warp
                        h.release()
                        acc_v.commit()
                    u = u - 1
                acc_producer.tail()

            elif warp_idx >= self.STORE_WARP0:
                cute.arch.warpgroup_reg_dealloc(self.CTRL_REGS)
                if cutlass.const_expr(self.tma_store):
                    # store warp sg drains lane group sg (channel rows 64 sg ..): one (64 x NP) TMA store per staged
                    # unit tile, the buffer stored before freed once at most EB - 1 stores are in flight
                    sg = warp_idx - self.STORE_WARP0
                    lane = tidx % 32
                    nb = mT.shape[2] // 2
                    sub_cnt = Int32(0)
                    b = t_beg // nt_per_b
                    n_t = t_beg - b * nt_per_b
                    u = units
                    while u > 0:
                        hb = rank_v * nb + b
                        bi = sub_cnt % self.EB
                        gs.store_wait(st_staged, self.EB * sg, bi, sub_cnt)
                        gT = cute.local_tile(
                            tma_t.tma_tensor, (LANE_GROUP_ROWS, NP, 1), (sg, n_t, hb)
                        )
                        gs.store(
                            tma_t.atom,
                            sE_all[(None, None, self.EB * sg + bi)],
                            gT,
                            lane,
                        )
                        gs.store_release(st_free, self.EB * sg, bi, sub_cnt, lane)
                        sub_cnt = sub_cnt + 1
                        u = u - 1
                        n_t = n_t + 1
                        if n_t == nt_per_b:
                            n_t = Int32(0)
                            b = b + 1
                    staging.store_warps_drain(self.row.drain)
                else:
                    # DIRECT (padded-row planes, N % 8 != 0; the routed domain is even N): store warp sg drains lane
                    # group sg's staged tiles with coalesced row stores -- one warp instruction writes 32 lanes x 4 B
                    # (two positions per lane; N even) or, under the odd-N escape hatch, 32 lanes x 2 B (N odd) of
                    # ONE channel row = 128 / 64 contiguous bytes, where lane =
                    # channel element stores would cost one 32 B sector per element.  Every lane maps its own
                    # position to the plane's (row, column) -- one division per half, so a half tile wraps any
                    # number of plane rows (N < 64 included); positions past the plane (the batch's last unit)
                    # land in the lane's own row's padding column (j = N < Np; rows 0..31 exist at every DIRECT
                    # N >= 34) by a select, not a branch, so the eight stores of a row group stay in flight and no
                    # two lanes write one word
                    sg = warp_idx - self.STORE_WARP0
                    lane = tidx % 32
                    nb = mT.shape[2] // 2
                    Nn = mT4.shape[1]
                    NPAD = mT4.stride[2].to(
                        Int32
                    )  # padded row pitch of a plane (elements)
                    PLANE = mT4.stride[0]  # channel plane stride (elements, 64-bit)
                    PLANE32 = PLANE.to(
                        Int32
                    )  # ... in-block form: DIRECT_BLOCK_ROWS rows of it stay below 2^31 (S9 "direct store block")
                    HBS = mT4.stride[3]  # (h, b) plane-group stride (elements, 64-bit)
                    sE32 = cute.make_tensor(
                        cute.recast_ptr(sE_plain.iterator, dtype=Int32),
                        cute.make_layout(
                            (self.EB * self.G * LANE_GROUP_ROWS * NP // 2,)
                        ),
                    )
                    dpl = (
                        cutlass.Int64(sg * LANE_GROUP_ROWS) * PLANE
                    )  # the group's first channel row
                    sub_cnt = Int32(0)
                    while sub_cnt < units:
                        t = t_beg + sub_cnt
                        b = t // nt_per_b
                        n_t = t - b * nt_per_b
                        bi = sub_cnt % self.EB
                        gs.store_wait(st_staged, self.EB * sg, bi, sub_cnt)
                        tile0 = (self.EB * sg + bi) * (
                            LANE_GROUP_ROWS * NP * 2
                        )  # the tile's byte offset
                        # the unit's plane group at the group's first channel row (64-bit); each DIRECT_BLOCK_ROWS-row
                        # block of the group takes its own 64-bit base below, so the in-block offsets stay in Int32
                        gp = mT4.iterator + (cutlass.Int64(rank_v * nb + b) * HBS + dpl)
                        for h in cutlass.range_constexpr(2):
                            ph = n_t * NP + h * HALF  # the half's first position
                            if Nn % 2 == 0:
                                # lane: positions 2 lane, 2 lane + 1 of the half (one 32-bit word; an even position
                                # pair never straddles a row of even length)
                                p = ph + 2 * lane
                                ip = p // Nn
                                wl = ip * NPAD + (p - ip * Nn)
                                wl = cutlass.select_(
                                    p < NNr, wl, lane * NPAD + Nn
                                )  # past the plane: the lane's own padding word
                                # the lane's 4 B word of staging row d_lo + 8 h + 16 d_hi: byte (row << 7) + ((d_lo ^
                                # chunk) << 4) + word; chunk / word = lane's position pair; the XOR acts on bits 4..6
                                lbx = (
                                    tile0
                                    + h * (8 * 128)
                                    + ((lane >> 2) << 4)
                                    + 4 * (lane & 3)
                                )
                                # the lane's 8 staging words and 8 plane words of a row block, once per half: the
                                # block step (2 KiB) commutes with the XOR on bits 4..6, so a store is one add, one
                                # load, one address and the store (the store warps pace the kernel)
                                soff = [
                                    ((lbx ^ (dl << 4)) + dl * 128) >> 2
                                    for dl in range(self.model.DIRECT_BLOCK_ROWS)
                                ]
                                w2 = (
                                    wl >> 1
                                )  # even N: wl and PLANE32 are even, so the word index splits exactly
                                P2 = PLANE32 >> 1
                                for dh in cutlass.range_constexpr(
                                    LANE_GROUP_ROWS // self.model.DIRECT_BLOCK_ROWS
                                ):
                                    sbd = dh * (16 * 128 // 4)
                                    gT32 = cute.make_tensor(
                                        cute.recast_ptr(
                                            gp
                                            + cutlass.Int64(
                                                dh * self.model.DIRECT_BLOCK_ROWS
                                            )
                                            * PLANE,
                                            dtype=Int32,
                                        ),
                                        cute.make_layout((2147483647,)),
                                    )
                                    for dl in cutlass.range_constexpr(
                                        self.model.DIRECT_BLOCK_ROWS
                                    ):
                                        gT32[w2 + dl * P2] = ga.write(
                                            "STORE", "T", sE32[soff[dl] + sbd]
                                        )
                            elif cutlass.const_expr(self.model.ODD_N_STORE_PATH):
                                # the odd-N escape hatch (ProjWeightStationaryModel.ODD_N_STORE_PATH): compiled,
                                # never routed -- odd N takes PROJ_STREAMED by the width table's N_ODD predicate
                                for q in cutlass.range_constexpr(2):
                                    # lane: position 32 q + lane of the half (one bf16)
                                    p = ph + 32 * q + lane
                                    ip = p // Nn
                                    wl = ip * NPAD + (p - ip * Nn)
                                    wl = cutlass.select_(
                                        p < NNr, wl, lane * NPAD + Nn
                                    )  # past the plane: the lane's own padding element
                                    lbx = (
                                        tile0
                                        + h * (8 * 128)
                                        + ((4 * q + (lane >> 3)) << 4)
                                        + 2 * (lane & 7)
                                    )
                                    soff = [
                                        ((lbx ^ (dl << 4)) + dl * 128) >> 1
                                        for dl in range(self.model.DIRECT_BLOCK_ROWS)
                                    ]
                                    for dh in cutlass.range_constexpr(
                                        LANE_GROUP_ROWS // self.model.DIRECT_BLOCK_ROWS
                                    ):
                                        sbd = dh * (16 * 128 // 2)
                                        gT16 = cute.make_tensor(
                                            gp
                                            + cutlass.Int64(
                                                dh * self.model.DIRECT_BLOCK_ROWS
                                            )
                                            * PLANE,
                                            cute.make_layout((2147483647,)),
                                        )
                                        for dl in cutlass.range_constexpr(
                                            self.model.DIRECT_BLOCK_ROWS
                                        ):
                                            gT16[wl + dl * PLANE32] = ga.write(
                                                "STORE", "T", sE_plain[soff[dl] + sbd]
                                            )
                        # the tile's reads are complete (their values were stored): every lane frees it for the
                        # epilogue (count 32; no elected-lane arrive between generic accesses)
                        cute.arch.mbarrier_arrive(st_free + self.EB * sg + bi)
                        sub_cnt = sub_cnt + 1
        elif warp_idx < self.EPI_WARPS:
            cg = ColumnScaledGate(self.row.gate_form, self.has_v)
            cute.arch.warpgroup_reg_alloc(self.EPI_REGS)
            pdl.wait("EPI")
            tmem.allocate()
            tmem.wait()
            tmem_ptr = tmem.base(Float32)
            tCtAcc_base = cute.make_tensor(tmem_ptr, tCtAcc_fake.layout)
            acc0 = tCtAcc_base[(None, None, None, 0)]
            acc0_epi = tile_load.subtiles(acc0)
            tiled_t2r = tile_load.EpilogueTileLoader(self.row.epilogue_tile_load).tiled(
                acc0_epi, (MMA_M_PER_CTA, NP, self.BK)
            )
            row = (
                tidx % 128
            )  # accumulator row == TMEM lane == channel d of this CTA's plane
            grp = (
                tidx // 128
            )  # the epilogue group owns positions HALF*grp .. of the unit
            lane = tidx % 32
            thr_t2r = tiled_t2r.get_slice(row)
            cAcc_epi = tile_load.coords(NP)
            tTR_c = thr_t2r.partition_D(cAcc_epi)
            frag = tTR_c[(None, None, None, 0, 0)].shape
            NV8 = 32 // SUB8  # statistics vectors (sub-chunks) per 32-column chunk
            rGs = [cute.make_rmem_tensor(frag, Float32) for _ in range(CH)]
            rPs = [cute.make_rmem_tensor(frag, Float32) for _ in range(CH)]
            hrs8s = [cute.make_rmem_tensor((SUB8,), Float32) for _ in range(NV8)]
            mask8s = [cute.make_rmem_tensor((SUB8,), Float32) for _ in range(NV8)]
            out8s = [cute.make_rmem_tensor((SUB8,), BFloat16) for _ in range(NV8)]
            v8l = cute.make_layout((SUB8,))
            vb = grp * (HALF // SUB8)  # the group's first statistics vector of a slot
            PF = STATS_PREFETCH_TMA if self.tma_store else STATS_PREFETCH_DIRECT
            # channel constants of the lane: 0.5 v_p and 0.5 v_g (W'cat rows [value TN | gate TN] per plane; the u
            # terms are folded into the centered weights; the fold stores the gate rows' v already halved)
            hbv = Float32(0.0)
            hbg = Float32(0.0)
            if cutlass.const_expr(self.has_v):
                hbv = ga.read("EPI", "uv", mUV[self.R + rank_v * self.NT + row]) * 0.5
                hbg = ga.read(
                    "EPI", "uv", mUV[self.R + rank_v * self.NT + self.TN + row]
                )
            nb = mT.shape[2] // 2
            Nn = mT4.shape[1]
            # the lane's 128-byte staging row of its lane group's tile (index d_lo + 8 half + 16 d_hi over the
            # group's 64 rows) with its SW128 phase (d_lo) in bits 4..6: chunk c of the half lands at byte
            # (row base ^ (c << 4))
            lg = row // LANE_GROUP_ROWS
            rt = row - lg * LANE_GROUP_ROWS
            srow = (rt & 7) + 8 * grp + 16 * (rt >> 3)
            sbase = srow * (2 * SWIZZLE_ROW) + ((srow & 7) << 4)
            sub_cnt = Int32(0)
            useq = Int32(0)
            b = t_beg // nt_per_b
            n_t = t_beg - b * nt_per_b
            u = units
            while u > 0:
                sb = useq % 2
                # the unit's column statistics first (the statistics warps run ahead): the slot's hrs / mask vectors
                # of the group's HALF positions, loaded PF sub-chunks ahead of their math -- the first ones before the
                # accumulator loads
                if cutlass.const_expr(PF > 0):
                    cute.arch.mbarrier_wait(stat_full + sb, (useq // 2) % 2)
                    for v in cutlass.range_constexpr(PF):
                        _load8(sStat[sb, 0, None], vb + v, hrs8s[v])
                # both slots' loads first (CH x 2 x 32 fp32 in flight per thread), one wait for all of them, then
                # both slots are released before any math so the MMA stays a unit ahead
                acc_g = acc_consumer.wait_and_advance()
                accs_g = tCtAcc_base[(None, None, None, acc_g.index)]
                tTR_g = thr_t2r.partition_S(
                    cute.flat_divide(accs_g[((None, None), 0, 0)], (128, 32))
                )
                for ci in cutlass.range_constexpr(CH):
                    cute.copy(
                        tiled_t2r, tTR_g[(None, None, None, 0, grp * CH + ci)], rGs[ci]
                    )
                acc_p = acc_consumer.wait_and_advance()
                accs_p = tCtAcc_base[(None, None, None, acc_p.index)]
                tTR_p = thr_t2r.partition_S(
                    cute.flat_divide(accs_p[((None, None), 0, 0)], (128, 32))
                )
                for ci in cutlass.range_constexpr(CH):
                    cute.copy(
                        tiled_t2r, tTR_p[(None, None, None, 0, grp * CH + ci)], rPs[ci]
                    )
                cute.arch.fence_view_async_tmem_load()
                with cute.arch.elect_one():
                    acc_g.release()
                    acc_p.release()
                if cutlass.const_expr(PF == 0):
                    cute.arch.mbarrier_wait(stat_full + sb, (useq // 2) % 2)
                bi = sub_cnt % self.EB
                # unit tile bi is free once the store warp has drained its previous use
                gs.stage_acquire(st_free, self.EB * lg, bi, sub_cnt)
                # the lane's row of its group's tile bi (bytes)
                bu = sbase + (self.EB * lg + bi) * (LANE_GROUP_ROWS * NP * 2)
                hb = rank_v * nb + b
                NV = (
                    NV8 * CH
                )  # the thread's statistics vectors per unit; vector v lives in buffer v % NV8
                for ci in cutlass.range_constexpr(CH):
                    rG = rGs[ci]
                    for s8 in cutlass.range_constexpr(NV8):
                        v = NV8 * ci + s8
                        if cutlass.const_expr(v + PF < NV):
                            _load8(
                                sStat[sb, 0, None], vb + v + PF, hrs8s[(v + PF) % NV8]
                            )
                        cg.pre_gate(rG, SUB8 * s8, hrs8s[s8], hbg)
                    for m in cutlass.range_constexpr(PF):
                        _load8(sStat[sb, 1, None], vb + NV8 * ci + m, mask8s[m])
                    cg.tanh(rG)
                    for s8 in cutlass.range_constexpr(NV8):
                        if cutlass.const_expr(s8 + PF < NV8):
                            _load8(
                                sStat[sb, 1, None],
                                vb + NV8 * ci + s8 + PF,
                                mask8s[s8 + PF],
                            )
                        cg.gate(rG, SUB8 * s8, mask8s[s8])
                # the value pass reads the scale vectors again, PF sub-chunks ahead; each sub-chunk's staged store
                # follows the next sub-chunk's math so the packed values are not stored the instruction after they
                # are made
                for v in cutlass.range_constexpr(PF):
                    _load8(sStat[sb, 0, None], vb + v, hrs8s[v])
                for ci in cutlass.range_constexpr(CH):
                    rG = rGs[ci]
                    rP = rPs[ci]
                    for s8 in cutlass.range_constexpr(NV8):
                        v = NV8 * ci + s8
                        if cutlass.const_expr(v + PF < NV):
                            _load8(
                                sStat[sb, 0, None], vb + v + PF, hrs8s[(v + PF) % NV8]
                            )
                        cg.value(rP, rG, SUB8 * s8, hrs8s[s8], hbv, out8s[s8])
                        if cutlass.const_expr(s8 >= 1):
                            # the group's half of the lane's unit row, one 16-byte chunk per sub-chunk
                            off = cute.assume(
                                (bu ^ (((32 * ci) // SUB8 + s8 - 1) << 4)) >> 1,
                                divby=SUB8,
                            )
                            cute.autovec_copy(
                                out8s[s8 - 1],
                                cute.make_tensor(sE_plain.iterator + off, v8l),
                            )
                    off = cute.assume(
                        (bu ^ (((32 * ci) // SUB8 + NV8 - 1) << 4)) >> 1, divby=SUB8
                    )
                    cute.autovec_copy(
                        out8s[NV8 - 1], cute.make_tensor(sE_plain.iterator + off, v8l)
                    )
                cute.arch.mbarrier_arrive(stat_empty + sb)
                if cutlass.const_expr(self.tma_store):
                    gs.stage_publish(st_staged, self.EB * lg, bi, lane)
                else:
                    # generic consumers (the store warps' LDS): every thread publishes its own chunks (count 128 per
                    # tile), so the hand-off is thread-to-thread without an elected-lane arrive
                    cute.arch.mbarrier_arrive(st_staged + self.EB * lg + bi)
                sub_cnt = sub_cnt + 1
                useq = useq + 1
                u = u - 1
                n_t = n_t + 1
                if n_t == nt_per_b:
                    n_t = Int32(0)
                    b = b + 1

            staging.epilogue_exit(
                self.row.drain,
                NamedBarrier(barrier_id=3, num_threads=32 * self.EPI_WARPS),
                tmem,
                tmem_ptr,
                tma_store=self.tma_store,
            )
        else:
            cute.arch.warpgroup_reg_dealloc(self.STATS_REGS)
            # ---------------- statistics warps: rstd and mask of the unit's positions from the ring stage ----------------
            # (row r of a K-major box is one contiguous BK*2-byte segment; the swizzle only permutes 16 B chunks
            # inside it, which sums do not care about).  The CTA's own 64 positions sit in slots 0.., the sibling's
            # in slots XNK..: lane r of the unit reads half (r // HALF) ^ rank_v
            sw = warp_idx - self.STATS_WARP0
            lane = tidx % 32
            rs = RowStats.of(self.row.reduction_order)
            r = sw * 32 + lane
            half = (r // HALF) ^ rank_v
            rh = r - (r // HALF) * HALF
            BK = self.BK
            x_full = storage.x_mbar.data_ptr()
            x_empty = x_full + self.stages
            sRow = cute.make_tensor(
                sX.iterator,
                cute.make_layout((2 * XNK, HALF, BK), stride=(HALF * BK, BK, 1)),
            )
            xr = cute.make_rmem_tensor(
                cute.make_layout((1, 1, BK), stride=(BK, BK, 1)), BFloat16
            )
            idx = Int32(0)
            ph = Int32(0)
            useq = Int32(0)
            anc = Float32(0.0)
            b = t_beg // nt_per_b
            n_t = t_beg - b * nt_per_b
            u = units
            while u > 0:
                rr = n_t * NP + r
                g = b * NNr + rr
                # unconditional mask load from a clamped row, converted and bounds-selected only after the k-loop,
                # so its latency overlaps the x sums
                mkb = ga.read("STATS", "mask", mMask[cutlass.min(rr, NNr - 1), b])
                s1, s2 = rs.zero()
                cute.arch.mbarrier_wait(x_full + idx, ph)
                # 2-CTA TMA only signals the leader's full barrier: forward to the peer
                forward_full_to_peer(x_full + idx, is_leader and sw == 0 and lane == 0)
                for k in cutlass.range(NK, unroll=1):
                    cute.autovec_copy(
                        cute.local_tile(
                            sRow, (1, 1, BK), (half * XNK + idx * NK + k, rh, 0)
                        ),
                        xr,
                    )
                    if k == 0:
                        anc = rs.anchor(xr)
                    s1, s2 = rs.accumulate(s1, s2, xr, anc)
                # order this lane's generic reads before the TMA refill (async proxy) of the stage
                release_after_generic_reads(x_empty, idx, lane)
                idx = idx + 1
                if idx == self.stages:
                    idx = Int32(0)
                    ph = ph ^ 1
                rsv = rs.finish(s1, s2, self.C, eps)
                mk = Float32(cutlass.select_(rr < NNr, mkb.to(Float32), Float32(0.0)))
                sb = useq % 2
                cute.arch.mbarrier_wait(stat_empty + sb, 1 - (useq // 2) % 2)
                sStat[sb, 0, r] = rsv * 0.5
                sStat[sb, 1, r] = mk
                if (
                    half == 0
                ):  # the CTA whose own ring half holds the position writes its rstd: one writer per word
                    if rr < NNr:
                        mRs[g] = ga.write("STATS", "rstd", rsv)
                cute.arch.mbarrier_arrive(stat_full + sb)
                useq = useq + 1
                u = u - 1
                n_t = n_t + 1
                if n_t == nt_per_b:
                    n_t = Int32(0)
                    b = b + 1
