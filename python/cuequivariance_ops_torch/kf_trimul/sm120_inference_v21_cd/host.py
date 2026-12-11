# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: LicenseRef-NvidiaProprietary
#
# NVIDIA CORPORATION, its affiliates and licensors retain all intellectual
# property and proprietary rights in and to this material, related
# documentation and any modifications thereto. Any use, reproduction,
# disclosure or distribution of this material and related documentation
# without an express license agreement from NVIDIA CORPORATION or
# its affiliates is strictly prohibited.
"""KF TriMul sm120 inference C = D sub-slot v21_cd (campaign 3te3weym8n1nv81dpt9t68bnjr, kernel c97e01df35, round 10) on prebuilt cubins.

The export's ``run()`` (``cpp/trimul_cutedsl/generation_inputs/kf_trimul_sm120_inference_v21_cd/kernel.py``)
with every compiled callable replaced by ``FAMILY.launch``: K1 (``_get_proj_in``), the
contraction K2 (``_get_tri``), K3 (``_get_proj_out_gate`` / ``_get_proj_out``) and the
single-launch ``FusedSmall`` path (``_small_plan``). The planning code below (cost models,
L2 policies, batch chunking, ``_plan``) is the export's, verbatim, except that

- each compile factory returns its image key (the export's own ``_cache`` key; ``"small"`` +
  the ``_small_plans`` key for ``FusedSmall``) instead of a compiled callable, and
- ``TRIMUL_*`` environment variables are not read: the images were generated with the
  export's defaults (``generate.py`` clears them), so ``_default`` returns the default.

The SM count (188, RTX PRO 6000 Blackwell Server) is baked into the images (persistent grids,
``FusedSmall``'s co-resident grid (not reached by this sub-slot's cells), the contraction's grid cap)
and into the cost models; ``Family(..., sms=188)`` declines any other device.
"""

import functools

import torch

from ..aot_host import Family

FAMILY = Family("kf_trimul_sm120_inference_v21_cd", {(12, 0): "sm_120a"}, sms=188)


def available(device=None) -> bool:
    return FAMILY.available(device)


def _default(name, value):
    """The export's ``os.environ.get(name, value)``: images carry the defaults."""
    return value


# --- the export's compile factories, as image keys (kernel.py _get_proj_in, _get_proj_out_gate,
# _get_proj_out, _get_tri, _get_tiny: the same cache keys)
def _get_proj_in(C, D, hb, fused, cfg, pdl, pers=False, gather=False):
    return ("in", C, D, hb, fused, cfg, pdl, pers, gather)


def _get_proj_out_gate(C, D, hb, pers=False, BM=64, gather=False, xf=None, tm=False):
    return ("outg", C, D, hb, pers, BM, gather, xf, tm)


def _get_proj_out(C, D, hb, pers=False, gather=False, tm=False):
    return ("out", C, D, hb, pers, gather, tm)


def _get_tri(outgoing, tile, occ=1, tm=False):
    return ("tri", bool(outgoing), tile, occ, tm)


def _get_tiny(C, D, hb, outgoing):
    return ("tiny", C, D, hb, outgoing)


# --- verbatim from kernel.py (_k1_cfg, constants, cost models, _plan, _chunk_batches, _small_plan)


def _k1_cfg(C, M):
    """(BN, min_blocks, BM, BKX, BKW, S, MT) for K1.  Small M (fewer than two 128-row tiles per
    SM) with C == 256: 64-row / 4-warp CTAs with 32+32-channel tiles and no column split."""
    if C == 256 and _SMALLM_CFG and M < _SMALLM_MAX_M:
        return (64, 2, 64, 32, 64, 4, 1)
    if C == 384 and 2048 <= M < 8192:
        return (64, 2, 64, 128, 128, 2, 1)
    if C == 384 and M >= _BIG_M:
        # many waves: one 128-row / 8-warp CTA per SM halves the per-row L2 weight stream
        # (every row tile re-reads the whole 4D x C weight block) at the cost of 2-CTA overlap
        return (_bn1(C), None, 128, _bkx1(C), 64, 4, 1)
    return (_bn1(C), _minb1(C), _bm1(C), _bkx1(C), _bkw1(C), _s1(C), _mt1(C))


_NUM_SMS = 188
# column-split prologue cost (in tile units) of the C >= 384 K1 CTAs (x load + LN over C)
_PRO1_BIG = float(_default("TRIMUL_PRO1_BIG", "2.0"))
_SMALLM_CFG = _default("TRIMUL_SMALLM", "1") == "1"
_SMALLM_MAX_M = int(_default("TRIMUL_SMALLM_MAX_M", str(1 << 20)))


# Prologue cost (x/prod staging + LayerNorm) in units of one column tile for the column-split
# model.  Measured: short tiles (C <= 256) -> ~4 tiles; the 6-8 k-step tiles of C >= 384 -> ~1.
def _pro1(c, row_tiles, per_sm):
    """K1 prologue cost in tile units for the split model.  C >= 384: splitting a multi-wave
    grid duplicates the x load + LN over C (measured ~2 tiles); within one wave the extra
    CTAs fill otherwise idle SMs."""
    if c <= 256:
        return 4.0
    return 1.0 if row_tiles <= _NUM_SMS * per_sm else _PRO1_BIG


_PRO3 = 4.0


_TRI_WIDE_MIN_N = int(_default("TRIMUL_TRI_WIDE_MIN_N", "512"))


_TRI_EFF = tuple(
    float(v) for v in _default("TRIMUL_TRI_EFF", "1.0,1.05,1.25,1.2,1.6").split(",")
)
_TRI_BK = int(_default("TRIMUL_TRI_BK", "32"))


def _tri_tile_pow2(L, N, outgoing, B=1):
    """Triangle-GEMM tile by a wave-quantization model: cost = waves x tile area / efficiency
    for wide (128x256, BK=32), square (128x128), half (128x64, 64x128) and quarter (64x64)
    tiles over L batches.  The 64-row tiles cut the ragged-edge waste of small N and of N just
    above a multiple of 128 (model and constants adopted from campaign candidate 6fb082b1f3)."""
    if outgoing and N == 512 and B >= 4:
        # K-major operands of N = 512 rows sit 1 KB apart; the wide tile's BK=32 TMA boxes read
        # them as 64-byte segments, which streams a/b from DRAM ~20% slower than the M-major
        # incoming boxes.  BK=64 boxes read whole 128-byte lines.
        return (128, 128, 64)
    t128, t256, t64 = -(-N // 128), -(-N // 256), -(-N // 64)
    cands = []
    if N % 256 == 0:
        cands.append(
            (
                L * t128 * t256,
                2.0 * _TRI_EFF[0],
                (128, 256, 32) if outgoing else (256, 128, 32),
            )
        )
    if outgoing:
        # k-major operands: BK = 32 boxes read 64-byte row segments (measured 6-9% slower at
        # ragged N), so only the BK = 64 square / half tiles
        cands.append((L * t128 * t128, 1.0 * _TRI_EFF[1], (128, 128, 64)))
        cands.append((L * t128 * t64, 0.5 * _TRI_EFF[2], (128, 64, 64)))
        if N <= 64:
            cands.append((L * t64 * t64, 0.25 * _TRI_EFF[4], (64, 64, 64)))
    else:
        # BK = 32 square tiles fit five TMA stages (BK = 64 fits only two: exposed latency)
        cands.append((L * t128 * t128, 1.0 * _TRI_EFF[1], (128, 128, _TRI_BK)))
        cands.append((L * t128 * t64, 0.5 * _TRI_EFF[2], (128, 64, 64)))
        cands.append((L * t64 * t128, 0.5 * _TRI_EFF[3], (64, 128, 32)))
        cands.append((L * t64 * t64, 0.25 * _TRI_EFF[4], (64, 64, 64)))
    best = None
    for tiles, unit, tile in cands:
        cost = -(-tiles // _NUM_SMS) * unit
        if best is None or cost < best[0] - 1e-9:
            best = (cost, tile)
    return best[1]


# Area-normalized efficiency of the power-of-two tiles (the constants of the model above).
_TILE_EFF = {
    (128, 256, 32): _TRI_EFF[0],
    (256, 128, 32): _TRI_EFF[0],
    (128, 128, 32): _TRI_EFF[1],
    (128, 128, 64): _TRI_EFF[1],
    (128, 64, 64): _TRI_EFF[2],
    (64, 128, 32): _TRI_EFF[3],
    (64, 64, 64): _TRI_EFF[4],
}
# Ragged-N tiles (M a multiple of 64 and N of 32 for the 4x2 MMA-warp layout, BK = 32).  At N just
# above a multiple of 64/128 the power-of-two tiles zero-pad up to 3-4x the work (N = 130 ran
# 2304-24576 64-wide tiles); these cover N with less padding and fewer, larger tiles, so each a/b
# row block is streamed from L2 fewer times.
# (tile, efficiency, max N): the 96-wide tiles only where one of them spans N (measured 1-5%
# faster at N = 80 / 96); at N = 257 their 15 small tiles per batch lost 3-5%.
_RAGGED_TILES = (
    ((192, 160, 32), 1.0, 1 << 30),
    ((128, 224, 32), 1.1, 1 << 30),
    ((192, 96, 32), 1.1, 1 << 30),
    ((128, 96, 32), 1.1, 96),
    ((64, 96, 32), 1.25, 96),
)
_RAGGED_GAIN = float(_default("TRIMUL_RAGGED_GAIN", "0.9"))


def _tile_cost(L, N, tile, eff, outgoing):
    """Wave-quantized cost: waves x tile area x padded K x efficiency.  BK = 32 k-major boxes
    read 64-byte row segments: measured 2% end-to-end losses at Baker N = 200 / 257 outgoing,
    so those tiles must beat the BK = 64 ones by a wide margin."""
    tm, tn, tk = tile
    tiles = L * -(-N // tm) * -(-N // tn)
    kpad = -(-N // tk) * tk
    if outgoing and tk == 32:
        eff *= 1.3
    return -(-tiles // _NUM_SMS) * (tm * tn / 16384.0) * eff * kpad


def _tri_tile(L, N, outgoing, B=1):
    tile = _tri_tile_pow2(L, N, outgoing, B)
    if N % 64 == 0 or tile not in _TILE_EFF:
        return tile
    best = _RAGGED_GAIN * _tile_cost(L, N, tile, _TILE_EFF[tile], outgoing)
    for cand, eff, max_n in _RAGGED_TILES:
        if N > max_n:
            continue
        c = _tile_cost(L, N, cand, eff, outgoing)
        if c < best:
            best, tile = c, cand
    return tile


_TRI_OCC2 = _default("TRIMUL_TRI_OCC2", "1") == "1"
_TRI_OCC2_MAX_ROUNDS = int(_default("TRIMUL_TRI_OCC2_MAX_ROUNDS", "3"))
# measured: -2.7% end to end at Baker N = 64 (two K = 64 tile rounds become one); neutral to
# +2% at N = 128 / 256, where the contraction is not bound by its serial tile rounds
_TRI_OCC2_MAX_N = int(_default("TRIMUL_TRI_OCC2_MAX_N", "64"))


def _tri_cfg(L, N, outgoing, B=1):
    """(tile, CTAs per SM).  The 1-CTA/SM kernel (8 MMA warps) runs its tiles in serial rounds;
    when that grid is 2-3 rounds deep, every round is mostly TMA latency + epilogue, so two
    4-MMA-warp CTAs per SM (BK = 32 tiles, three 12 KB stages each) overlap them instead."""
    if N <= 48:
        return ((32, 32, 32) if N <= 32 else (64, 64, 32)), 2
    tile = _tri_tile(L, N, outgoing, B)
    if N > _TRI_OCC2_MAX_N:
        return tile, 1
    tiles = L * -(-N // tile[0]) * -(-N // tile[1])
    if not _TRI_OCC2 or tiles <= _NUM_SMS or tiles > _TRI_OCC2_MAX_ROUNDS * _NUM_SMS:
        return tile, 1
    tm, tn = tile[0], tile[1]
    if tm * tn > 128 * 64:
        tm, tn = (128, 64) if outgoing else (64, 128)
    return (tm, tn, 32), 2


def _bn(k):
    """Column-tile width: 32 keeps registers low (2 CTAs/SM for K <= 256, no spills at 512)."""
    return 32 if 64 <= k <= 256 or k == 512 else 64


def _bm3(d):
    """K3 row tile: 64 rows (4 warps, 2 CTAs/SM) for D = 512 where A takes 128 registers, and
    for D = 256 / 384 (small-M Baker / C = 256 and the C = D = 384 class): twice the row tiles
    reach every SM (128 rows left 60 of 188 SMs idle at N = 64) and halve each CTA's product
    prologue (D = 384: 0.7-1.8% faster at N = 64 ... 512 than one 128-row CTA per SM)."""
    if d in (256, 384):
        return 64
    return 64 if d == 512 and _default("TRIMUL_BM3", "64") == "64" else 128


def _minb3(d):
    # The non-fused D=256 output projection is the small Baker path.  Two 128-thread CTAs
    # per SM still leave each thread the full 255-register budget (two 256-thread CTAs
    # capped it at 128 and spilled the normalization/gate fragments).
    return 2 if _bm3(d) == 64 else _minb(d)


def _bn1(c):
    """K1 column-tile width (C = 512 can afford 64 with its 64-row, 2-CTA/SM configuration)."""
    if c == 512 and _default("TRIMUL_BN512", "64") == "64":
        return 64
    return _bn(c)


def _bkw3(d):
    """Non-fused K3 weight k-step: 64 (D = 512: with 64-wide column tiles still 32 MMAs per
    warp between CTA barriers)."""
    return 64


def _bn3(d):
    """Non-fused K3 column tile: 64 for D = 512 (half the per-tile epilogues of 32-wide tiles;
    measured 2-5% faster end to end than 32 x 128-deep steps once LN params and the output
    bias come from smem)."""
    return 64 if d == 512 else _bn(d)


def _minb(k):
    return 2 if 64 <= k <= 256 else None


# row count from which K1 / K3 use 128-row CTAs for the C = 384 widths
_BIG_M = int(_default("TRIMUL_BIG_M", str(1 << 40)))


def _bm1(c):
    """K1 row-tile: 64 rows (4 warps) for C >= 384 so two 255-register CTAs share an SM and
    one CTA's prologue/epilogue overlaps the other's MMAs."""
    return 64 if c >= 384 else 128


def _bkx1(c):
    if c == 384:
        # Three wide input chunks replace twelve narrow chunks; two staging
        # buffers fit beneath the existing weight/epilogue shared allocation.
        return 128
    return 32 if c >= 128 else 64


def _mt1(c):
    """m16 tiles per warp in K1: 2 (32 rows/warp: 4 MMAs per B ldmatrix) for 64 <= C <= 256."""
    return 2 if 64 <= c <= 256 else 1


def _s1(c):
    """K1 weight stages: 4 for the 64-row C >= 384 CTAs and the 32-row-per-warp configs."""
    return 4 if _bm1(c) == 64 or _mt1(c) == 2 else None


def _bkw1(c):
    return 64


def _minb1(c):
    return 2 if c >= 384 else _minb(c)


# fused K3 stages + normalizes x before its grid-dependency wait up to this many rows (the
# contraction is short there and leaves SMs free for the early-launched K3 CTAs)
_XF_MAX_ROWS = int(_default("TRIMUL_XF_MAX_ROWS", str(1 << 16)))
_K3_PERS_MAX_RT = int(_default("TRIMUL_K3_PERS_MAX_RT", "256"))
# Fusion thresholds re-measured against the 64-row / 2-CTA non-fused D = 256 K3: below them the
# two-operand K3 prologue (x + product staging and two LayerNorms per row tile) costs more than
# the gate round trip.  Baker: 5% faster at M = 16384 / 17680, 2-3% at 32768, even at 40000.
_FUSE640_MIN_M = int(_default("TRIMUL_FUSE640_MIN_M", "34000"))
# C = D = 256: 5-6% faster non-fused at M = 4096 ... 16384 (measured before the x-first K3)
_FUSE512_MIN_M = int(_default("TRIMUL_FUSE512_MIN_M", "32768"))
# C = D = 64: non-fused 7-9% faster at M = 4096 (N = 64), fused 5-11% faster from M = 10192.
# C = D = 128 stays fused (5-11% faster at M = 4096 / 10192); C = D = 32 gains only 3-4% non-fused
# while its ratio_vs_native rises from 0.93 to 1.02 with biases (the extra gate rounding).
_FUSE128_MIN_M = int(_default("TRIMUL_FUSE128_MIN_M", "6144"))


def _fused_gate(C, D, M):
    """K3 recomputes LN(x) and the output-gate GEMM (no gate round trip through DRAM, and K1
    skips the C x C gate GEMM).  Always for C + D <= 512; for C + D = 640 only once M is
    large enough to amortize the heavier two-operand K3 prologue; at small M the C = D = 64 / 256
    classes run faster with the gate GEMM spread over K1's column-split grid."""
    if C == D == 256 and M < _FUSE512_MIN_M:
        return False
    if C == D == 64 and M < _FUSE128_MIN_M:
        return False
    return C + D <= 512 or (C + D <= 640 and M >= _FUSE640_MIN_M)


# fused K3 weight ring for the C = 256 / Baker widths: (BK, stages).  (128, 2) halves the CTA
# barriers; (64, 4) keeps three half-size stages in flight in the same 32 KB of smem.
_K3_RING = tuple(int(v) for v in _default("TRIMUL_K3_RING", "128,2").split(","))


def _k3_ring(C, D):
    if C == D == 256 or (C == 384 and D == 256):
        return _K3_RING
    return (64, 3)


def _s3g(C, D):
    return _k3_ring(C, D)[1]


def _bm3g(C, D, M=0):
    """Wider row tiles where two 128-row fused-K3 CTAs still fit per SM, and for Baker at many
    waves (one 128-row CTA per SM halves the per-row L2 weight stream)."""
    return 128 if C + D <= 128 or (C == 384 and D == 256 and M >= _BIG_M) else 64


def _k1_tiles(C, D, fused):
    return (4 * D) // _bn1(C) + (0 if fused else -(-C // _bn1(C)))


@functools.lru_cache(maxsize=None)
def _nsplit(row_tiles, nt, per_sm, prologue_tiles):
    """Split the column tiles of a row tile over `ns` CTAs, minimizing
    waves * (tiles per CTA + prologue cost); the prologue is repeated per split."""
    slots = _NUM_SMS * per_sm
    best, best_ns = None, 1
    for ns in range(1, nt + 1):
        tps = -(-nt // ns)
        ns_eff = -(-nt // tps)
        waves = -(-(row_tiles * ns_eff) // slots)
        cost = waves * (tps + prologue_tiles)
        if best is None or cost < best - 1e-9:
            best, best_ns = cost, ns_eff
    return best_ns


_PERS = _default("TRIMUL_PERS", "1") == "1"
_PERS_GAIN = float(_default("TRIMUL_PERS_GAIN", "0.93"))
_PERS_MAX_WAVES = int(_default("TRIMUL_PERS_MAX_WAVES", "4"))
_PERS_FORCE_WAVES = float(_default("TRIMUL_PERS_FORCE_WAVES", "3.0"))


def _split_cost(row_tiles, nt, per_sm, pro, ns):
    """Cost (tile units x waves) of the static grid: ns column splits per row tile."""
    tps = -(-nt // ns)
    waves = -(-(row_tiles * (-(-nt // tps))) // (_NUM_SMS * per_sm))
    return waves * (tps + pro)


@functools.lru_cache(maxsize=None)
def _pers_cost(row_tiles, nt, per_sm, pro, G):
    """Cost of G persistent CTAs owning balanced contiguous (row, column) unit ranges: every
    row tile a CTA touches repeats the prologue."""
    U = row_tiles * nt
    worst = 0.0
    for c in range(G):
        u0, u1 = c * U // G, (c + 1) * U // G
        if u1 > u0:
            segs = (u1 - 1) // nt - u0 // nt + 1
            worst = max(worst, (u1 - u0) + pro * segs)
    return -(-G // (_NUM_SMS * per_sm)) * worst


def _choose_grid(row_tiles, nt, per_sm, pro, ns, C=256):
    """(persistent?, grid arg): persistent unit ranges when the model gains >= 7% (measured:
    5-8% wins at 0.81-0.92 modeled ratios, 3% losses at 0.93 and for the memory-bound C = 64)."""
    if C < 128:
        return False, ns
    old = _split_cost(row_tiles, nt, per_sm, pro, ns)
    slots = _NUM_SMS * per_sm
    tps = -(-nt // ns)
    waves = -(-(row_tiles * (-(-nt // tps))) // slots)
    fractional_waves = row_tiles * (-(-nt // tps)) / slots
    # many-wave unsplit grids: the hardware block scheduler already absorbs the tail (measured
    # a 3% loss for 5.4 waves); static ranges pay off for few waves or column-split grids
    if not _PERS or (waves > _PERS_MAX_WAVES and ns == 1):
        return False, ns
    best = None
    for G in (slots, 2 * slots):
        G = min(G, row_tiles * nt)
        c = _pers_cost(row_tiles, nt, per_sm, pro, G)
        if best is None or c < best[0]:
            best = (c, G)
    if best[0] < _PERS_GAIN * old:
        return True, best[1]
    # Few-wave Baker/RFD4 grids leave a partial last wave that balanced ranges remove.
    if C == 384 and 1.0 <= fractional_waves <= _PERS_FORCE_WAVES:
        return True, best[1]
    return False, ns


_plans = {}
# C == D: the contraction writes the product into the output buffer ([row tile][d][64 rows]),
# which the fused output kernel overwrites in place (no separate product workspace)
_ALIAS = _default("TRIMUL_ALIAS", "1") == "1"
# Measured: 1-3% faster from 2^18 rows (C = 128 N = 512 ... 1024, C = 256 N >= 512), 1-3% slower
# at C = 128 N = 384 and C = 256 B = 4 N = 128; the non-fused C = 512 output kernel gains from N = 256
_ALIAS_NF = _default("TRIMUL_ALIAS_NF", "1") == "1"
_ALIAS_MIN_ROWS = int(_default("TRIMUL_ALIAS_MIN_ROWS", str(1 << 18)))
# L2 eviction-priority policies (createpolicy.fractional encodings, fraction 1.0)
_EVICT_NORMAL = 0x1000000000000000
_EVICT_FIRST = 0x12F0000000000000
_EVICT_LAST = 0x14F0000000000000
# intermediates up to this size are kept L2-resident between producer and consumer kernels
# (116 MB of the 128 MB L2: C = 128, N = 640, B = 1 then keeps 55% of its a/b channels, measured
# 3.7% faster; neutral within noise on 23 other C = 128 / 256 / 512 workloads)
_L2_KEEP = int(_default("TRIMUL_L2_KEEP", str(116 << 20)))


# a/b larger than the keep budget: keep a leading channel range when at least this fraction fits
_AB_KEEP_MIN_FRAC = float(_default("TRIMUL_AB_KEEP_MIN_FRAC", "0.55"))


def _policies(B, M, D, cute_tri, C=None):
    """L2 eviction policies: (K1 a/b store policy, channels kept, K2 a/b load policy, batches
    kept, K2 product store policy, batches kept).  a/b (4DM bytes) is written evict_last when it
    fits whole; for C <= 256 a leading channel range is kept when at least 55% of it fits
    (measured +3-9% where the contraction is DRAM-bound: C = 128 at N = 512, C = 256 at
    N = 384 or B = 2, N = 256; neutral below half, -1% at C = 512 whose contraction is
    compute-bound).  The contraction demotes the lines it consumes.  The product is kept for as
    many leading channels as fit, so K3 reads that fraction from L2."""
    if not cute_tri:
        return _EVICT_NORMAL, 0, _EVICT_NORMAL, 0, _EVICT_NORMAL, 0
    keep_ch = D if 4 * D * M <= _L2_KEEP else 0
    if (
        keep_ch == 0
        and C is not None
        and C <= 256
        and _L2_KEEP >= _AB_KEEP_MIN_FRAC * 4 * D * M
    ):
        keep_ch = min(D, _L2_KEEP // (4 * M))
    keep_p = min(D, _L2_KEEP // (2 * M))
    return (_EVICT_LAST, keep_ch, _EVICT_FIRST, keep_ch * B, _EVICT_LAST, keep_p * B)


# K1 is the first launch of a call: PDL would let its CTAs start inside the previous call's
# output kernel (spinning at the grid-dependency wait), stretching this call's latency.
_K1_PDL = _default("TRIMUL_K1_PDL", "0") == "1"


def _plan(B, N, C, D, hb, outgoing, chunked=False):
    """Per-shape launch plan: compiled kernels + grid split factors (no data is cached)."""
    key = (B, N, C, D, hb, outgoing, chunked)
    p = _plans.get(key)
    if p is None:
        Np = max((N + 7) // 8 * 8, ((128 + B * N - 1) // (B * N) + 7) // 8 * 8)
        gather = Np != N
        R = B * N * Np  # rows of the (padded) row space
        fused = _fused_gate(C, D, R)
        cfg1 = _k1_cfg(C, R)
        BN1, minb1, BM1 = cfg1[0], cfg1[1], cfg1[2]
        nt1 = (4 * D) // BN1 + (0 if fused else -(-C // BN1))
        per1 = 2 if minb1 else 1
        rt1 = -(-R // BM1)
        ns1 = (
            1
            if BM1 == 64 and C == 256
            else _nsplit(rt1, nt1, per1, _pro1(C, rt1, per1))
        )
        big = True
        pers1, ns1 = _choose_grid(rt1, nt1, per1, _pro1(C, rt1, per1), ns1, C)
        # These 256 row tiles land just outside the generic model's persistence threshold;
        # one full two-CTA/SM wave measured materially faster for this exact shape.
        if B == 1 and N == 128 and C == 256 and D == 256:
            pers1, ns1 = True, 2 * _NUM_SMS
        f1 = _get_proj_in(C, D, hb, fused, cfg1, _K1_PDL and big, pers1, gather)
        tcfg = _tri_cfg(B * D, N, outgoing, B)
        alias = False
        if fused:
            bm3g = _bm3g(C, D, R)
            per3 = 2 if bm3g == 64 or C + D <= 128 else 1
            rt3 = -(-R // bm3g)
            ns3 = _nsplit(rt3, C // 32, per3, _PRO3)
            pers3, ns3 = _choose_grid(rt3, C // 32, per3, _PRO3, ns3, C)
            # Likewise, balance the shallow 512-row fused-output tail over one CTA wave.
            if B == 2 and N == 128 and C == 256 and D == 256:
                pers3, ns3 = True, per3 * _NUM_SMS
            # Baker at 0.7-1.4 waves of 64-row CTAs: balanced unit ranges over every slot
            if C == 384 and D == 256 and rt3 <= _K3_PERS_MAX_RT:
                pers3, ns3 = True, min(per3 * _NUM_SMS, rt3 * (C // 32))
            xf = True if C + D <= 512 and R <= _XF_MAX_ROWS else None
            # product aliased into the output buffer: every row tile is owned by one CTA
            alias = (
                _ALIAS
                and C == D
                and bm3g == 64
                and not pers3
                and ns3 == 1
                and not gather
                and N % 64 == 0
                and N % tcfg[0][1] == 0
                and R >= _ALIAS_MIN_ROWS
            )
            f3 = _get_proj_out_gate(C, D, hb, pers3, bm3g, gather, xf, alias)
        else:
            rt3, nt3, per3 = -(-R // _bm3(D)), -(-C // _bn3(D)), 2 if _minb3(D) else 1
            ns3 = _nsplit(rt3, nt3, per3, 1.0)
            pers3, ns3 = _choose_grid(rt3, nt3, per3, 1.0, ns3, C)
            alias = (
                _ALIAS_NF
                and C == D
                and _bm3(D) == 64
                and not pers3
                and ns3 == 1
                and not gather
                and N % 64 == 0
                and N % tcfg[0][1] == 0
            )
            f3 = _get_proj_out(C, D, hb, pers3, gather, alias)
        # chunks after the first: K1 with PDL, so its input-only prologue (x staging + LayerNorm)
        # overlaps the previous chunk's output kernel; it waits before its first a/b store
        f1p = (
            _get_proj_in(C, D, hb, fused, cfg1, True, pers1, gather)
            if chunked
            else None
        )
        tri = _get_tri(outgoing, *tcfg, alias)
        p = (
            (fused, f1, ns1, tri, f3, ns3, Np, R)
            + _policies(B, R, D, big, C)
            + (f1p, alias)
        )
        _plans[key] = p
    return p


# Batch chunking: the batch elements are independent, so a problem whose a/b + product
# intermediates exceed L2 runs as consecutive chunks of kb batch elements that reuse one
# workspace.  Each chunk's intermediates then stay L2-resident between producer and consumer
# (the contraction reads a/b and the output kernel reads the product from L2, and the next chunk
# overwrites the dead lines in L2 instead of streaming them through DRAM).
_CHUNK_BUDGET = int(_default("TRIMUL_CHUNK_BUDGET", str(80 << 20)))
_CHUNK_MIN_ROWS = int(_default("TRIMUL_CHUNK_MIN_ROWS", "32768"))
_CHUNK_MAX_PER_B = int(_default("TRIMUL_CHUNK_MAX_PER_B", str(112 << 20)))


def _chunk_batches(B, N, C, D):
    """Batch elements per chunk (B when chunking does not pay).  Only the memory-bound widths
    (C <= 128) chunk: the compute-bound ones lose more to the smaller per-chunk grids (measured
    +5-14% for Baker / C = 256) than they gain from L2-resident intermediates.  Chunk only when
    the whole a/b exceeds the L2-keep budget, into the fewest chunks whose a/b fits it, each
    chunk large enough to keep the grids efficient, with 16-byte aligned row offsets."""
    Np = (N + 7) // 8 * 8
    ab_b = 4 * D * N * Np  # bytes of a/b per batch element
    if (
        B > 1
        and C <= 128
        and _L2_KEEP < ab_b <= _L2_KEEP / _AB_KEEP_MIN_FRAC
        and N * Np >= _CHUNK_MIN_ROWS
        and (N * N) % 8 == 0
    ):
        # one batch element per chunk with a partially kept a/b (measured +9% at B = 4, N = 512)
        return 1
    if B > 1 and C == 256 and B * ab_b > _L2_KEEP / _AB_KEEP_MIN_FRAC:
        # C = 256: the largest power-of-two chunk whose a/b is >= 55% L2-resident, if it still
        # holds two or more batch elements (measured +2-4% at B = 4..16, N = 128 / 256;
        # single-element chunks lost 3% at N = 384 to their smaller grids)
        kb = B
        while kb > 1 and (B % kb or kb * ab_b > _L2_KEEP / _AB_KEEP_MIN_FRAC):
            kb //= 2
        if kb >= 2 and (kb * N * N) % 8 == 0:
            return kb
        return B
    if B == 1 or C > 128 or B * ab_b <= _L2_KEEP or ab_b > _L2_KEEP:
        return B
    kb = B
    while kb > 1 and (B % kb or kb * ab_b > _L2_KEEP):
        kb //= 2
    if (kb * N * N) % 8 or kb * N * Np < _CHUNK_MIN_ROWS:
        return B
    return kb


def _small_plan(B, N, C, D, hb, outgoing):
    """Single-launch path for the six launch-bound N=128, C=D<=128 workloads."""
    # N = 128 only: at N = 64 the PDL-chained three-kernel path is 20-45% faster
    if not (C == D and C <= 128 and B * N * N <= 16384 and N == 128):
        return None
    key = (B, N, C, D, hb, outgoing)
    return ("small",) + key


def _sync_buf(device):
    """FusedSmall's zero-initialized grid-barrier semaphore, allocated and zeroed per call.

    Each launch counts every CTA's arrivals on it (and the last CTA resets it), so a
    semaphore must never be shared by two launches that can overlap, and it must be
    zero when a launch starts. One cached semaphore per device broke both: launches on
    two streams interleaved arrivals on it (early barrier release, or a count left
    non-zero that hangs later launches); a first call during torch.compile
    mode="reduce-overhead" warm-up allocated it in the CUDA-graph pool and kept it
    alive ("tensors in the cudagraph pool not tracked as outputs"); a first call inside
    a manual torch.cuda.graph capture recorded the zero fill without running it. A
    per-call allocation from the current stream's caching allocator is stream-ordered,
    and under capture the zero fill is part of the graph, so every replay starts at 0.
    """
    return torch.zeros((1,), device=device, dtype=torch.int32)


# --- cubin host contract
def image_keys(B, N, C, D, has_bias, outgoing) -> list:
    """Every image one run() call launches (the export's dispatch: tiny, FusedSmall, or the
    chunked K1 / K2 / K3 plan)."""
    hb, og = bool(has_bias), bool(outgoing)
    if N <= 3:
        return [_get_tiny(C, D, hb, og)]
    fs = _small_plan(B, N, C, D, hb, og)
    if fs is not None:
        return [fs]
    kb = _chunk_batches(B, N, C, D)
    p = _plan(kb, N, C, D, hb, og, B // kb > 1)
    keys = {p[1], p[3], p[4]} | ({p[14]} if p[14] is not None else set())
    return sorted(keys, key=str)


@torch.no_grad()
def run(
    x,
    mask,
    norm_in_weight,
    norm_in_bias,
    p_in_weight,
    g_in_weight,
    norm_out_weight,
    norm_out_bias,
    p_out_weight,
    g_out_weight,
    p_in_bias,
    g_in_bias,
    p_out_bias,
    g_out_bias,
    outgoing,
    has_bias,
    eps,
    output,
):
    """The export's destination-passing ``run`` (registry export ABI)."""
    arch, _ = FAMILY.device(x)
    B, N, _, C = x.shape
    D = p_out_weight.shape[1]
    M = B * N * N
    eps = float(eps)
    if N <= 3:
        FAMILY.launch(
            _get_tiny(C, D, bool(has_bias), bool(outgoing)),
            arch,
            (
                x.view(B, N * N, C),
                mask.view(B, N * N),
                norm_in_weight,
                norm_in_bias,
                p_in_weight,
                g_in_weight,
                g_out_weight,
                p_in_bias,
                g_in_bias,
                g_out_bias,
                norm_out_weight,
                norm_out_bias,
                p_out_weight,
                p_out_bias,
                output.view(B, N * N, C),
            ),
            f32=(eps,),
            i32=(N,),
        )
        return
    fs = _small_plan(B, N, C, D, bool(has_bias), bool(outgoing))
    if fs is not None:
        DM, L, NN = D * M, D * B, N * N
        ws = torch.empty((3 * DM,), device=x.device, dtype=torch.bfloat16)
        st = (N, 1, NN) if outgoing else (1, N, NN)
        FAMILY.launch(
            fs,
            arch,
            (
                x.view(M, C),
                mask.view(M),
                norm_in_weight,
                norm_in_bias,
                p_in_weight,
                g_in_weight,
                g_out_weight,
                p_in_bias,
                g_in_bias,
                g_out_bias,
                norm_out_weight,
                norm_out_bias,
                p_out_weight,
                p_out_bias,
                ws[: 2 * DM].view(2 * D, M),
                ws[2 * DM :].view(D, M),
                output.view(M, C),
                ws.as_strided((N, N, L), st, 0),
                ws.as_strided((N, N, L), st, DM),
                ws.as_strided((N, N, L), (N, 1, NN), 2 * DM),
                _sync_buf(x.device),
            ),
            f32=(eps,),
        )
        return
    kb = _chunk_batches(B, N, C, D)
    nchunk = B // kb
    (
        fused,
        f1,
        ns1,
        tri,
        f3,
        ns3,
        Np,
        R,
        pol1,
        kch,
        pol_ab,
        kab,
        pol_p,
        kp,
        f1p,
        alias,
    ) = _plan(kb, N, C, D, bool(has_bias), bool(outgoing), nchunk > 1)

    # one workspace (per chunk of kb batch elements) in the padded row space
    # m' = (b*N + i)*Np + k (Np = N rounded up to 8; equal to N, i.e. the natural layout,
    # whenever N % 8 == 0): a/b (channel-major [2D, R]), the contraction product [D, R] (unless
    # aliased into the output rows) and, when K3 cannot recompute it, the output gate [R, C]
    DR = D * R
    ws = torch.empty(
        ((2 if alias else 3) * DR + (0 if fused else R * C),),
        device=x.device,
        dtype=torch.bfloat16,
    )
    ab = ws[: 2 * DR].view(2 * D, R)
    prod = None if alias else ws[2 * DR : 3 * DR].view(D, R)
    x2 = x.view(M, C)
    m1 = mask.view(M)
    out2 = output.view(M, C)
    # K1 never touches the gate placeholder of the fused path
    gate = (
        ws[: R * C].view(R, C) if fused else ws[(2 if alias else 3) * DR :].view(R, C)
    )
    L, NNp = D * kb, N * Np
    # Build every K2 metadata view before K1 so no Python work delays the PDL-linked launch.
    kst = (Np, 1, NNp) if outgoing else (1, Np, NNp)
    tri_a = ws.as_strided((N, N, L), kst, 0)
    tri_b = ws.as_strided((N, N, L), kst, DR)
    Mc = kb * N * N
    if alias:
        # chunk c's product occupies its own output rows (C == D, Np == N)
        prods = [out2[c * Mc : (c + 1) * Mc].view(D, R) for c in range(nchunk)]
        prod_tris = [p.view(-1).as_strided((N, N, L), (N, 1, NNp)) for p in prods]
    else:
        prod_tri = ws.as_strided((N, Np, L), (Np, 1, NNp), 2 * DR)
    for c in range(nchunk):
        if nchunk > 1:
            xc, mc, oc = (
                x2[c * Mc : (c + 1) * Mc],
                m1[c * Mc : (c + 1) * Mc],
                out2[c * Mc : (c + 1) * Mc],
            )
        else:
            xc, mc, oc = x2, m1, out2
        FAMILY.launch(
            f1 if c == 0 else f1p,
            arch,
            (
                xc,
                norm_in_weight,
                norm_in_bias,
                p_in_weight,
                g_in_weight,
                g_out_weight,
                p_in_bias,
                g_in_bias,
                g_out_bias,
                mc,
                ab,
                gate,
            ),
            f32=(eps,),
            i32=(ns1, kch, R, N, Np),
            i64=(pol1,),
        )
        if alias:
            prod, prod_tri = prods[c], prod_tris[c]
        FAMILY.launch(
            tri, arch, (tri_a, tri_b, prod_tri), i32=(kab, kp, D), i64=(pol_ab, pol_p)
        )
        if fused:
            FAMILY.launch(
                f3,
                arch,
                (
                    prod,
                    xc,
                    norm_out_weight,
                    norm_out_bias,
                    norm_in_weight,
                    norm_in_bias,
                    p_out_weight,
                    p_out_bias,
                    g_out_weight,
                    g_out_bias,
                    oc,
                ),
                f32=(eps,),
                i32=(ns3, R, N, Np),
            )
        else:
            FAMILY.launch(
                f3,
                arch,
                (
                    prod,
                    norm_out_weight,
                    norm_out_bias,
                    p_out_weight,
                    p_out_bias,
                    gate,
                    oc,
                ),
                f32=(eps,),
                i32=(ns3, R, N, Np),
            )
