# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: LicenseRef-NvidiaProprietary
#
# NVIDIA CORPORATION, its affiliates and licensors retain all intellectual
# property and proprietary rights in and to this material, related
# documentation and any modifications thereto. Any use, reproduction,
# disclosure or distribution of this material and related documentation
# without an express license agreement from NVIDIA CORPORATION or
# its affiliates is strictly prohibited.
"""RTX PRO 6000 v2 generalist TriMul inference for C/D = 384/384, on prebuilt cubins (BIO-1364).

KF campaign e8kxksy9q93qh9045qz1rp05gc, kernel fdd77484a7, round 8. The export's host side
(``cpp/trimul_cutedsl/generation_inputs/kf_trimul_sm120_inference_gen_c384d384/kernel.py``: ``run()`` and every helper it
calls, VERBATIM) with its compile factories replaced by ``_Launch`` (one prebuilt image per
compile key, launched by ``FAMILY.launch`` with the same arguments in the same order). Scratch,
configuration choice, grid sizes and stream order are the export's. ``Family(..., sms=188)``
declines any other device.
"""

import functools

import torch

from ..aot_host import Family, check_arity, param_kinds

FAMILY = Family("kf_trimul_sm120_inference_gen_c384d384", {(12, 0): "sm_120a"}, sms=188)
_ARCH = "sm_120a"


def available(device=None) -> bool:
    return FAMILY.available(device)


def _family(tensor):
    """The image set for the tensor's device."""
    return FAMILY


class _Launch:
    """The export's compiled callable for one image: its positional call mapped onto
    FAMILY.launch by the image's parameter kinds (t tensor, f f32, i i32, b bool, l i64; from
    the generated manifest)."""

    def __init__(self, key):
        self.key = tuple(key)

    def __call__(self, *args):
        tensors = [a for a in args if isinstance(a, torch.Tensor)]
        family = _family(tensors[0])
        kinds = param_kinds(_PARAMS, family, self.key, _ARCH)
        check_arity(self.key, args, kinds)
        lists = {"t": [], "f": [], "i": [], "l": []}
        for kind, value in zip(kinds, args):
            if kind == "t":
                lists["t"].append(value)
            elif kind == "f":
                lists["f"].append(float(value))
            elif kind == "l":
                lists["l"].append(int(value))
            else:  # i32 and bool
                lists["i"].append(int(value))
        family.launch(
            self.key,
            family.device(lists["t"][0])[0],
            lists["t"],
            f32=lists["f"],
            i32=lists["i"],
            i64=lists["l"],
        )


def _get_proj_in(C, D, hb, gather, pdl=False):
    """The export's ``_get_proj_in``: the image of ``_k1_key(...)``."""
    return _Launch(_k1_key(C, D, hb, gather, pdl))


def _get_tri(N, outgoing):
    """The export's ``_get_tri``: the image of ``_tri_key(N, outgoing)``."""
    return _Launch(_tri_key(N, outgoing))


def _get_proj_out(C, D, hb, gather, dyn=False):
    """The export's ``_get_proj_out``: the image of ``_k3_key(...)``."""
    return _Launch(_k3_key(C, D, hb, gather, dyn))


# ---- verbatim from the export ----
_C_CLASS = 384


_D_CLASS = 384


_MIN_N = 128


_I32_LIMIT = 1 << 31


_K1_CFG = (64, 2, 64, 128, 64, 4, 1)


_K3_BM = 64


_K3_BN = 64


_FUSED = True


_K3_WS = True


def _k1_key(C, D, hb, gather, pdl=False):
    # pdl: the K1 launches after the first of a per-batch-element K1/K2 sequence are
    # programmatic dependent launches of the preceding contraction (see _grouped)
    if pdl:
        return ("in", C, D, bool(hb), bool(gather), "pdl")
    return ("in", C, D, bool(hb), bool(gather))


_GROUP_FIT_BYTES = 100 << 20


_GROUP_AB_BYTES = 450 << 20


_GROUP_MIN_BYTES = 48 << 20


_GROUP_TARGET_BYTES = 100 << 20


def _group_size(nb, N, Np, D):
    """Batch elements per K1 launch of grouped mode (0: not grouped).  When the chunk's a/b
    planes (4 D R bytes) exceed the L2 budget, K1 runs over groups of G batch elements and the
    contraction runs per element of the group, reading a/b from L2 instead of DRAM (one K3
    still covers the whole chunk).  Closed form of N and B."""
    one = 4 * D * N * Np
    if nb <= 1 or nb * one <= _GROUP_FIT_BYTES or one > _GROUP_AB_BYTES:
        return 0
    G = 1 if one >= _GROUP_MIN_BYTES else _GROUP_TARGET_BYTES // one
    # two parity a/b buffers of G elements each must fit the chunk's a/b region
    G = min(G, nb // 2)
    if G < 1 or G * one < _GROUP_MIN_BYTES:
        return 0
    return G


def _grouped(nb, N, Np, D):
    return _group_size(nb, N, Np, D) > 0


def _k3_key(C, D, hb, gather, dyn=False):
    # dyn: two-phase ProjOutGS with dynamic whole-row-tile claims (large R); else the
    # warp-specialized ProjOutWS
    return ("out", C, D, bool(hb), bool(gather), bool(dyn))


_K3_DYN_ROWS = 196608


_WS_LOOK_ROWS = 98304


def _ws_look(R):
    return 1 if R < _WS_LOOK_ROWS else 2


def _k3_dyn(R):
    """Output-kernel variant (closed form of the chunk's padded row count R)."""
    return R >= _K3_DYN_ROWS


def _tri_tile(N, outgoing):
    """Contraction tile by N regime (closed form, no SM count): 128 x 64 tiles for short N
    (more CTAs per wave, little ragged-edge waste), square 128 x 128 tiles for mid N and the
    wide 256 x 128 / 128 x 256 tiles (half the operand traffic per MMA) for long N.  K-major
    (outgoing) operands use BK = 64 boxes where the tile allows (whole 128-byte lines)."""
    if N < 240:
        # Two fixed configurations selected by their padded MMA volume (closed form of N):
        # the internal output-row stride and each tile's K padding are included; inputs and
        # outputs keep the real N.  No exact-N/B lookup.
        npad = (N + 7) // 8 * 8
        cost128 = (
            ((N + 127) // 128 * 128) * ((npad + 63) // 64 * 64) * ((N + 63) // 64 * 64)
        )
        cost96 = (
            ((N + 95) // 96 * 96) * ((npad + 95) // 96 * 96) * ((N + 31) // 32 * 32)
        )
        return (96, 96, 32) if cost96 < cost128 else (128, 64, 64)
    if outgoing:
        # K-major operands: the wide tile's BK = 32 boxes read 64-byte row segments, which
        # stream a/b from DRAM slower; measured 9-13% slower at N = 512 (B = 4, 8)
        return (128, 128, 64) if N < 640 else (128, 256, 32)
    return (128, 128, 32) if N < 480 else (256, 128, 32)


def _tri_key(N, outgoing):
    tile = _tri_tile(N, outgoing)
    # the 96 x 96 tile runs two CTAs per SM
    return ("tri", bool(outgoing), tile, 2 if tile == (96, 96, 32) else 1)


def _check(N, C, D):
    if C != _C_CLASS or D != _D_CLASS:
        raise ValueError(
            f"trimul C={_C_CLASS}/D={_D_CLASS} kernel called with C={C}, D={D}"
        )
    if N < _MIN_N:
        raise ValueError(f"trimul kernel requires N >= {_MIN_N} (got N={N})")
    Np = (N + 7) // 8 * 8
    if N * Np * max(C, D) >= _I32_LIMIT:
        raise ValueError(
            f"trimul kernel: one batch element (N={N}) exceeds 2^31 elements per buffer"
        )
    return Np


def compile_keys(B, N, C, D, outgoing, has_bias):
    """Compile keys a call with these arguments compiles (host only: no GPU, no compile)."""
    Np = _check(N, C, D)
    gather = Np != N
    kb = min(B, (_I32_LIMIT - 1) // (N * Np * max(C, D)))
    chunks = [min(kb, B - b0) for b0 in range(0, B, kb)]
    keys = [_k1_key(C, D, has_bias, gather)]
    if any(_grouped(nb, N, Np, D) for nb in chunks):
        keys.append(_k1_key(C, D, has_bias, gather, True))
    keys.append(_tri_key(N, outgoing))
    for nb in chunks:
        k3 = _k3_key(C, D, has_bias, gather, _k3_dyn(nb * N * Np))
        if k3 not in keys:
            keys.append(k3)
    return keys


@functools.lru_cache(maxsize=None)
def _device_info(index):
    p = torch.cuda.get_device_properties(index)
    return int(p.multi_processor_count), int(getattr(p, "L2_cache_size", 0))


@functools.lru_cache(maxsize=1024)
def _nsplit(row_tiles, nt, slots, prologue_tiles):
    """Split the column tiles of a row tile over `ns` CTAs, minimizing
    waves * (tiles per CTA + prologue cost); the prologue is repeated per split."""
    best, best_ns = None, 1
    for ns in range(1, nt + 1):
        tps = -(-nt // ns)
        ns_eff = -(-nt // tps)
        waves = -(-(row_tiles * ns_eff) // slots)
        cost = waves * (tps + prologue_tiles)
        if best is None or cost < best - 1e-9:
            best, best_ns = cost, ns_eff
    return best_ns


def _split_cost(row_tiles, nt, slots, pro, ns):
    """Cost (tile units x waves) of the static grid: ns column splits per row tile."""
    tps = -(-nt // ns)
    waves = -(-(row_tiles * (-(-nt // tps))) // slots)
    return waves * (tps + pro)


@functools.lru_cache(maxsize=1024)
def _pers_cost(row_tiles, nt, slots, pro, G):
    """Cost of G persistent CTAs owning balanced contiguous (row, column) unit ranges: every
    row tile a CTA touches repeats the prologue."""
    U = row_tiles * nt
    worst = 0.0
    for c in range(G):
        u0, u1 = c * U // G, (c + 1) * U // G
        if u1 > u0:
            segs = (u1 - 1) // nt - u0 // nt + 1
            worst = max(worst, (u1 - u0) + pro * segs)
    return -(-G // slots) * worst


_PERS_GAIN = 0.93


_PERS_MAX_WAVES = 4


_PERS_FORCE_WAVES = 3.0


def _grid(rows, BM, nt, slots, pro):
    """(pers flag, nsplit, grid size) for K1 / K3: column splits of a static grid, or balanced
    persistent unit ranges when the wave-quantization model gains >= 7% (or the grid is
    1-3 partial waves deep)."""
    row_tiles = -(-rows // BM)
    if row_tiles > slots:
        # deep grid: staggered head parts, whole row tiles in order, head remainders last (see
        # ProjIn.kernel; measured ahead of balanced persistent ranges and of uniform column
        # splits, which repeat the prologue for every row tile)
        return 2 + slots, 1, row_tiles + slots
    ns = _nsplit(row_tiles, nt, slots, pro)
    old = _split_cost(row_tiles, nt, slots, pro, ns)
    tps = -(-nt // ns)
    waves = -(-(row_tiles * (-(-nt // tps))) // slots)
    fractional_waves = row_tiles * (-(-nt // tps)) / slots
    if not (waves > _PERS_MAX_WAVES and ns == 1):
        best = None
        for G in (slots, 2 * slots):
            G = min(G, row_tiles * nt)
            c = _pers_cost(row_tiles, nt, slots, pro, G)
            if best is None or c < best[0]:
                best = (c, G)
        if best[0] < _PERS_GAIN * old or 1.0 <= fractional_waves <= _PERS_FORCE_WAVES:
            return 1, best[1], best[1]
    return 0, ns, row_tiles * ns


_EVICT_NORMAL = 0x1000000000000000


_EVICT_FIRST = 0x12F0000000000000


_EVICT_LAST = 0x14F0000000000000


_K2_DISCARD = True


_plans = {}


_PLANS_MAX = 256


def _plan(kb, N, C, D, hb, outgoing, sms, l2, k3=True):
    """Per-shape launch plan (compiled kernels + run-time grid arguments; no data).  k3=False:
    K1 / K2 part only (the per-batch-element plan of grouped mode compiles no output kernel)."""
    key = (kb, N, C, D, hb, outgoing, sms, l2, k3)
    p = _plans.get(key)
    if p is None:
        Np = (N + 7) // 8 * 8
        gather = Np != N
        R = kb * N * Np  # rows of the padded row space
        slots1 = (2 if _K1_CFG[1] else 1) * sms  # K1 CTAs per wave
        slots = 2 * sms  # K3: two 64-row CTAs per SM
        BM1 = _K1_CFG[2]
        nt1 = (4 * D) // _K1_CFG[0] + (0 if _FUSED else -(-C // _K1_CFG[0]))
        rt1 = -(-R // BM1)
        pro1 = 1.0 if rt1 <= slots1 else 2.0
        g1 = _grid(R, BM1, nt1, slots1, pro1)
        if _FUSED:
            # persistent unit ranges, at most one CTA per gate-scratch slot
            dyn3 = _k3_dyn(R)
            if dyn3:
                # dynamic row-tile claims: at most one CTA per row tile / scratch slot
                G3 = min(slots, -(-R // _K3_BM))
            else:
                units3 = -(-R // _K3_BM) * -(-C // _K3_BN)
                G3 = min(sms if _K3_WS else slots, units3)
            g3 = (1, G3, G3)
        else:
            g3 = _grid(R, _K3_BM, -(-C // _K3_BN), slots, 1.0)
        # Intermediates up to ~78% of L2 stay L2-resident between producer and consumer: a/b
        # is stored evict_last only when it fits whole (the contraction demotes it as it reads
        # it), the product for as many leading channels as fit.
        keep = l2 * 25 // 32 if l2 > 0 else 0
        # a/b: whole buffer when it fits, else the leading channels of up to half of L2
        # (the contraction consumes channel batches in order and demotes them as it reads)
        keep_ch = D if 4 * D * R <= keep else 0
        keep_p = min(D, keep // (2 * R))
        # a/b up to 4.5x the keep budget: the last ~keep bytes K1 wrote are still in L2 when the
        # contraction starts; loading every plane evict_first keeps that tail resident until the
        # contraction reaches it (measured 1-4% at N = 320 / 383 / 384).  From 2.5x the product
        # stores also stream through evict_first, so they do not displace the tail either
        # (measured +2% at N = 512; neutral to -1% below 2.5x).  Several times L2 (short planes,
        # small tail fraction) loses it: B = 16, N = 160 -4%.
        ab_bytes = 4 * D * R
        kab = D * kb if ab_bytes <= keep * 9 // 2 else keep_ch * kb
        pol_c, kpc = _EVICT_LAST, keep_p * kb
        if keep * 5 // 2 < ab_bytes <= keep * 9 // 2:
            pol_c, kpc = _EVICT_FIRST, D * kb
        p = (
            _get_proj_in(C, D, hb, gather),
            g1,
            _get_tri(N, outgoing),
            _get_proj_out(C, D, hb, gather, dyn3) if k3 else None,
            g3,
            Np,
            R,
            (
                _EVICT_LAST,
                keep_ch,
                _EVICT_FIRST,
                kab,
                pol_c,
                kpc,
                # contractions whose a/b planes are 2/3 .. 2.5x the keep budget discard each
                # consumed a/b plane from L2 (see Sm120GemmKernel's discard warp)
                1 if _K2_DISCARD and keep * 2 // 3 <= ab_bytes <= keep * 5 // 2 else 0,
            ),
            dyn3,
        )
        if len(_plans) >= _PLANS_MAX:
            _plans.clear()
        _plans[key] = p
    return p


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
    B, N, _, C = x.shape
    D = p_out_weight.shape[1]
    Np = _check(N, C, D)
    gather = Np != N
    hb = bool(has_bias)
    outgoing = bool(outgoing)
    eps = float(eps)
    device = x.device
    sms, l2 = _device_info(device.index if device.index is not None else 0)

    # batch chunk: the padded row space of one chunk keeps every buffer's per-chunk element
    # count (rows x max(C, D)) below 2^31; every valid call (B N^2 max(C, 2D) < 2^31) is one chunk
    kb = min(B, (_I32_LIMIT - 1) // (N * Np * max(C, D)))
    nchunk = -(-B // kb)
    R_max = kb * N * Np
    DR_max = D * R_max
    # fused: per-CTA gate scratch (64 rows per CTA, at most 2 CTAs per SM) after the planes
    scr_rows = 2 * sms * _K3_BM
    ws = torch.empty(
        (3 * DR_max + (scr_rows * C if _FUSED else R_max * C),),
        device=device,
        dtype=torch.bfloat16,
    )
    # per-call counters, no fill kernel: ctrs[0:2] are the dynamic output kernel's claim counters
    # (zeroed by every K1 launch, incremented by the output kernel only after its grid-dependency
    # wait), ctrs[8:8 + D] the contraction's per-batch discard counters (zeroed by the first K1 of
    # each chunk; every contraction launch leaves the counters it used at zero)
    ctrs = torch.empty((8 + D,), device=device, dtype=torch.int32)
    ctr = ctrs[:8]
    ctr2 = ctrs[8:]

    x2 = x.view(B * N * N, C)
    m1 = mask.view(B * N * N)
    out2 = output.view(B * N * N, C)
    for c in range(nchunk):
        b0 = c * kb
        nb = min(kb, B - b0)
        f1, g1, tri, f3, g3, _, R, pols, dyn3 = _plan(
            nb, N, C, D, hb, outgoing, sms, l2
        )
        pol1, kch, pol_ab, kab, pol_p, kp, _ = pols
        DR = D * R
        # scratch (padded row space m' = (b*N + i)*Np + k): a/b channel-major [2D, R], the
        # contraction product [D, R] and the output gate [R, C]
        ab = ws[: 2 * DR].view(2 * D, R)
        prod = ws[2 * DR : 3 * DR].view(D, R)
        if _FUSED:
            # K1 never touches the gate placeholder of the fused path
            gate = ws[: R * C].view(R, C)
            scratch = ws[3 * DR_max : 3 * DR_max + scr_rows * C].view(scr_rows, C)
        else:
            gate = ws[3 * DR : 3 * DR + R * C].view(R, C)
        L, NNp = D * nb, N * Np
        kst = (Np, 1, NNp) if outgoing else (1, Np, NNp)
        tri_a = ws.as_strided((N, N, L), kst, 0)
        tri_b = ws.as_strided((N, N, L), kst, DR)
        prod_tri = ws.as_strided((N, Np, L), (Np, 1, NNp), 2 * DR)
        r0, r1 = b0 * N * N, (b0 + nb) * N * N
        xc, mc, oc = x2[r0:r1], m1[r0:r1], out2[r0:r1]
        G = _group_size(nb, N, Np, D)
        # x is streamed once per kernel: when the chunk's a/b planes exceed the L2 keep budget
        # (or a grouped K1 overlaps the previous contraction) K1 loads it evict_first, so it does
        # not displace the a/b rows the contraction finds in L2
        xpol = _EVICT_FIRST if (G or 4 * D * R > l2 * 25 // 32) else _EVICT_NORMAL
        if G:
            # K1 per group of G batch elements, then K2 per element of the group: the group's
            # a/b planes are read back by the contraction from L2.  Groups alternate between two
            # parity a/b buffers: each later K1 is a programmatic dependent launch of the previous
            # contraction that computes and stores while that contraction drains (it writes the
            # other buffer) and waits for it only at its exit; every grouped contraction waits for
            # its producer before triggering the next launch, so K1(g+1) starts only after K1(g)
            # and hence everything before K1(g) completed (the buffer it overwrites is idle).
            f1b = _get_proj_in(C, D, hb, gather, True)
            NN = N * N
            RG = G * NNp  # padded rows of one parity buffer
            # two-CTA/SM contraction tile: cap its persistent grid at 3/4 of the SMs so the next
            # K1's CTAs co-reside with it (the one-CTA/SM tiles leave no room: full grid)
            sms_g = sms
            if _tri_key(N, outgoing)[3] == 2:
                sms_g = max(1, sms * 3 // 4)
            for b0g in range(0, nb, G):
                gs = min(G, nb - b0g)
                f1a, g1g, _, _, _, _, Rg, pols_g, _ = _plan(
                    gs, N, C, D, hb, outgoing, sms, l2, k3=False
                )
                pol1g, kchg, pol_abg, kabg, pol_pg, kpg, discg = pols_g
                base = ((b0g // G) % 2) * 2 * D * RG
                ab_g = ws[base : base + 2 * D * Rg].view(2 * D, Rg)
                gate_g = ws[: Rg * C].view(Rg, C)
                (f1a if b0g == 0 else f1b)(
                    xc[b0g * NN : (b0g + gs) * NN],
                    norm_in_weight,
                    norm_in_bias,
                    p_in_weight,
                    g_in_weight,
                    g_out_weight,
                    p_in_bias,
                    g_in_bias,
                    g_out_bias,
                    mc[b0g * NN : (b0g + gs) * NN],
                    ab_g,
                    gate_g,
                    ctrs,
                    eps,
                    g1g[1],
                    g1g[0],
                    g1g[2],
                    pol1g,
                    kchg,
                    Rg,
                    N,
                    Np,
                    xpol,
                )
                # element j of the group: a/b plane d at base + d * Rg + j * N * Np
                gst = (kst[0], kst[1], Rg)
                for j in range(gs):
                    b = b0g + j
                    tri_a_g = ws.as_strided((N, N, D), gst, base + j * NNp)
                    tri_b_g = ws.as_strided((N, N, D), gst, base + D * Rg + j * NNp)
                    prod_g = ws.as_strided((N, Np, D), (Np, 1, R), 2 * DR + b * NNp)
                    # only the last element's product is kept L2-resident (for K3); the earlier
                    # ones stream through evict_first so they do not displace the next group's
                    # a/b planes before its contraction reads them
                    last = b == nb - 1
                    tri(
                        tri_a_g,
                        tri_b_g,
                        prod_g,
                        sms_g,
                        pol_abg,
                        pol_pg if last else _EVICT_FIRST,
                        D,
                        kpg if last else D,
                        1,
                        ctr2,
                        # single-element groups only (measured: the discards' L2 traffic loses
                        # 1-4% at B = 8, N = 192 and in the two-element groups of B = 16, N = 160)
                        discg if gs == 1 else 0,
                        NNp,
                        Rg,
                    )
        else:
            f1(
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
                ctrs,
                eps,
                g1[1],
                g1[0],
                g1[2],
                pol1,
                kch,
                R,
                N,
                Np,
                xpol,
            )
            tri(
                tri_a,
                tri_b,
                prod_tri,
                sms,
                pol_ab,
                pol_p,
                kab,
                kp,
                0,
                ctr2,
                0,
                NNp,
                NNp,
            )
        if _FUSED and _K3_WS and not dyn3:
            f3(
                prod,
                xc,
                mc,
                norm_in_weight,
                norm_in_bias,
                g_out_weight,
                g_out_bias,
                norm_out_weight,
                norm_out_bias,
                p_out_weight,
                p_out_bias,
                oc,
                eps,
                g3[1],
                R,
                N,
                Np,
                _ws_look(R),
            )
        elif _FUSED:
            f3(
                prod,
                xc,
                mc,
                norm_in_weight,
                norm_in_bias,
                g_out_weight,
                g_out_bias,
                norm_out_weight,
                norm_out_bias,
                p_out_weight,
                p_out_bias,
                scratch,
                oc,
                ctr,
                eps,
                g3[1],
                R,
                N,
                Np,
                1 if G else 0,
            )
        else:
            f3(
                prod,
                norm_out_weight,
                norm_out_bias,
                p_out_weight,
                p_out_bias,
                gate,
                oc,
                eps,
                g3[1],
                g3[0],
                g3[2],
                R,
                N,
                Np,
            )


# ---- end of verbatim code ----


def image_keys(B, N, C, D, has_bias, outgoing) -> list:
    """Every image one call launches (the cubin host contract; tests check coverage): the
    export's own ``compile_keys``."""
    return [
        tuple(key) for key in compile_keys(B, N, C, D, bool(outgoing), bool(has_bias))
    ]


# Parameter kinds of every image (from the generated manifests): t tensor, f f32, i i32,
# b bool, l i64.
_PARAMS = {
    "kf_trimul_sm120_inference_gen_c384d384_in_384_384_0_0_pdl_sm120a": "tttttttttttttfiiiliiiil",
    "kf_trimul_sm120_inference_gen_c384d384_in_384_384_0_0_sm120a": "tttttttttttttfiiiliiiil",
    "kf_trimul_sm120_inference_gen_c384d384_in_384_384_0_1_pdl_sm120a": "tttttttttttttfiiiliiiil",
    "kf_trimul_sm120_inference_gen_c384d384_in_384_384_0_1_sm120a": "tttttttttttttfiiiliiiil",
    "kf_trimul_sm120_inference_gen_c384d384_in_384_384_1_0_pdl_sm120a": "tttttttttttttfiiiliiiil",
    "kf_trimul_sm120_inference_gen_c384d384_in_384_384_1_0_sm120a": "tttttttttttttfiiiliiiil",
    "kf_trimul_sm120_inference_gen_c384d384_in_384_384_1_1_pdl_sm120a": "tttttttttttttfiiiliiiil",
    "kf_trimul_sm120_inference_gen_c384d384_in_384_384_1_1_sm120a": "tttttttttttttfiiiliiiil",
    "kf_trimul_sm120_inference_gen_c384d384_out_384_384_0_0_0_sm120a": "ttttttttttttfiiiii",
    "kf_trimul_sm120_inference_gen_c384d384_out_384_384_0_0_1_sm120a": "ttttttttttttttfiiiii",
    "kf_trimul_sm120_inference_gen_c384d384_out_384_384_0_1_0_sm120a": "ttttttttttttfiiiii",
    "kf_trimul_sm120_inference_gen_c384d384_out_384_384_0_1_1_sm120a": "ttttttttttttttfiiiii",
    "kf_trimul_sm120_inference_gen_c384d384_out_384_384_1_0_0_sm120a": "ttttttttttttfiiiii",
    "kf_trimul_sm120_inference_gen_c384d384_out_384_384_1_0_1_sm120a": "ttttttttttttttfiiiii",
    "kf_trimul_sm120_inference_gen_c384d384_out_384_384_1_1_0_sm120a": "ttttttttttttfiiiii",
    "kf_trimul_sm120_inference_gen_c384d384_out_384_384_1_1_1_sm120a": "ttttttttttttttfiiiii",
    "kf_trimul_sm120_inference_gen_c384d384_tri_0_128x128x32_1_sm120a": "tttilliiitiii",
    "kf_trimul_sm120_inference_gen_c384d384_tri_0_128x64x64_1_sm120a": "tttilliiitiii",
    "kf_trimul_sm120_inference_gen_c384d384_tri_0_256x128x32_1_sm120a": "tttilliiitiii",
    "kf_trimul_sm120_inference_gen_c384d384_tri_0_96x96x32_2_sm120a": "tttilliiitiii",
    "kf_trimul_sm120_inference_gen_c384d384_tri_1_128x128x64_1_sm120a": "tttilliiitiii",
    "kf_trimul_sm120_inference_gen_c384d384_tri_1_128x256x32_1_sm120a": "tttilliiitiii",
    "kf_trimul_sm120_inference_gen_c384d384_tri_1_128x64x64_1_sm120a": "tttilliiitiii",
    "kf_trimul_sm120_inference_gen_c384d384_tri_1_96x96x32_2_sm120a": "tttilliiitiii",
}
