# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: LicenseRef-NvidiaProprietary
#
# NVIDIA CORPORATION, its affiliates and licensors retain all intellectual
# property and proprietary rights in and to this material, related
# documentation and any modifications thereto. Any use, reproduction,
# disclosure or distribution of this material and related documentation
# without an express license agreement from NVIDIA CORPORATION or
# its affiliates is strictly prohibited.
"""RTX PRO 6000 v2 generalist TriMul inference for C/D = 384/256, on prebuilt cubins (BIO-1364).

KF campaign zmvtpws97x1hs3j45a0d5fdb7r, kernel 1a0798c93b, round 7. The export's host side
(``cpp/trimul_cutedsl/generation_inputs/kf_trimul_sm120_inference_gen_c384d256/kernel.py``: ``run()`` and every helper it
calls, VERBATIM) with its compile factories replaced by ``_Launch`` (one prebuilt image per
compile key, launched by ``FAMILY.launch`` with the same arguments in the same order). Scratch,
configuration choice, grid sizes and stream order are the export's. ``Family(..., sms=188)``
declines any other device.
"""

# The verbatim export code keeps its unused locals.
# ruff: noqa: F841

import torch

from ..aot_host import BoundedCache, Family, check_arity, param_kinds

FAMILY = Family("kf_trimul_sm120_inference_gen_c384d256", {(12, 0): "sm_120a"}, sms=188)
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


def _compile(key):
    """The export's ``_compile(key)``: the image of ``key``."""
    return _Launch(key)


# ---- verbatim from the export ----
_C, _D = 384, 256


_FUSE_MIN_ROWS = 40000


_K1_BM = 64


_K1_TAIL = 4


_K1_OCC3_MIN_N = 512


_K1_CFG = {0: (64, 2), 1: (64, 2), 2: (32, 3)}


def _k1_regime(N, fused):
    if not fused:
        return 0
    return 2 if N >= _K1_OCC3_MIN_N else 1


def _k1_key(N, has_bias, fused):
    reg = _k1_regime(N, fused)
    gather = N % 8 != 0 or (reg == 0 and has_bias)
    return ("k1", has_bias, reg, gather)


def _k3_key(N, has_bias, fused):
    if fused:
        return ("k3g", has_bias, N % 8 != 0)
    return ("k3", has_bias, N % 8 != 0 or has_bias)


_K3_BM = 64


_K3_TAIL = 3


_K3_PERS_MAX_RT = 256


_L2_KEEP = 100 << 20


_PIPE_CHUNKS = 4


_EVICT_FIRST = 0x12F0000000000000


_EVICT_LAST = 0x14F0000000000000


_TRI_EFF = (1.0, 1.05, 1.25, 1.2)


_TILE_EFF = {
    (128, 256, 32): _TRI_EFF[0],
    (256, 128, 32): _TRI_EFF[0],
    (128, 128, 32): _TRI_EFF[1],
    (128, 128, 64): _TRI_EFF[1],
    (128, 64, 64): _TRI_EFF[2],
    (64, 128, 32): _TRI_EFF[3],
}


_RAGGED_TILES = (
    ((192, 160, 32), 1.0),
    ((192, 96, 32), 1.1),
)


_RAGGED_GAIN = 0.9


def _tri_tile_pow2(L, N, outgoing, sms):
    if outgoing and N % 256 == 0 and N <= 512 and 4 * L * N * N >= 8 * _L2_KEEP:
        # k-major a/b streamed from DRAM (>= 800 MB): the wide tile's BK = 32 TMA boxes read
        # 64-byte row segments, BK = 64 boxes whole 128-byte lines (measured 1.4-2.6% faster
        # at B = 4 / 8, N = 512; 1% slower when a/b is only 256 MB)
        return (128, 128, 64)
    t128, t256, t64 = -(-N // 128), -(-N // 256), -(-N // 64)
    cands = []
    # the wide tile wherever it pads N no further than the 128-row tile (N = 767, 1023, ...)
    if -(-N // 256) * 256 == t128 * 128:
        cands.append(
            (
                L * t128 * t256,
                2.0 * _TRI_EFF[0],
                (128, 256, 32) if outgoing else (256, 128, 32),
            )
        )
    if outgoing:
        # k-major operands: BK = 32 boxes read 64-byte row segments, so BK = 64 square/half tiles
        cands.append((L * t128 * t128, 1.0 * _TRI_EFF[1], (128, 128, 64)))
        cands.append((L * t128 * t64, 0.5 * _TRI_EFF[2], (128, 64, 64)))
    else:
        cands.append((L * t128 * t128, 1.0 * _TRI_EFF[1], (128, 128, 32)))
        cands.append((L * t64 * t128, 0.5 * _TRI_EFF[3], (64, 128, 32)))
    best = None
    for tiles, unit, tile in cands:
        cost = -(-tiles // sms) * unit
        if best is None or cost < best[0] - 1e-9:
            best = (cost, tile)
    return best[1]


def _tile_cost(L, N, tile, eff, outgoing, sms):
    tm, tn, tk = tile
    tiles = L * -(-N // tm) * -(-N // tn)
    kpad = -(-N // tk) * tk
    if outgoing and tk == 32:
        eff *= 1.3
    return -(-tiles // sms) * (tm * tn / 16384.0) * eff * kpad


def _tri_tile(L, N, outgoing, sms):
    tile = _tri_tile_pow2(L, N, outgoing, sms)
    if N % 64 == 0 and N % 192 != 0:
        return tile
    best = _RAGGED_GAIN * _tile_cost(L, N, tile, _TILE_EFF[tile], outgoing, sms)
    for cand, eff in _RAGGED_TILES:
        c = _tile_cost(L, N, cand, eff, outgoing, sms)
        if c < best:
            best, tile = c, cand
    return tile


_OCC2_MAX_N = 255


_OCC2_TILES = ((128, 128, 32), (192, 96, 32))


def _occ2_tile(L, N, sms):
    best = None
    for tile in _OCC2_TILES:
        tm, tn, _ = tile
        tiles = L * -(-N // tm) * -(-N // tn)
        cost = -(-tiles // (2 * sms)) * tm * tn
        if best is None or cost < best[0]:
            best = (cost, tile)
    return best[1]


def _nsplit(row_tiles, nt, per_sm, pro, sms):
    """Column splits per row tile minimizing waves * (tiles per CTA + prologue)."""
    slots = sms * per_sm
    best, best_ns = None, 1
    for ns in range(1, nt + 1):
        tps = -(-nt // ns)
        ns_eff = -(-nt // tps)
        waves = -(-(row_tiles * ns_eff) // slots)
        cost = waves * (tps + pro)
        if best is None or cost < best - 1e-9:
            best, best_ns = cost, ns_eff
    return best_ns


def _pers_cost(row_tiles, nt, per_sm, pro, G, sms):
    U = row_tiles * nt
    worst = 0.0
    for c in range(G):
        u0, u1 = c * U // G, (c + 1) * U // G
        if u1 > u0:
            segs = (u1 - 1) // nt - u0 // nt + 1
            worst = max(worst, (u1 - u0) + pro * segs)
    return -(-G // (sms * per_sm)) * worst


def _grid(row_tiles, nt, per_sm, pro, sms):
    """Number of CTAs of the persistent unit-range grid.  G = row_tiles * ns reproduces a static
    (row tile, column split) grid; G = one or two waves of CTAs balances a short grid."""
    ns = _nsplit(row_tiles, nt, per_sm, pro, sms)
    slots = sms * per_sm
    tps = -(-nt // ns)
    ns = -(-nt // tps)
    waves = -(-(row_tiles * ns) // slots)
    old = waves * (tps + pro)
    if waves > 4 and ns == 1:
        return row_tiles
    best = None
    for G in (slots, 2 * slots):
        G = min(G, row_tiles * nt)
        c = _pers_cost(row_tiles, nt, per_sm, pro, G, sms)
        if best is None or c < best[0]:
            best = (c, G)
    fractional_waves = row_tiles * ns / slots
    if best[0] < 0.93 * old or 1.0 <= fractional_waves <= 3.0:
        return best[1]
    return row_tiles * ns


def _tail_split(row_tiles, nt, slots, frac20=7):
    """Keep full waves of one-row-tile CTAs and divide a final wave at most frac20/20 full.

    Returns (grid, full-wave CTA count); zero leaves the original scheduler unchanged.
    """
    w = row_tiles // slots
    rem = row_tiles - w * slots
    if w >= 1 and 0 < rem and 20 * rem <= frac20 * slots:
        return w * slots + min(slots, rem * nt), w * slots
    return row_tiles, 0


_PLAN_CACHE_MAX = 32


_plans = BoundedCache(_PLAN_CACHE_MAX)


def _host_plan(B, N, outgoing, has_bias, sms):
    key = (B, N, outgoing, has_bias, sms)
    p = _plans.get(key)
    if p is not None:
        return p
    Np = (N + 7) // 8 * 8
    gather = Np != N
    R = B * N * Np
    fused = R >= _FUSE_MIN_ROWS
    # K1: 64-row / 4-warp CTAs, two (three) per SM; 2D/(BN/2) pair tiles (+ C/BN gate tiles
    # when not fused)
    bn1, occ1 = _K1_CFG[_k1_regime(N, fused)]
    nt1 = (4 * _D) // bn1 + (0 if fused else -(-_C // bn1))
    rt1 = -(-R // _K1_BM)
    pro1 = (1.0 if rt1 <= sms * 2 else 2.0) * (64 // bn1)
    g1 = _grid(rt1, nt1, occ1, pro1, sms)
    n1 = 0
    hh1 = 0
    if g1 == rt1:
        # 64-column tiles: at most _K1_TAIL pieces per tile (each repeats the x prologue);
        # 32-column tiles (three CTAs per SM) keep one piece per column tile
        g1, n1 = _tail_split(rt1, min(nt1, _K1_TAIL) if bn1 == 64 else nt1, occ1 * sms)
        if rt1 > occ1 * sms:
            # one row tile per CTA over several waves: de-phase the CTA pairs (see ProjIn)
            if occ1 == 3:
                # three CTAs per SM: first-wave 1/3 and 2/3 tiles (see ProjIn)
                hh1 = -sms
                g1 += sms
            else:
                hh1 = sms - sms % 2
                g1 += hh1 // 2
    tile = _tri_tile(B * _D, N, outgoing, sms)
    rt3 = -(-R // _K3_BM)
    hh3 = 0
    n3 = 0
    if fused:
        nt3 = _C // 32
        g3 = _grid(rt3, nt3, 2, 4.0, sms)
        if rt3 <= _K3_PERS_MAX_RT:
            g3 = min(2 * sms, rt3 * nt3)
        if g3 == rt3 and rt3 > 2 * sms:
            hh3 = sms - sms % 2
            # one tile per CTA: a short final wave's tiles are split into _K3_TAIL column
            # pieces (each piece repeats the tile's staging/LayerNorm prologue, so the pieces
            # stay several output tiles wide); first-wave half tiles de-phase the CTA pairs
            g3, n3 = _tail_split(rt3, _K3_TAIL, 2 * sms, 3)
            if n3 == 0:
                # a longer final wave (15-35% full): halves
                g3, n3 = _tail_split(rt3, 2, 2 * sms)
            g3 = g3 + hh3 // 2
    else:
        nt3 = -(-_C // 32)
        g3 = _grid(rt3, nt3, 2, 1.0, sms)
    # L2 policies: a/b kept L2-resident when it fits whole; the product for as many channels as fit
    keep_ch = min(_D, (_L2_KEEP // (4 * R) // 32) * 32)
    keep_p = min(_D, _L2_KEEP // (2 * R))
    pol = (_EVICT_LAST, keep_ch, _EVICT_FIRST, keep_ch * B, _EVICT_LAST, keep_p * B)
    k1 = _k1_key(N, has_bias, fused)
    k2 = ("k2", outgoing, tile)
    k3 = _k3_key(N, has_bias, fused)
    keys = [k1, k2, k3]
    chunks = None
    if fused and B >= 2:
        # batch-chunked K1/K2 pipeline: the contraction of chunk c runs on half the SMs while
        # the projections of chunk c+1 use the other half (the small-N contraction is DRAM-bound
        # and loses little on half the SMs); the last chunk's contraction uses every SM
        nch = min(_PIPE_CHUNKS, max(2, B // 2))
        # the last chunk's contraction has nothing to overlap with: from N = 256 on (contraction
        # share >= 1/3 of the SMs) give it about half the batch elements of the others; below,
        # the contraction on a quarter of the SMs needs the full next chunk to hide behind
        bl = max(1, B // (2 * (nch - 1) + 1)) if N >= 256 else B // nch
        bounds = [c * (B - bl) // (nch - 1) for c in range(nch)] + [B]
        chunks = []
        for c in range(nch):
            b0, b1 = bounds[c], bounds[c + 1]
            Rc = (b1 - b0) * N * Np
            rtc = -(-Rc // _K1_BM)
            g1c = (
                _grid(
                    rtc, nt1, occ1, (1.0 if rtc <= sms * 2 else 2.0) * (64 // bn1), sms
                )
                if c == 0
                else rtc
            )
            n1c = 0
            if g1c == rtc:
                g1c, n1c = _tail_split(rtc, nt1, occ1 * sms)
            # the overlapped contraction gets about the SM share at which it stops being DRAM-bound
            # (its compute / traffic ratio is about N / 750 of the whole GPU), 1/6 to 1/2
            sms_c = (
                max(1, min(sms // 2, max(sms // 6, sms * N // 750)))
                if c < nch - 1
                else sms
            )
            kch_c = min(_D, (_L2_KEEP // (8 * Rc) // 32) * 32)
            if N <= _OCC2_MAX_N:
                k2c = ("k2", outgoing, _occ2_tile(_D * (b1 - b0), N, sms_c), 2)
            else:
                k2c = ("k2", outgoing, _tri_tile(_D * (b1 - b0), N, outgoing, sms_c))
            if c < nch - 1 and len(k2c) > 3 and k2c[2] == (128, 128, 32):
                # early square two-per-SM contractions: half the SM share leaves more of the
                # GPU to the overlapped projections (measured 1-2% at B = 8/16, N = 128-192)
                sms_c = max(1, sms_c // 2)
            if k2c not in keys:
                keys.append(k2c)
            chunks.append((b0, b1, g1c, k2c, sms_c, kch_c, n1c))
    p = dict(
        Np=Np,
        R=R,
        fused=fused,
        g1=g1,
        n1=n1,
        hh1=hh1,
        g3=g3,
        hh3=hh3,
        n3=n3,
        pol=pol,
        keys=tuple(keys),
        chunks=chunks,
    )
    _plans[key] = p
    return p


def compile_keys(B, N, C, D, outgoing, has_bias):
    """Fixed code configurations; runtime SM count affects scheduling only.

    Prebuild the five contraction tiles for this direction. Every tile is exercised by
    supplied workloads, and selecting among them never changes the reported code keys.
    """
    _check_shape(B, N, C, D)
    outgoing, has_bias = bool(outgoing), bool(has_bias)
    Np = (N + 7) // 8 * 8
    fused, gather = B * N * Np >= _FUSE_MIN_ROWS, Np != N
    tiles = (
        ((128, 256, 32), (128, 128, 64), (128, 64, 64))
        if outgoing
        else ((256, 128, 32), (128, 128, 32), (64, 128, 32))
    )
    tiles += ((192, 160, 32), (192, 96, 32))
    return (
        [_k1_key(N, has_bias, fused)]
        + [("k2", outgoing, tile) for tile in tiles]
        + [("k2", outgoing, tile, 2) for tile in _OCC2_TILES]
        + [_k3_key(N, has_bias, fused)]
    )


def _check_shape(B, N, C, D):
    if C != _C or D != _D:
        raise ValueError(f"trimul C384/D256 kernel: unsupported (C, D) = ({C}, {D})")
    if N < 128:
        raise ValueError(
            f"trimul C384/D256 kernel: N = {N} < 128 is not supported (route to a fallback)"
        )
    # x / mask / output (and the small-M gate) use 32-bit element offsets; a/b, the product and
    # the contraction's TMA views use 64-bit strides
    if B * N * N * max(C, 2 * D) >= 1 << 31:
        raise ValueError(
            f"trimul C384/D256 kernel: B * N^2 * max(C, 2D) = {B * N * N * max(C, 2 * D)} >= 2^31 "
            "is outside the supported range (32-bit element offsets)"
        )


_compiled_directions = set()


_sms_cache = {}


def _num_sms(device):
    idx = device.index if device.index is not None else torch.cuda.current_device()
    s = _sms_cache.get(idx)
    if s is None:
        s = torch.cuda.get_device_properties(idx).multi_processor_count
        _sms_cache[idx] = s
    return s


def _workspace(device, numel):
    """Per-call scratch from the PyTorch caching allocator on the current stream.

    Nothing is kept alive after the call: the block returns to the allocator when the caller's
    reference drops, stream-ordered after the kernels that use it, so concurrent calls on other
    streams never share it and a CUDA graph capture draws it from the graph's private pool.
    Memory stays bounded by the live calls, whatever the number of calls, graph captures,
    streams or shapes.  Contents are undefined (NaN-poisoned by the R4 check): every element any
    kernel reads is written earlier in the same call (K1 writes every a/b row of the padded row
    space, padded rows as zeros; the contraction writes every product row; the contraction's
    TMA views have the real N extents, so it never reads a padded a/b row).
    """
    return torch.empty((numel,), device=device, dtype=torch.bfloat16)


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
    _check_shape(B, N, C, D)
    outgoing = bool(outgoing)
    hb = bool(has_bias)
    eps = float(eps)
    device = x.device
    if outgoing not in _compiled_directions:
        for code_key in compile_keys(B, N, C, D, outgoing, hb):
            if code_key[0] == "k2":
                _compile(code_key)
        _compiled_directions.add(outgoing)
    p = _host_plan(B, N, outgoing, hb, _num_sms(device))
    k1, k2, k3 = p["keys"][:3]
    f1, tri, f3 = _compile(k1), _compile(k2), _compile(k3)
    Np, R, fused = p["Np"], p["R"], p["fused"]
    pol1, kch, pol_ab, kab, pol_p, kp = p["pol"]
    M = B * N * N

    # workspace in the padded row space m' = (b*N + i)*Np + k: a/b (channel-major [2D, R]), the
    # contraction product [D, R] and, when K3 does not recompute it, the output gate [R, C]
    DR = D * R
    ws = _workspace(device, 3 * DR + (0 if fused else R * C))
    ab = ws[: 2 * DR].view(2 * D, R)
    prod = ws[2 * DR : 3 * DR].view(D, R)
    gate = ws[: R * C].view(R, C) if fused else ws[3 * DR : 3 * DR + R * C].view(R, C)
    x2 = x.view(M, C)
    m1 = mask.view(M)
    out2 = output.view(M, C)
    L, NNp = D * B, N * Np
    kst = (Np, 1, NNp) if outgoing else (1, Np, NNp)
    tri_a = ws.as_strided((N, N, L), kst, 0)
    tri_b = ws.as_strided((N, N, L), kst, DR)
    prod_tri = ws.as_strided((N, Np, L), (Np, 1, NNp), 2 * DR)

    chunks = p["chunks"]
    if chunks is None:
        f1(
            x2,
            norm_in_weight,
            norm_in_bias,
            p_in_weight,
            g_in_weight,
            g_out_weight,
            p_in_bias,
            g_in_bias,
            g_out_bias,
            m1,
            ab,
            gate,
            eps,
            p["g1"],
            pol1,
            kch,
            R,
            N,
            Np,
            1,
            p["n1"],
            p["hh1"],
        )
        tri(
            tri_a,
            tri_b,
            prod_tri,
            _num_sms(device),
            pol_ab,
            pol_p,
            kab,
            kp,
            B,
            0,
            B,
            D * B,
        )
    else:
        NN = N * N
        for ci, (b0, b1, g1c, k2c, sms_c, kch_c, n1c) in enumerate(chunks):
            r0, r1 = b0 * NNp, b1 * NNp
            f1(
                x2[b0 * NN : b1 * NN],
                norm_in_weight,
                norm_in_bias,
                p_in_weight,
                g_in_weight,
                g_out_weight,
                p_in_bias,
                g_in_bias,
                g_out_bias,
                m1[b0 * NN : b1 * NN],
                ab[:, r0:r1],
                gate[r0:r1],
                eps,
                g1c,
                pol1,
                kch_c,
                r1 - r0,
                N,
                Np,
                1 if ci == 0 else 2,
                n1c,
                0,
            )
            _compile(k2c)(
                tri_a,
                tri_b,
                prod_tri,
                sms_c,
                pol_ab,
                pol_p,
                kch_c * B,
                kp,
                B,
                b0,
                b1 - b0,
                D * (b1 - b0),
            )
    if fused:
        f3(
            prod,
            x2,
            norm_out_weight,
            norm_out_bias,
            norm_in_weight,
            norm_in_bias,
            p_out_weight,
            p_out_bias,
            g_out_weight,
            g_out_bias,
            out2,
            eps,
            p["g3"],
            R,
            N,
            Np,
            p["hh3"],
            p["n3"],
        )
    else:
        f3(
            prod,
            norm_out_weight,
            norm_out_bias,
            p_out_weight,
            p_out_bias,
            gate,
            out2,
            eps,
            p["g3"],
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
    "kf_trimul_sm120_inference_gen_c384d256_k1_0_0_0_sm120a": "ttttttttttttfiliiiiiii",
    "kf_trimul_sm120_inference_gen_c384d256_k1_0_0_1_sm120a": "ttttttttttttfiliiiiiii",
    "kf_trimul_sm120_inference_gen_c384d256_k1_0_1_0_sm120a": "ttttttttttttfiliiiiiii",
    "kf_trimul_sm120_inference_gen_c384d256_k1_0_1_1_sm120a": "ttttttttttttfiliiiiiii",
    "kf_trimul_sm120_inference_gen_c384d256_k1_0_2_0_sm120a": "ttttttttttttfiliiiiiii",
    "kf_trimul_sm120_inference_gen_c384d256_k1_0_2_1_sm120a": "ttttttttttttfiliiiiiii",
    "kf_trimul_sm120_inference_gen_c384d256_k1_1_0_1_sm120a": "ttttttttttttfiliiiiiii",
    "kf_trimul_sm120_inference_gen_c384d256_k1_1_1_0_sm120a": "ttttttttttttfiliiiiiii",
    "kf_trimul_sm120_inference_gen_c384d256_k1_1_1_1_sm120a": "ttttttttttttfiliiiiiii",
    "kf_trimul_sm120_inference_gen_c384d256_k1_1_2_0_sm120a": "ttttttttttttfiliiiiiii",
    "kf_trimul_sm120_inference_gen_c384d256_k1_1_2_1_sm120a": "ttttttttttttfiliiiiiii",
    "kf_trimul_sm120_inference_gen_c384d256_k2_0_128x128x32_2_sm120a": "tttilliiiiii",
    "kf_trimul_sm120_inference_gen_c384d256_k2_0_128x128x32_sm120a": "tttilliiiiii",
    "kf_trimul_sm120_inference_gen_c384d256_k2_0_192x160x32_sm120a": "tttilliiiiii",
    "kf_trimul_sm120_inference_gen_c384d256_k2_0_192x96x32_2_sm120a": "tttilliiiiii",
    "kf_trimul_sm120_inference_gen_c384d256_k2_0_192x96x32_sm120a": "tttilliiiiii",
    "kf_trimul_sm120_inference_gen_c384d256_k2_0_256x128x32_sm120a": "tttilliiiiii",
    "kf_trimul_sm120_inference_gen_c384d256_k2_0_64x128x32_sm120a": "tttilliiiiii",
    "kf_trimul_sm120_inference_gen_c384d256_k2_1_128x128x32_2_sm120a": "tttilliiiiii",
    "kf_trimul_sm120_inference_gen_c384d256_k2_1_128x128x64_sm120a": "tttilliiiiii",
    "kf_trimul_sm120_inference_gen_c384d256_k2_1_128x256x32_sm120a": "tttilliiiiii",
    "kf_trimul_sm120_inference_gen_c384d256_k2_1_128x64x64_sm120a": "tttilliiiiii",
    "kf_trimul_sm120_inference_gen_c384d256_k2_1_192x160x32_sm120a": "tttilliiiiii",
    "kf_trimul_sm120_inference_gen_c384d256_k2_1_192x96x32_2_sm120a": "tttilliiiiii",
    "kf_trimul_sm120_inference_gen_c384d256_k2_1_192x96x32_sm120a": "tttilliiiiii",
    "kf_trimul_sm120_inference_gen_c384d256_k3_0_0_sm120a": "tttttttfiiii",
    "kf_trimul_sm120_inference_gen_c384d256_k3_0_1_sm120a": "tttttttfiiii",
    "kf_trimul_sm120_inference_gen_c384d256_k3_1_1_sm120a": "tttttttfiiii",
    "kf_trimul_sm120_inference_gen_c384d256_k3g_0_0_sm120a": "tttttttttttfiiiiii",
    "kf_trimul_sm120_inference_gen_c384d256_k3g_0_1_sm120a": "tttttttttttfiiiiii",
    "kf_trimul_sm120_inference_gen_c384d256_k3g_1_0_sm120a": "tttttttttttfiiiiii",
    "kf_trimul_sm120_inference_gen_c384d256_k3g_1_1_sm120a": "tttttttttttfiiiiii",
}
