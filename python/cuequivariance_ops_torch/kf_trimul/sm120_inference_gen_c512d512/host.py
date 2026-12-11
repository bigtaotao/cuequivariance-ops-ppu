# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: LicenseRef-NvidiaProprietary
#
# NVIDIA CORPORATION, its affiliates and licensors retain all intellectual
# property and proprietary rights in and to this material, related
# documentation and any modifications thereto. Any use, reproduction,
# disclosure or distribution of this material and related documentation
# without an express license agreement from NVIDIA CORPORATION or
# its affiliates is strictly prohibited.
"""RTX PRO 6000 v2 generalist TriMul inference for C/D = 512/512, on prebuilt cubins (BIO-1364).

KF campaign fmy7ds434h06s7bh2vpwxek1yr, kernel 18bcf533d1, round 8. The export's host side
(``cpp/trimul_cutedsl/generation_inputs/kf_trimul_sm120_inference_gen_c512d512/kernel.py``: ``run()`` and every helper it
calls, VERBATIM) with its compile factories replaced by ``_Launch`` (one prebuilt image per
compile key, launched by ``FAMILY.launch`` with the same arguments in the same order). Scratch,
configuration choice, grid sizes and stream order are the export's. ``Family(..., sms=188)``
declines any other device.
"""

import functools

import torch

from ..aot_host import Family, check_arity, param_kinds

FAMILY = Family("kf_trimul_sm120_inference_gen_c512d512", {(12, 0): "sm_120a"}, sms=188)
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


def _get_proj_in(C, D, hb):
    """The export's ``_get_proj_in``: the image of ("in", C, D, hb)."""
    return _Launch(("in", C, D, hb))


def _get_proj_out(C, D, hb):
    """The export's ``_get_proj_out``: the image of ("out", C, D, hb)."""
    return _Launch(("out", C, D, hb))


def _get_tri(outgoing, tile):
    """The export's ``_get_tri``: the image of ("tri", outgoing, tile)."""
    return _Launch(("tri", bool(outgoing), tile))


def _workspace(device, numel):
    """The export's ``_workspace``: bf16 scratch, allocated per call (nothing kept)."""
    return torch.empty((numel,), device=device, dtype=torch.bfloat16)


# ---- verbatim from the export ----
_C_CLASS = 512


_D_CLASS = 512


_MIN_N = 128


_LIM32 = 1 << 31


_K1_CFG = (64, 2, 64, 32, 64, 4, 1)


_K1_BM = 64


_K1_PER_SM = 2


_K1_PRO = 2.0


_K3_BM = 64


_K3_BN = 64


_K3_PER_SM = 1


_WIDE_N_IN = 320


_WIDE_N_OUT = 512


def _tri_tile(N, outgoing):
    """Use a square 192 tile only when its padded work and input traffic both improve."""
    base = (
        ((128, 256, 32) if outgoing else (256, 128, 32))
        if N >= (_WIDE_N_OUT if outgoing else _WIDE_N_IN)
        else ((128, 128, 64) if outgoing else (128, 128, 32))
    )
    bm, bn, _ = base
    base_tiles = ((N + bm - 1) // bm) * ((N + bn - 1) // bn)
    square_tiles = ((N + 191) // 192) ** 2
    if (
        square_tiles * 192 * 192 < base_tiles * bm * bn
        and square_tiles * 384 < base_tiles * (bm + bn)
    ):
        return (192, 192, 32)
    return base


def _check_shape(B, N, C, D):
    if C != _C_CLASS or D != _D_CLASS:
        raise ValueError(
            f"trimul_c512: only the C = D = 512 class is supported (got C = {C}, D = {D})"
        )
    if N < _MIN_N:
        raise ValueError(
            f"trimul_c512: N >= {_MIN_N} required (got N = {N}); route smaller N elsewhere"
        )
    if B < 1:
        raise ValueError(f"trimul_c512: B >= 1 required (got B = {B})")
    Np = (N + 7) // 8 * 8
    if N * Np * max(C, 2 * D) >= _LIM32:
        raise ValueError(
            f"trimul_c512: N = {N} too large: one batch element of an internal buffer "
            f"(N * Np * max(C, 2D) = {N * Np * max(C, 2 * D)}) must stay below 2^31 elements"
        )


def compile_keys(B, N, C, D, outgoing, has_bias):
    """Compile keys a call with these arguments compiles (host only: no GPU, no compile)."""
    _check_shape(int(B), int(N), int(C), int(D))
    hb = bool(has_bias)
    return [
        ("in", int(C), int(D), hb),
        ("tri", bool(outgoing), _tri_tile(int(N), bool(outgoing))),
        ("out", int(C), int(D), hb),
    ]


_sms = {}


def _num_sms(device):
    idx = device.index if device.index is not None else torch.cuda.current_device()
    n = _sms.get(idx)
    if n is None:
        n = torch.cuda.get_device_properties(idx).multi_processor_count
        _sms[idx] = n
    return n


@functools.lru_cache(maxsize=4096)  # per-shape: bounded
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
    tps = -(-nt // ns)
    waves = -(-(row_tiles * (-(-nt // tps))) // slots)
    return waves * (tps + pro)


@functools.lru_cache(maxsize=4096)  # per-shape: bounded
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


_PERS_GAIN = 0.97


_PERS_MAX_WAVES = 4


@functools.lru_cache(maxsize=4096)  # per-shape: bounded
def _grid_ctas(row_tiles, nt, slots, pro):
    """Number of unit-range CTAs: row_tiles * ns (one CTA per row tile and column split) or, when
    the wave-quantization model gains >= 7%, one or two persistent CTAs per slot."""
    ns = _nsplit(row_tiles, nt, slots, pro)
    old = _split_cost(row_tiles, nt, slots, pro, ns)
    tps = -(-nt // ns)
    ns_eff = -(-nt // tps)
    waves = -(-(row_tiles * ns_eff) // slots)
    if waves > _PERS_MAX_WAVES and ns_eff == 1:
        return row_tiles * ns_eff
    best = None
    for G in (slots, 2 * slots):
        G = min(G, row_tiles * nt)
        c = _pers_cost(row_tiles, nt, slots, pro, G)
        if best is None or c < best[0]:
            best = (c, G)
    if best[0] < _PERS_GAIN * old:
        return best[1]
    return row_tiles * ns_eff


_EVICT_NORMAL = 0x1000000000000000


_EVICT_FIRST = 0x12F0000000000000


_EVICT_LAST = 0x14F0000000000000


_L2_KEEP = 120 << 20


def _policies(B, R, D):
    """(K1 a/b store policy, channels kept, K2 a/b load policy, batches kept, K2 product store
    policy, batches kept): a/b is written evict_last only when it fits whole; the contraction
    demotes the lines it consumes; the product is kept for as many leading channels as fit."""
    keep_ch = min(D, _L2_KEEP // (4 * R))
    keep_p = min(D, _L2_KEEP // (2 * R))
    return (_EVICT_LAST, keep_ch, _EVICT_FIRST, keep_ch * B, _EVICT_LAST, keep_p * B)


def _pf_dist(g1, R, sms):
    """K1 x-prefetch distance: one-row-tile CTAs prefetch the row tile one slot round ahead
    (about the CTA that takes their slot next); persistent CTAs prefetch their own next row tile."""
    return sms * _K1_PER_SM if g1 == -(-R // _K1_BM) else 0


@functools.lru_cache(maxsize=4096)  # per-shape: bounded
def _plan(kb, N, C, D, sms, outgoing):
    """Grid sizes and policies of one batch chunk of kb elements (no data is cached)."""
    Np = (N + 7) // 8 * 8
    R = kb * N * Np
    nt1 = (4 * D) // _K1_CFG[0]  # pair tiles only: K3 recomputes the output gate
    rt1 = -(-R // _K1_BM)
    g1 = _grid_ctas(rt1, nt1, sms * _K1_PER_SM, _K1_PRO)
    nt3 = -(-C // _K3_BN)
    rt3 = -(-R // _K3_BM)
    # K3: persistent unit ranges, one CTA per SM.
    g3 = min(sms * _K3_PER_SM, rt3 * nt3)
    tm, tn, _ = _tri_tile(N, outgoing)
    tiles = kb * D * -(-N // tm) * -(-Np // tn)
    g2 = min(tiles, sms)
    return (Np, R, g1, g2, g3) + _policies(kb, R, D)


_PIPE_ROWS = 1 << 17


def _chunk_batches(B, N, C, D):
    """Batch elements per chunk: all of them unless a chunk's tensors would reach 2^31 elements;
    fewer when one element's a/b intermediates fit the L2 keep budget (then as many as fit)."""
    Np = (N + 7) // 8 * 8
    per_b = N * Np * max(C, 2 * D)
    kb = max(1, min(B, (_LIM32 - 1) // per_b))
    ab_b = 4 * D * N * Np
    if ab_b <= _L2_KEEP:
        kb = min(kb, _L2_KEEP // ab_b)
    return kb


def _k3_part(f3, ws, D, NNp, N, Np, xc, oc, w_out, eps, part, g3=None, late=0):
    """K3 of one pipelined sub-chunk (its product and LayerNorm statistics in its workspace set)."""
    rs, Rs, o, _, _, g3p = part[:6]
    if g3 is None:
        g3 = g3p
    DRs = D * Rs
    f3(
        ws[o + 2 * DRs : o + 3 * DRs].view(D, Rs),
        xc[rs],
        ws[o + 3 * DRs : o + 3 * DRs + 4 * Rs].view(torch.float32).view(Rs, 2),
        *w_out,
        oc[rs],
        eps,
        g3,
        Rs,
        N,
        Np,
        late,
    )


def _tail_split(sms, N, ratio_elems):
    """SMs for the last contraction when it runs beside an output kernel over `ratio_elems`
    times its batch elements: proportional to their MMA work (contraction / output ~ N / 1024
    per element, C = D = 512), rounded up with a 10% margin (a late contraction idles the
    output kernel's many SMs, an early one only its own few), at least one SM."""
    g = -(-(sms * N * 11) // (10 * (N + 1024 * ratio_elems)))
    return max(1, min(sms // 2, g))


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
    hb = bool(has_bias)
    outgoing = bool(outgoing)
    eps = float(eps)
    f1 = _get_proj_in(C, D, hb)
    tri = _get_tri(outgoing, _tri_tile(N, outgoing))
    f3 = _get_proj_out(C, D, hb)
    sms = _num_sms(x.device)

    kb = _chunk_batches(B, N, C, D)
    Np = (N + 7) // 8 * 8
    NN, NNp = N * N, N * Np
    # Pipelined batch elements: when one element's a/b exceed the L2 keep budget (K2 then streams
    # them from DRAM), each element runs K1 -> K2 on ping-pong a/b buffers, the contraction of
    # element j on part of the SMs overlapping K1 of element j + 1, and one K3 covers the
    # chunk.  Ordering is PDL-only: K2 triggers after its dependency wait, so K1 of element
    # j + 1 starts only once K1 of element j is complete, and one CTA of that K1 waits for K2 of
    # element j before the grid exits (K3 and the reuse of a buffer two elements later).
    pipe = kb >= 2 and 4 * D * NNp > _L2_KEEP and NNp >= _PIPE_ROWS
    # Smaller such elements pipeline sub-chunks of `sub` elements (about _PIPE_ROWS rows) on two
    # alternating workspace sets instead, each sub-chunk with its own K3 (launch order K1(s),
    # K2(s), K1(s + 1), K3(s), K2(s + 1), ...): K2(s) overlaps K1(s + 1) on part of the SMs and
    # K3(s) reads an L2-resident product.  K2(s + 1) waits for K3(s); K1(s + 2) starts only after
    # K2(s + 1) passed that wait, so K2(s) and K3(s), the last users of its set, are complete.
    sub = -(-_PIPE_ROWS // NNp)
    pipe2 = not pipe and kb >= 2 * sub and 4 * D * NNp > _L2_KEEP
    # Elements whose a/b fit the L2 keep budget run K1 -> K2 in L2-fit sub-chunks of kb elements
    # (a/b stays L2-resident for the contraction), but one K3 covers the largest batch chunk that
    # keeps every tensor below 2^31 elements: the per-sub-chunk output kernels ran at 69-71% of
    # their MMA peak (few row tiles per CTA), one large K3 at ~80%.  One contraction covers each
    # sub-chunk: its product batch mode is (element, channel) with the large chunk's channel
    # stride (B = 16: N = 128 / 160 1-1.7% faster than one contraction per element).
    kbig = max(1, min(B, (_LIM32 - 1) // (N * Np * max(C, 2 * D))))
    cons = kb < kbig and 4 * D * NNp <= _L2_KEEP
    Rmax = kb * NNp
    if cons:
        ws = _workspace(x.device, 2 * D * Rmax + (D + 4) * kbig * NNp)
    elif pipe2:
        ws = _workspace(x.device, 2 * (3 * D + 4) * sub * NNp)
    elif pipe:
        ws = _workspace(x.device, 4 * D * NNp + (D + 4) * Rmax)
    else:
        ws = _workspace(x.device, (3 * D + 4) * Rmax)
    x2 = x.view(B * N * N, C)
    m1 = mask.view(B * N * N)
    out2 = output.view(B * N * N, C)
    kst = (Np, 1, NNp) if outgoing else (1, Np, NNp)
    w_in = (
        norm_in_weight,
        norm_in_bias,
        p_in_weight,
        g_in_weight,
        g_out_weight,
        p_in_bias,
        g_in_bias,
        g_out_bias,
    )
    w_out = (
        norm_out_weight,
        norm_out_bias,
        norm_in_weight,
        norm_in_bias,
        p_out_weight,
        p_out_bias,
        g_out_weight,
        g_out_bias,
    )
    # ceil(B / kb) chunks of balanced sizes (each <= kb): no small trailing chunk
    nch = -(-B // (kbig if cons else kb))
    b0 = 0
    for ci in range(nch):
        kc = -(-(B - b0) // (nch - ci))
        r0, r1 = b0 * NN, (b0 + kc) * NN
        xc, mc, oc = x2[r0:r1], m1[r0:r1], out2[r0:r1]
        if cons:
            R = kc * NNp
            p0 = 2 * D * Rmax
            prod = ws[p0 : p0 + D * R].view(D, R)
            ln_stats = (
                ws[p0 + D * R : p0 + D * R + 4 * R].view(torch.float32).view(R, 2)
            )
            nsub = -(-kc // kb)
            j0 = 0
            for si in range(nsub):
                sc = -(-(kc - j0) // (nsub - si))
                Rs = sc * NNp
                (_, _, g1, g2, _, pol1, kch, pol_ab, kab, _, _) = _plan(
                    sc, N, C, D, sms, outgoing
                )
                # one a/b buffer: K1 of the next sub-chunk waits for this sub-chunk's
                # contraction before its first a/b store
                f1(
                    xc[j0 * NN : (j0 + sc) * NN],
                    *w_in,
                    mc[j0 * NN : (j0 + sc) * NN],
                    ws[: 2 * D * Rs].view(2 * D, Rs),
                    ln_stats[j0 * NNp : (j0 + sc) * NNp],
                    eps,
                    g1,
                    pol1,
                    kch,
                    Rs,
                    N,
                    Np,
                    0,
                    _pf_dist(g1, Rs, sms),
                )
                # one contraction over the sub-chunk: batch l = element + sc * channel; the
                # product rows of element j0 + e sit in the large chunk's plane (channel stride R)
                tri(
                    ws.as_strided((N, N, D * sc), kst, 0),
                    ws.as_strided((N, N, D * sc), kst, D * Rs),
                    ws.as_strided((N, Np, sc, D), (Np, 1, NNp, R), p0 + j0 * NNp),
                    g2,
                    pol_ab,
                    _EVICT_FIRST,
                    kab,
                    1 << 30,
                    0,
                )
                j0 += sc
            g3 = min(sms * _K3_PER_SM, -(-R // _K3_BM) * -(-C // _K3_BN))
            f3(prod, xc, ln_stats, *w_out, oc, eps, g3, R, N, Np, 0)
            b0 += kc
            continue
        if pipe2:
            nsub = -(-kc // sub)
            parts = []
            j0 = 0
            for si in range(nsub):
                sc = -(-(kc - j0) // (nsub - si))
                o = (si & 1) * (3 * D + 4) * sub * NNp  # this sub-chunk's workspace set
                parts.append(
                    (slice(j0 * NN, (j0 + sc) * NN), sc * NNp, o)
                    + _plan(sc, N, C, D, sms, outgoing)[2:]
                )
                j0 += sc
            for si, part in enumerate(parts):
                rs, Rs, o, g1p, g2, g3, pol1, kch, pol_ab, kab, pol_p, kp = part
                DRs = D * Rs
                # the first sub-chunk's K1 runs alone: the planner's (persistent) grid; later
                # ones run one CTA per row tile next to the previous contraction
                g1 = g1p if si == 0 else -(-Rs // _K1_BM)
                f1(
                    xc[rs],
                    *w_in,
                    mc[rs],
                    ws[o : o + 2 * DRs].view(2 * D, Rs),
                    ws[o + 3 * DRs : o + 3 * DRs + 4 * Rs]
                    .view(torch.float32)
                    .view(Rs, 2),
                    eps,
                    g1,
                    pol1,
                    kch,
                    Rs,
                    N,
                    Np,
                    0 if si == 0 else 1,
                    _pf_dist(g1, Rs, sms),
                )
                tri_args = (
                    ws.as_strided((N, N, D * Rs // NNp), kst, o),
                    ws.as_strided((N, N, D * Rs // NNp), kst, o + DRs),
                    ws.as_strided((N, Np, Rs // NNp, D), (Np, 1, NNp, Rs), o + 2 * DRs),
                )
                if si == nsub - 1 and si > 0:
                    # last sub-chunk: no later K1 reuses a workspace set, so its contraction
                    # runs on a few SMs beside the previous sub-chunk's output kernel instead of
                    # after it.  That K3 triggers only after its dependency wait (K1(si)
                    # complete), so the contraction skips its own wait and holds its grid open
                    # until that K3 is complete; the last K3 then implies everything.
                    g2l = _tail_split(sms, N, 1)
                    _k3_part(
                        f3,
                        ws,
                        D,
                        NNp,
                        N,
                        Np,
                        xc,
                        oc,
                        w_out,
                        eps,
                        parts[si - 1],
                        g3=min(parts[si - 1][5], sms - g2l),
                        late=1,
                    )
                    tri(*tri_args, min(g2, g2l), pol_ab, pol_p, kab, kp, 1)
                    break
                if si > 0:
                    _k3_part(f3, ws, D, NNp, N, Np, xc, oc, w_out, eps, parts[si - 1])
                tri(
                    *tri_args,
                    g2 if si == nsub - 1 else max(1, min(g2, g2 * (N + 384) // 3072)),
                    pol_ab,
                    pol_p,
                    kab,
                    kp,
                    0,
                )
            _k3_part(f3, ws, D, NNp, N, Np, xc, oc, w_out, eps, parts[-1])
            b0 += kc
            continue
        if pipe:
            R = kc * NNp
            (_, R1, g1p, g2, _, pol1, kch, pol_ab, kab, _, _) = _plan(
                1, N, C, D, sms, outgoing
            )
            g1r = -(
                -R1 // _K1_BM
            )  # one CTA per row tile: CTAs fill whatever SMs K2 leaves
            # overlapped contractions get the SM share their work needs next to K1 (K2 / K1 work
            # ~ N / 2048): a quarter at N = 384 (third / half: +0.3-0.6% / +2%), 46% at N = 1023
            g2s = max(1, min(g2, g2 * (N + 384) // 3072))
            g3 = min(sms * _K3_PER_SM, -(-R // _K3_BM) * -(-C // _K3_BN))
            p0 = 4 * D * NNp
            prod = ws[p0 : p0 + D * R].view(D, R)
            ln_stats = (
                ws[p0 + D * R : p0 + D * R + 4 * R].view(torch.float32).view(R, 2)
            )
            for j in range(kc):
                oab = (j & 1) * 2 * D * NNp
                # the first element's K1 runs alone: the planner's (persistent) grid
                g1 = g1p if j == 0 else g1r
                f1(
                    xc[j * NN : (j + 1) * NN],
                    *w_in,
                    mc[j * NN : (j + 1) * NN],
                    ws[oab : oab + 2 * D * NNp].view(2 * D, NNp),
                    ln_stats[j * NNp : (j + 1) * NNp],
                    eps,
                    g1,
                    pol1,
                    kch,
                    NNp,
                    N,
                    Np,
                    0 if j == 0 else 1,
                    _pf_dist(g1, NNp, sms),
                )
                tri_args = (
                    ws.as_strided((N, N, D), kst, oab),
                    ws.as_strided((N, N, D), kst, oab + D * NNp),
                    ws.as_strided((N, Np, 1, D), (Np, 1, NNp, R), p0 + j * NNp),
                )
                if j < kc - 1:
                    tri(*tri_args, g2s, pol_ab, _EVICT_NORMAL, kab, 0, 0)
                    continue
                if kc >= 2:
                    # last element: the output kernel of the earlier elements (late trigger,
                    # after its dependency wait, i.e. K1 of this element complete) leaves a few
                    # SMs to this element's contraction, which skips its own wait and holds its
                    # grid open until that output kernel is complete; the last element's output
                    # kernel follows (as in the pipelined sub-chunk tail above)
                    g2l = _tail_split(sms, N, kc - 1)
                    Ra = (kc - 1) * NNp
                    ra = (kc - 1) * NN
                    g3a = min(sms - g2l, -(-Ra // _K3_BM) * -(-C // _K3_BN))
                    f3(
                        prod[:, :Ra],
                        xc[:ra],
                        ln_stats[:Ra],
                        *w_out,
                        oc[:ra],
                        eps,
                        g3a,
                        Ra,
                        N,
                        Np,
                        1,
                    )
                    tri(*tri_args, min(g2, g2l), pol_ab, _EVICT_NORMAL, kab, 0, 1)
                    g3b = min(sms * _K3_PER_SM, -(-NNp // _K3_BM) * -(-C // _K3_BN))
                    f3(
                        prod[:, Ra:],
                        xc[ra:],
                        ln_stats[Ra:],
                        *w_out,
                        oc[ra:],
                        eps,
                        g3b,
                        NNp,
                        N,
                        Np,
                        0,
                    )
                else:
                    tri(*tri_args, g2, pol_ab, _EVICT_NORMAL, kab, 0, 0)
                    f3(prod, xc, ln_stats, *w_out, oc, eps, g3, R, N, Np, 0)
            b0 += kc
            continue
        (Np, R, g1, g2, g3, pol1, kch, pol_ab, kab, pol_p, kp) = _plan(
            kc, N, C, D, sms, outgoing
        )
        # workspace in the padded row space m' = (b*N + i)*Np + k: a/b (channel-major [2D, R])
        # and the contraction product [D, R] (the output gate is recomputed by K3)
        DR = D * R
        ab = ws[: 2 * DR].view(2 * D, R)
        prod = ws[2 * DR : 3 * DR].view(D, R)
        # Four BF16 storage elements hold mean/rstd as two FP32 values per
        # padded row. All K1 stats are rewritten before K3 reads them.
        ln_stats = ws[3 * DR : 3 * DR + 4 * R].view(torch.float32).view(R, 2)
        L = D * kc
        tri_a = ws.as_strided((N, N, L), kst, 0)
        tri_b = ws.as_strided((N, N, L), kst, DR)
        prod_tri = ws.as_strided((N, Np, kc, D), (Np, 1, NNp, R), 2 * DR)
        f1(
            xc,
            *w_in,
            mc,
            ab,
            ln_stats,
            eps,
            g1,
            pol1,
            kch,
            R,
            N,
            Np,
            0,
            _pf_dist(g1, R, sms),
        )
        tri(tri_a, tri_b, prod_tri, g2, pol_ab, pol_p, kab, kp, 0)
        f3(prod, xc, ln_stats, *w_out, oc, eps, g3, R, N, Np, 0)
        b0 += kc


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
    "kf_trimul_sm120_inference_gen_c512d512_in_512_512_0_sm120a": "ttttttttttttfiliiiiii",
    "kf_trimul_sm120_inference_gen_c512d512_in_512_512_1_sm120a": "ttttttttttttfiliiiiii",
    "kf_trimul_sm120_inference_gen_c512d512_out_512_512_0_sm120a": "ttttttttttttfiiiii",
    "kf_trimul_sm120_inference_gen_c512d512_out_512_512_1_sm120a": "ttttttttttttfiiiii",
    "kf_trimul_sm120_inference_gen_c512d512_tri_0_128x128x32_sm120a": "tttilliii",
    "kf_trimul_sm120_inference_gen_c512d512_tri_0_192x192x32_sm120a": "tttilliii",
    "kf_trimul_sm120_inference_gen_c512d512_tri_0_256x128x32_sm120a": "tttilliii",
    "kf_trimul_sm120_inference_gen_c512d512_tri_1_128x128x64_sm120a": "tttilliii",
    "kf_trimul_sm120_inference_gen_c512d512_tri_1_128x256x32_sm120a": "tttilliii",
    "kf_trimul_sm120_inference_gen_c512d512_tri_1_192x192x32_sm120a": "tttilliii",
}
