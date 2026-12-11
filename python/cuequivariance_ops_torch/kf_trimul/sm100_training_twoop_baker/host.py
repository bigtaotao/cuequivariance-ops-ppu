# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: LicenseRef-NvidiaProprietary
#
# NVIDIA CORPORATION, its affiliates and licensors retain all intellectual
# property and proprietary rights in and to this material, related
# documentation and any modifications thereto. Any use, reproduction,
# disclosure or distribution of this material and related documentation
# without an express license agreement from NVIDIA CORPORATION or
# its affiliates is strictly prohibited.
"""KF TriMul sm100 two-op training, Baker 384/256 (campaign awkvmrq7jn71kceextzdd4qddc, kernel fcaef8c1a3) on prebuilt cubins.

The export's ``forward`` / ``backward`` / ``run``
(``cpp/trimul_cutedsl/generation_inputs/kf_trimul_sm100_training_twoop_baker/kernel.py``)
with each compiled chain (``_get_chain``: one host function per forward, backward or
cuBLAS-hybrid backward part) replaced by ``FAMILY.launch``: same plan, batch chunks,
buffers, views, cuBLAS calls (torch.mm) and launch arguments. Two-op ABI
(``kf_trimul.two_op``): this module's global ``torch`` is swapped for the allocation
proxy, and ``forward`` allocates exactly as the export does (output if not given, n, pg,
nrm, st, wall, facc unless aliased, vb, acc), so ``saved_layout.py`` (recorded from the
export) holds unchanged.

The images are compiled for B200: 148 SMs and MAXC4 co-resident 4-CTA clusters (the
export's ``HardwareInfo().get_max_active_clusters(4)`` occupancy query, measured on a
B200) are baked in. A device with another SM count is declined (``available``) and
refused (``RuntimeError``) here. Pair padding (N % 128 != 0) is not on the allow list
and not ported.
"""

import torch

from ..aot_host import Family

SMS = 148
MAXC4 = 33  # = aot_spec.MAXC4: compiled into the images (documentation; the host never reads it)
FAMILY = Family("kf_trimul_sm100_training_twoop_baker", {(10, 0): "sm_100a"}, sms=SMS)

# The export's module constants (kernel.py).
PDL_MAX_M = 1 << 40
TWO_CTA_MIN_M = 65536
HYB_MIN_M = 1 << 17
MONO_LNIN = True
CUTE_WG_MIN_M = 1 << 62
CHUNK_M = 760000
S2_MIN_M = 1 << 19
PF_MIN_M = 1 << 18
MONO384_MAX_M = 0


def available(device=None) -> bool:
    return FAMILY.available(device)


# The export's helpers, verbatim (chain.py tile_n, lnin_fused, tri_tile; kernel.py
# _acc_offsets, _split_k, _plan, _args, _wall_views).
def tile_n(n):
    for t in (256, 192, 128, 64, 32):
        if n % t == 0:
            return t
    return 32


def lnin_fused(C, hybrid):
    """Whether d_n can fuse the complete input-LayerNorm backward row."""
    return tile_n(C) == C or (C == 384 and hybrid)


def tri_tile(N):
    if N % 256 == 0:
        return 256
    if N % 192 == 0:
        return 192
    return 128


def _acc_offsets(C, D):
    o = {}
    pos = 0
    for name, size in (
        ("niw", C),
        ("nib", C),
        ("now", D),
        ("nob", D),
        ("pib", 2 * D),
        ("gib", 2 * D),
        ("pob", C),
        ("gob", C),
        ("cnt", 1),
    ):
        o[name] = pos
        pos += size
    return o, pos


def _split_k(M, R, Cn, tiles, sms):
    """split count for a K = M weight-gradient GEMM [R, Cn]: splits are reduce-added by the
    TMA store (no partial buffers). Cost model: mainloop streaming time scaled by the wave
    quantization of tiles * S work units, plus the fp32 reduce-add traffic."""
    stream = M * (R + Cn) * 2 / 6e12
    best, best_t = 1, None
    s = 1
    while s <= 128 and M // s >= 512:
        units = tiles * s
        t = stream * (-(-units // sms) * sms) / units + s * R * Cn * 4 / 3e12
        if best_t is None or t < best_t:
            best, best_t = s, t
        s *= 2
    return best


def _plan(B, N, C, D, hb, og, cb=None):
    """Shape-dependent configuration shared by forward and backward (per batch chunk)."""
    assert (N * N) % 256 == 0 and N % 128 == 0
    if cb is None:
        cb = max(
            [d for d in range(1, B + 1) if B % d == 0 and d * N * N <= CHUNK_M] or [1]
        )
        if cb < B and not _plan(B, N, C, D, hb, og, cb)["hyb"]:
            cb = B
    M = cb * N * N
    p = dict(M=M, cb=cb, nch=B // cb, hb=bool(hb), og=bool(og))
    p["pdl"] = M <= PDL_MAX_M
    p["two"] = two = M >= TWO_CTA_MIN_M
    big = M >= HYB_MIN_M
    mono = (
        (C == 256 and M < (1 << 22))
        or (C <= 128 and M <= (1 << 20))
        or (C == 384 and M < MONO384_MAX_M)
    )
    p["hyb"] = hyb = big and not mono
    p["big"] = big
    p["s2"] = two and M >= S2_MIN_M
    p["pfgx"] = M >= PF_MIN_M
    p["cwg"] = hyb and M >= CUTE_WG_MIN_M
    R4 = 4 * D + C
    p["wg2"] = wg2 = tuple(two and r * 5 >= 4 * 256 * -(-r // 256) for r in (C, R4))
    p["gb3"] = not (cb == 1 and N >= 1024)
    sms = SMS
    tn = tile_n
    wro, wrg = (256 if w else 128 for w in wg2)
    p["S"] = _split_k(M, R4, C, -(-R4 // wrg) * (C // tn(C)), sms * 128 // wrg)
    p["So"] = _split_k(M, C, D, -(-C // wro) * (D // tn(D)), sms * 128 // wro)
    p["early"] = not two or N % 256 != 0 or C < 128
    return p


def _args(
    x2,
    mask1,
    w,
    go2,
    out2,
    gx2,
    n2,
    g,
    pg,
    nrm,
    d_o,
    st,
    acc,
    wpg,
    wpgi,
    pwof,
    vb,
    wgof,
    facc,
    eps,
    N,
    B,
    S,
    So,
):
    """Positional argument list of a compiled chain (see Chain.__call__)."""
    return [
        x2,
        mask1,
        *w,
        go2,
        out2,
        gx2,
        n2,
        *g,
        pg,
        nrm,
        d_o,
        st,
        acc,
        wpg,
        wpgi,
        pwof,
        vb,
        wgof,
        facc,
        float(eps),
        N,
        B,
        S,
        So,
    ]


def _wall_views(wall, C, D):
    R4 = 4 * D + C
    wpg = wall[: R4 * C].view(R4, C)
    wpgi = wall[R4 * C : (8 * D + C) * C].view(4 * D, C)
    pwof = wall[(8 * D + C) * C : (8 * D + C) * C + C * D].view(C, D)
    wgof = wall[(8 * D + C) * C + C * D :].view(C, C)
    return wpg, wpgi, pwof, wgof


def _chain(
    C,
    D,
    hb,
    og,
    N,
    pdl,
    two,
    part,
    fuse_ln=True,
    sms=None,
    gb3=True,
    early=True,
    dmask=None,
    wg2=(False, False),
    zf=False,
    fbf=False,
    mono_lnin=False,
    cute_wg=False,
    fin=True,
    nch=1,
    s2=False,
    pfgx=False,
):
    """kernel._get_chain's cache key (= the image key) in place of the compiled chain."""
    return (
        "chain",
        C,
        D,
        hb,
        og,
        tri_tile(N),
        N % 256 == 0,
        pdl,
        two,
        part,
        fuse_ln,
        gb3,
        early,
        dmask,
        wg2,
        zf,
        fbf,
        mono_lnin,
        cute_wg,
        fin,
        nch,
        s2,
        pfgx,
    )


def _keys(B, N, C, D, hb, og):
    """(forward key, backward keys) for one call: forward / backward's choice code."""
    p = _plan(B, N, C, D, hb, og)
    fbf = p["hyb"] and not p["cwg"]
    head = (C, D, p["hb"], p["og"], N, p["pdl"], p["two"])
    fwd = _chain(
        *head, "F", gb3=p["gb3"], early=p["early"], wg2=p["wg2"], zf=not fbf, fbf=fbf
    )
    common = dict(gb3=p["gb3"], wg2=p["wg2"], fbf=fbf, s2=p["s2"], pfgx=p["pfgx"])
    if not p["hyb"]:
        bwd = _chain(
            *head, "B", early=p["early"], dmask=p["big"], mono_lnin=MONO_LNIN, **common
        )
        return p, fwd, (bwd,)
    cwg = p["cwg"]
    nch_facc = p["nch"] if fbf else 1  # the backward's facc.shape[0]
    bwd = (
        _chain(*head, "BO", **common),
        _chain(*head, 2, cute_wg=cwg, **common),
        _chain(*head, 3, cute_wg=cwg, nch=nch_facc, **common),
    )
    if p["nch"] > 1:  # chunks before the last skip the finalize
        bwd += (_chain(*head, 3, cute_wg=cwg, fin=False, **common),)
    return p, fwd, bwd


def image_keys(B, N, C, D, has_bias, outgoing) -> list:
    """Every image one forward + backward launches (the cubin host contract)."""
    _, fwd, bwd = _keys(B, N, C, D, bool(has_bias), bool(outgoing))
    return [fwd, *bwd]


def _arch(x):
    arch, sms = FAMILY.device(x)
    if sms != SMS:
        raise RuntimeError(
            f"{FAMILY.family}: images built for {SMS} SMs, device has {sms}"
        )
    return arch


def _check_n(N):
    if N % 128:
        raise NotImplementedError(
            f"{FAMILY.family}: N % 128 != 0 (pair padding) is not ported"
        )


def _launch(key, arch, a):
    """One compiled chain call: _args' tensors, then eps (f32), N, B, S, So (i32)."""
    FAMILY.launch(key, arch, a[:-5], f32=a[-5:-4], i32=a[-4:])


@torch.no_grad()
def forward(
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
    output=None,
):
    B, N, _, C = x.shape
    _check_n(N)
    arch = _arch(x)
    D = p_out_weight.shape[1]
    p, fwd, _ = _keys(B, N, C, D, bool(has_bias), bool(outgoing))
    M, nch = p["M"], p["nch"]  # positions per chunk, chunks
    dev = x.device
    bf = torch.bfloat16
    f32 = torch.float32
    if output is None:
        output = torch.empty_like(x)
    n = torch.empty((nch * M, C), device=dev, dtype=bf)  # xhat_in w_in
    pg = torch.empty((nch, 5 * D + C, M), device=dev, dtype=bf)  # chunk-major
    nrm = torch.empty((nch, D, M), device=dev, dtype=bf)  # xhat_out
    st = torch.empty((nch, 4, M), device=dev, dtype=f32)  # LN_in / LN_out mean, rstd
    # [Wall (4D + C, C) | Wpgi' (4D, C) | Wpo' (C, D) | Wgo' (C, C)]
    wall = torch.empty(((8 * D + C) * C + C * D + C * C,), device=dev, dtype=bf)
    fbf = p["hyb"] and not p["cwg"]
    fsz = C * D + (4 * D + C) * C
    facc = (
        norm_in_weight.view(1, C)
        if fbf
        else torch.empty((1, fsz), device=dev, dtype=f32)
    )
    vb = torch.empty(
        (2 * C + 4 * D,), device=dev, dtype=f32
    )  # [v_o | v_p | v_g | v_go]
    _, asz = _acc_offsets(C, D)
    acc = torch.empty((asz,), device=dev, dtype=f32)  # zeroed by LnIn
    wpg, wpgi, pwof, wgof = _wall_views(wall, C, D)
    w = (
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
    )
    x2 = x.view(nch * M, C)
    m1 = mask.view(nch * M)
    o2 = output.view(nch * M, C)
    for k in range(nch):
        r = slice(k * M, (k + 1) * M)
        nk = n[r]
        _launch(
            fwd,
            arch,
            _args(
                x2[r],
                m1[r],
                w,
                x2[r],
                o2[r],
                nk,
                nk,
                w,
                pg[k],
                nrm[k],
                nk,
                st[k],
                acc,
                wpg,
                wpgi,
                pwof,
                vb,
                wgof,
                facc[min(k, facc.shape[0] - 1)],
                eps,
                N,
                p["cb"],
                p["S"],
                p["So"],
            ),
        )
    saved = (
        x,
        mask,
        norm_in_weight,
        norm_in_bias,
        norm_out_weight,
        norm_out_bias,
        p_out_weight,
        g_out_weight,
        n,
        pg,
        nrm,
        st,
        acc,
        wall,
        vb,
        facc,
    )
    return output, saved


@torch.no_grad()
def backward(grad_output, saved, outgoing, has_bias, eps, grads=None):
    if len(saved) == 17:
        raise NotImplementedError(
            f"{FAMILY.family}: pair padding (N % 128 != 0) is not ported"
        )
    (x, mask, niw, nib, now, nob, pwo, gow, n, pg, nrm, st, acc, wall, vb, facc) = saved
    B, N, _, C = x.shape
    _check_n(N)
    arch = _arch(x)
    D = pwo.shape[1]
    p, _, bwd = _keys(B, N, C, D, bool(has_bias), bool(outgoing))
    M, nch = p["M"], p["nch"]
    dev = x.device
    bf = torch.bfloat16
    R4 = 4 * D + C
    if grads is None:
        grads = (
            torch.empty_like(x),
            torch.empty_like(niw),
            torch.empty_like(nib),
            torch.empty((2 * D, C), device=dev, dtype=bf),
            torch.empty((2 * D, C), device=dev, dtype=bf),
            torch.empty_like(now),
            torch.empty_like(nob),
            torch.empty_like(pwo),
            torch.empty_like(gow),
            torch.empty((2 * D,), device=dev, dtype=bf),
            torch.empty((2 * D,), device=dev, dtype=bf),
            torch.empty_like(niw),
            torch.empty_like(niw),
        )
    grad_x = grads[0]
    gx2 = grad_x.view(nch * M, C)
    go2 = grad_output.view(nch * M, C)
    x2 = x.view(nch * M, C)
    m1 = mask.view(nch * M)
    d_o = gx2[:M]  # per-chunk adjoint workspace, overwritten only after its last read
    wpg, wpgi, pwof, wgof = _wall_views(wall, C, D)
    if p["hyb"] and not p["cwg"]:
        facc = torch.empty((nch, C * D + R4 * C), device=dev, dtype=bf)
    # input slots the backward chain does not read: saved buffers of the right shapes stand in
    w = (
        niw,
        nib,
        wpgi[: 2 * D],
        wpgi[2 * D :],
        now,
        nob,
        pwo,
        gow,
        wall[: 2 * D],
        wall[2 * D : 4 * D],
        niw,
        nib,
    )

    def args(k, fk):
        r = slice(k * M, (k + 1) * M)
        return _args(
            x2[r],
            m1[r],
            w,
            go2[r],
            go2[r],
            gx2[r],
            n[r],
            grads[1:],
            pg[k],
            nrm[k],
            d_o,
            st[k],
            acc,
            wpg,
            wpgi,
            pwof,
            vb,
            wgof,
            fk,
            eps,
            N,
            p["cb"],
            p["S"],
            p["So"],
        )

    if not p["hyb"]:
        _launch(bwd[0], arch, args(0, facc[0]))
        return grads
    cwg = p["cwg"]
    fn1, fn2, fn3 = bwd[:3]
    fn3n = bwd[3] if nch > 1 else fn3
    for k in range(nch):
        fk = facc[min(k, facc.shape[0] - 1)]
        d_o = gx2[k * M : (k + 1) * M]
        a = args(k, fk)
        _launch(fn1, arch, a)  # d_o, d_gz (recomputed O, gz)
        if not cwg:
            torch.mm(
                d_o.t(), nrm[k].t(), out=fk[: C * D].view(C, D)
            )  # G_k = d_o^T xhat
        _launch(fn2, arch, a)  # d_prod, contraction/gating bwd
        dall = pg[k][D:]  # [dp_b; dg_a; dg_b; dp_a; d_gz]
        if not cwg:
            torch.mm(
                dall, n[k * M : (k + 1) * M], out=fk[C * D :].view(R4, C)
            )  # dWall_k
        if not lnin_fused(C, p["two"]):
            torch.mm(
                dall.t(), wpg, out=gx2[k * M : (k + 1) * M]
            )  # d_n (cuBLAS, over n)
        if k == nch - 1:
            a[-6] = facc.view(-1)  # finalize sums all partials
            _launch(fn3, arch, a)  # LN_in backward + finalize
        else:
            _launch(fn3n, arch, a)
    return grads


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
    grad_output,
    output,
    grad_x,
    grad_norm_in_weight,
    grad_norm_in_bias,
    grad_p_in_weight,
    grad_g_in_weight,
    grad_norm_out_weight,
    grad_norm_out_bias,
    grad_p_out_weight,
    grad_g_out_weight,
    grad_p_in_bias,
    grad_g_in_bias,
    grad_p_out_bias,
    grad_g_out_bias,
):
    """The export's destination-passing ``run`` (forward then backward)."""
    _, saved = forward(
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
        output=output,
    )
    backward(
        grad_output,
        saved,
        outgoing,
        has_bias,
        eps,
        grads=(
            grad_x,
            grad_norm_in_weight,
            grad_norm_in_bias,
            grad_p_in_weight,
            grad_g_in_weight,
            grad_norm_out_weight,
            grad_norm_out_bias,
            grad_p_out_weight,
            grad_g_out_weight,
            grad_p_in_bias,
            grad_g_in_bias,
            grad_p_out_bias,
            grad_g_out_bias,
        ),
    )
