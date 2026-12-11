# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: LicenseRef-NvidiaProprietary
#
# NVIDIA CORPORATION, its affiliates and licensors retain all intellectual
# property and proprietary rights in and to this material, related
# documentation and any modifications thereto. Any use, reproduction,
# disclosure or distribution of this material and related documentation
# without an express license agreement from NVIDIA CORPORATION or
# its affiliates is strictly prohibited.
"""KF TriMul sm100 two-op training, C = D (campaign khgb3b22v17fxfwcw9nh42w0c8, kernel 0b680845fd) on prebuilt cubins.

The export's ``forward`` / ``backward`` / ``run``
(``cpp/trimul_cutedsl/generation_inputs/kf_trimul_sm100_training_twoop_cd/kernel.py``)
with each compiled chain (one host function per forward / backward: chain.FwdEntry /
chain.BwdEntry) replaced by ``FAMILY.launch``: same plan, workspace, views and launch
arguments. Two-op ABI (``kf_trimul.two_op``): this module's global ``torch`` is swapped
for the allocation proxy, and ``forward`` allocates exactly as the export does (output if
not given, then ONE float32 workspace whose BF16 view carries the bf16 regions), so
``saved_layout.py`` (recorded from the export) holds unchanged.

The images are compiled for 148 SMs (the persistent GEMMs' max active clusters are baked
in). A device with another SM count is declined (``available``) and refused
(``RuntimeError``) here. The cuBLAS hybrid backward (C >= 512 and M >= 2^20) is not on
the allow list and not ported.
"""

import torch

from ..aot_host import Family

SMS = 148
FAMILY = Family("kf_trimul_sm100_training_twoop_cd", {(10, 0): "sm_100a"}, sms=SMS)

# The export's module constants (kernel.py).
PDL_MAX_M = 1 << 40
TWO_CTA_MIN_M = 65536
TWO_CTA_MIN_M_WIDE = 16384
HYB_MIN_M = 1 << 18


def available(device=None) -> bool:
    return FAMILY.available(device)


# The export's helpers, verbatim (chain.py tile_n, tri_tile; kernel.py _acc_offsets,
# _split_k).
def tile_n(n):
    for t in (256, 192, 128, 64, 32):
        if n % t == 0:
            return t
    return 32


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
    stream = max(M * (R + Cn) * 2 / 6e12, 2 * M * R * Cn / 1.6e15)
    best, best_t = 1, None
    s = 1
    while s <= 128 and M // s >= 512:
        units = tiles * s
        t = stream * (-(-units // sms) * sms) / units + s * R * Cn * 4 / 3e12
        if best_t is None or t < best_t:
            best, best_t = s, t
        s *= 2
    return best


def _chain_key(
    C,
    D,
    hb,
    og,
    N,
    pdl,
    two,
    part,
    fuse_ln=True,
    gb3=True,
    early=True,
    dmask=None,
    wg2=(False, False),
    zfacc=False,
    gate_only=False,
    late=False,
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
        zfacc,
        gate_only,
        late,
    )


_plans = {}


def _plan(B, N, C, D, hb, og, sms=SMS):
    """kernel._plan with chain keys in place of compiled chains."""
    key = (B, N, C, D, hb, og)
    pl = _plans.get(key)
    if pl is not None:
        return pl
    M = B * N * N
    assert M % 256 == 0
    two = M >= (TWO_CTA_MIN_M if C <= 128 else TWO_CTA_MIN_M_WIDE)
    big = M >= HYB_MIN_M
    pdl = M <= PDL_MAX_M
    hyb = big and C >= 512 and M >= (1 << 20)
    if hyb:
        raise NotImplementedError(
            f"{FAMILY.family}: the cuBLAS hybrid backward is not ported"
        )
    R4 = 4 * D + C
    wg2 = tuple(two and r * 5 >= 4 * 256 * -(-r // 256) for r in (C, R4))
    early = hyb or big or not two or N % 256 != 0 or C < 128
    gb3 = not (B == 1 and N >= 1024)
    tn = tile_n
    wro, wrg = (256 if w else 128 for w in wg2)
    S = _split_k(M, R4, C, -(-R4 // wrg) * (C // tn(C)), sms * 128 // wrg)
    So = _split_k(M, C, D, -(-C // wro) * (D // tn(D)), sms * 128 // wro)
    _, asz = _acc_offsets(C, D)
    bf, f32 = torch.bfloat16, torch.float32
    # forward workspace (one allocation; every region 1 KiB aligned):
    # n | pg | nrm | d_o (backward scratch) | st | acc | Wall | Wpgi | Wpo' | Wgo' | vb | facc
    layout, off = [], 0
    for shape, dt in (
        ((M, C), bf),
        ((5 * D + C, M), bf),
        ((D, M), bf),
        ((M, C), bf),
        ((4, M), f32),
        ((asz,), f32),
        ((R4, C), bf),
        ((4 * D, C), bf),
        ((C, D), bf),
        ((C, C), bf),
        ((2 * C + 4 * D,), f32),
        ((C * D + R4 * C,), bf if hyb else f32),
    ):
        nbytes = dt.itemsize
        for e in shape:
            nbytes *= e
        stride = (shape[1], 1) if len(shape) == 2 else (1,)
        layout.append((dt is f32, shape, stride, off // dt.itemsize))
        off += -(-nbytes // 1024) * 1024
    fwd = _chain_key(C, D, hb, og, N, pdl, two, 1, early=early, zfacc=not hyb)
    gate_only = C >= 256 and M >= (1 << 18)
    gk = dict(gb3=gb3, wg2=wg2, gate_only=gate_only)
    late = True
    bwd = _chain_key(
        C,
        D,
        hb,
        og,
        N,
        pdl,
        two,
        4,
        early=early or C >= 512,
        dmask=big,
        late=late,
        **gk,
    )
    pl = dict(
        M=M,
        R4=R4,
        hyb=hyb,
        two=two,
        S=S,
        So=So,
        layout=layout,
        ws=off,
        fwd=fwd,
        bwd=bwd,
    )
    _plans[key] = pl
    return pl


def image_keys(B, N, C, D, has_bias, outgoing) -> list:
    """Every image one forward + backward launches (the cubin host contract)."""
    pl = _plan(B, N, C, D, bool(has_bias), bool(outgoing))
    return [pl["fwd"], pl["bwd"]]


def _arch(x):
    arch, sms = FAMILY.device(x)
    if sms != SMS:
        raise RuntimeError(
            f"{FAMILY.family}: images built for {SMS} SMs, device has {sms}"
        )
    return arch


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
    D = p_out_weight.shape[1]
    arch = _arch(x)
    pl = _plan(B, N, C, D, bool(has_bias), bool(outgoing))
    M = pl["M"]
    if output is None:
        output = torch.empty_like(x)
    wsf = torch.empty((pl["ws"] // 4,), device=x.device, dtype=torch.float32)
    wsv = (wsf.view(torch.bfloat16), wsf)
    n, pg, nrm, d_o, st, acc, wpg, wpgi, pwof, wgof, vb, facc = (
        wsv[f].as_strided(shape, stride, o) for f, shape, stride, o in pl["layout"]
    )
    x2 = x.view(M, C)
    m1 = mask.view(M)
    out2 = output.view(M, C)
    FAMILY.launch(
        pl["fwd"],
        arch,
        (
            x2,
            m1,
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
            out2,
            n,
            pg,
            nrm,
            st,
            acc,
            wpg,
            wpgi,
            pwof,
            vb,
            wgof,
            facc,
        ),
        f32=(float(eps),),
        i32=(N, B),
    )
    saved = (
        x2,
        m1,
        norm_in_weight,
        norm_in_bias,
        norm_out_weight,
        norm_out_bias,
        p_out_weight,
        n,
        pg,
        nrm,
        d_o,
        st,
        acc,
        wpg,
        pwof,
        vb,
        wgof,
        facc,
        mask,
        out2,
    )
    return output, saved


def backward(grad_output, saved, outgoing, has_bias, eps, grads=None):
    (
        x2,
        m1,
        niw,
        nib,
        now,
        nob,
        pwo,
        n,
        pg,
        nrm,
        d_o,
        st,
        acc,
        wpg,
        pwof,
        vb,
        wgof,
        facc,
        mask,
        out,
    ) = saved
    B, N = mask.shape[0], mask.shape[1]
    M, C = x2.shape
    D = pwo.shape[1]
    arch = _arch(x2)
    pl = _plan(B, N, C, D, bool(has_bias), bool(outgoing))
    if grads is None:
        dev, bf = x2.device, torch.bfloat16
        shapes = (
            (B, N, N, C),
            (C,),
            (C,),
            (2 * D, C),
            (2 * D, C),
            (D,),
            (D,),
            (C, D),
            (C, C),
            (2 * D,),
            (2 * D,),
            (C,),
            (C,),
        )
        grads = tuple(torch.empty(s, device=dev, dtype=bf) for s in shapes)
    gx2 = grads[0].view(M, C)
    FAMILY.launch(
        pl["bwd"],
        arch,
        (
            x2,
            m1,
            niw,
            nib,
            now,
            nob,
            pwo,
            grad_output.view(M, C),
            n,
            gx2,
            *grads[1:],
            pg,
            nrm,
            d_o,
            st,
            acc,
            wpg,
            pwof,
            vb,
            wgof,
            facc,
            out,
        ),
        i32=(N, B, pl["S"], pl["So"]),
    )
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
