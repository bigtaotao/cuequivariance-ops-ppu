# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: LicenseRef-NvidiaProprietary
#
# NVIDIA CORPORATION, its affiliates and licensors retain all intellectual
# property and proprietary rights in and to this material, related
# documentation and any modifications thereto. Any use, reproduction,
# disclosure or distribution of this material and related documentation
# without an express license agreement from NVIDIA CORPORATION or
# its affiliates is strictly prohibited.
"""KF TriMul sm90 two-op training, Baker 384/256 (campaign 4154sddwn132bda4ykjwez4z4m, kernel 4638fde157) on prebuilt cubins.

The export's ``forward`` / ``backward`` / ``run``
(``cpp/trimul_cutedsl/generation_inputs/kf_trimul_sm90_training_twoop_baker/kernel.py``)
with every compiled CuTe callable replaced by ``FAMILY.launch``: same buffers, views,
cuBLAS calls (torch.bmm / torch.mm) and launch arguments. Two-op ABI
(``kf_trimul.two_op``): this module's global ``torch`` is swapped for the allocation
proxy, and ``forward`` allocates exactly as the export does (output if not given, then
pg, n, sto, stf), so ``saved_layout.py`` (recorded from the export) holds unchanged.

The images are compiled for 132 SMs: grid sizes are baked in, and the fused contraction
backward (tribf) spins dB tiles on counters bumped by dA tiles, assuming every CTA is
co-resident. A device with another SM count is declined (``available``) and refused
(``RuntimeError``) here, never launched. Cells with N % 128 != 0 (the export's pair
padding) are not on the allow list and not ported.
"""

import torch

from ..aot_host import Family

SMS = 132
FAMILY = Family("kf_trimul_sm90_training_twoop_baker", {(9, 0): "sm_90a"}, sms=SMS)

# The export's module constants at their defaults (the images were generated with the
# TRIMUL_* variables cleared).
DNLN_KIND = "PP"
FUSED_DX384 = 0
TRIB_KIND = "PP"
TRIB_FUSED = 1
F1_KIND = "WT"
SAVE_NRM = 1
LN_SEP = 0
F1_MC = 1
DXW = 1
DXWS = 1


def available(device=None) -> bool:
    return FAMILY.available(device)


# The export's helper, verbatim (kernel.py _acc_offsets).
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
    ):
        o[name] = pos
        pos += size
    return o, pos


class _Images:
    """kernel.py ``_Kernels``' choice code with its ``_compile`` keys in place of the
    compiled callables (= the image keys). Branches the allow list never takes raise."""

    def __init__(self, C, D, hb, og, N, sms=SMS):
        hb, og = bool(hb), bool(og)
        self.offs, self.acc_size = _acc_offsets(C, D)
        if not (D % 64 == 0 and C % 64 == 0 and C >= 256 and F1_KIND == "WT"):
            raise NotImplementedError("F1TKernel input stage: not ported")
        self.ln_sep = bool(LN_SEP)
        self.f1 = ("f1", C, D, hb, "F1WTKernel", bool(F1_MC) and sms % 2 == 0, True)
        self.f2f = ("f2fs", C, D, hb)
        self.ogb = None if (not hb and C % 32 == 0) else ("ogb", C, hb)
        if not (TRIB_FUSED and TRIB_KIND == "PP" and not (N % 256 == 0 and N >= 1024)):
            raise NotImplementedError("split contraction backward: not ported")
        self.tribf = ("tribf", C, D, hb, og)
        self.pack = ("pack", C, D)
        self.fuse_og = SAVE_NRM and not hb and C % 32 == 0
        self.dnog = ("dnog", C, D) if self.fuse_og else None
        self.dnln = None if self.fuse_og else ("dnln" + DNLN_KIND, C, D)
        dxw_ok = C > 256 and C // 2 <= 256 and (C // 8) % 16 == 0 and sms % 2 == 0
        self.fused_dx = 32 < C <= 256 or (C == 384 and FUSED_DX384) or (DXW and dxw_ok)
        if not (self.fused_dx and C > 256 and DXW and dxw_ok):
            raise NotImplementedError("d_n GEMM variant: not ported")
        self.dxln = ("dxln", C, D, "DxLnBwdWS" if DXWS else "DxLnBwdW")
        self.final = ("final", C, D, hb)

    def keys(self) -> list:
        keys = [
            self.f1,
            self.f2f,
            self.ogb,
            self.tribf,
            self.pack,
            self.dnog,
            self.dnln,
            self.dxln,
            self.final,
        ]
        return [key for key in keys if key is not None]


_images = {}


def _get(C, D, hb, og, N):
    key = (C, D, hb, og, N % 256 == 0 and N >= 1024)
    if key not in _images:
        _images[key] = _Images(C, D, hb, og, N)
    return _images[key]


def image_keys(B, N, C, D, has_bias, outgoing) -> list:
    """Every image one forward + backward launches (the cubin host contract)."""
    return _get(C, D, bool(has_bias), bool(outgoing), N).keys()


def _arch(x):
    arch, sms = FAMILY.device(x)
    if sms != SMS:
        # the fused contraction backward would deadlock with fewer co-resident CTAs
        raise RuntimeError(
            f"{FAMILY.family}: images built for {SMS} SMs, device has {sms}"
        )
    return arch


def _check_n(N):
    if N % 128 != 0:
        raise NotImplementedError(
            f"{FAMILY.family}: N % 128 != 0 (pair padding) is not ported"
        )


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
    D = p_out_weight.shape[1]
    _check_n(N)
    NN = N * N
    M = B * NN
    hb = bool(has_bias)
    og = bool(outgoing)
    eps = float(eps)
    dev = x.device
    bf = torch.bfloat16
    arch = _arch(x)
    K = _get(C, D, hb, og, N)
    if output is None:
        output = torch.empty_like(x)
    x2 = x.view(M, C)
    out2 = output.view(M, C)
    mask1 = mask.view(M)

    # every buffer is allocated before the first launch (the recorded saved layout)
    pg = torch.empty((6 * D + C, M), device=dev, dtype=bf)
    n = torch.empty((M, C), device=dev, dtype=bf)
    nrm = pg[D : 2 * D]
    sto = torch.empty((2, M), device=dev, dtype=torch.float32)
    # LN_in mean | rstd (saved) | placeholder for the F2 accumulator argument (never touched)
    stf = torch.empty((2 * M + K.acc_size,), device=dev, dtype=torch.float32)
    st = stf[: 2 * M].view(2, M)
    gate = pg[5 * D : 5 * D + C].t()
    FAMILY.launch(
        K.f1,
        arch,
        (
            x2,
            mask1,
            norm_in_weight,
            norm_in_bias,
            p_in_weight,
            g_in_weight,
            g_out_weight,
            p_in_bias,
            g_in_bias,
            g_out_bias,
            pg[: 5 * D + C].t(),
            gate,
            n,
            st[0],
            st[1],
            st[0],
        ),
        f32=(eps,),
        i32=(NN,),
    )

    BD = B * D
    a3 = pg[:D].as_strided((BD, N, N), (NN, N, 1))
    b3 = pg[2 * D : 3 * D].as_strided((BD, N, N), (NN, N, 1))
    prod = pg[5 * D + C :]
    p3 = prod.as_strided((BD, N, N), (NN, N, 1))
    if og:
        torch.bmm(a3, b3.transpose(1, 2), out=p3)
    else:
        torch.bmm(a3.transpose(1, 2), b3, out=p3)

    # forward output stage: the gradient-side arguments are placeholders it never touches
    pv = prod.view(D, B, NN).permute(2, 0, 1)
    FAMILY.launch(
        K.f2f,
        arch,
        (
            pv,
            norm_out_weight,
            norm_out_bias,
            p_out_weight,
            p_out_bias,
            g_out_bias,
            gate,
            out2,
            out2,
            out2,
            gate,
            nrm.view(D, B, NN).permute(2, 0, 1),
            sto[0],
            sto[1],
            stf[2 * M :],
        ),
        f32=(eps,),
        i32=(NN,),
    )
    saved = (
        x,
        mask,
        norm_in_weight,
        norm_out_weight,
        norm_out_bias,
        p_in_weight,
        g_in_weight,
        p_out_weight,
        g_out_weight,
        p_out_bias,
        g_out_bias,
        pg,
        n,
        st,
        out2,
        nrm,
        sto,
    )
    return output, saved


@torch.no_grad()
def backward(grad_output, saved, outgoing, has_bias, eps, grads=None):
    (
        x,
        mask,
        norm_in_weight,
        norm_out_weight,
        norm_out_bias,
        p_in_weight,
        g_in_weight,
        p_out_weight,
        g_out_weight,
        p_out_bias,
        g_out_bias,
        pg,
        n,
        st,
    ) = saved[:14]
    B, N, _, C = x.shape
    D = p_out_weight.shape[1]
    _check_n(N)
    NN = N * N
    M = B * NN
    hb = bool(has_bias)
    og = bool(outgoing)
    dev = x.device
    bf = torch.bfloat16
    arch = _arch(x)
    K = _get(C, D, hb, og, N)
    if grads is None:
        grads = (
            torch.empty_like(x),
            torch.empty((C,), device=dev, dtype=bf),
            torch.empty((C,), device=dev, dtype=bf),
            torch.empty((2 * D, C), device=dev, dtype=bf),
            torch.empty((2 * D, C), device=dev, dtype=bf),
            torch.empty((D,), device=dev, dtype=bf),
            torch.empty((D,), device=dev, dtype=bf),
            torch.empty((C, D), device=dev, dtype=bf),
            torch.empty((C, C), device=dev, dtype=bf),
            torch.empty((2 * D,), device=dev, dtype=bf),
            torch.empty((2 * D,), device=dev, dtype=bf),
            torch.empty((C,), device=dev, dtype=bf),
            torch.empty((C,), device=dev, dtype=bf),
        )
    (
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
    ) = grads
    x2 = x.view(M, C)
    go2 = grad_output.view(M, C)
    gx2 = grad_x.view(M, C)
    mask1 = mask.view(M)

    BD = B * D
    # fp32 gradient accumulators | per-slice dA-tile counters of the fused contraction backward
    acc_all = torch.empty((K.acc_size + BD,), device=dev, dtype=torch.float32)
    acc = acc_all[: K.acc_size]
    wall = torch.empty((4 * D + C, C), device=dev, dtype=bf)  # [Wp; Wg; Wgo]
    dwall = torch.empty((4 * D + C, C), device=dev, dtype=bf)
    FAMILY.launch(
        K.pack,
        arch,
        (
            p_in_weight.view(-1),
            g_in_weight.view(-1),
            g_out_weight.view(-1),
            wall.view(-1),
            acc_all,
        ),
    )
    prod = pg[5 * D + C :]
    gate = pg[5 * D : 5 * D + C].t()
    d_o = gx2  # grad_x is dead until d_n: it holds d_o meanwhile
    dn = prod
    output, nrm, sto = saved[14:17]
    # d_o = go*gate, d_gz = go*out*(1-gate) in place over the gate rows
    if K.fuse_og:
        FAMILY.launch(
            K.dnog,
            arch,
            (
                go2.as_strided((M, C, 1), (C, 1, M * C)),
                output.view(M, C).as_strided((M, C, 1), (C, 1, M * C)),
                gate.as_strided((M, C, 1), (1, M, M * C)),
                p_out_weight.as_strided((D, C, 1), (1, D, C * D)),
                dn.as_strided((M, D, 1), (1, M, D * M)),
                prod.as_strided((M, D, 1), (1, M, D * M)),
                sto[0],
                sto[1],
                norm_out_weight,
                acc,
                d_o.as_strided((M, C, 1), (C, 1, M * C)),
            ),
        )
    else:
        FAMILY.launch(K.ogb, arch, (go2, output.view(M, C), gate, d_o, gate, acc))

    torch.mm(d_o.t(), nrm.t(), out=grad_p_out_weight)
    if not K.fuse_og:
        FAMILY.launch(
            K.dnln,
            arch,
            (
                d_o.as_strided((M, C, 1), (C, 1, M * C)),
                p_out_weight.as_strided((D, C, 1), (1, D, C * D)),
                dn.as_strided((M, D, 1), (1, M, D * M)),
                prod.as_strided((M, D, 1), (1, M, D * M)),
                sto[0],
                sto[1],
                norm_out_weight,
                acc,
            ),
        )

    pairs = lambda t: t.as_strided((BD, N, N), (NN, N, 1))  # noqa: E731
    a3 = pairs(pg[:D])
    b3 = pairs(pg[2 * D : 3 * D])
    dP3 = pairs(dn)
    c3 = lambda t: t.permute(1, 2, 0)  # noqa: E731
    t3 = lambda t: t.permute(2, 1, 0)  # noqa: E731
    if og:
        opA = (c3(dP3), t3(b3))  # dA[i,k] = sum_j dP[i,j] b[j,k]
        opB = (t3(dP3), t3(a3))  # dB[j,k] = sum_i dP[i,j] a[i,k]
    else:
        opA = (c3(b3), c3(dP3))  # dA[k,i] = sum_j b[k,j] dP[i,j]
        opB = (c3(a3), t3(dP3))  # dB[k,j] = sum_i a[k,i] dP[i,j]
    # trailing half mode: [..., 0] = (a, s_a, prod rows) / [..., 1] = (b, s_b, b rows)
    h4 = lambda row0, hs: pg.as_strided(  # noqa: E731
        (N, N, BD, 2), (N, 1, NN, hs), row0 * M
    )
    FAMILY.launch(
        K.tribf,
        arch,
        (
            *opA,
            *opB,
            h4(0, 2 * D * M),
            h4(3 * D, D * M),
            h4(D, D * M),
            mask1,
            acc,
            acc_all[K.acc_size :].view(torch.int32),
        ),
        i32=(B,),
    )
    del dn, nrm

    dall = pg[D : 5 * D + C]  # [dp | dg | d_gz]  (4D + C rows)
    torch.mm(dall, n, out=dwall)
    K4 = 4 * D + C
    FAMILY.launch(
        K.dxln,
        arch,
        (
            dall.as_strided((M, K4, 1), (1, M, M * K4)),
            wall.as_strided((C, K4, 1), (1, C, C * K4)),
            gx2.as_strided((M, C, 1), (C, 1, M * C)),
            x2,
            st[0],
            st[1],
            norm_in_weight,
            acc,
        ),
    )
    FAMILY.launch(
        K.final,
        arch,
        (
            acc,
            grad_norm_in_weight,
            grad_norm_in_bias,
            grad_norm_out_weight,
            grad_norm_out_bias,
            grad_p_in_bias,
            grad_g_in_bias,
            grad_p_out_bias,
            grad_g_out_bias,
            dwall.view(-1),
            grad_p_in_weight.view(-1),
            grad_g_in_weight.view(-1),
            grad_g_out_weight.view(-1),
        ),
    )
    return grads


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
