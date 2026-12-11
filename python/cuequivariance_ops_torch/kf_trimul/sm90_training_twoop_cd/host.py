# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: LicenseRef-NvidiaProprietary
#
# NVIDIA CORPORATION, its affiliates and licensors retain all intellectual
# property and proprietary rights in and to this material, related
# documentation and any modifications thereto. Any use, reproduction,
# disclosure or distribution of this material and related documentation
# without an express license agreement from NVIDIA CORPORATION or
# its affiliates is strictly prohibited.
"""KF TriMul sm90 two-op training, C = D (campaign ycrtxje9kh2wv2b13bb2wd1yn0, kernel ef9fa80f37) on prebuilt cubins.

The export's ``forward`` / ``backward`` / ``run``
(``cpp/trimul_cutedsl/generation_inputs/kf_trimul_sm90_training_twoop_cd/kernel.py``)
with every compiled CuTe callable (the multi-launch path's kernels and the "small" /
"mid" chains, one compiled host function per direction) replaced by ``FAMILY.launch``:
same buffers, views, cuBLAS calls (torch.bmm / torch.mm) and launch arguments. Two-op
ABI (``kf_trimul.two_op``): this module's global ``torch`` is swapped for the
allocation proxy, and ``forward`` allocates exactly as the export does (output if not
given, then st, acc, ws), so ``saved_layout.py`` (recorded from the export) holds
unchanged.

The images are compiled for 132 SMs (persistent grids); a device with another SM
count is declined (``available``) and refused (``RuntimeError``) here, never launched.
"""

import torch

from ..aot_host import Family

SMS = 132
FAMILY = Family("kf_trimul_sm90_training_twoop_cd", {(9, 0): "sm_90a"}, sms=SMS)

# The export's module constants at their defaults (the images were generated with the
# TRIMUL_* variables cleared): kernel.py MID_MAX_MC, DNLN_KIND, USE_F2S; chain.py
# FUSED_TRIB.
MID_MAX_MC = 65536 * 128
DNLN_KIND = "PP"
USE_F2S = 1
FUSED_TRIB = False


def available(device=None) -> bool:
    return FAMILY.available(device)


# The export's helpers, verbatim (kernel.py _acc_offsets, _use_ppc, _ws_split, _use_chain,
# _chain_splits; chain.py tri_tile; f2s.py f2s_cfg).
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


def tri_tile(N):
    if N % 256 == 0:
        return 256
    if N % 192 == 0:
        return 192
    return 128


def f2s_cfg(C, D, has_bias, tile_m, threads, grads=True):
    """64-position tiles, one warpgroup, two CTAs per SM -> (Tc, Kt, stages) or None"""
    W = threads // 32
    cap = 113 * 1024
    fixed = (2 * W * tile_m + 2 * tile_m + 2 * D + 2 * C) * 4 + 256
    if has_bias and grads:
        fixed += 2 * W * C * 4
    # (64-channel tiles for C = 512 fit two CTAs per SM but measured ~2% slower than F2T)
    tcs = (128,) if C % 128 == 0 else ((64,) if C % 64 == 0 else (C,))
    for tc in tcs:
        left = cap - tile_m * D * 2 - tile_m * tc * 2 - fixed
        for kt in (min(64, D), 32):
            if D % kt:
                continue
            stages = min(8, left // (tc * kt * 2))
            if stages >= 2 and stages * kt >= 160:
                return tc, kt, stages
    return None


def _use_ppc(N, D):
    """contraction backward on 2-CTA clusters with B multicast (needs an even tile count). H100
    end-to-end: wins from N = 1024 (up to 15% at N = 2048), and at D = 512 already from N = 512;
    the plain ping-pong kernel wins below"""
    return N % 256 == 0 and (N >= 1024 or (D >= 512 and N >= 512))


def _ws_split(ws, M, C, D):
    """PG [5D + C, M], n [M, C], nrm [D, M], gate [M, C] views of the forward workspace"""
    R = 5 * D + C
    return (
        ws[: R * M].view(R, M),
        ws[R * M : (R + C) * M].view(M, C),
        ws[(R + C) * M : (R + C + D) * M].view(D, M),
        ws[(R + C + D) * M :].view(M, C),
    )


def _use_chain(M, C, D):
    """None: multi-launch path (cuBLAS GEMMs); "small" / "mid": one compiled host call per op.
    The multi-launch path issues ~25 host operations per step, so small and mid cells turn
    host-bound on slower / contended hosts (measured: latency 0.47 ms vs 0.38 ms GPU-active at
    N = 256, C = 128); the mid chain keeps its fused kernels and only replaces the cuBLAS weight
    gradients with split-K WGMMA GEMMs."""
    if M <= 32768 and M * C <= 16384 * 256 and C <= 256:
        return "small"
    if M * C <= MID_MAX_MC and C <= 256:
        return "mid"
    return None


def _chain_splits(M, C, D):
    # split-K factor of the chain's weight-gradient GEMMs (bf16 partials): enough splits to fill
    # the GPU (the [4D + C, C] output has only ~5-10 tiles), at least 1024 positions per split,
    # partials under ~0.85 [M, C] of memory (peak-memory budget)
    S = 64 if C <= 128 else 32
    while S > 2 and (S * (C * D + (4 * D + C) * C) > 0.85 * M * C or M // S < 1024):
        S //= 2
    return S


class _Images:
    """kernel.py forward / backward choice code with the image keys (the export's
    ``_compile`` keys; the chains' ``_chains_f`` / ``_chains_b`` keys prefixed
    "chainf" / "chainb") in place of the compiled callables."""

    def __init__(self, C, D, hb, og, B, N):
        hb, og = bool(hb), bool(og)
        M = B * N * N
        self.chain = (
            _use_chain(M, C, D) if N % 128 == 0 else None
        )  # chains assume 128 | N
        if self.chain:
            mid = self.chain == "mid"
            self.S = _chain_splits(M, C, D)
            self.chainf = ("chainf", C, D, hb, og, tri_tile(N), mid)
            self.chainb = ("chainb", C, D, hb, og, tri_tile(N), self.S, mid)
            self.unfused = self.chain == "small" and not FUSED_TRIB
            return
        # _Fwd
        f1 = "F1WTKernel" if D % 64 == 0 and C % 64 == 0 and C >= 256 else "F1TKernel"
        f2s = USE_F2S and C > 128 and f2s_cfg(C, D, hb, 64, 128, False) is not None
        self.f1 = ("f1t", C, D, hb, f1)
        self.f2 = ("f2fwdsave", C, D, hb, "F2SKernel" if f2s else "F2TKernel")
        # _Bwd (the launched callables)
        self.ogb = ("ogb", C, hb)
        self.fused_dn = 32 < D <= 256
        self.dnln = ("dnln" + DNLN_KIND, C, D) if self.fused_dn else None
        self.pack = ("pack", C, D) if self.fused_dn else None
        self.lnoutb = None if self.fused_dn else ("lnoutb2", C, D)
        kind = "tribppc" if _use_ppc(N, D) else "tribpp"
        self.trib = [(kind, C, D, hb, og, half) for half in (0, 1)]
        self.fused_dx = 32 < C <= 256
        self.dxln = ("dxln", C, D) if self.fused_dx else None
        self.lninb = None if self.fused_dx else ("lninb", C, D)
        self.final = ("final", C, D, hb)

    def keys(self) -> list:
        if self.chain:
            return [self.chainf, self.chainb]
        keys = [self.f1, self.f2, self.ogb, self.dnln, self.pack, self.lnoutb]
        keys += self.trib + [self.dxln, self.lninb, self.final]
        return [key for key in keys if key is not None]


_images = {}


def _get(C, D, hb, og, B, N):
    key = (C, D, bool(hb), bool(og), B, N)
    if key not in _images:
        _images[key] = _Images(C, D, hb, og, B, N)
    return _images[key]


def image_keys(B, N, C, D, has_bias, outgoing) -> list:
    """Every image one forward + backward launches (the cubin host contract)."""
    return _get(C, D, has_bias, outgoing, B, N).keys()


def _arch(x):
    arch, sms = FAMILY.device(x)
    if sms != SMS:
        raise RuntimeError(
            f"{FAMILY.family}: images built for {SMS} SMs, device has {sms}"
        )
    return arch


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
    M = B * N * N
    assert M % 256 == 0
    hb = bool(has_bias)
    og = bool(outgoing)
    eps = float(eps)
    dev = x.device
    bf = torch.bfloat16
    arch = _arch(x)
    K = _get(C, D, hb, og, B, N)
    if output is None:
        output = torch.empty_like(x)
    offs, asz = _acc_offsets(C, D)
    st = torch.empty((4, M), device=dev, dtype=torch.float32)
    acc = torch.empty((asz,), device=dev, dtype=torch.float64)
    # one bf16 workspace: PG [5D + C, M] | n [M, C] | nrm [D, M] | gate [M, C]
    ws = torch.empty((M * (6 * D + 3 * C),), device=dev, dtype=bf)
    x2 = x.view(M, C)
    out2 = output.view(M, C)
    if K.chain:
        FAMILY.launch(
            K.chainf,
            arch,
            (
                x2,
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
                out2,
                st,
                acc,
                ws,
            ),
            f32=(eps,),
            i32=(N * N, N, B),
        )
    else:
        pg, n, nrm, gate = _ws_split(ws, M, C, D)
        NN = N * N
        FAMILY.launch(
            K.f1,
            arch,
            (
                x2,
                mask.view(M),
                norm_in_weight,
                norm_in_bias,
                p_in_weight,
                g_in_weight,
                g_out_weight,
                p_in_bias,
                g_in_bias,
                g_out_bias,
                pg.t(),
                gate,
                n,
                st[0],
                st[1],
                acc,
            ),
            f32=(eps,),
            i32=(NN,),
        )
        BD = B * D
        a3 = pg[:D].view(BD, N, N)
        b3 = pg[2 * D : 3 * D].view(BD, N, N)
        prod = pg[D : 2 * D]
        p3 = prod.view(BD, N, N)
        if og:
            torch.bmm(a3, b3.transpose(1, 2), out=p3)
        else:
            torch.bmm(a3.transpose(1, 2), b3, out=p3)
        pos = prod.view(D, B, NN).permute(2, 0, 1)
        FAMILY.launch(
            K.f2,
            arch,
            (
                pos,
                norm_out_weight,
                norm_out_bias,
                p_out_weight,
                p_out_bias,
                g_out_bias,
                gate,
                out2,
                out2,
                out2,
                out2,
                nrm.view(D, B, NN).permute(2, 0, 1),
                st[2],
                st[3],
                acc,
            ),
            f32=(eps,),
            i32=(NN,),
        )
    saved = (
        x,
        mask,
        norm_in_weight,
        p_in_weight,
        g_in_weight,
        g_out_weight,
        norm_out_weight,
        p_out_weight,
        output,
        ws,
        st,
        acc,
    )
    return output, saved


@torch.no_grad()
def backward(grad_output, saved, outgoing, has_bias, eps, grads=None):
    (
        x,
        mask,
        norm_in_weight,
        p_in_weight,
        g_in_weight,
        g_out_weight,
        norm_out_weight,
        p_out_weight,
        output,
        ws,
        st,
        acc,
    ) = saved
    B, N, _, C = x.shape
    D = p_out_weight.shape[1]
    M = B * N * N
    hb = bool(has_bias)
    og = bool(outgoing)
    eps = float(eps)
    dev = x.device
    bf = torch.bfloat16
    arch = _arch(x)
    K = _get(C, D, hb, og, B, N)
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
    out2 = output.view(M, C)
    if K.chain:
        S = K.S
        # one scratch: wall [(4D + C) C] | split-K partials (S C D + S (4D + C) C) | the unfused
        # contraction backward's dA | dB [2D, M]
        wsb = torch.empty(
            ((S + 1) * (4 * D + C) * C + S * C * D + (2 * D * M if K.unfused else 0),),
            device=dev,
            dtype=bf,
        )
        FAMILY.launch(
            K.chainb,
            arch,
            (
                x2,
                mask1,
                norm_in_weight,
                p_in_weight,
                g_in_weight,
                g_out_weight,
                norm_out_weight,
                p_out_weight,
                go2,
                out2,
                gx2,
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
                st,
                acc,
                ws,
                wsb,
            ),
            f32=(eps,),
            i32=(N * N, N, B),
        )
        return grads
    pg, n, nrm, gate = _ws_split(ws, M, C, D)
    NN = N * N  # noqa: F841 (verbatim from the export)
    BD = B * D
    prod = pg[D : 2 * D]
    d_o = gx2  # grad_x buffer: d_o is dead before d_n is written there
    FAMILY.launch(K.ogb, arch, (go2, out2, gate, d_o, pg[5 * D :].t(), acc))
    torch.mm(d_o.t(), nrm.t(), out=grad_p_out_weight)
    dn = nrm  # reuse: dn^T = Wpo^T d_o^T  [D, M] -> d_prod
    wall = torch.empty((4 * D + C, C), device=dev, dtype=bf)  # [Wp; Wg; Wgo]
    if K.fused_dn:
        FAMILY.launch(
            K.dnln,
            arch,
            (
                d_o.as_strided((M, C, 1), (C, 1, M * C)),
                p_out_weight.as_strided((D, C, 1), (1, D, C * D)),
                dn.as_strided((M, D, 1), (1, M, D * M)),
                prod.as_strided((M, D, 1), (1, M, D * M)),
                st[2],
                st[3],
                norm_out_weight,
                acc,
            ),
        )
        FAMILY.launch(
            K.pack,
            arch,
            (
                p_in_weight.view(-1),
                g_in_weight.view(-1),
                g_out_weight.view(-1),
                wall.view(-1),
            ),
        )
    else:
        torch.mm(p_out_weight.t(), d_o.t(), out=dn)
        FAMILY.launch(
            K.lnoutb,
            arch,
            (
                dn,
                prod,
                st[2],
                st[3],
                norm_out_weight,
                acc,
                p_in_weight.view(-1),
                g_in_weight.view(-1),
                g_out_weight.view(-1),
                wall.view(-1),
            ),
        )
    dP3 = dn.view(BD, N, N)
    a3 = pg[:D].view(BD, N, N)
    b3 = pg[2 * D : 3 * D].view(BD, N, N)
    p3 = prod.view(BD, N, N)
    sa3 = pg[3 * D : 4 * D].view(BD, N, N)
    sb3 = pg[4 * D : 5 * D].view(BD, N, N)
    c3 = lambda t: t.permute(1, 2, 0)  # noqa: E731
    t3 = lambda t: t.permute(2, 1, 0)  # noqa: E731
    if og:
        opA = (c3(dP3), t3(b3))  # dA[i,k] = sum_j dP[i,j] b[j,k]
        opB = (t3(dP3), t3(a3))  # dB[j,k] = sum_i dP[i,j] a[i,k]
    else:
        opA = (c3(b3), c3(dP3))  # dA[k,i] = sum_j b[k,j] dP[i,j]
        opB = (c3(a3), t3(dP3))  # dB[k,j] = sum_i a[k,i] dP[i,j]
    # dA first (its epilogue writes dp_a over the dead product rows), then dB (dp_b over b)
    FAMILY.launch(
        K.trib[0], arch, (*opA, c3(a3), c3(sa3), c3(p3), mask1, acc), i32=(B,)
    )
    FAMILY.launch(
        K.trib[1], arch, (*opB, c3(b3), c3(sb3), c3(b3), mask1, acc), i32=(B,)
    )
    del dn, nrm
    dall = pg[D:]  # [dp | dg | d_gz]  (4D + C rows)
    dwall = torch.empty((4 * D + C, C), device=dev, dtype=bf)
    torch.mm(dall, n, out=dwall)
    if K.fused_dx:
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
    else:
        torch.mm(dall.t(), wall, out=gx2)
        FAMILY.launch(K.lninb, arch, (gx2, x2, st[0], st[1], norm_in_weight, acc))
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
