# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: LicenseRef-NvidiaProprietary
#
# NVIDIA CORPORATION, its affiliates and licensors retain all intellectual
# property and proprietary rights in and to this material, related
# documentation and any modifications thereto. Any use, reproduction,
# disclosure or distribution of this material and related documentation
# without an express license agreement from NVIDIA CORPORATION or
# its affiliates is strictly prohibited.
"""RTX PRO 6000 v2 generalist TriMul inference for C/D = 256/256, on prebuilt cubins (BIO-1364).

KF campaign gk7faxz1ax211ar98kse34qsc8, kernel a8bc7bc58a, round 8. The export's host side
(``cpp/trimul_cutedsl/generation_inputs/kf_trimul_sm120_inference_gen_c256d256/kernel.py``: ``run()`` and every helper it
calls, VERBATIM) with its compile factories replaced by ``_Launch`` (one prebuilt image per
compile key, launched by ``FAMILY.launch`` with the same arguments in the same order). Scratch,
configuration choice, grid sizes and stream order are the export's. ``Family(..., sms=188)``
declines any other device.
"""

import functools

import torch

from ..aot_host import BoundedCache, Family, check_arity, param_kinds

FAMILY = Family("kf_trimul_sm120_inference_gen_c256d256", {(12, 0): "sm_120a"}, sms=188)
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


def _get_proj_in(key):
    """The export's ``_get_proj_in(key)``: the image of ``key``."""
    return _Launch(key)


def _get_tri(key):
    """The export's ``_get_tri(key)``: the image of ``key``."""
    return _Launch(key)


def _get_proj_out_gate(key):
    """The export's ``_get_proj_out_gate(key)``: the image of ``key``."""
    return _Launch(key)


def _workspace(device, numel):
    """The export's ``_workspace``: bf16 scratch, allocated per call (nothing kept)."""
    return torch.empty((numel,), device=device, dtype=torch.bfloat16)


# ---- verbatim from the export ----
_C = 256


_D = 256


_MIN_N = 128


_K1_SMALL = (64, 2, 64, 32, 64, 4, 1)


_K1_LARGE = (32, 2, 128, 32, 64, 4, 2)


_K1_LARGE_MIN_ROWS = 3 << 15


def _k1_cfg(R, hb):
    if R >= _K1_LARGE_MIN_ROWS:
        return _K1_LARGE
    return _K1_SMALL


_TRI_SMALL_MAX = 144


_TRI_HALF_MAX_ROWS = 1 << 15


_TRI_R160_MAX = 176


_TRI_R96_MAX = 196


_TRI_R224_MAX = 232


_TRI_WIDE_MIN = 448


_TRI_OUT_SQ_MAX = 640


_TRI_NARROW_MAX_ROWS = 1 << 18


def _tri_cfg(N, outgoing, R):
    if N < _TRI_SMALL_MAX and R < _TRI_HALF_MAX_ROWS:
        tile = (128, 64, 64) if outgoing else (64, 128, 32)
    elif N < _TRI_SMALL_MAX:
        tile = (128, 128, 64) if outgoing else (128, 128, 32)
    elif N < _TRI_R160_MAX:
        tile = (192, 160, 32)
    elif N < _TRI_R96_MAX:
        tile = (192, 96, 32)
    elif N < _TRI_R224_MAX:
        tile = (128, 224, 32)
    elif N < _TRI_WIDE_MIN:
        # Compare padded MMA work for the existing tile families.  Below 2^18 padded rows the
        # 192 x 96 tile also competes (on equal work it wins: fewer tiles per plane, i.e. a
        # better last wave for one batch element).
        square_work = ((N + 127) // 128) ** 2 * 128 * 128
        rect_work = ((N + 191) // 192) * ((N + 159) // 160) * 192 * 160
        narrow_work = ((N + 191) // 192) * ((N + 95) // 96) * 192 * 96
        if R >= _TRI_NARROW_MAX_ROWS:
            narrow_work = square_work + 1
        if rect_work < min(square_work, narrow_work):
            tile = (192, 160, 32)
        elif narrow_work <= square_work:
            tile = (192, 96, 32)
        else:
            tile = (128, 128, 64) if outgoing else (128, 128, 32)
    elif outgoing and N < _TRI_OUT_SQ_MAX:
        tile = (128, 128, 64)
    else:
        if outgoing:
            # Keep BK64 only when its spatial padding does not add MMA work.
            # This is arithmetic on tile counts, not a table of sequence lengths.
            old_area = ((N + 127) // 128) * ((N + 255) // 256) * (128 * 256)
            new_area = ((N + 191) // 192) * ((N + 127) // 128) * (192 * 128)
            tile = (192, 128, 64) if new_area <= old_area else (128, 256, 32)
        else:
            # For large incoming planes, use a square tile only when it adds no
            # padded MMA work. Its explicit 64x64/S2 epilogue needs nine
            # subtiles instead of eighteen 64x32 subtiles.
            rect_area = ((N + 255) // 256) * ((N + 127) // 128) * (256 * 128)
            square_area = ((N + 191) // 192) ** 2 * (192 * 192)
            tile = (192, 192, 32) if square_area <= rect_area else (256, 128, 32)
    return tile, 1


_TR_IN_K_MIN = 352


_TR_K_MIN = 1280


def _k1_tr(N, outgoing, R):
    """1: K1 emits transposed a/b planes and the call runs the other direction's contraction."""
    if outgoing:
        m_major = N < _TRI_R224_MAX or _TRI_WIDE_MIN <= N < _TR_K_MIN
        return 1 if m_major else 0
    return 1 if _TR_IN_K_MIN <= N < _TRI_WIDE_MIN or N >= _TR_K_MIN else 0


def _check(B, N, C, D):
    if (C, D) != (_C, _D):
        raise ValueError(f"trimul C=D=256 kernel: unsupported (C, D) = ({C}, {D})")
    if N < _MIN_N:
        raise ValueError(
            f"trimul C=D=256 kernel: N = {N} < {_MIN_N} (route small N elsewhere)"
        )
    if B < 1:
        raise ValueError("trimul C=D=256 kernel: B must be >= 1")
    # declared limit: every tensor (x, output and one batch element of every intermediate) below
    # 2^31 elements, i.e. B * N^2 * max(C, 2D) < 2^31 (32-bit row indices in K1 / K3)
    if B * N * N * max(C, 2 * D) >= (1 << 31):
        raise ValueError(
            f"trimul C=D=256 kernel: B * N^2 * max(C, 2D) = {B * N * N * max(C, 2 * D)} >= 2^31 "
            "(declared limit)"
        )


def _padded_n(N):
    return (N + 7) // 8 * 8


_K3_WS_MAX_ROWS = 18432


_K3_WS_BM = 96


_K3_WS_CTAS = 1


_K3_WS_S = 4


_CHUNK_ROWS = 76 << 10


_CHUNK_MAX = 32


def _chunks(B, N):
    """[(first batch element, batch elements)] of the call's chunks (shape-only rule)."""
    rows_b = N * _padded_n(N)
    kb = max(1, _CHUNK_ROWS // rows_b)
    if B <= kb or B > _CHUNK_MAX * kb:
        return [(0, B)]
    n = -(-B // kb)
    q, r = divmod(B, n)
    out, b0 = [], 0
    for c in range(n):
        bc = q + (1 if c < r else 0)
        out.append((b0, bc))
        b0 += bc
    return out


def _chunk_keys(bc, N, C, D, og, hb, first):
    """Keys of one chunk of bc batch elements (first: the call's first chunk)."""
    R = bc * N * _padded_n(N)
    # K1 of later chunks launches with PDL (its input-only prologue overlaps the previous K3)
    k1 = ("in", C, D, hb, _k1_cfg(R, hb), not first)
    eg = og != bool(_k1_tr(N, og, R))  # direction whose contraction this chunk runs
    k2 = ("tri", eg) + _tri_cfg(N, eg, R)
    # Ordinary K3 keys contain (x_first, weight-ring BK, stages): stage and normalize x
    # before the dependency wait, then the product, through a BK64/S4 weight ring, with and
    # without biases (x-first beat interleaved product/x chunk pairs at every size: -2% at
    # N = 191/200; the biased calls measured ~1% faster than with BK128/S2 and LayerNorm(x)
    # after the product issue). The small split-role path overrides both.
    k3 = ("outg", C, D, hb) + (True, 64, 4)
    if R <= _K3_WS_MAX_ROWS:
        # small calls: warp-role split K3 with 96-row CTAs (one per SM) -- about one wave of
        # row tiles, where the 64-row CTAs leave a 1.4-wave tail (measured -8% at N = 128)
        k3 = ("outg_ws_pair", C, D, hb, 64, _K3_WS_S, _K3_WS_BM, _K3_WS_CTAS)
    return k1, k2, k3


def _keys(B, N, C, D, outgoing, has_bias):
    hb, og = bool(has_bias), bool(outgoing)
    keys = []
    for i, (_, bc) in enumerate(_chunks(B, N)):
        for k in _chunk_keys(bc, N, C, D, og, hb, i == 0):
            if k not in keys:
                keys.append(k)
    return keys


def compile_keys(B, N, C, D, outgoing, has_bias):
    """Compile keys a call with these arguments compiles (host only: no GPU, no compile)."""
    _check(B, N, C, D)
    return _keys(B, N, C, D, outgoing, has_bias)


@functools.lru_cache(maxsize=None)
def _device_info(index):
    p = torch.cuda.get_device_properties(index)
    return int(p.multi_processor_count), int(
        getattr(p, "L2_cache_size", 0) or (64 << 20)
    )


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


_K3_BAL_MAX_WAVES = 8


_K1_BAL_MAX_WAVES = 6


_PERS_GAIN = 0.93


_PERS_MAX_WAVES = 4


@functools.lru_cache(maxsize=4096)  # per-shape: bounded
def _grid_ctas(row_tiles, nt, slots, pro, ns):
    """CTA count of the persistent unit-range grid.  Default: row_tiles x ns CTAs (each one row
    tile's 1/ns column share, the static split grid); one or two waves of balanced unit ranges
    when the model gains >= 7%.  `slots` = run-time SM count x CTAs per SM."""
    tps = -(-nt // ns)
    ns_eff = -(-nt // tps)
    static = row_tiles * ns_eff
    waves = -(-static // slots)
    old = waves * (tps + pro)
    if waves > _PERS_MAX_WAVES and ns_eff == 1:
        return static
    best = None
    for G in (slots, 2 * slots):
        G = min(G, row_tiles * nt)
        c = _pers_cost(row_tiles, nt, slots, pro, G)
        if best is None or c < best[0]:
            best = (c, G)
    if best[0] < _PERS_GAIN * old:
        return best[1]
    return static


_EVICT_FIRST = 0x12F0000000000000


_EVICT_LAST = 0x14F0000000000000


_plans = BoundedCache(1024)  # per-shape launch plans, bounded and locked


def _plan(B, N, hb, outgoing, dev_index):
    """Per-shape launch plan (no data): padded N, workspace rows and one entry per batch chunk
    with its compiled kernels and run-time grid / L2-policy arguments."""
    sms, l2 = _device_info(dev_index)
    key = (B, N, hb, outgoing, sms, l2)
    p = _plans.get(key)
    if p is None:
        C, D = _C, _D
        Np = _padded_n(N)
        keep = int(0.78 * l2)
        chunks = []
        for i, (b0, bc) in enumerate(_chunks(B, N)):
            R = bc * N * Np
            k1, k2, k3 = _chunk_keys(bc, N, C, D, outgoing, hb, i == 0)
            f1, tri, f3 = _get_proj_in(k1), _get_tri(k2), _get_proj_out_gate(k3)
            BN1, minb1, BM1 = k1[4][0], k1[4][1], k1[4][2]
            nt1 = (4 * D) // BN1
            slots1 = sms * (minb1 if minb1 is not None else 1)
            rt1 = -(-R // BM1)
            # prologue (x staging + LayerNorm) in column-tile units: the 64-row CTAs' 4-k-step
            # x prologue is short (measured: one balanced 2-CTA/SM wave beats 1.4 static waves)
            pro1 = 4.0 if BM1 == 128 else 2.0
            ns1 = 1 if BM1 == 64 else _nsplit(rt1, nt1, slots1, pro1)
            g1 = _grid_ctas(rt1, nt1, slots1, pro1, ns1)
            if BM1 == 64 and rt1 <= _K1_BAL_MAX_WAVES * slots1:
                # up to three static waves of 64-row CTAs: one balanced wave of unit ranges
                # instead (measured 3.5% faster at 2.7 waves; 1-6% slower from ten waves on)
                g1 = min(slots1, rt1 * nt1)
            # K3: 64-row CTAs, two per SM, 32-channel output tiles (role-split K3: BM-row
            # CTAs, ctas per SM)
            bm3, cps3 = (k3[6], k3[7]) if k3[0] == "outg_ws_pair" else (64, 2)
            rt3, nt3, slots3, pro3 = -(-R // bm3), C // 32, cps3 * sms, 4.0
            ns3 = _nsplit(rt3, nt3, slots3, pro3)
            g3 = _grid_ctas(rt3, nt3, slots3, pro3, ns3)
            if slots3 < rt3 <= _K3_BAL_MAX_WAVES * slots3:
                # one to eight static waves: one balanced wave of unit ranges instead (measured
                # 1-5% faster up to three waves, 1-3% at three to six; from about ten waves on
                # the static grid's hardware load balancing is 1% faster; below one wave the
                # static grid stays: 2% faster there)
                g3 = min(slots3, rt3 * nt3)
            # L2 residency: a/b (4D bytes per row) kept whole when it fits the budget, the
            # product for as many leading channels as fit (K3 then reads that share from L2)
            keep_ch = min(D, (keep // (4 * R)) // (BN1 // 2) * (BN1 // 2))
            keep_p = min(D, keep // (2 * R))
            occ = k2[3]
            load_keep = keep_ch * bc
            tm, tn, _ = k2[2]
            spatial_tiles = ((N + tm - 1) // tm) * ((N + tn - 1) // tn)
            if keep < 4 * D * R <= 4 * keep and spatial_tiles <= 9:
                load_keep = D * bc
            chunks.append(
                (
                    b0,
                    bc,
                    R,
                    f1,
                    g1,
                    tri,
                    sms * occ,
                    f3,
                    g3,
                    keep_ch,
                    load_keep,
                    keep_p * bc,
                    _k1_tr(N, outgoing, R),
                )
            )
        p = (Np, max(c[2] for c in chunks), tuple(chunks))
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
    _check(B, N, C, D)
    hb, og = bool(has_bias), bool(outgoing)
    eps = float(eps)
    dev = x.device
    Np, R_max, chunks = _plan(
        B,
        N,
        hb,
        og,
        dev.index if dev.index is not None else torch.cuda.current_device(),
    )
    NN, NNp = N * N, N * Np
    x2 = x.view(B * NN, C)
    m1 = mask.view(B * NN)
    out2 = output.view(B * NN, C)
    # one workspace (reused by every chunk) in the padded row space m' = (b*N + i)*Np + k:
    # a/b (channel-major [2D, R]) and the contraction product [D, R]
    ws = _workspace(dev, 3 * D * R_max)
    for b0, bc, R, f1, g1, tri, tri_ctas, f3, g3, kch, kab, kp, tr in chunks:
        # the contraction runs as outgoing (K-major operands) or incoming (M-major) per K1's order
        kst = (Np, 1, NNp) if og != bool(tr) else (1, Np, NNp)
        DR = D * R
        L = D * bc
        ab = ws[: 2 * DR].view(2 * D, R)
        # the product sits after the largest chunk's a/b: a later chunk's K1 (which runs
        # concurrently with the previous chunk's K3) never writes into the product it reads
        prod = ws[2 * D * R_max : 2 * D * R_max + DR].view(D, R)
        gate = ws[: R * C].view(R, C)  # placeholder: the fused K1 has no gate output
        tri_a = ws.as_strided((N, N, L), kst, 0)
        tri_b = ws.as_strided((N, N, L), kst, DR)
        prod_tri = ws.as_strided((N, Np, L), (Np, 1, NNp), 2 * D * R_max)
        r0, r1 = b0 * NN, (b0 + bc) * NN
        xc, mc, oc = x2[r0:r1], m1[r0:r1], out2[r0:r1]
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
            eps,
            g1,
            _EVICT_LAST,
            kch,
            R,
            N,
            Np,
            tr,
        )
        tri(tri_a, tri_b, prod_tri, tri_ctas, _EVICT_FIRST, _EVICT_LAST, kab, kp)
        f3(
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
            eps,
            g3,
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
    "kf_trimul_sm120_inference_gen_c256d256_in_256_256_0_32x2x128x32x64x4x2_0_sm120a": "ttttttttttttfiliiiii",
    "kf_trimul_sm120_inference_gen_c256d256_in_256_256_0_32x2x128x32x64x4x2_1_sm120a": "ttttttttttttfiliiiii",
    "kf_trimul_sm120_inference_gen_c256d256_in_256_256_0_64x2x64x32x64x4x1_0_sm120a": "ttttttttttttfiliiiii",
    "kf_trimul_sm120_inference_gen_c256d256_in_256_256_0_64x2x64x32x64x4x1_1_sm120a": "ttttttttttttfiliiiii",
    "kf_trimul_sm120_inference_gen_c256d256_in_256_256_1_32x2x128x32x64x4x2_0_sm120a": "ttttttttttttfiliiiii",
    "kf_trimul_sm120_inference_gen_c256d256_in_256_256_1_32x2x128x32x64x4x2_1_sm120a": "ttttttttttttfiliiiii",
    "kf_trimul_sm120_inference_gen_c256d256_in_256_256_1_64x2x64x32x64x4x1_0_sm120a": "ttttttttttttfiliiiii",
    "kf_trimul_sm120_inference_gen_c256d256_in_256_256_1_64x2x64x32x64x4x1_1_sm120a": "ttttttttttttfiliiiii",
    "kf_trimul_sm120_inference_gen_c256d256_outg_256_256_0_1_64_4_sm120a": "tttttttttttfiiii",
    "kf_trimul_sm120_inference_gen_c256d256_outg_256_256_1_1_64_4_sm120a": "tttttttttttfiiii",
    "kf_trimul_sm120_inference_gen_c256d256_outg_ws_pair_256_256_0_64_4_96_1_sm120a": "tttttttttttfiiii",
    "kf_trimul_sm120_inference_gen_c256d256_outg_ws_pair_256_256_1_64_4_96_1_sm120a": "tttttttttttfiiii",
    "kf_trimul_sm120_inference_gen_c256d256_tri_0_128x128x32_1_sm120a": "tttillii",
    "kf_trimul_sm120_inference_gen_c256d256_tri_0_128x224x32_1_sm120a": "tttillii",
    "kf_trimul_sm120_inference_gen_c256d256_tri_0_192x160x32_1_sm120a": "tttillii",
    "kf_trimul_sm120_inference_gen_c256d256_tri_0_192x192x32_1_sm120a": "tttillii",
    "kf_trimul_sm120_inference_gen_c256d256_tri_0_192x96x32_1_sm120a": "tttillii",
    "kf_trimul_sm120_inference_gen_c256d256_tri_0_256x128x32_1_sm120a": "tttillii",
    "kf_trimul_sm120_inference_gen_c256d256_tri_0_64x128x32_1_sm120a": "tttillii",
    "kf_trimul_sm120_inference_gen_c256d256_tri_1_128x128x64_1_sm120a": "tttillii",
    "kf_trimul_sm120_inference_gen_c256d256_tri_1_128x256x32_1_sm120a": "tttillii",
    "kf_trimul_sm120_inference_gen_c256d256_tri_1_192x128x64_1_sm120a": "tttillii",
    "kf_trimul_sm120_inference_gen_c256d256_tri_1_192x160x32_1_sm120a": "tttillii",
    "kf_trimul_sm120_inference_gen_c256d256_tri_1_192x96x32_1_sm120a": "tttillii",
}
