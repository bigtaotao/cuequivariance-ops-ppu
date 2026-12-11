# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: LicenseRef-NvidiaProprietary
#
# NVIDIA CORPORATION, its affiliates and licensors retain all intellectual
# property and proprietary rights in and to this material, related
# documentation and any modifications thereto. Any use, reproduction,
# disclosure or distribution of this material and related documentation
# without an express license agreement from NVIDIA CORPORATION or
# its affiliates is strictly prohibited.
"""RTX PRO 6000 v2 generalist TriMul inference for C/D = 128/128, on prebuilt cubins (BIO-1364).

KF campaign y0j808cr9d7p124r7sp5gxgjfc, kernel 059a43b474, round 8. The export's host side
(``cpp/trimul_cutedsl/generation_inputs/kf_trimul_sm120_inference_gen_c128d128/kernel.py``: ``run()`` and every helper it
calls, VERBATIM) with its compile factories replaced by ``_Launch`` (one prebuilt image per
compile key, launched by ``FAMILY.launch`` with the same arguments in the same order). Scratch,
configuration choice, grid sizes and stream order are the export's. ``Family(..., sms=188)``
declines any other device.
"""

import threading

import torch

from ..aot_host import Family, check_arity, param_kinds

FAMILY = Family("kf_trimul_sm120_inference_gen_c128d128", {(12, 0): "sm_120a"}, sms=188)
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


def _get(key):
    """The export's ``_get(key)``: the image of ``key``."""
    return _Launch(key)


class HardwareInfo:
    """``cutlass.utils.HardwareInfo`` as the export uses it (the L2 size of a device): the same
    device attribute, from torch."""

    def __init__(self, device_id=0):
        self.device_id = device_id

    def get_l2_cache_size_in_bytes(self):
        return torch.cuda.get_device_properties(self.device_id).L2_cache_size


def _workspace(device, elements):
    """The export's ``_workspace``: bf16 scratch, allocated per call (nothing kept)."""
    return torch.empty((elements,), device=device, dtype=torch.bfloat16)


# ---- verbatim from the export ----
_K1_WARPS = 8


_K1_STAGGER = 2100


_K1_STAGGER_SHORT = 1400


_PH_MIN = 1152


_devices = {}


_enqueue_lock = threading.RLock()


def compile_keys(B, N, C, D, outgoing, has_bias):
    """Sixteen keys: three K1 methods per bias, two K3 tile heights per bias, six K2 tiles."""
    square_extent = (N + 127) // 128 * 128
    best_area = square_extent * square_extent
    tri_kind = "triangle"
    ragged_n = 96 if outgoing else 128
    ragged_area = ((N + 191) // 192 * 192) * ((N + ragged_n - 1) // ragged_n * ragged_n)
    if ragged_area < best_area:
        tri_kind = "triangle_ragged"
        best_area = ragged_area
    area_160 = ((N + 191) // 192 * 192) * ((N + 159) // 160 * 160)
    if area_160 < best_area:
        tri_kind = "triangle_160"
        best_area = area_160
    area_192 = ((N + 191) // 192 * 192) ** 2
    if not outgoing and area_192 <= best_area:
        tri_kind = "triangle_square192"
    Np = (N + 15) // 16 * 16
    input_kind = "input_r" if 4 * 128 * N * Np <= (1 << 28) else "input"
    if B * N * Np <= (1 << 16):
        # Small calls (at most 2^16 padded rows in total, one chunk): four CTAs share each
        # 16-row tile with a quarter of the weights each, which halves the per-CTA weight
        # staging that dominates when every warp has only a few row tiles (B = 1: N = 191
        # -5.5 %, N = 200 -3.4 %, N = 128 -2.5 %; batched calls lose 3-5 % and keep pairs).
        input_kind = "input_r4"
    # The same small calls give K3 32-row tiles (adapted from candidate c02fb2ba): a few
    # hundred 64-row tiles leave each CTA two to six serial tiles, and halving the tile
    # spreads the rows over every SM.
    output_kind = "output_r32" if B * N * Np <= (1 << 16) else "output_r"
    return [
        (input_kind, bool(has_bias)),
        (tri_kind, bool(outgoing)),
        (output_kind, bool(has_bias)),
    ]


def _tri_tile(kind, outgoing):
    if kind == "triangle_square192":
        return (192, 192)
    if kind == "triangle_160":
        return (192, 160)
    if kind == "triangle_ragged":
        return (192, 96) if outgoing else (192, 128)
    return (128, 128)


def _share(sms, s0, k2_tiles, t2, k3_tiles):
    """SM share of an output kernel that overlaps a contraction phase.  s0 is the
    work-proportional share; smaller shares (down to 3/4 s0) are taken when they remove a
    contraction wave without making the output kernel the longer of the two (64-row output
    tiles at 64/18.4 SM-us each, the same measured rate as the proportional estimate)."""
    t3 = 64 / 18.4
    best, pick = None, s0
    for s in range(s0, max(sms // 8, (3 * s0 + 3) // 4) - 1, -1):
        c = max(-(-k2_tiles // (sms - s)) * t2, -(-k3_tiles // s) * t3)
        if best is None or c < best:
            best, pick = c, s
    return pick


def _splits(rows, bm, tiles, sms, occupancy=2):
    rowtiles = (rows + bm - 1) // bm
    # Runtime column splitting fills a wave without changing compiled code.
    best, split = None, 1
    for ns in range(1, tiles + 1):
        per = (tiles + ns - 1) // ns
        eff = (tiles + per - 1) // per
        cost = ((rowtiles * eff + occupancy * sms - 1) // (occupancy * sms)) * (per + 4)
        if best is None or cost < best:
            best, split = cost, eff
    return split


@torch.no_grad()
def _run(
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
    if N < 128:
        raise ValueError("This triangle-update class requires N >= 128")
    if C != 128 or D != 128:
        raise ValueError("This triangle-update class requires C = D = 128")
    Np = (N + 15) // 16 * 16
    plane = N * Np
    if plane * max(C, D) >= 2**31:
        raise ValueError(
            "A single padded batch plane must contain fewer than 2^31 elements"
        )
    # Chunk only for integer-index bounds. The mask accepts 2-byte alignment,
    # so arbitrary odd batch boundaries remain legal; tensor rows align to C.
    device = x.device
    info = _devices.get(device)
    if info is None:
        props = torch.cuda.get_device_properties(device)
        l2 = HardwareInfo(device_id=device.index).get_l2_cache_size_in_bytes()
        info = (props.multi_processor_count, l2)
        _devices[device] = info
    sms, l2 = info
    keep_budget = l2 * 3 // 4
    kb = min(B, (2**31 - 1) // (plane * max(C, D)))
    # Keep complete a/b chunks resident when a batch plane fits the queried L2.
    ab_per_batch = 4 * D * plane
    big_budget = l2 * 5 // 4
    if B > 1 and 2 * ab_per_batch <= big_budget:
        # Multi-batch chunks of padded planes >= 256 rows: one chunk's three
        # kernel ramps cost more than a partial a/b spill (measured B = 4:
        # one N = 256 chunk -4.6 %, two N = 384 chunks -4.5..-6.3 %), so they
        # retain and chunk against 5/4 of L2, in equal-sized chunks.
        keep_budget = big_budget
        kb = min(kb, max(1, big_budget // ab_per_batch))
        nch = (B + kb - 1) // kb
        kb = (B + nch - 1) // nch
    elif ab_per_batch <= keep_budget:
        kb = min(kb, max(1, keep_budget // ab_per_batch))
    elif 2 * D * plane <= keep_budget:
        # Retain complete product chunks for the following output projection.
        kb = min(kb, max(1, keep_budget // (2 * D * plane)))
    keys = compile_keys(B, N, C, D, outgoing, has_bias)
    f1, tri, f3 = (_get(key) for key in keys)
    # Streaming-K1 sizes with one batch element per chunk split the contraction into row
    # phases (i ranges).  The output kernel of phase p-1 runs on a few SMs concurrently
    # with the contraction of phase p on the others (a DRAM-bound and a tensor-bound kernel
    # side by side); each later contraction phase waits for that output kernel at its end,
    # so every grid-dependency wait covers all earlier kernels.  Below N = _PH_MIN the
    # combined DRAM traffic saturates the memory system and the split loses (measured
    # N = 767: +9 %, N = 1024: +3..4 %).
    tm, tn = _tri_tile(keys[1][0], outgoing)
    mt = (N + tm - 1) // tm
    nt2 = (N + tn - 1) // tn
    bk = 64 if outgoing else 32
    # one contraction tile at the measured 1.34e-4 SM-us per N^3 unit over D channels
    t2 = tm * tn * ((N + bk - 1) // bk * bk) * 1.34e-4 / D
    nph = 1
    if keys[0][0] == "input" and kb == 1 and N >= _PH_MIN and sms >= 8 and mt >= 3:
        # three phases shrink the final unoverlapped output kernel; at N = 1536 the extra
        # phase boundary costs more than it saves (measured +1.4..2.1 % incoming)
        nph = 3 if N >= 1792 else 2
    # ceil: the last phase (whose output kernel cannot overlap) is the smallest
    edges = [min(N, (p * mt + nph - 1) // nph * tm) for p in range(nph + 1)]
    ws = _workspace(device, 3 * D * kb * plane)
    normal, first, last = 0x1000000000000000, 0x12F0000000000000, 0x14F0000000000000
    for b0 in range(0, B, kb):
        bc = min(kb, B - b0)
        R, M = bc * plane, bc * N * N
        DR = D * R
        ab, prod = ws[: 2 * DR].view(2 * D, R), ws[2 * DR : 3 * DR].view(D, R)
        gate = ws[: R * C].view(R, C)  # unused placeholder in fused K1
        xc, mc, oc = (
            x[b0 : b0 + bc].view(M, C),
            mask[b0 : b0 + bc].view(M),
            output[b0 : b0 + bc].view(M, C),
        )
        st = (Np, 1, plane) if outgoing else (1, Np, plane)
        a = ws.as_strided((N, N, D * bc), st, 0)
        b = ws.as_strided((N, N, D * bc), st, DR)
        p = ws.as_strided((N, Np, D * bc), (Np, 1, plane), 2 * DR)
        if keys[0][0] in ("input_r", "input_r4"):
            parts = 4 if keys[0][0] == "input_r4" else 2
            k1_pairs = min(
                max(1, sms // parts),
                max(1, ((R + 15) // 16 + _K1_WARPS - 1) // _K1_WARPS),
            )
            ns1 = parts * k1_pairs
        else:
            ns1 = _splits(R, 128, 16, sms, 3)
        # fewest persistent K3 CTAs with the same tiles-per-CTA maximum (fewer weight fills)
        bm3 = 32 if keys[2][0] == "output_r32" else 64
        nt3 = (R + bm3 - 1) // bm3
        ns3 = (nt3 + (nt3 + sms - 1) // sms - 1) // ((nt3 + sms - 1) // sms)
        # K3 drops consumed product lines from L2 when channel planes are line aligned
        ab2 = ws[: 2 * DR].view(DR // 32, 64)
        # Cache retention uses whole 16-channel K1 store tiles.  Retain a
        # partial prefix only if at least half of the A/B channels fit L2.
        kch = min(D, max(keep_budget, l2) // (4 * R)) // 16 * 16
        if kch < D // 2:
            kch = 0
        kp = min(D, max(keep_budget, l2) // (2 * R)) * bc
        # The contraction demotes the a/b channels K1 retained as it consumes them.  When
        # nearly every product channel is retained (kp >= 7/8 D), demoting the streamed
        # channels too protects the product (N = 767, 768: -2.2 %); with a partially
        # retained product their reuse across tiles matters more (N = 1024..2048: +3..6 %).
        kab = kch * bc
        if 8 * kp >= 7 * D * bc:
            kab = D * bc
        k1_args = (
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
            float(eps),
            ns1,
            last,
            kch,
            R,
            N,
            Np,
            int(b0 == 0),
        )
        if keys[0][0] in ("input_r", "input_r4"):
            # x rows are read twice from L2 by a CTA pair/quad and again by K3: keep them
            # cacheable unless this chunk's a/b planes alone exceed L2 (B = 16, N = 128:
            # -5 %; B = 1, N <= 512 keeps K3's x re-read in L2)
            # The two warp groups of an SM sub-partition start apart so their LayerNorm / load
            # phases interleave with the other group's MMAs.  CTA pairs whose warps run 4+
            # row tiles take 2100 clocks (-1..-2.5 % against 1400; 2800 is no better); quads
            # and shorter runs keep 1400 (2100: N = 191 +5.8 %, N = 200 +2.5 %).
            stg = _K1_STAGGER_SHORT
            if parts == 2 and (R + 15) // 16 >= 4 * _K1_WARPS * (ns1 // parts):
                stg = _K1_STAGGER
            f1(*k1_args, first if 4 * DR >= l2 else normal, stg)
        else:
            f1(*k1_args)
        if bc > 1 and keys[0][0] == "input" and N * N >= (1 << 20):
            # Batch overlap (adapted from candidate 66968eac; B = 4, N = 1286: -3.5..-5.5 %
            # against one batch element per chunk with row phases): K1 has completed all
            # batches before K2's first dependency wait, so each later batch contraction
            # overlaps the preceding batch's bandwidth-bound output kernel on a balanced
            # SM share; all products occupy disjoint slices.
            w3 = plane / 18.4
            w2 = 1.34e-4 * N**3
            share3 = min(sms // 2, max(sms // 8, round(w3 * sms / (w2 + w3))))
            tiles3 = (plane + 63) // 64
            share3 = _share(sms, share3, mt * nt2 * D, t2, tiles3)
            prev3 = 0
            for cb in range(bc):
                if cb > 0:
                    r0, r1 = (cb - 1) * plane, cb * plane
                    x0, x1 = (cb - 1) * N * N, cb * N * N
                    per3 = (tiles3 + share3 - 1) // share3
                    prev3 = (tiles3 + per3 - 1) // per3
                    f3(
                        prod[:, r0:r1],
                        xc[x0:x1],
                        norm_out_weight,
                        norm_out_bias,
                        norm_in_weight,
                        norm_in_bias,
                        p_out_weight,
                        p_out_bias,
                        g_out_weight,
                        g_out_bias,
                        oc[x0:x1],
                        ab2,
                        float(eps),
                        prev3,
                        plane,
                        N,
                        Np,
                        0,
                        int(plane % 64 == 0),
                    )
                tri(
                    a[:, :, cb::bc],
                    b[:, :, cb::bc],
                    p[:, :, cb::bc],
                    sms - prev3,
                    first,
                    last,
                    kch,
                    kp // bc,
                    int(cb > 0),
                )
            r0, x0 = (bc - 1) * plane, (bc - 1) * N * N
            per3 = (tiles3 + sms - 1) // sms
            last3 = (tiles3 + per3 - 1) // per3
            f3(
                prod[:, r0:],
                xc[x0:],
                norm_out_weight,
                norm_out_bias,
                norm_in_weight,
                norm_in_bias,
                p_out_weight,
                p_out_bias,
                g_out_weight,
                g_out_bias,
                oc[x0:],
                ab2,
                float(eps),
                last3,
                plane,
                N,
                Np,
                0,
                int(plane % 64 == 0),
            )
            continue
        if nph == 1:
            tri(a, b, p, sms, first, last, kab, kp, 0)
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
                ab2,
                float(eps),
                ns3,
                R,
                N,
                Np,
                0,
                int(bm3 == 64 and R % 64 == 0),
            )
            continue
        disc = int(R % 64 == 0)
        ns_prev = 0
        for ph in range(nph):
            i0, i1 = edges[ph], edges[ph + 1]
            if ph > 0:
                # output kernel of the previous phase on s3 SMs, balanced against this phase's
                # contraction on the rest: rows at ~1/18.4 SM-us each (measured) against
                # (i1-i0)/N of the N^3 contraction at ~1.34e-4 SM-us per unit (measured)
                j0, j1 = edges[ph - 1], i0
                w3 = (j1 - j0) * N / 18.4
                w2 = (i1 - i0) / N * 1.34e-4 * N**3
                s3 = min(sms // 2, max(sms // 8, round(w3 * sms / (w2 + w3))))
                r0, r1 = j0 * Np, j1 * Np
                nt = (r1 - r0) // 64
                s3 = _share(sms, s3, (i1 - i0 + tm - 1) // tm * nt2 * D, t2, nt)
                per = (nt + s3 - 1) // s3
                ns_prev = (nt + per - 1) // per
                f3(
                    prod[:, r0:r1],
                    xc[j0 * N : j1 * N],
                    norm_out_weight,
                    norm_out_bias,
                    norm_in_weight,
                    norm_in_bias,
                    p_out_weight,
                    p_out_bias,
                    g_out_weight,
                    g_out_bias,
                    oc[j0 * N : j1 * N],
                    ab2,
                    float(eps),
                    ns_prev,
                    r1 - r0,
                    N,
                    Np,
                    0,
                    disc,
                )
            tri(a[i0:i1], b, p[i0:i1], sms - ns_prev, first, last, kab, kp, int(ph > 0))
        j0 = edges[nph - 1]
        r0 = j0 * Np
        ntb = (R - r0 + 63) // 64
        nsb = (ntb + (ntb + sms - 1) // sms - 1) // ((ntb + sms - 1) // sms)
        f3(
            prod[:, r0:],
            xc[j0 * N :],
            norm_out_weight,
            norm_out_bias,
            norm_in_weight,
            norm_in_bias,
            p_out_weight,
            p_out_bias,
            g_out_weight,
            g_out_bias,
            oc[j0 * N :],
            ab2,
            float(eps),
            nsb,
            R - r0,
            N,
            Np,
            0,
            disc,
        )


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
    # Keep a complete launch chain contiguous when host threads share a stream.
    with _enqueue_lock:
        _run(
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
    "kf_trimul_sm120_inference_gen_c128d128_input_0_sm120a": "ttttttttttttfiliiiii",
    "kf_trimul_sm120_inference_gen_c128d128_input_1_sm120a": "ttttttttttttfiliiiii",
    "kf_trimul_sm120_inference_gen_c128d128_input_r4_0_sm120a": "ttttttttttttfiliiiiili",
    "kf_trimul_sm120_inference_gen_c128d128_input_r4_1_sm120a": "ttttttttttttfiliiiiili",
    "kf_trimul_sm120_inference_gen_c128d128_input_r_0_sm120a": "ttttttttttttfiliiiiili",
    "kf_trimul_sm120_inference_gen_c128d128_input_r_1_sm120a": "ttttttttttttfiliiiiili",
    "kf_trimul_sm120_inference_gen_c128d128_output_r32_0_sm120a": "ttttttttttttfiiiiii",
    "kf_trimul_sm120_inference_gen_c128d128_output_r32_1_sm120a": "ttttttttttttfiiiiii",
    "kf_trimul_sm120_inference_gen_c128d128_output_r_0_sm120a": "ttttttttttttfiiiiii",
    "kf_trimul_sm120_inference_gen_c128d128_output_r_1_sm120a": "ttttttttttttfiiiiii",
    "kf_trimul_sm120_inference_gen_c128d128_triangle_0_sm120a": "tttilliii",
    "kf_trimul_sm120_inference_gen_c128d128_triangle_160_0_sm120a": "tttilliii",
    "kf_trimul_sm120_inference_gen_c128d128_triangle_160_1_sm120a": "tttilliii",
    "kf_trimul_sm120_inference_gen_c128d128_triangle_1_sm120a": "tttilliii",
    "kf_trimul_sm120_inference_gen_c128d128_triangle_ragged_1_sm120a": "tttilliii",
    "kf_trimul_sm120_inference_gen_c128d128_triangle_square192_0_sm120a": "tttilliii",
}
