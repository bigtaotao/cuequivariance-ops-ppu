# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: LicenseRef-NvidiaProprietary
#
# NVIDIA CORPORATION, its affiliates and licensors retain all intellectual
# property and proprietary rights in and to this material, related
# documentation and any modifications thereto. Any use, reproduction,
# disclosure or distribution of this material and related documentation
# without an express license agreement from NVIDIA CORPORATION or
# its affiliates is strictly prohibited.
"""H100 v2 generalist TriMul inference, C/D = 384/384, on prebuilt cubins (BIO-1364).

KF campaign hnj2zhrfgd2217vt9mcdnm8628, kernel 79fe0df63b, round 2. The export's ``run()`` /
``_run_chunk()`` (``cpp/trimul_cutedsl/generation_inputs/kf_trimul_sm90_inference_gen_c384d384/
kernel.py``) with its compiled whole-layer callable replaced by ``FAMILY.launch``: the same batch
chunks, scratch sizes, configuration choice and launch arguments (has_bias and the work splits
are run-time arguments). The helpers below are copied from the export. The SM count is
baked (132: H100 SXM / H200 / GH200); ``Family(..., sms=132)`` declines any other device.
"""

import math

import torch

from ..aot_host import Family

FAMILY = Family("kf_trimul_sm90_inference_gen_c384d384", {(9, 0): "sm_90a"}, sms=132)


def available(device=None) -> bool:
    return FAMILY.available(device)


def _num_sms():
    return FAMILY.sms


# ---- from the export (AST-checked: tests/test_trimul_kf_host_drift.py) ----
K1_CLUSTER = 2
K3_CLUSTER = 2


XR = 64
XR_NARROW = 16
# the size regimes are a closed-form rule of the H100 SXM SM count (not the device query), so
# compile_keys() is host-only and the key set is fixed
PLAN_SMS = 132
# relative MMA-area throughput of each contraction variant (tile_n, cluster_m); K2 runs close
# to the L2->SMEM bandwidth limit, so the 2-CTA B-multicast 128 x 256 tile is the reference.
_K2_EFF = {(192, 1): 0.85, (256, 2): 1.0}


def _k2_cost(n, l, tn, cm, eff):  # noqa: E741
    # padded tile area per wave
    mt = -(-n // 128)
    units, slots = mt * -(-n // tn) * l, PLAN_SMS
    return max(units / slots, 1.0) * 128 * tn / eff


def _k2_shape(n, l):  # noqa: E741
    # contraction tile 128 x tile_n and cluster shape (cluster_m, cluster_n): minimize the
    # padded tile area per wave, weighted by the measured relative efficiency of each variant
    if n <= 128:
        return 128, 1, 1
    tn, cm = min(_K2_EFF, key=lambda o: _k2_cost(n, l, *o, _K2_EFF[o]))
    cn = 1
    if tn == 256 and -(-n // 128) == 4:
        # exactly four row tiles (384 < n <= 512): the contraction is L2-bandwidth bound (K = n
        # is short), so 4 x 2 clusters multicast B to all four row tiles of a column block and
        # A to both 256-wide column tiles
        cm, cn = 4, 2
    elif tn == 192 and -(-n // 192) % 2 == 0:
        # 192-wide tiles with an even column-tile count: 1 x 2 clusters share (multicast) A
        cn = 2
    elif tn == 192 and -(-n // 192) == 1 and -(-n // 128) == 2:
        # one 192-wide column tile over two row tiles: 2 x 1 clusters multicast B
        cm = 2
    return tn, cm, cn


def _tail_cost(tiles, slots, splits, ovh):
    # persistent rounds (in whole-tile units) when the first tiles // slots rounds run whole
    # tiles and the tail tiles are split s ways (per-item overhead ovh tile); -> (cost, s, nfull)
    nfull = tiles // slots * slots
    rem = tiles - nfull
    if rem == 0:
        return nfull / slots, 1, nfull
    best = None
    for s in splits:
        cost = nfull / slots + -(-rem * s // slots) * (1.0 / s + ovh)
        if best is None or cost < best[0] - 1e-9:
            best = (cost, s, nfull)
    return best


def _gate_k1(C, D):
    # gate-in-K1 chain: 128-wide gate groups in K1, K3 keeps the 128 x D product tile resident
    return C % 128 == 0 and D % 64 == 0 and 128 <= C <= 384 and 64 <= D <= 384


def _check_class(C, D):
    # this solution is built for the C = 384, D = 384 class only (the router sends no other)
    if C != 384 or D != 384:
        raise ValueError(
            f"TriMul H100 kernel supports C = D = 384 only (got C={C}, D={D})"
        )


def _chunks(B, N, C, D):
    # The compiled chains index flattened 1-D views with int32 extents. Batches are independent,
    # so problems whose activations or channel-first scratch would exceed the int32 range run
    # as batch chunks that each stay inside it (never inside the declared limits
    # B * N^2 * max(C, 2D) < 2^31). Chunk sizes are multiples of the batch count that keeps every
    # chunk's base pointer 16-byte aligned for every tensor (x / output: C % 8 == 0; the BF16
    # mask: chunk * N^2 % 8 == 0), unless a single batch element is already at the limit.
    np_ = -(-N // XR) * XR
    per_b = N * np_ * max(C, D)
    max_b = (2**31 - 1 - 256 * max(C, D)) // per_b
    if max_b < 1:
        raise ValueError(
            f"trimul: one batch element of N = {N} exceeds the int32 range of the kernels "
            "(N * Np * max(C, D) > 2^31 - 1 - 256 * max(C, D); the router admits "
            "B * N * N * max(C, 2D) < 2^31)"
        )
    if B <= max_b:
        return [(0, B)]
    g = 8 // math.gcd(N * N, 8)
    if max_b >= g:
        # equal chunks, each a multiple of g batch elements (<= max_b, itself rounded down)
        nchunk = -(-B // (max_b // g * g))
        bc = -(-(-(-B // nchunk)) // g) * g
    else:
        # one element exceeds a g-element chunk: the mask (read element-wise, compiled with
        # 2-byte alignment) may start unaligned; x / output stay 16-byte aligned
        bc = max_b
    return [(b0, min(B, b0 + bc)) for b0 in range(0, B, bc)]


# size regime -> (K3 cluster size, L2 hints, K1 range schedule, streaming gate stores)
_REGIME_FLAGS = {
    0: (
        1,
        True,
        False,
        False,
    ),  # tiny: one K1 round; a / b and gate logits fit in L2 together
    1: (1, True, True, True),  # small: a / b intermediates L2-sized
    2: (1, False, True, True),  # mid: at most 9 K3 rounds
    3: (K3_CLUSTER, False, True, True),  # large
}


def _regime(P, D, shape):
    # size regime of P = B * N * Np padded positions (closed-form thresholds):
    #   0: P / 128 <= #SMs (K1: one round of whole row-tile pairs; a / b and the gate logits
    #      fit in L2 together), 1: a / b intermediates (4 D bytes per position) <= 128 MiB,
    #   2: <= 9 K3 rounds per SM (K3 weight-multicast pairs only pay off with many tiles per SM;
    #      few-round problems run unclustered), 3: larger.
    # Per contraction shape, regimes that no shape class of that tile reaches in practice are
    # merged into a neighbour (N <= 128: 1 and 2 -> 3; 192 x 2 clusters: 1 -> 2; 192-wide
    # 2 x 1 clusters: 2 -> 1), so every compiled configuration is a reachable, tested one.
    if P <= PLAN_SMS * 128:
        r = 0
    elif 4 * D * P <= 128 * 2**20:
        r = 1
    elif P <= 9 * PLAN_SMS * 128:
        r = 2
    else:
        r = 3
    tile_n, cm, cn = shape
    if tile_n == 128 and r in (1, 2):
        r = 3
    elif (tile_n, cm, cn) == (192, 1, 2) and r == 1:
        r = 2
    elif (tile_n, cm, cn) == (192, 2, 1) and r == 2:
        r = 1
    return r


def _plan(B, N, C, D, outgoing):
    # -> (compile key, run-time schedule) of one batch chunk of B elements
    shape = _k2_shape(N, B * D)
    xr = XR
    if shape == (192, 2, 1):
        r64 = _regime(B * N * (-(-N // XR) * XR), D, shape)
        if N <= 176 or r64 == 3:
            xr = XR_NARROW
    np_ = -(-N // xr) * xr
    mp = B * N * np_
    num_tiles = (mp + 127) // 128
    k3_cl, l2h, rp, gst = _REGIME_FLAGS[_regime(mp, D, shape)]
    key = ("trimul_fwd", C, D, bool(outgoing)) + shape + (k3_cl, l2h, rp, gst, xr)
    return key, dict(np_=np_, mp=mp, num_tiles=num_tiles, k3_cl=k3_cl)


def compile_keys(B, N, C, D, outgoing, has_bias):
    """Compile keys (host only: no GPU, no compile) that run() compiles for these arguments.
    Key = ("trimul_fwd", C, D, outgoing, K2 tile_n, K2 cluster_m, K2 cluster_n, K3 cluster,
    L2 hints, K1 range schedule, streaming gate stores, XR); the last five follow from the size
    regime. has_bias is a run-time argument and not part of the key."""
    _check_class(C, D)
    if N < 128:
        raise ValueError(f"TriMul H100 kernel supports N >= 128 only (got N={N})")
    keys = []
    for b0, b1 in _chunks(B, N, C, D):
        k = _plan(b1 - b0, N, C, D, outgoing)[0]
        if k not in keys:
            keys.append(k)
    return keys


# ---- end of the export's helpers ----


def image_keys(B, N, C, D, has_bias, outgoing) -> list:
    """Every image one call launches (the cubin host contract; tests check coverage): the
    export's own ``compile_keys``."""
    return sorted(
        set(compile_keys(B, N, C, D, bool(outgoing), bool(has_bias))), key=str
    )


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
    B, N, _, C = x.shape
    D = p_out_weight.shape[1]
    _check_class(C, D)
    if N < 128:
        raise ValueError(f"TriMul H100 kernel supports N >= 128 only (got N={N})")
    for b0, b1 in _chunks(B, N, C, D):
        _run_chunk(
            x[b0:b1],
            mask[b0:b1],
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
            output[b0:b1],
        )


def _run_chunk(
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
    key, pl = _plan(B, N, C, D, outgoing)
    arch, _ = FAMILY.device(x)
    dev = x.device
    Np, mp, num_tiles = pl["np_"], pl["mp"], pl["num_tiles"]
    sms = _num_sms()
    # K2 tile stores overlap the next tile's first dk (2 <= dk <= 8, <= the k-block count)
    # k-blocks
    dk = max(2, min(8, N // 64))
    # K1 work split: 2D / 64 a/b groups + C / 128 gate groups; every split item keeps >= 2
    # groups; K1 clusters schedule pairs of row tiles over the cluster slots
    ng1 = 2 * D // 64 + C // 128
    s1, f1 = _tail_cost(
        -(-num_tiles // K1_CLUSTER),
        sms // K1_CLUSTER,
        [s for s in (1, 2, 3, 4, 5, 6, 8) if ng1 % s == 0 and ng1 // s >= 2],
        0.15,
    )[1:]
    # K3: whole row tiles in full persistent rounds, the tail row tiles split over their
    # 128-channel groups (a split item re-loads the product tile and its statistics)
    # (with clusters: pairs of row tiles over the cluster slots)
    k3_cl = pl["k3_cl"]
    ng3 = C // 128
    s3, f3 = _tail_cost(
        -(-num_tiles // k3_cl),
        sms // k3_cl,
        [s for s in (1, 2, 3, 4, 6, 8) if ng3 % s == 0],
        0.35,
    )[1:]
    at = torch.empty((D * mp,), device=dev, dtype=torch.bfloat16)
    bt = torch.empty((D * mp,), device=dev, dtype=torch.bfloat16)
    prod = torch.empty((D * mp,), device=dev, dtype=torch.bfloat16)
    wp2 = torch.empty(((4 * D + C) * C,), device=dev, dtype=torch.bfloat16)
    # prep outputs (8D) + slack for the K1 statistics view
    vec1 = torch.empty(
        (8 * D + 2 * (num_tiles + 1) * 128 + 2 * (4 * Np + 128),),
        device=dev,
        dtype=torch.float32,
    )
    # output-gate logits in K1's fragment order: whole 128-row tiles, rounded up to K1's
    # tile pairs (rows past mp included; an odd count's last pair has an all-padding tile)
    gt = torch.empty(
        ((num_tiles + 1) // 2 * 2 * 128 * C,), device=dev, dtype=torch.bfloat16
    )
    wpo2 = torch.empty((C * D,), device=dev, dtype=torch.bfloat16)
    vec = torch.empty((4 * C,), device=dev, dtype=torch.float32)
    FAMILY.launch(
        key,
        arch,
        (
            x.view(-1),
            mask.reshape(-1),
            norm_in_weight,
            norm_in_bias,
            p_in_weight.view(-1),
            g_in_weight.view(-1),
            p_in_bias,
            g_in_bias,
            norm_out_weight,
            norm_out_bias,
            p_out_weight.view(-1),
            g_out_weight.view(-1),
            p_out_bias,
            g_out_bias,
            at,
            bt,
            prod,
            wp2,
            wpo2,
            vec1,
            vec,
            gt,
            output.view(-1),
        ),
        f32=(float(eps),),
        i32=(N, Np, B, s1, f1, s3, f3, int(bool(has_bias)), dk),
    )
