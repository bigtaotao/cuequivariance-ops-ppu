# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: LicenseRef-NvidiaProprietary
#
# NVIDIA CORPORATION, its affiliates and licensors retain all intellectual
# property and proprietary rights in and to this material, related
# documentation and any modifications thereto. Any use, reproduction,
# disclosure or distribution of this material and related documentation
# without an express license agreement from NVIDIA CORPORATION or
# its affiliates is strictly prohibited.
"""H100 v2 generalist TriMul inference, C/D = 512/512, on prebuilt cubins (BIO-1364).

KF campaign y644z8kj9x5674m8771jans8mc, kernel 4b88c1c105, round 3. The export's ``run()`` /
``_run1()`` (``cpp/trimul_cutedsl/generation_inputs/kf_trimul_sm90_inference_gen_c512d512/
kernel.py``) with each compiled callable replaced by ``FAMILY.launch``: the single-launch chain
("fwd") or, for B >= 2 and N > 128, the batch-pipelined chain (K1 of the next batch overlaps the
contraction of this one: "pk1" head / next, "pk2" per batch, "pk3" once), with the same batch
chunks, scratch sizes, configuration choice, SM caps, L2 policies and launch arguments. The
helpers below are copied from the export. The SM count is baked (132: H100 SXM / H200 /
GH200); ``Family(..., sms=132)`` declines any other device.
"""

import math

import torch

from ..aot_host import Family

FAMILY = Family("kf_trimul_sm90_inference_gen_c512d512", {(9, 0): "sm_90a"}, sms=132)


def available(device=None) -> bool:
    return FAMILY.available(device)


def _num_sms():
    return FAMILY.sms


# ---- from the export (AST-checked: tests/test_trimul_kf_host_drift.py) ----
L2_EVICT_FIRST = 0x12F0000000000000
L2_EVICT_LAST = 0x14F0000000000000
L2_EVICT_NORMAL = 0x1000000000000000


# rows per x / output TMA box; the padded row stride Np of the channel-first intermediates is a
# multiple of it (odd N runs the tiles and descriptors of the next aligned N; the extra rows and
# columns are zero-filled by the TMA unit and never stored)
XR = 64
# SM count of the size-regime rules (H100 SXM). Only the regime choice uses it, so the compile
# keys of a call are a pure function of (B, N, C, D, outgoing, has_bias); grids use the real
# device SM count.
REGIME_SMS = 132
# contraction (K2) configurations: (tile_m, tile_n, cluster_m, deferred-store k-blocks)
# contraction grids whose product plane is at most this many MB store it evict-last
K2_LAST_MB = 320
K2_SHORT = (128, 128, 1, 0)  # N <= 128: 256-thread contraction, two CTAs per SM
K2_W256_D4 = (128, 256, 2, 4)  # 128 x 256 tiles, 2-CTA cluster (B multicast), N < 512
K2_W256_D8 = (128, 256, 2, 8)  # the same for N >= 512 (stores overlap 8 k-blocks)
K2_S192_C1 = (192, 192, 1, 0)  # 192 x 192 tiles, three MMA warpgroups, no cluster
K2_S192_C2 = (192, 192, 2, 0)  # 192 x 192 tiles, 2-CTA cluster
# relative per-SM MMA throughput of each tile shape (measured in v1)
_K2_EFF = {(128, 256, 2): 1.0, (192, 192, 1): 0.8, (192, 192, 2): 0.95}


def _k2_cost(n, l, tm, tn, cm, eff):  # noqa: E741
    # padded tile area per active cluster slot (wave quantization included)
    clusters = -(-n // (tm * cm)) * -(-n // tn) * l
    slots = max(1, REGIME_SMS // cm)
    return max(clusters / slots, 1.0) * tm * tn / eff


def _k2_cfg(n, l):  # noqa: E741
    """Contraction configuration for N = n and l = (batch elements in one grid) * D GEMMs: a
    closed-form padded-area / wave cost over a fixed set of five configurations."""
    if n <= 128:
        return K2_SHORT
    best, best_cost = None, None
    for (tm, tn, cm), eff in _K2_EFF.items():
        if tn == 256 and n <= 192:
            continue  # the deferred-store tile needs >= 4 k-blocks
        cost = _k2_cost(n, l, tm, tn, cm, eff)
        if best_cost is None or cost < best_cost:
            best, best_cost = (tm, tn, cm), cost
    if best[1] == 256:
        return K2_W256_D8 if n >= 512 else K2_W256_D4
    return K2_S192_C1 if best[2] == 1 else K2_S192_C2


def _check_class(C, D):
    # (k): this module implements the C = D = 512 class only
    if C != 512 or D != 512:
        raise ValueError(f"trimul C = D = 512 kernel called with C = {C}, D = {D}")


def _padded_row(N):
    return -(-N // XR) * XR


def _max_batch(N, C, D):
    # batch elements per launch: every flattened 1-D extent (x, output, the channel-first planes
    # and the K1 -> K3 gate plane, up to 128 rows past the batch) stays inside int32
    per_b = N * (_padded_row(N) + XR) * max(C, D)
    return (2**31 - 1 - 128 * max(C, D)) // per_b


def _plan(B, N, C, D, outgoing):
    """-> (pipe, Np, compile keys) for one launch group of B batch elements (no chunking)."""
    Np = _padded_row(N)
    # batch-pipelined chain: B >= 2 and N > 128 (K1 of batch b + 1 overlaps the contraction of
    # batch b). Its per-batch K1 writes whole 128-row gate tiles, so one batch spans whole tiles:
    # the row stride is padded until N * Np is a multiple of 128 (only odd N need it).
    if B >= 2 and N > 128:
        if (N * Np) % 128:
            Np += XR
        cfg = _k2_cfg(N, D)
        keys = [
            ("pk1", C, D, True),
            ("pk1", C, D, False),
            ("pk2", C, D, bool(outgoing)) + cfg,
            ("pk3", C, D),
        ]
        return True, Np, keys
    cfg = _k2_cfg(N, B * D)
    return False, Np, [("fwd", C, D, bool(outgoing)) + cfg]


def _chunks(B, N, C, D):
    max_b = _max_batch(N, C, D)
    if max_b < 1:
        raise ValueError(
            f"trimul: one batch element of N = {N} exceeds the int32 range of the kernels "
            "(N * (Np + 64) * max(C, D) > 2^31 - 1 - 128 * max(C, D); the router admits "
            "B * N * N * max(C, 2D) < 2^31)"
        )
    if B <= max_b:
        return [(0, B)]
    nchunk = -(-B // max_b)
    bc = -(-B // nchunk)
    return [(b0, min(B, b0 + bc)) for b0 in range(0, B, bc)]


def compile_keys(B, N, C, D, outgoing, has_bias):
    """Compile keys that run(...) compiles for these arguments (host only: no GPU, no compile).

    Key fields: ("fwd", C, D, outgoing, tile_m, tile_n, cluster_m, defer) -- single-launch
    chain; ("pk1", C, D, head), ("pk2", C, D, outgoing, tile_m, tile_n, cluster_m, defer),
    ("pk3", C, D) -- batch-pipelined chain (B >= 2, N > 128). has_bias, eps, B, N and the K3
    stagger are run-time arguments of every configuration."""
    _check_class(C, D)
    keys = []
    for b0, b1 in _chunks(B, N, C, D):
        for k in _plan(b1 - b0, N, C, D, outgoing)[2]:
            if k not in keys:
                keys.append(k)
    return keys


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


def _k1_sched(num_tiles, pairs, c):
    # K1 work split (split, nfull): the first nfull row tiles (whole persistent rounds) run as
    # whole tiles; the remaining tail tiles are split `split` ways over their channel-group
    # pairs so the last round is short. A split item re-loads its x tile (~0.15 tile per item)
    ovh = 0.15 if c >= 256 else 0.05
    return _tail_cost(
        num_tiles,
        _num_sms(),
        [s for s in (1, 2, 3, 4, 5, 6, 8, 10) if pairs % s == 0],
        ovh,
    )[1:]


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
        raise ValueError(f"trimul kernel requires N >= 128 (got N = {N})")
    chunks = _chunks(B, N, C, D)
    if len(chunks) > 1:
        # batch elements are independent: equal chunks, each inside the int32 range. Chunk
        # bases of x / output stay 16-byte aligned (C * 2 bytes per row); the mask is read
        # element-wise (2-byte alignment) and the scratch planes are allocated per chunk.
        for b0, b1 in chunks:
            _run1(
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
        return
    _run1(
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


def _run1(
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
    pipe, Np, keys = _plan(B, N, C, D, outgoing)
    hb = 1 if bool(has_bias) else 0
    eps_f = float(eps)
    arch, _ = FAMILY.device(x)
    dev = x.device
    nn = N * Np
    mp = B * nn
    num_tiles = (mp + 127) // 128
    # K3 half-tile stagger of odd CTAs: only when K3 runs more than one persistent round
    stg_on = 1 if num_tiles > _num_sms() else 0
    s1, f1 = _k1_sched(num_tiles, D // math.gcd(D, 64) + C // 256, C)
    # K3: a tail split hands each of the two channel-group pairs of a row tile to its own CTA
    s3, f3 = _tail_cost(num_tiles, _num_sms(), (1, 2), 0.1)[1:]
    # L2 policy of the contraction: while the product plane (what K3 re-reads first) fits in
    # L2 at most ~1.5x over, K2 reads a/b evict-first (dead after K2) and writes the product
    # evict-last so most of it is still in L2 when K3 loads its tiles. Mid-size products (up to
    # K2_LAST_MB, ~6x L2) are written evict-last too, so the planes written last are still in
    # L2 for K3 (a/b evict-normal for K2's own operand reuse; measured 0.5-2 % at N = 383-512,
    # 4.5 % at B = 4, N = 256). Larger products stream out evict-first: evict-last there costs
    # K2 its a/b reuse (measured +1.5 % at N = 767-1024 and in the large batch pipelines).
    if mp * D * 2 <= (72 << 20):
        k2_ld_pol, k2_st_pol = L2_EVICT_FIRST, L2_EVICT_LAST
    elif mp * D * 2 <= (K2_LAST_MB << 20):
        k2_ld_pol, k2_st_pol = L2_EVICT_NORMAL, L2_EVICT_LAST
    else:
        k2_ld_pol, k2_st_pol = L2_EVICT_NORMAL, L2_EVICT_FIRST
    # a / b planes small enough to stay in L2 until the contraction reads them: evict-last
    k1_st_pol = L2_EVICT_LAST if 2 * mp * D * 2 <= (36 << 20) else L2_EVICT_NORMAL
    at = torch.empty((D * mp,), device=dev, dtype=torch.bfloat16)
    bt = torch.empty((D * mp,), device=dev, dtype=torch.bfloat16)
    prod = torch.empty((D * mp,), device=dev, dtype=torch.bfloat16)
    # W'go rows follow the interleaved W'p / W'g rows (K1 streams them as extra groups)
    wp2 = torch.empty(((4 * D + C) * C,), device=dev, dtype=torch.bfloat16)
    wg2 = torch.empty(
        (8,), device=dev, dtype=torch.bfloat16
    )  # unused (interleaved weights)
    # prep outputs (8D) + slack
    vec1 = torch.empty(
        (8 * D + 2 * (num_tiles + 1) * 128 + 2 * (4 * Np + 128),),
        device=dev,
        dtype=torch.float32,
    )
    wpo2 = torch.empty((C * D,), device=dev, dtype=torch.bfloat16)
    wgo2 = wp2[4 * D * C :]
    vec = torch.empty((8 * C,), device=dev, dtype=torch.float32)
    # output gate plane written by K1 (every row of every 128-row tile), read by K3
    gt = torch.empty((num_tiles * 128 * C,), device=dev, dtype=torch.float16)
    wargs = (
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
    )
    if pipe:
        head, k1n, k2k, k3k = keys
        cfg = keys[2][4:8]
        # contraction clusters running beside K1: their share of the SMs follows the
        # contraction : projection FLOP ratio (D N : C (4 D + C)), weighted by the lower
        # per-SM efficiency of the contraction tile (measured: 128 x 256 1.1, 192 x 192 1.4)
        r = (1.4 if cfg[0] == 192 else 1.1) * D * N / (C * (4 * D + C))
        g2 = max(1, round((_num_sms() // 2) * r / (1.0 + r)))
        k2_cap = g2 if cfg[2] == 2 else 2 * g2
        k1_cap = _num_sms() - 2 * g2

        def _k1(key, b, cap):
            FAMILY.launch(
                key,
                arch,
                (
                    mask[b].reshape(-1),
                    x[b].reshape(-1),
                    *wargs,
                    at[b * nn :],
                    bt[b * nn :],
                    wp2,
                    wg2,
                    wpo2,
                    wgo2,
                    vec1,
                    vec,
                    gt[b * nn * C :],
                ),
                f32=(eps_f,),
                i32=(N, Np, hb, B * nn, cap),
                i64=(k1_st_pol,),
            )

        _k1(head, 0, _num_sms())
        # Ordering rule (!945 review, item 6): the weight prep (in the head image, a plain
        # launch) writes wp2 / vec1 / vec, and every K1 reads them. The head K1 waits for
        # the prep (griddepcontrol.wait), but the later K1s launch with PDL behind the
        # previous batch's contraction and do not wait, so without this they were ordered
        # behind the prep only by occupancy (the head K1 filling all 132 SMs). A plain
        # stream-ordered kernel here starts only after the prep and the head K1 have
        # completed, and every later kernel of the chain launches behind it: the prep is
        # complete before any K1 reads its outputs, whatever the SM count or concurrent
        # work. Cost: K2(0) no longer overlaps the head K1's tail (it waited for K1(0)'s
        # outputs anyway). PDL stays between the later chain kernels.
        torch.empty((1,), device=dev, dtype=torch.int32).zero_()
        for b in range(B):
            FAMILY.launch(
                k2k,
                arch,
                (at[b * nn :], bt[b * nn :], prod[b * nn :]),
                i32=(N, Np, D, B * nn, k2_cap if b + 1 < B else (1 << 20)),
                i64=(k2_ld_pol, k2_st_pol),
            )
            if b + 1 < B:
                _k1(k1n, b + 1, k1_cap)
        FAMILY.launch(
            k3k,
            arch,
            (prod, gt, wpo2, vec, output.view(-1)),
            f32=(eps_f,),
            i32=(N, Np, B, s3, f3, stg_on),
        )
        return
    (key,) = keys
    FAMILY.launch(
        key,
        arch,
        (
            x.view(-1),
            mask.reshape(-1),
            *wargs,
            at,
            bt,
            prod,
            wp2,
            wg2,
            wpo2,
            wgo2,
            vec1,
            vec,
            gt,
            output.view(-1),
        ),
        f32=(eps_f,),
        i32=(N, Np, B, s1, f1, s3, f3, hb, stg_on),
        i64=(k2_ld_pol, k2_st_pol, k1_st_pol),
    )
