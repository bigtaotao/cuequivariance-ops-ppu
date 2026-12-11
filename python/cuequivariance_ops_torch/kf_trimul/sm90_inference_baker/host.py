# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: LicenseRef-NvidiaProprietary
#
# NVIDIA CORPORATION, its affiliates and licensors retain all intellectual
# property and proprietary rights in and to this material, related
# documentation and any modifications thereto. Any use, reproduction,
# disclosure or distribution of this material and related documentation
# without an express license agreement from NVIDIA CORPORATION or
# its affiliates is strictly prohibited.
"""KF TriMul sm90 inference, Baker 384/256 sub-slot (campaign x42rxyvxj56nx8sp8tx0sjm5hm, kernel 614ef06096) on prebuilt cubins.

The export's ``run()`` (``cpp/trimul_cutedsl/generation_inputs/kf_trimul_sm90_inference_baker/kernel.py``)
with its one compiled whole-layer callable (``_get_fwd``: TriMulForward, four PDL-chained
launches) replaced by ``FAMILY.launch``: same scratch sizes, configuration choice and launch
arguments. B, N and the work splits are runtime arguments of the images; the SM count is
baked (grid cap) for the one validated product (132 SMs), and ``Family(..., sms=132)``
declines any other device, so the cost models below read that constant.
"""

import math

import torch

from ..aot_host import Family

FAMILY = Family("kf_trimul_sm90_inference_baker", {(9, 0): "sm_90a"}, sms=132)


def available(device=None) -> bool:
    return FAMILY.available(device)


def _num_sms():
    return FAMILY.sms


# The export's configuration constants and helpers, verbatim (kernel.py K2_DEFER,
# K3_GATE_FIRST, _K2_EFF_LEGACY, _K2_EFF_NARROW, _k2_cost, _k2_tile, _x_rows, _tail_cost,
# _k3_bj, _k1_sched, _split).
K3_GATE_FIRST = False
K2_DEFER = True

# relative MMA-area throughput of each contraction variant (tile_n, cluster_m); K2 runs close
# to the L2->SMEM bandwidth limit, so the 2-CTA B-multicast 128 x 256 tile is the reference.
_K2_EFF_LEGACY = {(0, 1): 0.77, (192, 1): 0.85, (256, 2): 1.0}
# 160 / 224 wide tiles (no cluster), outgoing (K-major) operands only: incoming MN-major B
# tiles of those widths fall back to a 64B swizzle and measured slower than the legacy tiles
_K2_EFF_NARROW = {(160, 1): 0.76, (224, 1): 0.83}


def _k2_cost(n, l, tn, cm, eff, pair_pad=True):  # noqa: E741 (verbatim from the export)
    # padded tile area per wave; a 2-CTA cluster pairs row tiles, so an odd row-tile count
    # runs one all-padding tile per column block
    w = 128 if tn == 0 else tn
    mt = -(-n // 128)
    if pair_pad:
        units, slots = -(-mt // cm) * -(-n // w) * l, _num_sms() // cm
    else:
        units, slots = mt * -(-n // w) * l, _num_sms()
    return max(units / slots, 1.0) * 128 * w / eff


def _k2_tile(n, l, outgoing, d):  # noqa: E741 (verbatim from the export)
    # contraction tile 128 x tile_n (0: 128 x 128 ping-pong) and cluster size: minimize the
    # padded tile area per wave, weighted by the measured relative efficiency of each variant
    if n <= 128:
        return 128, 1
    best = min(
        _K2_EFF_LEGACY, key=lambda o: _k2_cost(n, l, *o, _K2_EFF_LEGACY[o], False)
    )
    # outgoing, narrow contraction widths (the contraction dominates the chain), n >= 256: a
    # 160 / 224 wide tile when it pads at least 6% less effective area than the legacy choice
    # (whose 2-CTA cluster may run an all-padding row tile)
    if outgoing and d <= 128 and n >= 256:
        eff = _K2_EFF_NARROW
        alt = min(eff, key=lambda o: _k2_cost(n, l, *o, eff[o]))
        if _k2_cost(n, l, *alt, eff[alt]) < 0.94 * _k2_cost(
            n, l, *best, _K2_EFF_LEGACY[best]
        ):
            return alt
    return best


def _x_rows(n, c):
    # rows per x TMA box: larger boxes cut TMA issue overhead in K1/K3, but the padded row
    # stride roundup(n, xr) adds wasted positions; per-box overhead modeled as inversely
    # proportional to the box size (xr rows x K1's k-block width)
    bk = 32 if c >= 512 else min(64, c)
    best, best_cost = 8, None
    for xr in (8, 16, 32, 64):
        cost = (-(-n // xr) * xr) / n * (1.0 + 90.0 / (xr * bk))
        if best_cost is None or cost < best_cost:
            best, best_cost = xr, cost
    return best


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


def _k3_bj(n, c, d, num_tiles, b=1):
    # Baker widths (C = 384, D = 256): gate-first K3 on (128 / bj) x bj position tiles unless the
    # problem is small enough for OutProjFH's channel-group split (3 groups per row tile).
    # -> (bj, split, nfull): tile width and tail split (over the two 192-channel groups) with
    # the fewest persistent rounds; the narrower tile pads less of the last column block but
    # runs ~10% slower per tile
    if c != 384 or d != 256 or num_tiles * 3 <= _num_sms():
        return 0, 1, 0
    best = None
    for bj, slow in ((64, 1.0), (32, 1.1)):
        tiles = -(-n // bj) * -(-n // (128 // bj)) * b
        cost, s, nfull = _tail_cost(tiles, _num_sms(), (1, 2), 0.05)
        if best is None or cost * slow < best[0] - 1e-9:
            best = (cost * slow, bj, s, nfull)
    return best[1:]


def _k1_sched(num_tiles, pairs, occ, c):
    # K1 work split (split, nfull): the first nfull row tiles (whole persistent rounds) run as
    # whole tiles; the remaining tail tiles are split `split` ways over their channel-group
    # pairs so the last round is short. A split item re-loads its x tile, which (single x
    # buffer at C >= 256) stalls the MMAs: ~0.15 tile per item (measured), ~0.05 when the
    # x tile is double-buffered.
    ovh = 0.15 if c >= 256 else 0.05
    return _tail_cost(
        num_tiles,
        _num_sms() * occ,
        [s for s in (1, 2, 3, 4, 6, 8) if pairs % s == 0],
        ovh,
    )[1:]


def _split(num_tiles, groups):
    # largest split of `groups` channel groups that keeps every work item in one wave
    best = 1
    for s in (2, 3, 4, 6, 8):
        if groups % s == 0 and num_tiles * s <= _num_sms():
            best = s
    return best


def _max_b(N, C, D):
    """run()'s batch chunk bound: the images index flattened 1-D views with int32 extents."""
    xr = _x_rows(N, C)
    Np = (N + xr - 1) // xr * xr
    return max(1, (2**31 - 1) // (N * Np * max(C, D)))


def _chunks(B, N, C, D):
    """run()'s equal batch chunks [(b0, b1)] (one chunk unless the int32 range is exceeded)."""
    max_b = _max_b(N, C, D)
    if B <= max_b:
        return [(0, B)]
    bc = -(-B // -(-B // max_b))
    return [(b0, min(B, b0 + bc)) for b0 in range(0, B, bc)]


def image_key(B, N, C, D, has_bias, outgoing) -> tuple:
    """The image one unchunked call launches (kernel.py ``_get_fwd``'s cache key)."""
    xr = _x_rows(N, C)
    Np = (N + xr - 1) // xr * xr
    num_tiles = (B * N * Np + 127) // 128
    k3_bj = _k3_bj(N, C, D, num_tiles, B)[0]
    tile_n, k2_cm = _k2_tile(N, B * D, outgoing, D)
    k2_defer = min(8, N // 64) if (K2_DEFER and tile_n in (160, 224, 256)) else 0
    return (
        "fwd",
        C,
        D,
        bool(has_bias),
        bool(outgoing),
        tile_n,
        k2_cm,
        k2_defer,
        xr,
        k3_bj,
    )


def image_keys(B, N, C, D, has_bias, outgoing) -> list:
    """Every image one call launches (the cubin host contract; tests check coverage)."""
    keys = {
        image_key(b1 - b0, N, C, D, has_bias, outgoing)
        for b0, b1 in _chunks(B, N, C, D)
    }
    return sorted(keys, key=str)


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
    chunks = _chunks(B, N, C, D)
    if len(chunks) > 1:  # never on the allow list; kept as the export does it
        for b0, b1 in chunks:
            run(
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
    arch, _ = FAMILY.device(x)
    dev = x.device
    xr = _x_rows(N, C)
    Np = (N + xr - 1) // xr * xr
    mp = B * N * Np
    num_tiles = (mp + 127) // 128
    k3_bj, s3k, f3 = _k3_bj(N, C, D, num_tiles, B)
    key = image_key(B, N, C, D, has_bias, outgoing)
    # small problems: spread each row tile's channel groups over several CTAs
    s1, f1 = _k1_sched(
        num_tiles, D // math.gcd(D, 64), 2 if C == 32 and D == 32 else 1, C
    )
    s3 = (
        s3k
        if k3_bj
        else _split(
            num_tiles, C // (192 if (K3_GATE_FIRST and C == 384) else math.gcd(C, 128))
        )
    )
    at = torch.empty((D * mp,), device=dev, dtype=torch.bfloat16)
    bt = torch.empty((D * mp,), device=dev, dtype=torch.bfloat16)
    prod = torch.empty((D * mp,), device=dev, dtype=torch.bfloat16)
    wp2 = torch.empty((4 * D * C,), device=dev, dtype=torch.bfloat16)
    wg2 = torch.empty((8,), device=dev, dtype=torch.bfloat16)  # unused
    # prep outputs (8D) + input-LN row statistics handed from K1 to K3 (+ slack: OutProjFGT's
    # last row slabs may read statistics of positions past the end; never stored)
    vec1 = torch.empty(
        (8 * D + 2 * (num_tiles + 1) * 128 + 2 * (4 * Np + 128),),
        device=dev,
        dtype=torch.float32,
    )
    wpo2 = torch.empty((C * D,), device=dev, dtype=torch.bfloat16)
    wgo2 = torch.empty((C * C,), device=dev, dtype=torch.bfloat16)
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
            wg2,
            wpo2,
            wgo2,
            vec1,
            vec,
            output.view(-1),
        ),
        f32=(float(eps),),
        i32=(N, Np, B, s1, f1, s3, f3),
    )
