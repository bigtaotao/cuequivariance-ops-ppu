# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: LicenseRef-NvidiaProprietary
#
# NVIDIA CORPORATION, its affiliates and licensors retain all intellectual
# property and proprietary rights in and to this material, related
# documentation and any modifications thereto. Any use, reproduction,
# disclosure or distribution of this material and related documentation
# without an express license agreement from NVIDIA CORPORATION or
# its affiliates is strictly prohibited.
"""H100 generalist TriMul inference, C/D = 128/128, on prebuilt cubins (BIO-1364).

KF campaign 1j3tg68n2d48k9s9m82w0xjj1m, kernel 29e086ddde, round 6 (the bias-race repair of the
v2 kernel e4d066a3d3; serves calls with and without bias). The export's ``run()``
(``cpp/trimul_cutedsl/generation_inputs/kf_trimul_sm90_inference_gen_c128d128/kernel.py``) with its
compiled whole-layer callable replaced by ``FAMILY.launch``: the same scratch sizes (including the
product plane that aliases ``at`` / ``bt`` in the regimes where the export reuses it),
configuration choice and launch arguments. The helpers below are copied from the
export. The SM count is baked (132: H100 SXM / H200 / GH200); ``Family(..., sms=132)`` declines
any other device.
"""

import torch

from ..aot_host import Family

FAMILY = Family("kf_trimul_sm90_inference_gen_c128d128", {(9, 0): "sm_90a"}, sms=132)


def available(device=None) -> bool:
    return FAMILY.available(device)


def _num_sms():
    return FAMILY.sms


# ---- from the export (AST-checked: tests/test_trimul_kf_host_drift.py) ----
_REGIMES = {
    # N = 128: 128 x 128 contraction tiles (two cooperative warpgroups), no deferred stores
    "n128": (128, 128, 1, 0, 64, True, "rw", False, False, False),
    # 128 < N <= 192: one 192 x 192 tile per (batch, channel) plane
    "n192": (192, 192, 1, 2, 64, True, "rw3", False, False, False),
    # 192 < N <= 256: 128 x 256 tiles, the two row tiles of a column block share B (2-CTA);
    # blocked a / b planes (-5 % at B = 16, neutral at B = 1 / 4); two-consumer K3 with
    # dynamic items (measured +1.5..2 % over the three-consumer K3 at B = 1, N = 256)
    "n256": (256, 128, 2, 3, 64, True, "rw", True, False, True),
    # 256 < N <= 384: 192 x 192 tiles, 2-CTA B multicast (row-major planes); two-consumer K3
    # with dynamic items (measured +2..3 % over the three-consumer K3 at N = 383 / 384)
    "n384": (192, 192, 2, 4, 64, True, "rw", False, False, True),
    # Biased, B >= 4 or when a 16-row stride saves padding: 16-row intermediate stride and
    # single-CTA dynamic contraction tiles (no cluster coupling; measured -2..-6 % at
    # B = 4, N = 384 and B = 8, N = 300; +3..5 % at B = 1, which keeps n384)
    "n384pad16": (192, 192, 1, 4, 16, True, "rw", False, True, True),
    # 384 < N < 1024: 128 x 256 tiles, 2-CTA B multicast, blocked a / b planes
    "m256c2": (256, 128, 2, 6, 64, True, "rw", True, False, True),
    # 384 < N <= 512 or 896 < N < 1024 (four row tiles per column block) and B * N^2 >= 2^20
    # (no bias): 4-CTA B multicast, plain stream order after K1
    "m256c4": (256, 128, 4, 6, 64, False, "rw", True, False, True),
    # N >= 1024: 128 x 256 tiles without cluster, dynamic tile schedule
    "l256": (256, 128, 1, 16, 64, True, "rw", True, True, True),
    # N >= 1024 where 192 x 192 tiles pad clearly less (no bias)
    "l192": (192, 192, 1, 16, 64, True, "rw", True, True, True),
    # one batch element whose intermediates reach 1.8e9 bytes (N >= ~2620): 8-row stride
    # granularity (keeps them below 2^31 bytes up to the 2^31-element limit) and the
    # cooperative-store K3 (the TMA-store K3 is not used that close to the 32-bit range)
    "huge": (256, 128, 1, 16, 8, True, "rwc", False, True, False),
}
# bytes of one D-channel bf16 intermediate (D * positions * 2) above which a batch is split
# into chunks, and above which a single batch element runs the "huge" regime
_SCRATCH_LIMIT = 1800000000
# the per-chunk position count B * N^2 from which the 4-CTA cluster pays off
_MCAST4_MIN_POS = 1 << 20
_K2_EFF_M192 = 0.92


def _rup(a, b):
    return (a + b - 1) // b * b


def _l192_better(n):
    # large N: 192 x 192 tiles (three MMA warpgroups, ~8% lower throughput per tile area) when
    # they pad at least 5% less effective contraction area than 128 x 256 tiles
    a256 = _rup(n, 128) * _rup(n, 256)
    a192 = _rup(n, 192) * _rup(n, 192) / _K2_EFF_M192
    return a192 < 0.95 * a256


def _regime(b, n, has_bias):
    if n * _rup(n, 64) * 256 >= _SCRATCH_LIMIT:
        return "huge"
    if n <= 128:
        # with biases, N = 128 shares the 192 x 192 regime (keeps the key budget)
        return "n192" if has_bias else "n128"
    if n <= 192:
        return "n192"
    if n <= 256:
        return "n256"
    if n <= 384:
        if has_bias and (b >= 4 or _rup(n, 16) < _rup(n, 64)):
            return "n384pad16"
        return "n384"
    if n < 1024:
        if not has_bias and (n <= 512 or n > 896) and b * n * n >= _MCAST4_MIN_POS:
            return "m256c4"
        return "m256c2"
    if not has_bias and _l192_better(n):
        return "l192"
    return "l256"


def _chunks(B, N):
    # Batches are independent: problems whose intermediates would reach _SCRATCH_LIMIT bytes
    # run as near-equal batch chunks below it (inputs / outputs are sliced, never copied; the
    # mask is read with element loads, so a chunk's mask base needs no extra alignment).
    per_b = N * _rup(N, 64) * 256
    max_b = max(1, (_SCRATCH_LIMIT - 1) // per_b)
    nchunk = -(-B // max_b)
    bc = -(-B // nchunk)
    return [(b0, min(B, b0 + bc)) for b0 in range(0, B, bc)]


def _key(C, D, has_bias, outgoing, regime):
    return ("trimul_fwd", C, D, bool(has_bias), bool(outgoing), regime)


def compile_keys(B, N, C, D, outgoing, has_bias):
    """Compile keys of the configurations a call with these arguments compiles (host-only)."""
    _check_class(N, C, D)
    keys = []
    for b0, b1 in _chunks(B, N):
        k = _key(C, D, has_bias, outgoing, _regime(b1 - b0, N, bool(has_bias)))
        if k not in keys:
            keys.append(k)
    return keys


def _check_class(N, C, D):
    if C != 128 or D != 128:
        raise ValueError(
            f"trimul kernel supports C = D = 128 only (got C = {C}, D = {D})"
        )
    if N < 128:
        raise ValueError(f"trimul kernel supports N >= 128 only (got N = {N})")
    # one batch element's intermediates (8-row stride granularity) must stay below 2^31 bytes;
    # this is N <= 2896, i.e. the B * N^2 * 2D < 2^31 limit at B = 1 (larger B is chunked)
    if N * _rup(N, 8) * 256 >= 2**31:
        raise ValueError(f"trimul kernel supports N <= 2896 only (got N = {N})")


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
    _check_class(N, C, D)
    has_bias = bool(has_bias)
    outgoing = bool(outgoing)
    arch, _ = FAMILY.device(x)
    dev = x.device
    xv = x.view(-1)
    mv = mask.reshape(-1)
    ov = output.view(-1)
    for b0, b1 in _chunks(B, N):
        nb = b1 - b0
        regime = _regime(nb, N, has_bias)
        cfg = _REGIMES[regime]
        key = _key(C, D, has_bias, outgoing, regime)
        # padded position space: row stride Np (multiple of the x TMA box height) for the
        # channel-first intermediates; every kernel bounds its boxes by the true N
        xr = 32 if has_bias and regime == "n192" else cfg[4]
        Np = _rup(N, xr)
        mp = nb * N * Np
        num_tiles = (mp + 127) // 128
        # K1 row tiles of 64 rows; the register-A K1 (one item per MMA warpgroup) runs whole
        # items only
        s1, f1 = 1, (mp + 63) // 64
        # K16 steps of real positions in the last K64 block of the deferred-store contraction
        # (zero padding beyond N is skipped)
        ktr = (N % 64 + 15) // 16 if (cfg[3] > 1 and 0 < N % 64 <= 48) else 4
        # moderate sizes (< 2^20 padded positions): keep the contraction's products L2-resident
        # for the output stage
        l2f = 1 if mp < (1 << 20) else 0
        # small problems (a / b planes 2 * D * mp bf16 below ~80 MB): evict-first x loads and
        # contraction operand loads, so each stage's output stays in L2 for the next stage
        if mp < 160000:
            l2f |= 2
        # small problems whose product lines are 128-byte aligned per channel plane: K3 drops
        # each line from L2 after reading it
        if mp < 160000 and mp % 64 == 0:
            l2f |= 4
        # a / b planes (2 * D * mp bf16) below ~40 MB: K1 stores them evict-last
        if mp < 80000:
            l2f |= 8
        # x, a / b and products below ~40 MB: K1 keeps x L2-resident for K3
        if mp < 40000:
            l2f |= 16
        at = torch.empty((D * mp,), device=dev, dtype=torch.bfloat16)
        bt = torch.empty((D * mp,), device=dev, dtype=torch.bfloat16)
        # One CTA consumes each complete n128/n192 A plane before its stores.
        # Plain n384 has one two-CTA cluster across all contraction M rows.
        # Incoming: a cluster reads its B columns via multicast, then stores
        # product columns into exactly those consumed columns. Outgoing swaps
        # operands and transposes C, giving each cluster original A rows instead.
        # Each cluster's aliased region is disjoint; reuse is within this call.
        if (cfg[0] == cfg[1] and cfg[3] <= 2) or (regime == "n384" and outgoing):
            prod = at
        elif regime == "n384":
            prod = bt
        else:
            # Only l192 has compact product rows; A/B and K1 keep Np64.
            pmp = nb * N * _rup(N, 8) if regime == "l192" else mp
            prod = torch.empty((D * pmp,), device=dev, dtype=torch.bfloat16)
        # [8D unused | input-LN row statistics handed from K1 to K3 (+ slack)]
        vec1 = torch.empty(
            (8 * D + 2 * (num_tiles + 1) * 128 + 2 * (4 * Np + 128),),
            device=dev,
            dtype=torch.float32,
        )
        wpo2 = torch.empty((C * D,), device=dev, dtype=torch.bfloat16)
        wgo2 = torch.empty((C * C,), device=dev, dtype=torch.bfloat16)
        vec = torch.empty((4 * C,), device=dev, dtype=torch.float32)
        e0, e1 = b0 * N * N * C, b1 * N * N * C
        FAMILY.launch(
            key,
            arch,
            (
                xv[e0:e1],
                mv[b0 * N * N : b1 * N * N],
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
                wpo2,
                wgo2,
                vec1,
                vec,
                ov[e0:e1],
            ),
            f32=(float(eps),),
            i32=(N, Np, nb, s1, f1, ktr, l2f),
        )
