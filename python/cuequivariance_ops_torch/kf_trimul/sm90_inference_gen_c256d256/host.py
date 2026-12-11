# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: LicenseRef-NvidiaProprietary
#
# NVIDIA CORPORATION, its affiliates and licensors retain all intellectual
# property and proprietary rights in and to this material, related
# documentation and any modifications thereto. Any use, reproduction,
# disclosure or distribution of this material and related documentation
# without an express license agreement from NVIDIA CORPORATION or
# its affiliates is strictly prohibited.
"""H100 v2 generalist TriMul inference, C/D = 256/256, on prebuilt cubins (BIO-1364).

KF campaign bzq4npa40x0p9efp9s7bq28yvr, kernel 3d706702ba, round 3. The export's ``run()``
(``cpp/trimul_cutedsl/generation_inputs/kf_trimul_sm90_inference_gen_c256d256/kernel.py``) with its
compiled whole-layer callable replaced by ``FAMILY.launch``: the same scratch sizes, configuration
choice and launch arguments. The helpers below are copied from the export. The SM count
is baked (132: H100 SXM / H200 / GH200); ``Family(..., sms=132)`` declines any other device.
"""

import torch

from ..aot_host import Family

FAMILY = Family("kf_trimul_sm90_inference_gen_c256d256", {(9, 0): "sm_90a"}, sms=132)


def available(device=None) -> bool:
    return FAMILY.available(device)


def _num_sms():
    return FAMILY.sms


# ---- from the export (AST-checked: tests/test_trimul_kf_host_drift.py) ----
def _shape_config(n):
    # Six intervals, derived from tile widths; no exact-shape specialization.
    # (M tile, N tile, cluster M, cluster N, deferred K stages, X box rows)
    if n < 160:
        return (128, 128, 1, 1, 0, 32)
    if n < 224:
        return (192, 192, 1, 1, 0, 64)
    if n < 352:
        return (128, 256, 2, 1, 4, 128)
    if n <= 448:
        return (128, 192, 1, 2, 0, 128)
    if n <= 640:
        return (128, 256, 2, 2, 4, 128)
    return (128, 256, 2, 1, 4, 128)


def _x_rows(n, c):
    return _shape_config(n)[5]


def compile_keys(B, N, C, D, outgoing, has_bias):
    """Exactly the host compile key; runtime B/N/bias and small-regime K3 choice."""
    if C != 256 or D != 256:
        raise ValueError("This kernel supports C=D=256")
    tm, tn, cm, cn, defer, xr = _shape_config(N)
    # First two size regimes contain both output paths in one host binary.
    # All remaining regimes retain their verified wide-only output choice.
    alt = "runtime" if (tn == 128 or tm == 192) else "wide"
    return [("fwd", C, D, bool(outgoing), tm, tn, cm, defer, xr, 0, alt, cn)]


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


def _k1_sched(num_tiles, pairs, occ, c):
    # K1 work split (split, nfull): the first nfull row tiles (whole persistent rounds) run as
    # whole tiles; the remaining tail tiles are split `split` ways over their channel-group
    # pairs so the last round is short. A split item re-loads its x tile, which (single x
    # buffer at C >= 256) stalls the MMAs: ~0.15 tile per item (measured), ~0.05 when the
    # x tile is double-buffered.
    ovh = 0.05
    return _tail_cost(
        num_tiles,
        _num_sms() * occ,
        [s for s in (1, 2, 3, 4, 6, 8) if pairs % s == 0],
        ovh,
    )[1:]


# ---- end of the export's helpers ----


def image_keys(B, N, C, D, has_bias, outgoing) -> list:
    """Every image one call launches (the cubin host contract; tests check coverage): the
    export's own ``compile_keys``."""
    return sorted(
        set(compile_keys(B, N, C, D, bool(outgoing), bool(has_bias))), key=str
    )


# The kernels index flattened 1-D views with int32 extents: the channel-first planes
# (D * B * N * Np elements) and x / output (B * N^2 * C <= B * N * Np * C). With C = D = 256 both
# stay inside int32 while B * N * Np < 2^31 / 256. The router admits B * N^2 * max(C, 2D) < 2^31
# only, which keeps every admitted call inside; this kernel does not chunk the batch, so run()
# refuses a call outside (one compare per call).
MAX_POSITIONS = 2**31 // 256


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
    # raises for C, D != 256 (the class check) before anything else
    key = compile_keys(B, N, C, D, bool(outgoing), bool(has_bias))[0]
    arch, _ = FAMILY.device(x)
    xr = _x_rows(N, C)
    Np = (N + xr - 1) // xr * xr
    dev = x.device
    mp = B * N * Np
    if mp >= MAX_POSITIONS:
        raise ValueError(
            f"trimul: B = {B}, N = {N} exceeds the int32 range of the kernel "
            "(B * N * Np >= 2^31 / 256; the router admits B * N * N * max(C, 2D) < 2^31)"
        )
    num_tiles = (mp + 127) // 128
    s1, f1 = _k1_sched(num_tiles, 4, 1, C)
    s3, f3 = 1, num_tiles
    at = torch.empty((D * mp,), device=dev, dtype=torch.bfloat16)
    bt = torch.empty((D * mp,), device=dev, dtype=torch.bfloat16)
    prod = torch.empty((D * mp,), device=dev, dtype=torch.bfloat16)
    wp2 = torch.empty((4 * D * C,), device=dev, dtype=torch.bfloat16)
    wg2 = torch.empty(
        (8,), device=dev, dtype=torch.bfloat16
    )  # unused (interleaved weights)
    stat_fields = 1 if C == 256 and D == 256 else 2
    vec1 = torch.empty(
        (8 * D + stat_fields * ((num_tiles + 1) * 128 + 4 * Np + 128),),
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
        # the export's trailing Boolean has_bias is a "bool" image parameter, read from i32
        i32=(N, Np, B, s1, f1, s3, f3, 1 if has_bias else 0),
    )
