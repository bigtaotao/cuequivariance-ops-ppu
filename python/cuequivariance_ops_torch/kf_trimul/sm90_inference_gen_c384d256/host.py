# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: LicenseRef-NvidiaProprietary
#
# NVIDIA CORPORATION, its affiliates and licensors retain all intellectual
# property and proprietary rights in and to this material, related
# documentation and any modifications thereto. Any use, reproduction,
# disclosure or distribution of this material and related documentation
# without an express license agreement from NVIDIA CORPORATION or
# its affiliates is strictly prohibited.
"""H100 v2 generalist TriMul inference, C/D = 384/256, on prebuilt cubins (BIO-1364).

KF campaign 363en9knps65x7w7va24zv32nc, kernel 51dc63921b, round 3. The export's ``run()``
(``cpp/trimul_cutedsl/generation_inputs/kf_trimul_sm90_inference_gen_c384d256/kernel.py``) with its
compiled whole-layer callable replaced by ``FAMILY.launch``: the same scratch sizes, configuration
choice and launch arguments. The helpers below are copied from the export. The SM count
is baked (132: H100 SXM / H200 / GH200); ``Family(..., sms=132)`` declines any other device.
"""

import math

import torch

from ..aot_host import Family

FAMILY = Family("kf_trimul_sm90_inference_gen_c384d256", {(9, 0): "sm_90a"}, sms=132)


def available(device=None) -> bool:
    return FAMILY.available(device)


def _num_sms():
    return FAMILY.sms


# ---- from the export (AST-checked: tests/test_trimul_kf_host_drift.py) ----
K1_CONTIG_TILES_PER_SM = 2


K1_CM = 2


K3_BN = 192


L2KEEP_MIN = 20 << 20


L2KEEP_MAX = 70 << 20


XKEEP_MAX = 16 << 20


XR = 64


SUPPORTED_CD = ((384, 256),)


REGIMES = (
    (128, ("n128", 0, 1, 1, False, 128)),
    (192, ("n192", 192, 2, 1, True, 64)),
    (256, ("n256", 256, 2, 1, True, 128)),
    (384, ("n384", 384, 1, 1, False, 128)),
    (512, ("n512", 256, 2, 2, True, 128)),
    (None, ("nbig", 256, 2, 1, True, 128)),
)


def _check(C, D, N):
    if (C, D) not in SUPPORTED_CD:
        raise ValueError(
            f"trimul: unsupported channel class (C, D) = ({C}, {D}); supported {SUPPORTED_CD}"
        )
    if N < 128:
        raise ValueError(
            f"trimul: N = {N} < 128 is not supported (smaller N use the fallback)"
        )


def _regime(n):
    for bound, regime in REGIMES:
        if bound is None or n <= bound:
            return regime


def _key(C, D, outgoing, n):
    return ("trimul_fwd", C, D, bool(outgoing), _regime(n)[0])


def compile_keys(B, N, C, D, outgoing, has_bias):
    """Compile keys a call with these arguments compiles (host-only; no GPU, no compile).
    Key = (name, C, D, outgoing, size regime of N): 2 directions x 6 regimes = 12 keys for the
    supported class. B, has_bias and every schedule / cache-policy switch are run-time arguments."""
    _check(C, D, N)
    return [_key(C, D, outgoing, N)]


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


def _k1_sched(num_tiles, pairs, slots, c):
    # K1 work split (split, nfull): the first nfull row tiles (whole persistent rounds) run as
    # whole tiles; the remaining tail tiles are split `split` ways over their channel-group
    # pairs so the last round is short. A split item re-loads its x tile, which (single x
    # buffer at C >= 256) stalls the MMAs: ~0.15 tile per item (measured), ~0.05 when the
    # x tile is double-buffered.
    ovh = 0.15 if c >= 256 else 0.05
    return _tail_cost(
        num_tiles, slots, [s for s in (1, 2, 3, 4, 6, 8) if pairs % s == 0], ovh
    )[1:]


def _k3_sched(n, b, bj, c, slots):
    # K3 tail split (split, nfull) over the two 192-channel output groups for the regime's
    # (128 / bj) x bj position tiles
    tiles = -(-n // bj) * -(-n // (128 // bj)) * b
    return _tail_cost(tiles, slots, (1, c // K3_BN), 0.05)[1:]


def _batch_chunk(B, N, Np, C, D):
    # The compiled chains index flattened 1-D views with int32 extents. Batches are independent,
    # so problems whose activations or channel-first scratch would exceed the int32 range run as
    # batch chunks that each stay inside it. Chunk bases stay 16-byte aligned for every tensor:
    # x / output (N^2 * C * 2 bytes per batch, C % 8 == 0) always; the BF16 mask needs
    # chunk * N^2 % 8 == 0 (a multiple of 8 batch elements for odd N).
    max_b = (2**31 - 1) // (N * Np * max(C, D))
    if max_b < 1:
        raise ValueError(
            f"trimul: one batch element of N = {N} exceeds the int32 range of the kernels "
            "(N * Np * max(C, D) >= 2^31; the router admits B * N * N * max(C, 2D) < 2^31)"
        )
    if B <= max_b:
        return B
    g = 8 // math.gcd(N * N, 8)
    return max(g, max_b // g * g) if max_b >= g else max_b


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
    _check(C, D, N)
    Np = (N + XR - 1) // XR * XR
    bc = _batch_chunk(B, N, Np, C, D)
    if bc < B:
        for b0 in range(0, B, bc):
            b1 = min(B, b0 + bc)
            # the kernels assume 16-byte aligned tensors (assumed_align=16): a mask chunk
            # starts b0 * N * N * 2 bytes in, which is not a multiple of 16 for odd N, so
            # copy it then (x / output chunks: C * 2 = 768 bytes per row, always aligned).
            # Direct callers only: the router never sends a 384/256 call that chunks.
            m = mask[b0:b1]
            if m.data_ptr() % 16:
                m = m.clone()
            run(
                x[b0:b1],
                m,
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
    nsm = _num_sms()
    regime = _regime(N)
    mp = B * N * Np
    num_tiles = (mp + 127) // 128
    key = _key(C, D, bool(outgoing), N)
    k1c = 1 if num_tiles >= K1_CONTIG_TILES_PER_SM * nsm else 0
    s1, f1 = _k1_sched(-(-num_tiles // K1_CM), D // math.gcd(D, 64), nsm // K1_CM, C)
    s3, f3 = _k3_sched(N, B, regime[5], C, nsm)
    l2k = 1 if L2KEEP_MIN < 4 * D * B * N * Np <= L2KEEP_MAX else 0
    if l2k == 0 and 2 * C * B * N * N <= XKEEP_MAX:
        l2k = 2
    dk = min(16 if N > 512 else 8, N // 64)
    at = torch.empty((D * mp,), device=dev, dtype=torch.bfloat16)
    bt = torch.empty((D * mp,), device=dev, dtype=torch.bfloat16)
    prod = torch.empty((D * mp,), device=dev, dtype=torch.bfloat16)
    wp2 = torch.empty((4 * D * C,), device=dev, dtype=torch.bfloat16)
    wg2 = torch.empty(
        (8,), device=dev, dtype=torch.bfloat16
    )  # unused (interleaved weights)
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
        i32=(N, Np, B, s1, f1, s3, f3, nsm, 1 if has_bias else 0, k1c, l2k, dk),
    )
