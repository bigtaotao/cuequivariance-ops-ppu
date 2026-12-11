# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: LicenseRef-NvidiaProprietary
#
# NVIDIA CORPORATION, its affiliates and licensors retain all intellectual
# property and proprietary rights in and to this material, related
# documentation and any modifications thereto. Any use, reproduction,
# disclosure or distribution of this material and related documentation
# without an express license agreement from NVIDIA CORPORATION or
# its affiliates is strictly prohibited.
"""KF TriMul sm100 inference v21_cd (campaign h15dv1s9yd0d1dky3xszbb769r, kernel 4d957a5013) on prebuilt cubins.

The export's ``run()`` (``cpp/trimul_cutedsl/generation_inputs/kf_trimul_sm100_inference_v21_cd/kernel.py``)
with its compiled host callables (``_pipeline``: phase "all" = four PDL-chained launches,
or "pre" + "post" around a ``torch.bmm`` (cuBLAS) contraction for N >= 512 or N == 384
with B * D >= 512) replaced by ``FAMILY.launch``: same scratch sizes, configuration
choice, grid sizes, launch arguments and stream order. B and N are runtime shapes of the
images; the SM count only sizes the persistent grids and is read from the device at run
time.
"""

import torch

from ..aot_host import Family

FAMILY = Family("kf_trimul_sm100_inference_v21_cd", {(10, 0): "sm_100a"}, sms=148)


def available(device=None) -> bool:
    return FAMILY.available(device)


# The export's configuration helpers, verbatim (kernel.py _use_2cta, _proj_cfg, _out_cfg,
# _use_par, _grid, _con_cfg).
def _use_2cta(C):
    return C >= 256 or C == 32


def _proj_cfg(C, D):
    TN = min(128, 2 * D)
    NT = 2 * TN
    NBp = (2 * D) // TN
    return TN, NT, NBp


def _out_cfg(C):
    return C if C <= 128 else 128


def _use_par(C, D, par128=False):
    # resident-x projection: x tile + weight ring + epilogue staging must fit
    TN, NT, NBp = _proj_cfg(C, D)
    two = _use_2cta(C) or (par128 and C == 128)
    return two and NBp > 1 and C * 256 + 2 * NBp * NT * 4 <= 112 * 1024


def _grid(B, NN, NB, two_cta, sms):
    if two_cta:
        return 2 * min(B * ((NN + 255) // 256) * NB, sms // 2)
    return min(B * ((NN + 127) // 128) * NB, sms)


def _con_cfg(N):
    """(two_cta, NT) of the contraction tiles: 128 x 128 for small / ragged N, 256 x 256 above."""
    return (False, 128) if N <= 384 else (True, 256)


def _choice(B, N, D):
    """run()'s choices: (use_cublas, ring, par128, dv)."""
    par128 = True
    ring = N >= 1024
    dv = 0
    use_cublas = N >= 512 or (N == 384 and B * D >= 512)
    return use_cublas, ring, par128, dv


def image_keys(B, N, C, D, has_bias, outgoing) -> list:
    """Every image one call launches (kernel.py ``_pipeline``'s cache keys; the cubin host
    contract, tests check coverage)."""
    two_c, nt_c = _con_cfg(N)
    use_cublas, ring, par128, dv = _choice(B, N, D)
    pair_store = _use_par(C, D, par128) and N >= 1024
    phases = ("pre", "post") if use_cublas else ("all",)
    return [
        ("pipe", C, D, bool(has_bias), bool(outgoing), two_c, nt_c, N % 8 == 0, phase)
        + (pair_store, par128, ring, dv, True)
        for phase in phases
    ]


def _workspace(C, D):
    """Pipeline.__init__'s sizes: (W, uvl) = (packed weight elements, fp32 vector length)."""
    _, NT, NBp = _proj_cfg(C, D)
    R = NBp * NT
    return R * C + C * C + C * D, 2 * R + 4 * C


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
    D = p_in_weight.shape[0] // 2
    NN = N * N
    Np = (N + 7) // 8 * 8
    NNp = (NN + 7) // 8 * 8
    arch, sms = FAMILY.device(x)
    two_c, nt_c = _con_cfg(N)
    use_cublas, _, par128, _ = _choice(B, N, D)
    keys = image_keys(B, N, C, D, has_bias, outgoing)
    W, uvl = _workspace(C, D)
    L = B * D
    dev = x.device
    wsb = torch.empty((W + 2 * L * N * Np + L * NNp,), device=dev, dtype=torch.bfloat16)
    wsf = torch.empty((uvl + B * NN,), device=dev, dtype=torch.float32)
    TN, NT, NBp = _proj_cfg(C, D)
    two = _use_2cta(C)
    g_proj = _grid(B, NN, NBp, two or _use_par(C, D, par128), sms)
    g_out = _grid(B, NN, C // _out_cfg(C), two, sms)
    Vc = 2 if two_c else 1
    tiles_c = L * ((N + 128 * Vc - 1) // (128 * Vc)) * ((N + nt_c - 1) // nt_c)
    g_con = Vc * min(tiles_c, sms // Vc)
    tensors = (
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
        output,
        wsb,
        wsf,
    )
    scalars = dict(f32=(float(eps),), i32=(g_proj, g_con, g_out))
    FAMILY.launch(keys[0], arch, tensors, **scalars)
    if use_cublas:
        # Both projections are planar [batch * D, i, j], with padded row stride
        # Np. Views expose only logical N; unwritten padding is never contracted.
        # cuBLAS executes on PyTorch's current stream after the pre-phase ends.
        plane = N * Np
        a = wsb.as_strided((L, N, N), (plane, Np, 1), storage_offset=W)
        b = wsb.as_strided((L, N, N), (plane, Np, 1), storage_offset=W + L * plane)
        prod = wsb.as_strided((L, N, N), (NNp, N, 1), storage_offset=W + 2 * L * plane)
        if bool(outgoing):
            torch.bmm(a, b.transpose(1, 2), out=prod)
        else:
            torch.bmm(a.transpose(1, 2), b, out=prod)
        # PDL is disabled for this phase: ordinary same-stream ordering waits
        # for cuBLAS to finish before the output GEMM reads its destination.
        FAMILY.launch(keys[1], arch, tensors, **scalars)
