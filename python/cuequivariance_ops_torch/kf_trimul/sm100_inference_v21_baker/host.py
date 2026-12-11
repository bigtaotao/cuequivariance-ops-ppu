# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: LicenseRef-NvidiaProprietary
#
# NVIDIA CORPORATION, its affiliates and licensors retain all intellectual
# property and proprietary rights in and to this material, related
# documentation and any modifications thereto. Any use, reproduction,
# disclosure or distribution of this material and related documentation
# without an express license agreement from NVIDIA CORPORATION or
# its affiliates is strictly prohibited.
"""KF TriMul sm100 inference v21_baker (campaign 5ekayg0ned5xdaa6n0qb56est8, kernel 4266bf02f4) on prebuilt cubins.

The export's ``run()`` (``cpp/trimul_cutedsl/generation_inputs/kf_trimul_sm100_inference_v21_baker/kernel.py``)
with its compiled host callables (``_pipeline``: "all" = four PDL-chained launches, or
"pre" + "post" around a ``torch.bmm`` contraction for N >= 512 with B >= 2) replaced by
``FAMILY.launch``: same scratch sizes, configuration choice, grid sizes, launch arguments
and stream order. B and N are runtime shapes of the images; the SM count only sizes the
persistent grids and is read from the device at run time.
"""

import torch

from ..aot_host import Family

FAMILY = Family("kf_trimul_sm100_inference_v21_baker", {(10, 0): "sm_100a"}, sms=148)


def available(device=None) -> bool:
    return FAMILY.available(device)


# The export's configuration helpers, verbatim (kernel.py _use_2cta, _proj_cfg, _out_cfg,
# _grid, _con_cfg).
def _use_2cta(C):
    return C >= 256 or C == 32


def _proj_cfg(C, D):
    TN = min(128, 2 * D)
    NT = 2 * TN
    NBp = (2 * D) // TN
    return TN, NT, NBp


def _out_cfg(C):
    return C if C <= 128 else 128


def _grid(B, NN, NB, two_cta, sms):
    if two_cta:
        return 2 * min(B * ((NN + 255) // 256) * NB, sms // 2)
    return min(B * ((NN + 127) // 128) * NB, sms)


def _con_cfg(N, B):
    """(two_cta, NT) of the contraction tiles: 128 x 128 for small / ragged N, 256 x 256 above."""
    if N <= 128 or 256 < N <= 320:
        return (False, 128)
    if 320 < N <= 384:
        # 2 x 2 tiles of 256 x 192 per plane: 2-CTA halves the B operand traffic per CTA
        return (True, 192)
    return (True, 256)


def _use_blas(B, N):
    """run()'s split: the contraction runs as a cuBLAS batched GEMM between "pre" and "post"."""
    return N >= 512 and B >= 2


def image_keys(B, N, C, D, has_bias, outgoing) -> list:
    """Every image one call launches (kernel.py ``_pipeline``'s cache keys; the cubin host
    contract, tests check coverage)."""
    two_c, nt_c = _con_cfg(N, B)
    parts = ("pre", "post") if _use_blas(B, N) else ("all",)
    return [
        ("pipe", C, D, bool(has_bias), bool(outgoing), two_c, nt_c, N % 8 == 0, part)
        for part in parts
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
    two_c, nt_c = _con_cfg(N, B)
    keys = image_keys(B, N, C, D, has_bias, outgoing)
    W, uvl = _workspace(C, D)
    L = B * D
    dev = x.device
    wsb = torch.empty((W + 2 * L * N * Np + L * NNp,), device=dev, dtype=torch.bfloat16)
    wsf = torch.empty((uvl + B * NN,), device=dev, dtype=torch.float32)
    _, _, NBp = _proj_cfg(C, D)
    two = _use_2cta(C)
    g_proj = _grid(B, NN, NBp, two, sms)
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
    if len(keys) == 1:
        FAMILY.launch(keys[0], arch, tensors, **scalars)
        return
    # projection (CuTe DSL image) -> contraction as a cuBLAS batched GEMM -> output GEMM
    pre, post = keys
    FAMILY.launch(pre, arch, tensors, **scalars)
    planes = wsb[W : W + 2 * L * N * Np].view(2, L, N, Np)[:, :, :, :N]
    a, b = planes[0], planes[1]
    prod = (
        wsb[W + 2 * L * N * Np : W + 2 * L * N * Np + L * NNp]
        .view(L, NNp)[:, :NN]
        .view(L, N, N)
    )
    if outgoing:
        torch.bmm(
            a, b.transpose(1, 2), out=prod
        )  # P_l[i, j] = sum_k A_l[i, k] B_l[j, k]
    else:
        torch.bmm(
            a.transpose(1, 2), b, out=prod
        )  # P_l[i, j] = sum_k A_l[k, i] B_l[k, j]
    FAMILY.launch(post, arch, tensors, **scalars)
