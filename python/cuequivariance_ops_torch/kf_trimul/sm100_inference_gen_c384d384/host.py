# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: LicenseRef-NvidiaProprietary
#
# NVIDIA CORPORATION, its affiliates and licensors retain all intellectual
# property and proprietary rights in and to this material, related
# documentation and any modifications thereto. Any use, reproduction,
# disclosure or distribution of this material and related documentation
# without an express license agreement from NVIDIA CORPORATION or
# its affiliates is strictly prohibited.
"""B200 v2 generalist TriMul inference for C/D = 384/384, on prebuilt cubins (BIO-1364).

KF campaign zm8w3xfm2x7qn19g2aq17fhqdr, kernel c160362db5, round 1. The export's host side
(``cpp/trimul_cutedsl/generation_inputs/kf_trimul_sm100_inference_gen_c384d384/kernel.py``: ``run()`` and every helper it
calls, VERBATIM) with its compiled whole-layer callable replaced by ``FAMILY.launch``: the same
configuration choice, grid sizes, launch arguments and stream order. Scratch comes from the
PyTorch caching allocator per call (the export keeps a per-stream workspace instead; every element
a call reads is written earlier in the same call, so the output does not depend on it). ``Family(..., sms=148)`` declines any other device.
"""

import torch

from ..aot_host import Family

FAMILY = Family("kf_trimul_sm100_inference_gen_c384d384", {(10, 0): "sm_100a"}, sms=148)


def available(device=None) -> bool:
    return FAMILY.available(device)


def _num_sms(device):
    """The images' SM count (Family declines any other device)."""
    return FAMILY.sms


class _Launch:
    """The export's compiled callable for one image: positional tensors, then float32 and
    int32 scalars, in the export's call order (the image's launch signature)."""

    def __init__(self, key):
        self.key = key

    def __call__(self, *args):
        tensors = [a for a in args if isinstance(a, torch.Tensor)]
        f32 = [a for a in args if isinstance(a, float)]
        i32 = [int(a) for a in args if isinstance(a, int)]
        assert len(tensors) + len(f32) + len(i32) == len(args), self.key
        FAMILY.launch(self.key, FAMILY.device(tensors[0])[0], tensors, f32=f32, i32=i32)


class _Geometry:
    """The ``Pipeline`` fields run() reads (Pipeline.__init__, verbatim formulas)."""

    def __init__(self, C, D):
        TN, NT, NBp = _proj_cfg(C, D)
        self.R = NBp * NT
        self.W = self.R * C + C * C + C * D
        self.uvl = 2 * self.R + 4 * C
        self.NTo = _out_cfg(C)


def _pipeline(*args):
    """The export's ``_pipeline(...)`` -> (callable, Pipeline): the image of key (KIND, *args)."""
    return _Launch(("pipe", *args)), _Geometry(args[0], args[1])


def _workspace(device, *sizes):
    """The export's ``_workspace(..., nb, nf)``: (bf16 [nb], fp32 [nf]) scratch, allocated per
    call on the current stream (nothing is kept between calls)."""
    nb, nf = sizes[-2], sizes[-1]
    dev = torch.device("cuda", device) if isinstance(device, int) else device
    return (
        torch.empty((nb,), device=dev, dtype=torch.bfloat16),
        torch.empty((nf,), device=dev, dtype=torch.float32),
    )


# ---- verbatim from the export ----
def _use_2cta(C):
    # measured: 2-CTA + 16-warp projection epilogue wins for C >= 256 and C == 32 but
    # loses 2-19% for C = 64/128, which keep the 1-CTA / 8-warp configuration
    return C >= 256 or C == 32


def _proj_cfg(C, D):
    TN = min(128, 2 * D)
    NT = 2 * TN
    NBp = (2 * D) // TN
    return TN, NT, NBp


def _out_cfg(C):
    return C if C <= 128 else 128


def _use_par(C, D):
    # resident-x projection: x tile + weight ring + epilogue staging must fit
    TN, NT, NBp = _proj_cfg(C, D)
    return _use_2cta(C) and NBp > 1 and C * 256 + 2 * NBp * NT * 4 <= 112 * 1024


def _grid(B, NN, NB, two_cta, sms):
    if two_cta:
        return 2 * min(B * ((NN + 255) // 256) * NB, sms // 2)
    return min(B * ((NN + 127) // 128) * NB, sms)


def _con_cfg(N):
    """(two_cta, NT) of the contraction tiles, from the N regime only:
    1-CTA 128 x 256 when one 256-wide tile covers a plane whose 128-tiling would leave a
    second, mostly empty tile column (128 < N <= 224); 1-CTA 128 x 128 for the other
    N <= 384 (no or little padding with 128 tiles); 2-CTA 256 x 256 above 384."""
    if 128 < N <= 224:
        return (False, 256)
    return (False, 128) if N <= 384 else (True, 256)


def _key(C, D, has_bias, outgoing, N):
    """(C, D, has_bias, outgoing, contraction 2-CTA, contraction N tile, flat-T flag).
    The contraction config depends only on the N regime (_con_cfg).  The odd-N handling
    is run-time (padded-plane TMA stores in ProjGemmAR, run-time contraction epilogue);
    the flat-T flag is a key field only for classes without the resident-x projection
    (not the C = D = 384 class, where it is always None)."""
    two_c, nt_c = _con_cfg(N)
    flat = None if _use_par(C, D) else (N % 8 == 0)
    return (C, D, bool(has_bias), bool(outgoing), two_c, nt_c, flat)


def compile_keys(B, N, C, D, outgoing, has_bias):
    """Host-only: the compile keys a call with these arguments compiles (no GPU, no compile)."""
    return [_key(C, D, has_bias, outgoing, N)]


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
    D = p_in_weight.shape[0] // 2
    if N < 128:
        raise ValueError(f"trimul sm100 kernel: N >= 128 required (got N = {N})")
    if C % 8 or D % 8:
        raise ValueError(
            f"trimul sm100 kernel: C % 8 == 0 and D % 8 == 0 required (C = {C}, D = {D})"
        )
    NN = N * N
    Np = (N + 7) // 8 * 8
    NNp = (NN + 7) // 8 * 8
    if NN * max(C, 2 * D) >= 2**31 or N * Np >= 2**31:
        raise ValueError(
            "trimul sm100 kernel: one batch element exceeds 2^31 elements (N too large)"
        )
    dev = x.device
    sms = _num_sms(dev)
    key = _key(C, D, has_bias, outgoing, N)
    two_c, nt_c = key[4], key[5]
    f, g = _pipeline(*key)
    L = B * D
    wsb, wsf = _workspace(dev, g.W + 2 * L * N * Np + L * NNp, g.uvl + B * NN)
    TN, NT, NBp = _proj_cfg(C, D)
    two = _use_2cta(C)
    g_proj = _grid(B, NN, NBp, two, sms)
    g_out = _grid(B, NN, C // g.NTo, two, sms)
    Vc = 2 if two_c else 1
    tiles_c = L * ((N + 128 * Vc - 1) // (128 * Vc)) * ((N + nt_c - 1) // nt_c)
    g_con = Vc * min(tiles_c, sms // Vc)
    f(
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
        float(eps),
        g_proj,
        g_con,
        g_out,
    )


# ---- end of verbatim code ----


def image_keys(B, N, C, D, has_bias, outgoing) -> list:
    """Every image one call launches (the cubin host contract; tests check coverage): the
    export's own ``compile_keys``."""
    return [
        ("pipe", *key)
        for key in compile_keys(B, N, C, D, bool(outgoing), bool(has_bias))
    ]
